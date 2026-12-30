# Stage 1 methods guide: Frangi and Simple_AV_seg

Stage 1 has three segmentation methods. The first, TotalSegmentator, is covered in the
[Stage 1 code guide](stage1_code_guide.md). This guide covers the other two, which run after it and
use its masks. (They were called "Stage 2" until December 2026; Stage 2 now means validation and
measurement.) It is written in the same way: each idea in plain words first, the technical term after.

| Method | What it gives | Where | File |
|---|---|---|---|
| **2. Frangi vesselness** (classical filter, no training) | arteries + veins **together** | laptop CPU | [`src/stage1/step2_segment/frangi.py`](../src/stage1/step2_segment/frangi.py), [`scripts/run_frangi.py`](../scripts/run_frangi.py) |
| **3. Simple_AV_seg** (deep learning) | arteries and veins **separately** | UM DICC GPU | [`src/stage1/step2_segment/av_separation.py`](../src/stage1/step2_segment/av_separation.py), [`scripts/run_av_seg.py`](../scripts/run_av_seg.py) — see [section 8](#8-simple_av_seg-artery-and-vein-separately) |

Neither method changes the TotalSegmentator files.
Here "Stage 1 done", in messages and file names, means `run_stage1.py` has finished. Each method writes into its own folder inside the case
folder and has its own done marker, log and summary CSV.

---

## 1. Key ideas

| Plain words | Technical term |
|---|---|
| How the brightness curves around a voxel: like a bowl (blob), a gutter (tube) or a fold (sheet) | the **Hessian** (3D second derivatives) and its three **eigenvalues** |
| A score from 0 to 1 for "this voxel looks like the middle of a bright tube" | **vesselness** (Frangi, 1998) |
| How wide a tube the filter is looking for, set by how much the image is blurred first | the **scale** σ (sigma) |
| Making voxels cubic (same size in every direction) by interpolation | **isotropic resampling** |
| A yes/no mask made from a score by a cut-off | **thresholding** |
| A value chosen by reasoning but not yet tested on data | **PROVISIONAL** (marked in the config) |

---

## 2. The order the files are called in

```
scripts/run_frangi.py
  main()             load config -> find cases -> for each mode, for each case: process_case()
  process_case()     the steps for ONE case:

    1  src/stage1/step2_segment/totalseg_inputs.py  run_stage1.py done? lung + airway masks there? find the CT (see section 4)
    2  src/stage1/step2_segment/frangi.py           crop -> HU window -> isotropic -> vesselness -> back to the CT grid
    3  src/stage1/step2_segment/frangi.py           binary mask: threshold, inside the lung, outside the airway exclusion zone
    4  src/stage1/step3_qc/qc2_methods.py           QC: technical (rerun) vs quality flags
    5  src/common/method_records.py                 frangi_done.json (written last), one row in results/frangi_summary.csv

  rethreshold_case() steps 3-5 only, from the saved vesselness map (no filtering)
  shared helpers: src/common/io.py (save_mask_like, save_float_like),
                  src/common/summary.py (logging, case folder)
  settings:       configs/default.yaml -> "frangi", "qc_stage2", "path_map"
```

---

## 3. Frangi, step by step, and why

### 3.1 Crop to the lungs
**What.** Only the lung bounding box plus 10 mm (`crop_margin_mm`) is filtered.
**Why.** Vessels are only wanted inside the lungs, and the box is roughly 40 % of the CT, which
saves the same share of time and memory. The margin keeps the filter's edge effects away from
lung voxels and includes the airway just outside the lung.

### 3.2 HU window, scaled to 0..1
**What.** HU is clipped to `hu_window` (PROVISIONAL `[-1000, 300]`) and scaled to 0..1.
**Why.** Without clipping, bone, dense contrast and HiPaS padding (−3000) would dominate the
Hessian. Scaling to 0..1 means that `gamma` and the threshold mean the same in every scan.
**The window and `gamma` must be frozen together.** A different window changes every vessel's
contrast in 0..1 units, so a `gamma` tuned for one window is wrong for another.

### 3.3 Make the voxels cubic (isotropic resampling)
**The problem.** `skimage.filters.frangi` measures distances in voxels and assumes every voxel is
a cube. HiPaS voxels are e.g. 0.70 × 0.70 × 1.0 mm. A tube running head to foot would look 30 %
shorter than it is, and the same σ would blur 0.7 mm in one direction and 1.0 mm in another.
Giving skimage a different σ per axis does **not** fix this: its derivatives would still be per
voxel, not per mm (checked in the skimage source).
**What.** The cropped CT is resampled by linear interpolation to cubic voxels of the CT's finest
spacing (`iso_spacing_mm: null`, e.g. 0.703 mm). Only the head–foot direction is interpolated, so
no in-plane detail is lost. The vesselness is computed on this grid and resampled back onto the
CT grid (linear). The first voxel of both grids is the same point, so nothing shifts
(`tests/test_frangi.py` checks this).

### 3.4 Vesselness at several scales
**What.** One scale per vessel size, set in mm (`sigmas_mm`) and converted to voxels of the cubic
grid. A voxel's vesselness is its best score over all scales.

**Choosing the scales.** On synthetic tubes, a tube of radius *r* gives its strongest score at
σ ≈ 0.7 *r* (theory: *r*/√2), so σ ≈ 0.35 × diameter. Typical intrapulmonary vessel diameters
on adult CT are roughly (approximate, textbook-level values):

| Vessels | Diameter | Best σ |
|---|---|---|
| lobar | ~7–12 mm | ~2.5–4.2 mm |
| segmental | ~4–7 mm | ~1.4–2.5 mm |
| subsegmental | ~2–4 mm | ~0.7–1.4 mm |
| smaller branches | ~1–2 mm | ~0.35–0.7 mm: at or below the voxel size, not resolvable |

Each scale responds to a broad range of sizes, so steps of ~1.5× cover 2–12 mm:
`[0.75, 1.25, 2.0, 3.0, 4.0]` mm (PROVISIONAL). The smallest is kept just above one HiPaS voxel:
below one voxel, skimage switches to a 12× longer filter (slow) and the result is mostly noise.
The hilum and the central vessels are outside the lung mask and are not part of this mask.

**Two problems in skimage's `frangi` (0.25.2), and the fix (`mode: normalised`).**

1. *No σ² normalisation.* The Hessian comes from `_hessian_matrix_with_gaussian`
   (`skimage/feature/corner.py:195-222`): plain Gaussian second derivatives, never multiplied by
   σ². A tube's Hessian strength falls as 1/σ². On synthetic tubes of contrast 1 at σ = radius:

   | Tube radius (voxels) | Hessian strength *s* | *s* × σ² |
   |---|---|---|
   | 1 | 0.473 | 0.473 |
   | 2 | 0.107 | 0.430 |
   | 4 | 0.026 | 0.422 |

   The "structuredness" term `1 − exp(−s² / 2γ²)` (`skimage/filters/ridges.py:300-302`) therefore
   gives wide vessels a low score.
2. *γ depends on the image.* With `gamma=None`, skimage sets γ to half the largest Hessian
   strength in the whole input, once, at the first σ (`ridges.py:288-289`), and reuses it for
   every larger σ. The scores then depend on the scan, on the crop and on the order of the scales,
   so one threshold would not mean the same thing in every case.

**Fix.** `frangi` is called once per σ with γ/σ². This is mathematically the same as using the
σ²-normalised Hessian (σ² × *s*) with a **fixed** γ, because σ²*s*/γ = *s*/(γ/σ²). The blob and
plate ratios are unchanged by the factor. The result is the standard scale-normalised Frangi
measure. `tests/test_frangi.py` checks it: tubes of radius 1, 2 and 4 voxels score
0.72 / 0.67 / 0.66 in normalised mode, and 0.72 / 0.08 / 0.005 with plain skimage and the same γ.

`mode: skimage` runs plain `skimage.filters.frangi` (all scales in one call; γ from
`skimage_gamma`, null = automatic) for comparison, and writes `frangi_skimage/`.

Normalised σ² × *s* has no units and is the same whether σ is counted in voxels or in mm, so γ does
not depend on the voxel size.

### 3.5 Memory: fitting a 16 GB laptop
At its peak, skimage's `frangi` holds about 30 float32 arrays of the image size (Hessian
components, eigenvalues, sorting indices, intermediate terms). For a whole 512 × 512 × 300 CT
that is ~9 GB per scale, and more in float64. Three choices keep it small:
1. only the lung box is filtered (section 3.1);
2. everything is float32;
3. in normalised mode, the cubic crop is filtered in head–foot **slabs** (`slab_slices`, 96),
   each read with an overlap of 6σ on both sides. With a fixed γ, a voxel's score depends only on
   its neighbourhood, and Gaussian tails beyond 6σ are below 10⁻⁸. So slabs give the same result
   as the whole crop (tested: largest difference 1.2 × 10⁻⁶) while memory depends on the slab size
   (~2 GB), not on the scan.

skimage mode cannot use slabs, because its automatic γ depends on the whole image. It needs ~5 GB
for a typical crop.

### 3.6 From score to mask: lung, airway, threshold
**What.** `frangi_vessels = vesselness ≥ threshold AND lung_whole AND NOT airway_excluded`.
- `threshold` is PROVISIONAL (0.10), with one value per mode because the scores are scaled differently.
- `airway_excluded` = the airway exclusion zone, set by `airway_exclusion` (PROVISIONAL, default
  `model_wall`):

| `airway_exclusion` | zone removed from the mask |
|---|---|
| `none` | nothing |
| `dilate` | the TotalSegmentator airway mask grown by `airway_dilation_mm` (PROVISIONAL 2 mm), a true distance in mm |
| `model_wall` (default) | the TotalSegmentator airway mask + its airway-wall mask (`candidate_av/totalseg_lung_airways_wall`), no dilation |

**Why remove the airway wall.** The airway mask covers the air inside the bronchi. The bronchial
**wall** is a thin bright tube around it, which the filter cannot tell from a vessel. A fixed shell
(`dilate`) removes the wall, but also any vessel lying within that distance. After LEGACY was dropped,
the airway mask (trachea + `lung_airways`) follows the bronchi much further out, and a 2 mm shell around
it removed 17.7 % of the expert vessel volume on HiPaS 107 (5.7 % with the old airway). `model_wall`
removes the wall the model actually drew instead: thick where the wall is thick, thin where it is thin.
**The final mode will be chosen on the tuning cases, not on HiPaS 107 alone** (results in section 7).

**Re-thresholding.** `vesselness.nii.gz` is saved **before** the lung and airway masking, so a new
threshold or airway exclusion needs no filtering (seconds):
```powershell
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --threshold 0.15
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --airway-exclusion dilate --airway-dilation-mm 1
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --airway-exclusion model_wall
```
`--airway-dilation-mm` alone implies `--airway-exclusion dilate`. The previous values (threshold,
airway exclusion, dilation, volume) are kept in `rethreshold_history` in `frangi_done.json`.

---

## 4. Finding the TotalSegmentator results on another machine (`path_map`)

`ct_metadata.json` stores **absolute** paths, so a case processed on UM DICC points to
`/scr/user/.../converted/hipas/107/ct.nii.gz`, which does not exist on the laptop.
[`src/stage1/step2_segment/totalseg_inputs.py`](../src/stage1/step2_segment/totalseg_inputs.py) looks for the CT in this order:
1. the stored path;
2. the stored path with its root replaced, using `path_map` in the config (DICC → laptop);
3. rebuilt from the raw data with `prepare.prepare_case` (HiPaS: writes the NIfTI copy to
   `converted_root`). The rebuilt CT must have the **same shape and affine** as `ct_metadata.json`,
   or the case fails.

`frangi_done.json` records which of the three was used (`ct_found_by`). Masks are found relative to
the case folder, so they already work anywhere. Not done yet (option 2, would change `run_stage1.py`):
it could also store each path relative to its root.

---

## 5. Outputs

```
results/<dataset>/<case_id>/
    frangi/                    mode normalised (default)
        vesselness.nii.gz      float32 0..1 on the CT grid; before lung/airway masking; 0 outside the crop
        frangi_vessels.nii.gz  binary mask: arteries + veins TOGETHER (never an artery mask)
        airway_excluded.nii.gz the airway exclusion zone removed from the mask (airway_exclusion)
        qc.json, qc.csv        QC (technical vs quality flags)
        frangi.log             log for this case
        frangi_done.json       written last: settings, inputs, QC, software versions
    frangi_skimage/            the same files, for mode skimage
results/frangi_summary.csv     one row per case and mode (column "mode")
results/logs/frangi_<time>.log one log per run; versions and settings at the top
```

`frangi_done.json` records: `mode`, `gamma`, `sigmas_mm`, `hu_window`, `threshold`, `alpha`, `beta`,
`airway_exclusion`, `airway_dilation_mm` (null unless `dilate`); the crop, the isotropic grid and σ in voxels (`processing`); the CT path and
how it was found; the TotalSegmentator settings (device, fast, use_roi_subset, TotalSegmentator version);
volume, % of lung, number of pieces; the QC flags; software versions.

### QC ([`src/stage1/step3_qc/qc2_methods.py`](../src/stage1/step3_qc/qc2_methods.py))
Same two flag types as QC 2, decided by cause:

| Type | When |
|---|---|
| **technical** (rerun) | a file is missing; a file is not on the CT grid; a mask is not 0/1; the vesselness has NaN or values outside 0..1, or is all zero (the filter produced nothing) |
| **quality** (keep, record) | the mask is empty although the vesselness is not (threshold too high); volume outside `frangi_percent_of_lung` (PROVISIONAL 1–15 %); < 80 % inside the lung |

Also reported, without flags: number of connected pieces, the largest piece's share, the
vesselness range. QC never changes a mask and never stops the run.

---

## 6. How to run

```powershell
python tests/test_frangi.py                                       # ~15 s, synthetic data
python scripts/run_frangi.py --dataset hipas --list               # cases, run_stage1.py / Frangi status
python scripts/run_frangi.py --dataset hipas --case 107           # normalised mode
python scripts/run_frangi.py --dataset hipas --case 107 --mode both
python scripts/run_frangi.py --dataset hipas                      # all cases run_stage1.py finished; resumes
```
Same options as `run_stage1.py` (`--config`, `--raw-root`, `--results-root`, `--converted-root`,
`--dataset`, `--ct-dir`, `--case`, `--case-index`, `--overwrite`, `--list`), plus `--mode`,
`--rethreshold`, `--threshold`, `--airway-exclusion`, `--airway-dilation-mm`, and for test runs `--sigmas-mm` with
`--variant NAME` (output in `frangi_<NAME>/`, so the default result is never overwritten; `--sigmas-mm`
without `--variant` is refused). A case that `run_stage1.py` has not finished fails with a clear message and the
batch carries on.

One-off check against the expert labels (HiPaS): `python scripts/compare_frangi_gt.py --case-dir
results/hipas/107 --gt-dir data_converted/hipas/107` (recall, precision, Dice inside the lung; recall
for wide and narrow vessels; writes `frangi_vs_gt.csv` in the case folder).

**3D Slicer:** load the CT (`frangi_done.json` → `ct_nifti`), then `frangi/frangi_vessels.nii.gz`
and `frangi_skimage/frangi_vessels.nii.gz` as label maps or segmentations. `vesselness.nii.gz` can
be shown as a colour overlay (window 0–1).

---

## 7. Test results

**HiPaS 107 (unenhanced, 0.703 × 0.703 × 1.0 mm), laptop CPU, 20 December 2026.** TotalSegmentator masks from
the full-resolution UM DICC run (`--no-roi-subset`), copied to `results/hipas/107`. All settings as in
the config (PROVISIONAL: window −1000..300 HU, γ 0.15, σ 0.75–4 mm, α = β = 0.5, threshold 0.10,
airway dilation 2 mm).

| | normalised (`frangi/`) | plain skimage (`frangi_skimage/`) |
|---|---|---|
| Time (whole case / filter only) | 784 s / 749 s | 554 s / 521 s |
| Estimated peak filter memory | ~2 GB (slabs of 96) | ~6 GB (whole crop) |
| Vessel volume | **101.2 mL** (2.83 % of lung) | **35.6 mL** (1.00 % of lung) |
| Pieces (≥ 1 mL) / largest piece's share | 4218 (8) / 22 % | 2521 (1) / 3 % |
| QC | passed | passed (just at the 1 % lower limit) |

The cubic crop was 271 × 378 × 419 voxels (42.9 M). The stored DICC CT path did not exist on the
laptop and `data_converted/hipas/107` did not exist yet, so the first run rebuilt the CT with
`prepare_case` (shape and affine matched); the second run found it through `path_map`.

**Agreement with TotalSegmentator `vessels_combined`** (the old `lung_vessels_LEGACY` mask, since
dropped; 89.9 mL inside the lung and outside the airway exclusion). This is agreement with another method, **not accuracy** (that needs the expert labels):

| | normalised | skimage |
|---|---|---|
| share of the Frangi mask inside TotalSegmentator's vessels | 71 % | 95 % |
| share of TotalSegmentator's vessels covered | 80 % | 37 % |
| covered, vessels of local radius < 1 mm / 1–2 mm / 2–3.5 mm | 72 % / 85 % / 90 % | 40 % / 42 % / 14 % |

The skimage mask lies entirely inside the normalised mask. Plain skimage misses most wide vessels,
which is the missing σ² normalisation (section 3.4). Its automatic γ was 0.191, close to the
normalised mode's γ/σ² = 0.132 at the first scale, so γ is not the main cause on this case.

Re-threshold test (on a copy): threshold 0.15 → 72.1 mL, 33 s, previous values kept in `rethreshold_history`.

Estimates written down before the run: normalised ≈ 18 min and 50–120 mL; skimage ≈ 13 min and
5–40 mL with an automatic γ of about 0.5. Volumes were within the ranges and both runs were faster
than estimated. The γ guess was wrong (0.191).


**Against the expert labels (gt_artery + gt_vein), inside the lung — HiPaS 107, 20 Dec 2026**
([`scripts/compare_frangi_gt.py`](../scripts/compare_frangi_gt.py); one case, provisional settings, so
a first look and not the Tier 1 evaluation). Expert vessels in the lung: 115.3 mL (54.8 mL wide =
radius ≥ 2 mm, 60.5 mL narrow).

| | mask (mL) | recall | precision | Dice | recall wide (r ≥ 2 mm) | recall narrow | recall BV5-sized (r < 1.26 mm) |
|---|---|---|---|---|---|---|---|
| normalised (`frangi/`) | 101.2 | 0.54 | 0.61 | 0.57 | 0.51 | 0.56 | 0.59 |
| plain skimage (`frangi_skimage/`) | 35.6 | 0.19 | 0.63 | 0.30 | 0.12 | 0.26 | 0.30 |

These two rows used the old airway mask (trachea + LEGACY bronchi) with a 2 mm dilation.
**After LEGACY was dropped** (masks rebuilt with `rebuild_stage1_masks.py` into `results_lungvessels/`,
25 Dec 2026; airway = trachea + `lung_airways`, 53.3 mL instead of 34.0 mL), with the new default
`airway_exclusion: model_wall`:

| | mask (mL) | recall | precision | Dice | recall wide (r ≥ 2 mm) | recall narrow | recall BV5-sized (r < 1.26 mm) |
|---|---|---|---|---|---|---|---|
| normalised (`frangi/`) | 100.6 | 0.54 | 0.62 | 0.58 | 0.51 | 0.57 | 0.60 |
| plain skimage (`frangi_skimage/`) | 36.1 | 0.20 | 0.64 | 0.30 | 0.12 | 0.27 | 0.31 |
| TotalSegmentator `lung_vessels` arteries + veins, inside the lung (reference) | 176.8 | 0.80 | 0.52 | 0.63 | 0.77 | 0.83 | 0.89 |

The reference row is now the `lung_vessels` model (scored inside the lung mask only). *Dropped LEGACY
model, for the record:* 92.8 mL, recall 0.47, precision 0.58, Dice 0.52 (wide 0.42, narrow 0.51, BV5
0.52). It found less than half of the expert vessel volume and none of the central vessels, which is
why it was dropped. The newer model finds 80 % but draws vessels wider than the experts (precision 0.52).

BV5-sized = cross-section < 5 mm², i.e. radius < √(5/π) = 1.26 mm: 18.8 mL (16 %) of the in-lung expert
vessels. Below ~1.5 mm the radius estimate reads up to 0.4 mm too large, so some true BV5 vessels are
counted as wider; the BV5 column covers the thinnest part of that class.

With the old airway mask, 5.7 % of the expert vessels lay in the airway exclusion zone, so Frangi recall
could not exceed 0.94 (with the new airway and `model_wall`: 7.9 %, cap 0.92).
Why recall is only about 0.5: the misses are mostly at the **vessel edges**, not whole vessels. 63 % of the
expert voxels lie within 1 mm of the label's edge. The normalised mask covers 77 % of the interior but
40 % of that edge band, and it touches (within 1 voxel) **99 % of the wide and 97 % of the narrow expert
centrelines** (skimage: 58 % / 89 %; TotalSegmentator: 91 % / 98 %). The expert masks are drawn wider
than either automatic mask, so voxel recall and Dice depend strongly on where each draws the vessel
boundary; the threshold changes that boundary (to be tuned). Radius = distance from the expert
centreline to the label edge (bias about +0.1 mm at 2 mm, checked on synthetic tubes).

**Expert vessels inside the airway exclusion zone** (`frangi_vs_gt_airway_exclusion.csv`; the Frangi mask
never contains these voxels, so this caps its recall). Old airway mask (trachea + LEGACY bronchi):

| airway dilation | zone in the lung | expert vessels in it | % of expert | % of wide | % of BV5-sized |
|---|---|---|---|---|---|
| 0 mm (lumen only) | 4.2 mL | 0.41 mL | 0.4 % | 0.6 % | 0.1 % |
| 1 mm | 15.9 mL | 2.23 mL | 1.9 % | 2.6 % | 1.1 % |
| 2 mm (current, PROVISIONAL) | 41.3 mL | 6.61 mL | 5.7 % | 6.6 % | 3.9 % |
| 3 mm | 80.1 mL | 12.37 mL | 10.7 % | 12.7 % | 6.8 % |

Wide vessels lose more than small ones because the large arteries run right next to the bronchi.

New airway mask (trachea + `lung_airways`, after LEGACY was dropped):

| exclusion | zone in the lung | expert vessels in it | % of expert | % of wide | % of BV5-sized |
|---|---|---|---|---|---|
| dilate 0 mm (lumen only) | 19.5 mL | 2.33 mL | 2.0 % | 2.5 % | 1.1 % |
| dilate 1 mm | 48.5 mL | 8.16 mL | 7.1 % | 7.6 % | 4.8 % |
| dilate 2 mm | 102.9 mL | 20.40 mL | **17.7 %** | 17.1 % | 13.9 % |
| dilate 3 mm | 186.7 mL | 37.43 mL | 32.5 % | 30.9 % | 26.0 % |
| **model_wall** (lumen + model's wall) | 79.4 mL | 9.10 mL | 7.9 % | 9.0 % | 4.8 % |

The new airway mask reaches much further into the lung (19.5 mL inside it vs 4.2 mL), so the same 2 mm
shell now covers 103 mL of lung and 17.7 % of the expert vessels. Even the lumen alone overlaps 2.0 % of
the expert vessels: where the model's airway and the experts' vessels disagree by a voxel or two.

**Frangi with each airway exclusion mode** (same saved vesselness map and threshold 0.10, re-masked with
the pipeline's own functions; `frangi_vs_gt_exclusion_modes.csv`):

| normalised mode | mask (mL) | recall | precision | Dice | in exclusion zone |
|---|---|---|---|---|---|
| none | 105.4 | 0.56 | 0.62 | 0.59 | 0 % |
| dilate 1 mm | 100.5 | 0.54 | 0.62 | 0.57 | 7.1 % |
| dilate 2 mm (old default) | 90.8 | 0.47 | 0.60 | 0.52 | 17.7 % |
| **model_wall (new default, PROVISIONAL)** | 100.6 | 0.54 | 0.62 | 0.58 | 7.9 % |

(skimage mode: Dice 0.31 / 0.30 / 0.27 / 0.30 in the same order.) The predicted values for `model_wall`
(100.6 mL, recall 0.54, precision 0.62, Dice 0.58) were met exactly. On this case `none` scores highest:
removing the wall barely raises precision (0.617 → 0.622) but loses true vessel voxels next to the
bronchi, so the wall is not a large source of false positives on 107. One unenhanced case cannot settle
this. **The final mode is chosen on the tuning cases, not on HiPaS 107 alone.**
The vesselness map is voxel-identical to the 20 Dec run (only the airway mask changed). Run time of the
new normalised run: 469 s (784 s on 20 Dec); the code did not change, so this is probably laptop load (a guess).

**Extra smallest scale σ = 0.5 mm: tested and dropped.** On 107 it took 1171 s instead of 784 s for
+0.24 mL (101.24 → 101.48 mL; 75 new pieces, 0.04 mL in total), with no change in recall, precision or
Dice. σ 0.5 mm is 0.71 voxels here, below what the image resolves. The σ list stays 0.75–4 mm; the test
output was deleted. (`--sigmas-mm` with `--variant` remains for such tests.)

---

## 8. Simple_AV_seg: artery and vein separately

### 8.1 What it is
[Simple_AV_seg](https://github.com/Tohsaka194/Simple_AV_seg) is described in its README as an
"unofficial implementation" of HiPaS. It is a chain of neural networks trained on HiPaS
CTs; the weights are on Zenodo (record 17073997, MIT licence; the code repo has no licence file).
We run it **as published**: the author's networks, steps and cut-offs, nothing re-trained or tuned.
The author's code and weights are **not copied** into this repo: `simple_av_seg.repo_dir` and
`simple_av_seg.weights_dir` in the config point to them, and every result records the repo's
commit hash (checked: `5373c8e`, 12 Dec 2025; another commit gives a warning).

### 8.2 The author's steps (`prediction.py`), as run by [`src/stage1/step2_segment/av_separation.py`](../src/stage1/step2_segment/av_separation.py)

| # | Plain words | What the code does |
|---|---|---|
| 1 | scale HU to 0..1 | `clip((HU + 1000) / 1600, 0, 1)` (−1000..600 HU) |
| 2 | remove noise | RED-CNN (a 2D denoising network), slice by slice. **On by default** (config `red_cnn`); off is a Tier 1 variant |
| 3 | **drop the last slice if the number of slices is odd** | `ct[:, :, :-1]` ⚠ author's behaviour, kept |
| 4 | quick first look at half resolution | lung network (> 0.51) and a coarse artery/vein network (> 0.52), half precision (fp16), result upsampled ×2 |
| 5 | **cut out the lung region** | box around the first-pass lung, `x_min:x_max` — **the max index is excluded**, so the last lung row/column/slice on each axis is cut off ⚠ author's behaviour, kept |
| 6 | vessel enhancement | the author's GPU Frangi (2D, per slice along array axis 0, σ = 0.5, 1, 1.5 voxels) |
| 7 | hint from step 4 | prior = artery × 0.25 + vein × 0.75 |
| 8 | final network | MedNeXt on 3 channels [CT, prior, Frangi], sliding window 192 × 192 × 160, fp16 → 2 output channels: artery and vein **logits** |
| 9 | yes/no masks | paste back into a zero volume; **mask = logit > 0.5** (the author's cut-off) |

⚠ Steps 3 and 5 look like small mistakes, but they are **kept on purpose** so that our masks are
the author's masks. Their effect: with an odd number of slices the top slice (axis 2 points
superior) is never segmented, and vessels in the outermost lung row/column/slice of the box are
lost. Both affect only the edge of the lung region.

Other things found while reading the author's code (not changed, because we call it as it is):
the GPU Frangi blurs with `exp(−x²/σ²)` instead of `exp(−x²/2σ²)`, so its effective σ is σ/√2;
its gradient leaves the second-to-last row at 0 (off-by-one); it sets γ per slice. The final layer
has no activation, so the outputs are **logits**, and the author's 0.5 is a cut-off on the logit
(if read as a sigmoid probability it would be ≈ 0.62; *that reading is a guess*). The artery and vein
channels are independent, so a voxel can be both; the QC reports how many.

### 8.3 What we added (all outside the author's steps)
* **Orientation.** The networks learned HiPaS arrays, whose axes point to P, L, S
  ([`prepare.hipas_affine`](../src/stage1/step1_prepare/prepare.py)). The CT array is turned into that order before
  step 1 and back afterwards (nibabel orientation codes). For HiPaS nothing changes, so HiPaS
  results are exactly the author's. For PARSE and AirRC (LPS) the axes are swapped; that the
  networks then see the anatomy as in training is **our assumption** (not tested).
* **Back onto the CT grid.** The slice dropped in step 3 is put back as logit 0 (no vessel);
  outside the step-5 box the logits are 0 (the author's fill). Masks and logits are saved with
  `io.save_mask_like` / `io.save_float_like`, so they have the CT's exact affine and header.
* **Odd in-plane sizes** (not in HiPaS, always 512 × 512) would crash the author's ×0.5 → ×2
  resampling; one air slice is added before and removed after. Recorded as `padded_axes_0_1`.
* The networks are loaded once per run, not once per call/slice (same weights, same output).
* **Repeatable GPU runs** (config `cudnn_deterministic`, on by default): `torch.backends.cudnn` is set to
  `deterministic = True`, `benchmark = False`, so the same CT gives the same masks every time (8.6). With
  `false`, PyTorch's defaults are used and masks differ by ~100 voxels from run to run.
* **No GPU → stop with a message.** There is no CPU path (the author's code is CUDA + fp16).

### 8.4 Outputs
```
results/<dataset>/<case_id>/av/simple_av_seg/      (av/simple_av_seg_no_redcnn/ with --no-red-cnn)
    artery.nii.gz, vein.nii.gz               masks 0/1 = logit > 0.5 (the author's output)
    artery_logit.nii.gz, vein_logit.nii.gz   float32 logits, for a different cut-off later (no rerun)
    qc.json, qc.csv, av_seg.log
    av_done.json                             written last: settings, RED-CNN on/off, crop box, whether
                                             the last slice was dropped, timings, GPU peak memory,
                                             repo commit, CT path, volumes, QC, software versions,
                                             and `cudnn`: the settings in use, read back from PyTorch
results/av_simple_av_seg_summary.csv         one row per case (column red_cnn)
results/logs/av_seg_<time>.log
```
QC ([`src/stage1/step3_qc/qc2_methods.py`](../src/stage1/step3_qc/qc2_methods.py)): the same technical/quality split as for Frangi.
Technical: missing file, wrong grid, not 0/1, NaN in the logits, logits all zero, both masks empty.
Quality: one mask empty; a mask outside `av_percent_of_lung` (PROVISIONAL 0.5–15 %); artery and vein
sharing more than `av_max_overlap_percent` (PROVISIONAL 5 %) of the smaller mask. There is **no
"outside the lung" flag**: the method also labels the central arteries and veins, which lie outside
the lung mask by design.

### 8.5 How to run (UM DICC)
**Installing MONAI without touching the working env.** `requirements-avseg.txt` pins `monai==1.5.2`:
DICC's ~/envs/fyp has torch 2.5.1, and MONAI 1.6.x needs torch ≥ 2.8 (it would upgrade torch).
MONAI 1.5.2 needs torch ≥ 2.4.1 and numpy ≥ 1.24, < 3 (from its wheel metadata; checked on the laptop,
not yet on DICC). First a dry run (installs nothing):
```bash
bash scripts/check_avseg_install.sh                 # pip install --dry-run in ~/envs/fyp + a verdict
```
It shows pip's dry-run output and ends with `VERDICT: SAFE` (torch, numpy, nibabel unchanged) or
`WOULD CHANGE ...`. Only if SAFE: `~/envs/fyp/bin/pip install -r requirements-avseg.txt`.
If it would change any of them, make a separate env that copies ~/envs/fyp and adds MONAI on top,
with the three versions locked (pip then fails instead of changing them):
```bash
~/envs/fyp/bin/pip freeze > ~/fyp_freeze.txt
python3 -m venv ~/envs/fyp-avseg                    # same python as ~/envs/fyp (check with --version)
# torch is a CUDA build: add the same --index-url / --extra-index-url used when ~/envs/fyp was made
~/envs/fyp-avseg/bin/pip install -r ~/fyp_freeze.txt
grep -iE '^(torch|numpy|nibabel)==' ~/fyp_freeze.txt > ~/fyp_locked.txt
~/envs/fyp-avseg/bin/pip install -r requirements-avseg.txt -c ~/fyp_locked.txt
```
and submit the jobs with `VENV=$HOME/envs/fyp-avseg` (see below). If pip says the lock cannot be met,
the MONAI version in `requirements-avseg.txt` needs changing (tell me the message).

```bash
bash scripts/download_avseg.sh                      # code (commit 5373c8e) + weights -> external/
sbatch --export=ALL,CASE=107,EQUIV=1 scripts/slurm_av_seg.sh   # FIRST: equivalence test
sbatch --export=ALL,CASE=107 scripts/slurm_av_seg.sh           # one case
sbatch --array=0-100 scripts/slurm_av_seg.sh                    # all HiPaS cases (see --list)
```
`scripts/run_av_seg.py` has the same options as `run_stage1.py`, plus `--repo-dir`, `--weights-dir`
and `--no-red-cnn`. `slurm_av_seg.sh` already holds the DICC settings of the TotalSegmentator job that was
actually run (`~/fyp/jobs/stage1_hipas.sh`): partition `gpu-v100s`, `--gpus=1`, code in `~/fyp/code`,
logs in `~/fyp/logs`, raw data and converted CTs under `/scr/user/chinming/fyp_data/`, and the TotalSegmentator
results folder `~/fyp/results/stage1_fullres_noroi` (Simple_AV_seg reads the lung mask there and writes
`<case>/av/` next to it; another folder with `--export=ALL,RESULTS=...`).
The job uses `~/envs/fyp`; for a separate env add it to the export, e.g.
`sbatch --export=ALL,CASE=107,EQUIV=1,VENV=$HOME/envs/fyp-avseg scripts/slurm_av_seg.sh`.

**NumPy crash on the GPU nodes (CentOS 7).** For large temporary arrays, e.g. `(a + 1000.0) / 1600.0`,
NumPy calls `backtrace()` to see whether it may reuse the memory; on these nodes that call crashes the
job. Every SLURM script therefore runs [`scripts/dicc_node_setup.sh`](../scripts/dicc_node_setup.sh) first. It
1. turns core files off (`ulimit -c 0`);
2. builds `build/libno_backtrace.so` from [`scripts/no_backtrace.c`](../scripts/no_backtrace.c) if it is missing
   (a `backtrace()` that finds nothing, so NumPy makes a new array instead: same values, a little more memory);
3. checks that it loads and exports it with `LD_PRELOAD`;
4. runs the calculation above with the job's own Python.

If any of this fails, the job stops before the case starts, with a line `ERROR (dicc_node_setup.sh): ...`. A job
script kept outside this repo needs the same two lines after its `cd ~/fyp/code`:
```bash
PY=$HOME/envs/fyp/bin/python
source scripts/dicc_node_setup.sh
```

### 8.6 Equivalence test ([`tests/avseg_equivalence.py`](../tests/avseg_equivalence.py))
Runs, on one case and in one job, (A) the author's `prediction.py` as its `__main__` block does and
(B) our wrapper, on the same HU array, and checks the artery and vein masks are **voxel-identical**
(where the author drops a slice, our restored slice must be empty). To make the author's file
importable it is copied to `results/_equivalence/<ds>_<case>/prediction_patched.py` with four changes
that do not touch any computation (a missing plotting import replaced by `import os, torch`;
`from .models` → `from models`; the `CUDA_VISIBLE_DEVICES` line removed; weight paths made absolute).
The exact diff is saved next to it as `prediction.patch`. For HiPaS it also checks that the NIfTI CT
array equals the raw `.npz` array. Exit 0 = PASS. Both runs use the config's `cudnn_deterministic` (on);
`--no-deterministic` tests PyTorch's defaults instead.

**Result: with repeatable settings our wrapper is voxel-identical to the author's code** (HiPaS 107, UM DICC,
V100S, torch 2.5.1, MONAI 1.5.2, our commit `48bdaa6`). Voxels that differ, artery / vein:

| Compared | Default settings | Repeatable settings |
|---|---|---|
| ours vs ours | 114 / 97 | 0 / 0 |
| author vs author | 100 / 90 | 0 / 0 |
| ours vs author | 89 / 97 and 119 / 94 | 0 / 0 |
| time per run | 103–107 s | 98–100 s |

With default settings the author's code differs from itself about as much as ours differs from it, so
those differences come from the GPU settings, not from our wrapper. Repeatable settings were not slower here.

**This shows equivalence, not accuracy**: our masks are the author's masks. How well they match the expert
labels is a separate question (Stage 2). It is one case on one GPU model; another GPU or library version
may give slightly different masks.

CPU tests of our additions (orientation, padding, the restored slice, the cut-off, the no-GPU stop):
`python tests/test_av_separation.py`.

### 8.7 Status
Built on 20 Dec 2026. The equivalence test passed on UM DICC for HiPaS 107 (8.6), with the code before
`src/` was reorganised (`48bdaa6`) and repeatable settings, which are now the default. On the laptop the CPU tests
pass (9/9). The node setup script was tested on the laptop only (its stops, and jobs starting together);
the laptop has no CentOS 7 or GPU, so its first job on DICC is the real test. Still to do: accuracy
against the expert labels, and PARSE/AirRC cases.
