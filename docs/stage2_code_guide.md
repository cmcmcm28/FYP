# Stage 2 code guide

Stage 2 runs the methods being compared on the masks made by Stage 1. This guide is written like
the [Stage 1 guide](stage1_code_guide.md): each idea in plain words first, the technical term after.

| Method | What it gives | Where | File |
|---|---|---|---|
| **2a. Frangi vesselness** (classical filter, no training) | arteries + veins **together** | laptop CPU | [`src/frangi.py`](../src/frangi.py), [`scripts/run_frangi.py`](../scripts/run_frangi.py) |
| **2b. Simple_AV_seg** (deep learning) | arteries and veins **separately** | UM DICC GPU | not built yet |

Stage 2 never changes Stage 1's files. Each method writes into its own folder inside the case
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

    1  src/stage1_inputs.py  Stage 1 done? lung + airway masks there? find the CT (see section 4)
    2  src/frangi.py         crop -> HU window -> isotropic -> vesselness -> back to the CT grid
    3  src/frangi.py         binary mask: threshold, inside the lung, outside the dilated airway
    4  src/qc_stage2.py      QC: technical (rerun) vs quality flags
    5  src/stage2_records.py frangi_done.json (written last), one row in results/frangi_summary.csv

  rethreshold_case() steps 3-5 only, from the saved vesselness map (no filtering)
  shared helpers: src/io.py (save_mask_like, save_float_like), src/summary.py (logging, case folder)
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
- `airway_excluded` = the Stage 1 airway mask grown by `airway_dilation_mm` (PROVISIONAL 2 mm), as a
  true distance in mm (a distance transform with the voxel spacing).

**Why the airway dilation.** The airway mask covers the air inside the bronchi. The bronchial
**wall** is a thin bright tube around it, which the filter cannot tell from a vessel. Removing a
2 mm shell removes the wall; a vessel touching a bronchus loses at most that shell.

**Re-thresholding.** `vesselness.nii.gz` is saved **before** the lung and airway masking, so a new
threshold or airway dilation needs no filtering (seconds):
```powershell
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --threshold 0.15
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --airway-dilation-mm 3
```
The previous values are kept in `rethreshold_history` in `frangi_done.json`.

---

## 4. Finding Stage 1's files on another machine (`path_map`)

`ct_metadata.json` stores **absolute** paths, so a case processed on UM DICC points to
`/scr/user/.../converted/hipas/107/ct.nii.gz`, which does not exist on the laptop.
[`src/stage1_inputs.py`](../src/stage1_inputs.py) looks for the CT in this order:
1. the stored path;
2. the stored path with its root replaced, using `path_map` in the config (DICC → laptop);
3. rebuilt from the raw data with `prepare.prepare_case` (HiPaS: writes the NIfTI copy to
   `converted_root`). The rebuilt CT must have the **same shape and affine** as `ct_metadata.json`,
   or the case fails.

`frangi_done.json` records which of the three was used (`ct_found_by`). Masks are found relative to
the case folder, so they already work anywhere. Not done yet (option 2, would change Stage 1):
Stage 1 could also store each path relative to its root.

---

## 5. Outputs

```
results/<dataset>/<case_id>/
    frangi/                    mode normalised (default)
        vesselness.nii.gz      float32 0..1 on the CT grid; before lung/airway masking; 0 outside the crop
        frangi_vessels.nii.gz  binary mask: arteries + veins TOGETHER (never an artery mask)
        airway_excluded.nii.gz the dilated airway region removed from the mask
        qc.json, qc.csv        QC (technical vs quality flags)
        frangi.log             log for this case
        frangi_done.json       written last: settings, inputs, QC, software versions
    frangi_skimage/            the same files, for mode skimage
results/frangi_summary.csv     one row per case and mode (column "mode")
results/logs/frangi_<time>.log one log per run; versions and settings at the top
```

`frangi_done.json` records: `mode`, `gamma`, `sigmas_mm`, `hu_window`, `threshold`, `alpha`, `beta`,
`airway_dilation_mm`; the crop, the isotropic grid and σ in voxels (`processing`); the CT path and
how it was found; the Stage 1 settings (device, fast, use_roi_subset, TotalSegmentator version);
volume, % of lung, number of pieces; the QC flags; software versions.

### QC ([`src/qc_stage2.py`](../src/qc_stage2.py))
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
python scripts/run_frangi.py --dataset hipas --list               # cases, Stage 1 / Frangi status
python scripts/run_frangi.py --dataset hipas --case 107           # normalised mode
python scripts/run_frangi.py --dataset hipas --case 107 --mode both
python scripts/run_frangi.py --dataset hipas                      # all done-by-Stage-1 cases; resumes
```
Same options as `run_stage1.py` (`--config`, `--raw-root`, `--results-root`, `--converted-root`,
`--dataset`, `--ct-dir`, `--case`, `--case-index`, `--overwrite`, `--list`), plus `--mode`,
`--rethreshold`, `--threshold`, `--airway-dilation-mm`. A case whose Stage 1 is not done fails with
a clear message and the batch carries on.

**3D Slicer:** load the CT (`frangi_done.json` → `ct_nifti`), then `frangi/frangi_vessels.nii.gz`
and `frangi_skimage/frangi_vessels.nii.gz` as label maps or segmentations. `vesselness.nii.gz` can
be shown as a colour overlay (window 0–1).

---

## 7. Test results

**HiPaS 107 (unenhanced, 0.703 × 0.703 × 1.0 mm), laptop CPU, 20 December 2026.** Stage 1 masks from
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

**Agreement with TotalSegmentator `vessels_combined`** (89.9 mL inside the lung and outside the
airway exclusion). This is agreement with another method, **not accuracy** (that needs the expert labels):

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
