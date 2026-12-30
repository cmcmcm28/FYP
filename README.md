# FYP pulmonary vessel pipeline: Stage 1 (vessel masks) and Stage 2 (validation and measurement)

* **Stage 1: CT in, checked vessel masks out.** It prepares and checks the CT (QC 1), runs three
  segmentation methods, and checks their masks (QC 2). The methods are
  [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) (lungs, airway, heart, vessels),
  Frangi vesselness, and Simple_AV_seg (artery/vein). TotalSegmentator runs first, because the other
  two use its masks.
* **Stage 2: masks in, scores and measurements out** (not implemented yet). It will validate the masks
  against expert labels, and measure TBV, BV5 and PA/aorta.

```
Pipeline/                     (= "fyp/")
├── src/          the code; one line per file in src/README.md
│   ├── common/   used by both stages: config.py, io.py, summary.py, method_records.py, viz.py
│   ├── stage1/   step1_prepare/  prepare.py, qc1_input.py
│   │             step2_segment/  totalseg_runner.py, masks.py, totalseg_inputs.py, frangi.py, av_separation.py
│   │             step3_qc/       qc2_masks.py, qc2_methods.py
│   └── stage2/   step4_validate/ evaluation.py (placeholder), step5_measure/ (empty for now)
├── scripts/      inspect_data.py, run_stage1.py, slurm_stage1.sh, run_frangi.py,
│                 dicc_node_setup.sh + no_backtrace.c (used by every slurm_*.sh),
│                 run_av_seg.py, slurm_av_seg.sh, download_avseg.sh, check_avseg_install.sh,
│                 compare_frangi_gt.py, compare_masks.py (old-vs-new mask check),
│                 rebuild_stage1_masks.py (masks + QC from saved totalseg_raw, new folder)
├── tests/        test_stage1_masks.py, test_frangi.py, test_av_separation.py (CPU; python tests/<file>),
│                 avseg_equivalence.py (GPU: wrapper vs the author's code)
├── notebooks/    01_inspect_data.ipynb, 02_stage1_single_case.ipynb
├── configs/      default.yaml (laptop), colab.yaml, hipas_spacing.csv, airrc_cases.csv
├── results/      outputs, one folder per case (git-ignored)
├── data_converted/  NIfTI copies of HiPaS .npz files (git-ignored)
└── requirements.txt, requirements-lock.txt
```

The raw data folder (`E:/FYP/Dataset`, set as `raw_root` in `configs/default.yaml`) is **read-only**:
nothing writes inside it.

### Older names that were kept
Frangi and Simple_AV_seg used to be called "Stage 2". Scripts, config keys, output files and results
folders keep their names, because the DICC jobs and existing results depend on them:

| The name "stage1" in | covers |
|---|---|
| `run_stage1.py`, `rebuild_stage1_masks.py`, `slurm_stage1.sh`, `STEP=stage1`, `stage1_done.json`, `stage1_summary.csv`, `stage1*.log`, messages such as "Stage 1 not done" | only the first part of Stage 1: preparation, QC 1, **TotalSegmentator**, QC 2 on its masks |
| `qc_stage2` (config key) | QC 2 of the Frangi and Simple_AV_seg masks, now part of Stage 1 |
| the step numbers 1 to 6 in `run_stage1.py`, its log and `stage1_done.json` | that script's own steps, not the folders `step1_prepare` to `step5_measure` |

## Data notes (from the inspection step)

| | PARSE2022 | HiPaS | AirRC |
|---|---|---|---|
| format | NIfTI `.nii.gz` | `.npz`, one int16 array `data`, **no geometry** | NIfTI: `<UID> (Resampled).nii.gz`, the `.mhd` CT resampled onto the 1 mm label grid by `airrc_check.py` |
| labels | artery {0,1} | artery {0,1}, vein {0,1} | one file: 3 = artery, 4 = vein (1, 2 = airway, unused); split into `gt_artery`, `gt_vein` |
| spacing | in header (e.g. 0.6465 × 0.6465 × 1.0 mm) | from `metadata.xlsx` on [Zenodo 14879605](https://zenodo.org/records/14879605) → `configs/hipas_spacing.csv` (250 cases) | 1 × 1 × 1 mm (label grid) |
| orientation | LPS | PLS (first two axes swapped relative to PARSE) | LPS |

* **HiPaS geometry.** The `.npz` files have no spacing or orientation. Spacing comes from the
  Zenodo `metadata.xlsx`. Orientation was worked out by comparing voxels with PARSE (next point). HiPaS
  volumes are converted to NIfTI in `data_converted/hipas/<id>/` with that geometry (origin set to 0).
* **The datasets overlap.** HiPaS 001 and 002 are voxel-identical to PARSE PA000005 and PA000016
  (HiPaS 002 has one slice fewer). Their artery annotations differ (Dice 0.88 / 0.84).
  The PARSE copies have been **removed from the dataset**, so only HiPaS 001 and 002 are processed
  (record kept in a comment above `duplicates` in the config). If both copies are ever used again,
  list the pairs under `duplicates`: **evaluation must not count them as independent cases**.
* **AirRC case numbers.** Case folders are named by Series UID. The pipeline uses the short numbers
  001-254 from the AirRC case map (`configs/airrc_cases.csv`, which also records contrast status), e.g.
  `--case 026` → `results/airrc/026/`. The CT is used in place; only the split labels are written,
  to `data_converted/airrc/<id>/`.

## Setup

### Windows laptop (CPU)
```powershell
cd "Final Year Project\Pipeline"
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch==2.14.1             # CPU build
pip install -r requirements.txt       # do NOT pip install nnunetv2 separately
```
Model weights (a few hundred MB per task) are downloaded on first use into
`%USERPROFILE%\.totalsegmentator`. The MX450 GPU (2 GB) is too small for TotalSegmentator, so the
laptop uses the CPU. Measured on PA000005 (a PARSE case since removed as a duplicate; 16 GB RAM, 8 threads, `--fast`): `total` ≈ 2 min,
`lung_vessels` ≈ 16 min, so **≈ 18 min per case** (the `lung_vessels_LEGACY` task, ≈ 13 min, is no longer run). Without
`--fast` the `total` task takes longer. Keep `nr_threads: 1` on the laptop: TotalSegmentator's
default of 6 saving workers ran out of RAM.

### Google Colab (GPU)
```python
from google.colab import drive; drive.mount('/content/drive')
!git clone <your repo> /content/fyp   # or copy the Pipeline folder to Drive
%cd /content/fyp
!pip install -r requirements.txt      # keeps Colab's CUDA PyTorch
```
Edit the `TODO` paths in `configs/colab.yaml`, then run the scripts with `--config configs/colab.yaml`.

### University cluster (SLURM)
Create the same venv (Python 3.10) with a CUDA PyTorch build. Edit the `TODO` lines in
`scripts/slurm_stage1.sh` (partition, modules, paths), then from the project root:
```bash
bash scripts/download_weights.sh                      # once, on the login node: compute nodes may have no internet
python scripts/run_stage1.py --dataset hipas --list   # shows case indices
sbatch --export=ALL,CASE=107 scripts/slurm_stage1.sh  # one case
sbatch --array=0-100 scripts/slurm_stage1.sh          # or one array task per case
# a case in another HiPaS CT folder (e.g. 003): give the folder with CT_DIR
sbatch --export=ALL,CASE=003,CT_DIR="CT Scan/Enhanced Scan (Consistent with CTPA)/CTPA (Exact PARSE match)" scripts/slurm_stage1.sh
```
The SLURM script uses `--dataset hipas` by default. Once every dataset is on the cluster, use
`DATASET=all` (`sbatch --export=ALL,DATASET=all ...`). SLURM writes job logs to `logs/`, which must
exist before submitting (it comes with the repo).

## Running

```powershell
# 1. Inspect the raw data (read-only): writes results/inspection/inspection.json and preview PNGs
python scripts/inspect_data.py

# 2. One case, quick test (fast = 3 mm "total" model; the vessel models always run at full resolution)
python scripts/run_stage1.py --dataset parse2022 --case PA000053 --fast

# 3. Full batch. Finished cases are skipped, so re-running resumes after a crash.
python scripts/run_stage1.py --dataset all
python scripts/run_stage1.py --dataset hipas --overwrite      # redo even if finished

# 4. A mask rule changed? Rebuild masks + QC from the saved TotalSegmentator output (no model run),
#    into a NEW results folder; the old one is only read.
python scripts/rebuild_stage1_masks.py --dataset all --results-root results_lungvessels
```

| option | meaning |
|---|---|
| `--config` | YAML config (default `configs/default.yaml`) |
| `--raw-root`, `--results-root`, `--converted-root` | override paths |
| `--dataset` | `parse2022`, `hipas`, `airrc` or `all` |
| `--ct-dir` | HiPaS CT folder to read this run (overrides `ct_dir` in the config) |
| `--case ID` / `--case-index N` | single case by id / by position (for SLURM arrays) |
| `--device` | `auto` (default), `gpu`, `cpu`. On GPU out-of-memory, a task is retried on CPU |
| `--fast` | low-resolution `total` model, for testing only |
| `--overwrite` | redo finished cases (default: skip) |
| `--list` | list selected cases and whether they are done |

A failed case is logged (`results/logs/`, `results/stage1_summary.csv`) and the batch carries on.
The failed case is not marked done, so the next run retries it.

## What `run_stage1.py` does (per case)

This is Stage 1 up to the TotalSegmentator masks and their QC. Frangi and Simple_AV_seg follow below.

A plain-language walk-through of the code is in [`docs/stage1_code_guide.md`](docs/stage1_code_guide.md).

1. **Prepare.** PARSE is used directly. HiPaS `.npz` is converted to NIfTI with spacing from the table.
   **QC 1** (`src/stage1/step1_prepare/qc1_input.py` → `qc1.json`) then checks spacing (vs. source), orientation, HU range, and that
   each label is on the CT grid; a QC 1 flag points back to preparation. Label *alignment* is not
   checked here: it was checked before the pipeline (`docs/HANDOFF_label_alignment.md`).
2. **TotalSegmentator `total`** with `roi_subset` = 5 lobes, trachea, heart, pulmonary_vein, aorta,
   superior_vena_cava. Names are checked against the installed version. (2.18.0 has **no
   `pulmonary_artery`** class in `total`.)
3. **`lung_vessels`** produces `lung_airways`, `lung_airways_wall`, `lung_arteries` and `lung_veins`.
   All four are kept in `candidate_av/` (the artery/vein pair is one candidate method for the
   artery/vein comparison in Stage 2). The older `lung_vessels_LEGACY` model is no longer used (agreed with the
   supervisor; reasons in `docs/stage1_code_guide.md`; old code under the git tag `before-legacy-removal`).
4. **Derived masks:** whole lung = union of 5 lobes; left = 2 left lobes; right = 3 right lobes;
   airway = trachea ∪ lung_airways (lumen, not the wall); vessels_combined = lung_arteries ∪ lung_veins
   (arteries + veins together, including the central vessels outside the lung).
5. **Saving.** Every mask is saved with the **CT's own affine and header**.
6. **QC 2** (`src/stage1/step3_qc/qc2_masks.py` → `qc2.json`, `qc2.csv`), run on the saved mask files:
   * per-mask checks: geometry matches the CT, values are binary, voxel count, volume (mL), empty;
   * connected components for the lung and vessel masks;
   * flags for: lung volume outside 1.5–9 L, right/left ratio outside 0.7–1.8, more than one sizeable
     component per lung;
   * vessel volume inside the lung mask (`volume_in_lung_ml`; also `vessels_combined_in_lung_ml` in the
     summary) and the share of each vessel mask inside the lung (reported, not flagged: central vessels
     lie outside the lung by design);
   * added (provisional limits): missing task outputs, vessel % of lung volume (inside-lung volume), airway volume;
   * every flag is **technical** (rerun: output missing, a whole task empty, wrong grid) or
     **quality** (keep and record: the task ran but one structure is poor). QC never changes a mask.
7. **QC 1 checks that need masks** (in `qc1.json`): lung coverage (not cut off at top/bottom)
   and anatomical orientation (heart on the left, trachea above the lungs).

### Outputs
```
results/<dataset>/<case_id>/
    ct_metadata.json     shape, spacing, origin, orientation, affine, source + ground-truth paths
    masks/               lung_whole, lung_left, lung_right, 5 lobes, trachea, airway,
                         vessels_combined (arteries+veins, incl. central), heart, pulmonary_vein, aorta, superior_vena_cava
    candidate_av/        totalseg_lung_arteries, totalseg_lung_veins, totalseg_lung_airways, totalseg_lung_airways_wall
    totalseg_raw/<task>/ untouched TotalSegmentator output
    qc1.json             QC 1 (prepared CT and labels; coverage and orientation)
    qc2.json, qc2.csv    QC 2 (masks), technical vs quality flags
    stage1.log           log for this case
    stage1_done.json     written last: timings, QC summary, software versions
results/logs/stage1_<time>.log    run log (TotalSegmentator, nnU-Net, PyTorch, CUDA versions at the top)
results/stage1_summary.csv        one row per processed case
```

## Viewing in 3D Slicer

1. **File → Add Data** and choose the CT:
   * PARSE: the original `E:/FYP/Dataset/Parse2022 Dataset/train/train/<case>/image/<case>.nii.gz`;
   * HiPaS: `data_converted/hipas/<id>/ct.nii.gz`.

   The path is also in `ct_metadata.json` → `ct_nifti`.
2. In the same dialog, add masks from `results/<dataset>/<case>/masks/`. Tick **Show Options →
   LabelMap** for each mask, or load them as a **Segmentation** for 3D rendering.
3. Masks have the same geometry as the CT, so they overlay without any registration. In the
   Segmentations module, **Show 3D** renders the lungs, airway and vessels.
4. Ground truth for HiPaS is in `data_converted/hipas/<id>/gt_artery.nii.gz` and `gt_vein.nii.gz`.

## Stage 1, method 2 of 3: Frangi vesselness (CPU)

A classical, training-free vessel filter run on the CT inside the TotalSegmentator lung mask, with the
airway walls removed. The mask contains **arteries and veins together**. Plain-language guide:
[`docs/stage1_methods_guide.md`](docs/stage1_methods_guide.md).

```powershell
python tests/test_frangi.py                                        # synthetic checks, ~15 s
python scripts/run_frangi.py --dataset hipas --case 107            # needs run_stage1.py done for the case
python scripts/run_frangi.py --dataset hipas --case 107 --mode skimage   # plain skimage, for comparison
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --threshold 0.15   # no re-filtering
python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --airway-exclusion dilate --airway-dilation-mm 1
```
* Default `mode: normalised`: scale-normalised Frangi with a fixed `gamma` (plain skimage gives wide
  vessels low scores and sets `gamma` per image; see the guide, section 3.4).
* The CT is resampled to cubic voxels before filtering and the result is resampled back to the CT grid.
* Airway wall removal (`frangi.airway_exclusion`, **PROVISIONAL**): `model_wall` (default: airway +
  TotalSegmentator's airway-wall mask), `dilate` (airway + `airway_dilation_mm`) or `none`.
* Scales are set in mm (`frangi.sigmas_mm`). The HU window, `gamma`, `alpha`, threshold and airway
  exclusion are **PROVISIONAL** (to be tuned on ~10 HiPaS cases; window and `gamma` frozen together).
* Outputs in `results/<ds>/<case>/frangi/` (`frangi_skimage/` for mode skimage): `vesselness.nii.gz`
  (float, before masking), `frangi_vessels.nii.gz`, `airway_excluded.nii.gz`, `qc.json/csv`,
  `frangi_done.json`; one row per case in `results/frangi_summary.csv`.
* Results copied from UM DICC: stored CT paths are mapped with `path_map` in the config, or the CT is
  rebuilt from the raw data and checked against `ct_metadata.json`.

## Stage 1, method 3 of 3: Simple_AV_seg artery/vein separation (GPU, UM DICC)

Runs the published Simple_AV_seg networks (unofficial HiPaS implementation) unchanged and maps the
result back onto the CT grid. Guide: [`docs/stage1_methods_guide.md`](docs/stage1_methods_guide.md), section 8.

```bash
bash scripts/check_avseg_install.sh          # dry run first: would MONAI change torch/numpy/nibabel?
~/envs/fyp/bin/pip install -r requirements-avseg.txt   # only if SAFE (else a separate env: guide 8.5)
bash scripts/download_avseg.sh               # author's code + weights into external/ (not in this repo)
sbatch --export=ALL,CASE=107,EQUIV=1 scripts/slurm_av_seg.sh   # equivalence test first
sbatch --export=ALL,CASE=107 scripts/slurm_av_seg.sh           # one case
```
* On HiPaS 107 the masks are voxel-identical to the author's code (equivalence, not accuracy; guide 8.6).
* GPU runs are repeatable by default (config `simple_av_seg.cudnn_deterministic`; recorded in `av_done.json`).
* Every SLURM script first runs `scripts/dicc_node_setup.sh`, which avoids a NumPy crash on the DICC GPU nodes
  (CentOS 7) and stops the job with a message if it cannot (guide 8.5).
* Outputs in `results/<ds>/<case>/av/simple_av_seg/`: `artery.nii.gz`, `vein.nii.gz` (logit > 0.5, the
  author's cut-off), `artery_logit.nii.gz`, `vein_logit.nii.gz`, `qc.json/csv`, `av_done.json` (with the
  author's repo commit); one row per case in `results/av_simple_av_seg_summary.csv`.
* RED-CNN denoising is on by default; `--no-red-cnn` writes to `av/simple_av_seg_no_redcnn/`.
* Needs a CUDA GPU; without one it stops with a message (no CPU path).

## Stage 2 (not implemented yet)

* `src/stage2/step4_validate/evaluation.py`: comparison with ground truth (watch the HiPaS/PARSE duplicates).
* `src/stage2/step5_measure/`: TBV, BV5 and PA/aorta measurements.
