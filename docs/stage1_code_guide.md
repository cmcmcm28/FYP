# Stage 1 code guide: preparation, TotalSegmentator and QC

This guide is for someone new to medical image analysis who needs to read, run or change the
Stage 1 code. Each idea is given in plain words first, with the technical term after it.

**Stage 1 in one sentence.** You give it chest CT scans, and for each scan it produces a set of
checked **masks**: 3D "stencils" marking where the lungs, airways, heart and blood vessels are.
**Stage 2** (not written yet) will use these masks for validation and measurement.

Stage 1 has three segmentation methods: TotalSegmentator, Frangi and Simple_AV_seg. **This guide covers
`scripts/run_stage1.py`**: preparation, QC 1, TotalSegmentator, and QC 2 on its masks. It runs first,
because the other two methods use its masks. They are explained in
[`stage1_methods_guide.md`](stage1_methods_guide.md).

In file names, logs and messages, "stage1" means only the part covered here, and the step numbers
below are those of `run_stage1.py`, not of the `src/` folders (see "Older names that were kept" in the
[README](../README.md)).

```
① Find + prepare the scan → ② QC 1 → ③④ segmentation models (TotalSegmentator) → build extra masks → ⑤ QC 2 → ⑥ save + mark done
```

---

## 1. Key ideas first

| Plain words | Technical term |
|---|---|
| A CT scan is a 3D block of small cubes. Each cube holds one brightness number. | **voxels**, **volume** |
| The brightness scale of CT: air ≈ −1000, water = 0, blood ≈ +40 (more with contrast dye), bone up to ≈ +2000 | **Hounsfield units (HU)** |
| How big one cube is, in mm (e.g. 0.65 × 0.65 × 1.0 mm) | **voxel spacing** |
| Which way the block's axes point in the body: left/right, front/back, head/foot | **orientation**, written as 3 letters, e.g. `LPS` = axes point to Left, Posterior, Superior |
| The rule that turns "cube number (i, j, k)" into "position in the body in mm". It holds both spacing and orientation. | **affine** (a 4 × 4 matrix in the file header) |
| A 3D yes/no image, the same size as the CT: 1 = "this cube is lung", 0 = not | **mask**, **segmentation**, **label** |
| A mask drawn by an expert, used as the right answer | **ground truth (GT)** |
| Two images "on the same grid": same size, same spacing, same affine, so cube (i, j, k) is the same spot in both | **same voxel grid** |
| The medical image file format that stores voxels **and** spacing and orientation | **NIfTI** (`.nii.gz`) |
| The pre-trained segmentation model that draws the masks | **TotalSegmentator** (built on **nnU-Net**) |

---

## 2. The order the files are called in

You run one script. It calls one file per step:

```
scripts/run_stage1.py
  main()                      load config -> find cases -> for each case: process_case()
  process_case()              the steps for ONE case, in order:

    1   src/stage1/step1_prepare/prepare.py          find the case, convert HiPaS .npz -> NIfTI, write ct_metadata.json
    2   src/stage1/step1_prepare/qc1_input.py        QC 1: check the prepared CT and labels
    3+4 src/stage1/step2_segment/totalseg_runner.py run TotalSegmentator: anatomy ("total") + lung vessels
        src/stage1/step2_segment/masks.py            combine the model outputs into lung / airway / vessel masks
    5   src/stage1/step3_qc/qc2_masks.py             QC 2: check the saved masks (technical vs quality flags)
        src/stage1/step1_prepare/qc1_input.py        "QC 1 checks that need masks" (coverage, anatomical orientation)
    6   src/common/summary.py                        stage1_done.json, one row in stage1_summary.csv

  shared helpers: src/common/io.py (read/write files), src/common/config.py (settings)
  settings:       configs/default.yaml (laptop), configs/colab.yaml (Colab)
```

`process_case()` in [`scripts/run_stage1.py`](../scripts/run_stage1.py) is short on purpose:
reading it top to bottom gives you this whole part of the pipeline. Each file in `src/` starts with a header
saying what it does, why it exists, and its inputs and outputs. [`src/README.md`](../src/README.md) lists
every file in one line.

To change behaviour, edit the settings file, not the code.

**Supporting files** (not part of the main run):

| File | Purpose |
|---|---|
| [`scripts/inspect_data.py`](../scripts/inspect_data.py) | "Look before you build": lists what is in the datasets (sizes, voxel spacing, label values). Produces no masks. |
| [`src/common/viz.py`](../src/common/viz.py) | Draws masks overlaid on the CT, for the notebooks. |
| [`notebooks/`](../notebooks/) | The same pipeline run on a single scan, with pictures, for exploring. |
| [`scripts/slurm_stage1.sh`](../scripts/slurm_stage1.sh) | Template for running the batch on the university cluster. |
| [`scripts/rebuild_stage1_masks.py`](../scripts/rebuild_stage1_masks.py) | Rebuilds the derived masks, QC 2 and the QC 1 mask checks from a finished case's saved `totalseg_raw/`, **without** running TotalSegmentator again, into a **new** results folder (the old one is only read). Used when a mask rule changes. |
| `frangi.py`, `av_separation.py`, `totalseg_inputs.py` (in `src/stage1/step2_segment/`), `src/stage1/step3_qc/qc2_methods.py`, `src/common/method_records.py` | The other two Stage 1 methods, Frangi and Simple_AV_seg: see [`stage1_methods_guide.md`](stage1_methods_guide.md). |
| `src/stage2/` | Stage 2, validation and measurement: only placeholders so far. |

---

## 3. What each step does, and why

### 1. Prepare: [`src/stage1/step1_prepare/prepare.py`](../src/stage1/step1_prepare/prepare.py)
**What.** It finds the cases on disk; each dataset has its own folder layout. Every case leaves
this step as one NIfTI CT in HU, plus its ground-truth labels on the same grid.
- **PARSE2022** is already NIfTI and is used as it is.
- **HiPaS** comes as `.npz` files: bare numbers with no spacing and no orientation. This step adds
  them:
  - **spacing** from `configs/hipas_spacing.csv`, which was copied from HiPaS `metadata.xlsx`;
  - **orientation** from `hipas_affine`, worked out by comparing HiPaS 001 voxel by voxel with
    PARSE PA000005 (they are the same scan; the PARSE copy has since been removed from the dataset).
  
  The NIfTI copy is written to `converted_root`.

**Why.** Every later step needs a scan whose header says how big a voxel is and which way is left.
A wrong value here silently spoils every volume and diameter measured later.

**Never** writes inside the raw dataset folder (`raw_root`).

### 2. QC 1: [`src/stage1/step1_prepare/qc1_input.py`](../src/stage1/step1_prepare/qc1_input.py)
**What.** It checks the *input* before the segmentation models run:
- **Voxel spacing.** Is it plausible? For HiPaS, does it match the spacing table?
- **Orientation.** Is it the one expected for this dataset (`expected_orientation` in the config)?
- **HU.** Are the values Hounsfield units? There must be negative values, and some voxels must look
  like air.
  - Padding is left out. Padding is filler outside the scanned area; HiPaS uses −3000 for about
    20% of its voxels.
- **Labels.** Each ground-truth label must:
  - be on the CT grid;
  - not be empty;
  - contain only 0 and 1.

  These only confirm that preparation wrote the labels correctly. **Whether a label lines up with
  the anatomy (label alignment) is not checked in the pipeline.** It was checked for both datasets
  before the pipeline was built, and a "mean HU inside the label" test was tried and rejected
  because it flags many correct labels and misses a real flip. See
  [`HANDOFF_label_alignment.md`](HANDOFF_label_alignment.md).

Two more checks need the lung, heart and trachea masks, so they run after step 5. They are
reported as **"QC 1 checks that need masks"**:
- **Coverage.** The lung must not touch the top or bottom slice. If it does, the scan may have cut
  the lung off.
- **Anatomical orientation.** The heart must be on the patient's left, and the trachea above the
  lungs. A left–right or head–foot flip in the affine reverses these.

**Why.** A QC 1 flag points back to **preparation**: the dataset, the spacing table or
`hipas_affine`. It does not point to the segmentation models.

### 3 + 4. TotalSegmentator: [`src/stage1/step2_segment/totalseg_runner.py`](../src/stage1/step2_segment/totalseg_runner.py)
**What.** Runs two TotalSegmentator tasks and keeps their untouched output in `totalseg_raw/<task>/`:

| Task | Gives |
|---|---|
| `total` (only the structures listed in `total_roi_subset`) | 5 lung lobes, trachea, heart, pulmonary vein, aorta, superior vena cava |
| `lung_vessels` | arteries and veins **separately**; airways (lumen); airway walls |

The older `lung_vessels_LEGACY` model is no longer run (see "Why LEGACY was dropped" below).

**Why.** These are the anatomy everything else is built on.

Details:
- `--fast` (a lower-resolution model) only affects `total`.
- `use_roi_subset` (config, default `true`; `--no-roi-subset` turns it off for one run). With `true`,
  `total_roi_subset` is passed to TotalSegmentator, which first crops the CT around those structures
  and then keeps only their labels. With `false`, `total` runs on the whole CT and writes all its
  classes (about 117 files). The later steps (masks, QC 2) still use only the `total_roi_subset`
  classes and ignore the other files. **Why it exists:** on UM DICC (CentOS 7, glibc 2.17)
  TotalSegmentator 2.18 crashes (segfault) in `nnunet.py` line 825, the `np.isin` step that keeps only
  the `roi_subset` labels. Without `roi_subset` it runs (checked on HiPaS 107). The masks are not
  exactly the same either way, because there is no crop without it (see section 7).
- The vessel models always run at full resolution.
- If the GPU runs out of memory, the task is retried on the CPU.
- A `.done` file marks a finished task, so an interrupted run redoes it and doesn't reuse half an
  output.

**Known gap.** TotalSegmentator 2.18 has **no `pulmonary_artery`** class in `total`. So it
gives the aorta but no main pulmonary artery mask for the planned PA/aorta diameter measurement.
That is still an open question.

### Derived masks: [`src/stage1/step2_segment/masks.py`](../src/stage1/step2_segment/masks.py)
**What.** Builds:
- left lung = 2 left lobes;
- right lung = 3 right lobes;
- whole lung = all 5 lobes;
- `airway` = trachea (`total`) + `lung_airways` (`lung_vessels`): the **lumen** (the air inside),
  **not** the airway wall;
- `vessels_combined` = `lung_arteries` + `lung_veins` (`lung_vessels`): arteries and veins together;
  **not** an artery mask. It also contains the central vessels (pulmonary trunk, hilum), which lie
  outside the lung mask; QC 2 reports the part inside the lung separately.

The model's four outputs are also kept unchanged in `candidate_av/`. The artery/vein pair is one
*candidate* method for the artery/vein comparison in Stage 2, not the truth.

Checked on HiPaS 107: the four `lung_vessels` outputs never overlap (one class per voxel), and the
trachea from `total` touches no vessel voxel. The `total` trachea does share 3.6 mL with
`lung_airways_wall`, so the airway mask contains some wall at the trachea, outside the lungs only.

**Why LEGACY was dropped (agreed with the supervisor, December 2026).** Until then `vessels_combined`
and the bronchi came from `lung_vessels_LEGACY`. On HiPaS 107 (DICC, full resolution) it gave
`vessels_combined` = 93.1 mL (all of it inside the lung, 2.6 % of lung volume, 1668 pieces) and
`airway` = 34.0 mL. The newer model gives 416.0 mL (176.8 mL inside the lung, 4.9 %; 39 pieces) and
53.3 mL. Against the expert labels inside the lung, LEGACY found only 47 % of the expert vessel
volume (precision 0.58, Dice 0.52), and it misses the central vessels entirely. The old results
are kept under the git tag `before-legacy-removal` and in `results/`; the rebuilt ones are in
`results_lungvessels/`.

Every mask is saved with the CT's own affine and header, so it overlays the CT exactly in 3D Slicer.

### 5. QC 2: [`src/stage1/step3_qc/qc2_masks.py`](../src/stage1/step3_qc/qc2_masks.py)
**What.** Checks the saved masks:
- **Task outputs.** Did every task write all its files?
- **Per mask:** same grid as the CT; empty or not; only 0/1 values; volume (mL); number of separate
  pieces (connected components).
- **Per case:** lung volume, right/left lung ratio, each lung in one piece, vessel volume
  **inside the lung** and its % of lung volume, and airway volume.
- **Vessels inside the lung.** For each vessel mask: `volume_in_lung_ml` (inside the plain
  `lung_whole` mask) and `percent_of_lung_volume` (= that volume ÷ lung volume; the check uses this,
  range PROVISIONAL 1–15 %). `fraction_inside_lung` (share of the mask inside the lung dilated by
  3 voxels) is **reported, not flagged**: the model correctly includes the central vessels outside
  the lung (HiPaS 107: 0.48).

There is no vessel–airway overlap check: the vessels and the bronchi (`lung_airways`) come from one
`lung_vessels` output, which gives each voxel only one class, so they can never overlap; the trachea
lies outside the lungs, away from the lung vessels.

Every flag gets a **type**, decided by its **cause**:

| Type | When | What to do |
|---|---|---|
| **technical** | A task's output is missing; **all** masks of a task are empty; a mask is not on the CT grid or not 0/1; a crash (the case then has `status = failed`) | Rerun the case (`qc2_needs_rerun = True`) |
| **quality** | The task ran and its other masks are fine, but one structure is empty, implausible or poor (e.g. lung ratio, vessel % of lung) | **Do not rerun.** Keep the mask and record the flag: it is a result for validation |

The same rule applies to every structure, including pulmonary vein, lung arteries and lung veins.

**QC never changes a mask and never stops the pipeline.** It only reads and reports.

### 6. Summary: [`src/common/summary.py`](../src/common/summary.py)
**What.** Writes `stage1_done.json` last; its presence means "this case is finished". Adds one row
to `results/stage1_summary.csv`, and keeps the per-case log and the run log.

**Why.** A batch of 30-minute cases must be able to resume after a crash. Finished cases are
skipped, and failed cases are retried on the next run.

**Step times.** After each step, the case log and the run log get one line such as
`step 3+4 TotalSegmentator finished at 14:02:31 (took 1043.2 s)` (`summary.StepTimer`). The same
times go into `stage1_done.json` as `step_finished` (clock time) and `step_seconds` for steps 1 to 5;
step 6 writes that file, so its own line is only in the log. `rebuild_stage1_masks.py` logs its steps
the same way. Example (HiPaS 107 on the laptop, TotalSegmentator output already there): QC 1 8 s,
derived masks 39 s, QC 2 + QC 1 mask checks 105 s.

---

## 4. What each output file is

```
results/<dataset>/<case_id>/
    ct_metadata.json     the CT's shape, spacing, origin, orientation, affine; source file; ground-truth paths
    qc1.json             QC 1: spacing, orientation, HU, labels; + "needs_masks": coverage, anatomical orientation
    totalseg_raw/<task>/ untouched TotalSegmentator output, one file per structure (+ .done marker)
    masks/               lung_whole, lung_left, lung_right, 5 lobes, trachea, airway, heart,
                         pulmonary_vein, aorta, superior_vena_cava, vessels_combined (arteries+veins, incl. central)
    candidate_av/        totalseg_lung_arteries, totalseg_lung_veins, totalseg_lung_airways, totalseg_lung_airways_wall
    qc2.json             QC 2, everything (incl. technical_flags, quality_flags, needs_rerun, task_outputs)
    qc2.csv              QC 2, one row per mask (opens in Excel)
    stage1.log           what happened for this case
    stage1_done.json     written last: time, QC 1 + QC 2 results, mask list, software versions,
                         step_finished / step_seconds (when each step finished, how long it took)
converted_root/hipas/<id>/
    ct.nii.gz, gt_artery.nii.gz, gt_vein.nii.gz     NIfTI copies of the HiPaS .npz files
results/stage1_summary.csv     one row per processed case (columns below)
results/logs/stage1_<time>.log one log per run; software versions at the top
```

`stage1_summary.csv` columns:
- `time, dataset, case_id, status, seconds, device, fast, qc2_passed, lung_whole_ml,
  vessels_combined_ml, qc2_flags, error`
- `qc1_passed, qc1_flags, qc2_needs_rerun, qc2_technical_flags, qc2_quality_flags`
- `use_roi_subset` (whether `total` ran with `roi_subset`; also in `stage1_done.json`)
- `vessels_combined_in_lung_ml` (the part of `vessels_combined` inside `lung_whole`; also in `stage1_done.json`)

Every QC column starts with `qc1_` (input checks) or `qc2_` (mask checks). `qc2_passed` /
`qc2_flags` cover all QC 2 flags, of either type. Older summary CSVs, whose QC 2 columns started
with `qc_`, are renamed to the new header automatically the next time a case is added.

The QC limits are in the config under `qc1:` and `qc2:`. All limits added with QC 1 / QC 2 are
marked **PROVISIONAL**.

---

## 5. How to run one case

### On the laptop (CPU)
From the `Pipeline` folder, with the virtual environment active (`.\.venv\Scripts\Activate.ps1`):

```powershell
# list cases and their index numbers
python scripts/run_stage1.py --dataset all --list

# one case, quick test (~25-31 min on the laptop CPU with --fast)
python scripts/run_stage1.py --dataset parse2022 --case PA000053 --fast --device cpu
python scripts/run_stage1.py --dataset hipas --case 107 --fast --device cpu

# a whole dataset (leave out --case), or everything
python scripts/run_stage1.py --dataset hipas
python scripts/run_stage1.py --dataset all
```

`configs/default.yaml` points to the dataset in `E:\FYP\Dataset`:
- PARSE: `Parse2022 Dataset\train\train` (the labelled cases).
- HiPaS: one CT folder per run, set by `ct_dir`. The default is `CT Scan\Unenhanced Scan`. To run
  an enhanced folder, change `ct_dir` to one of the folders listed in the comment above it.
- If the data is somewhere else, give the folder with `--raw-root <path>`.

`--fast` lowers the resolution of the `total` task only. Use it for testing; final results run without it.

### On the university cluster (UM DICC, Slurm, GPU)
Full resolution (no `--fast`), one case:

```bash
python scripts/run_stage1.py --dataset parse2022 --case PA000053 --device gpu --no-roi-subset \
    --raw-root <scratch path to the datasets> --results-root <results path>
```

**On DICC always add `--no-roi-subset`** (or set `use_roi_subset: false` in the config): with
`roi_subset`, TotalSegmentator 2.18 segfaults there (step 3 + 4). Write into a new, empty results
folder, so no `total` output made with the other setting is reused.

For many cases, use the job-array template [`scripts/slurm_stage1.sh`](../scripts/slurm_stage1.sh):
1. Edit its `TODO` lines (partition, modules, paths).
2. Run `python scripts/run_stage1.py --dataset all --list` to see how many cases there are.
3. Submit: `sbatch --array=0-<N-1> scripts/slurm_stage1.sh`. Each array task runs one case via `--case-index`.

### After a run
- **First look:** `results/stage1_summary.csv`.
  - `qc2_needs_rerun = True`: rerun that case with `--overwrite`.
  - Quality flags: open the masks in 3D Slicer to see what happened. Don't rerun.
  - `qc1_passed = False`: check that dataset's preparation (spacing, orientation, labels).
- **To view in 3D Slicer:** load the CT (`ct_metadata.json` → `ct_nifti`), then the masks from `masks/`.

### Rebuilding masks after a mask rule changes (no TotalSegmentator run)
```bash
python scripts/rebuild_stage1_masks.py --dataset hipas --case 107 --results-root results_lungvessels
python scripts/rebuild_stage1_masks.py --dataset all --results-root results_lungvessels   # every done case
```
It reads the finished cases in `--from-root` (default `results/`), copies `totalseg_raw/total` and
`totalseg_raw/lung_vessels`, `ct_metadata.json` and `qc1.json`, then reruns masks → QC 2 → QC 1 mask
checks → `stage1_done.json` (with a `rebuilt_from` record) in the new folder. It refuses to write into
the folder it reads. HiPaS 107 took 162 s on the laptop. On DICC, pass the same `--raw-root` /
`--converted-root` as the Stage 1 job, `--from-root ~/fyp/results/stage1_fullres_noroi` and a new
`--results-root`.

---

## 6. Important points found while building it

1. **HiPaS 001 and 002 are the same scans as PARSE PA000005 and PA000016.** Their artery labels
   were drawn separately, so they differ. The PARSE copies have been removed from the dataset; the
   record is kept as a comment above `duplicates` in the config.
2. **`vessels_combined` contains arteries and veins together.** Never treat it as an artery mask.
   Since LEGACY was dropped it also contains the large central vessels outside the lungs; use
   `vessels_combined_in_lung_ml` for lung measures.
3. **TotalSegmentator 2.18 has no `pulmonary_artery` class** in the `total` task (see step 3 + 4).
4. **On the laptop, only one worker process is used** when saving masks (`nr_threads: 1`). With
   more, the laptop ran out of memory.
5. **On UM DICC, `total` must run without `roi_subset`** (`--no-roi-subset`), because TotalSegmentator
   2.18 segfaults in its `roi_subset` step there (CentOS 7, glibc 2.17). See step 3 + 4.

---

## 7. Test results so far

All on the laptop CPU with `--fast`, so the lobe and lung masks come from the low-resolution
`total` model. Final results should be run without `--fast`.

| Case | Time | Whole-lung volume | Right/left ratio | QC 2 |
|---|---|---|---|---|
| HiPaS 107 (unenhanced) | 32 min | 3.59 L | 1.31 | passed |
| PARSE PA000053 | 23 min | 3.34 L | 2.51 | 1 quality flag: right/left ratio (left lung 951 mL) |
| HiPaS 003 (earlier code version) | 26 min | 3.44 L | 1.35 | passed |

PA000053 is a planned test case: the flag is kept as a quality result and the masks are not
changed.

**`use_roi_subset` test (HiPaS 107, laptop CPU, `--fast`, 10 December 2026).** With it on, all 19
masks and the QC files are identical to the code before the option was added. With it off
(`--no-roi-subset`), the 14 masks taken from `total` differ slightly; the vessel and `candidate_av`
masks do not use `total` and are identical. QC 1 and QC 2 still passed with no flags.

| Mask | Dice (off vs on) | Volume change |
|---|---|---|
| lung_whole / lung_right / lung_left | 0.978 / 0.980 / 0.975 | -0.08% / -0.04% / -0.13% |
| lobes (5) | 0.967 to 0.979 | -0.53% to +0.34% |
| heart / aorta | 0.961 / 0.951 | +1.1% / +0.85% |
| trachea / airway | 0.930 / 0.962 | +2.8% / +1.1% |
| superior_vena_cava | 0.911 | -4.6% |
| pulmonary_vein | 0.811 | +7.4% (18.0 to 19.4 mL) |

Volumes barely change, but the boundaries move by a voxel or so; the small structures move most.
This was the low-resolution `--fast` model. At full resolution (as on DICC) the differences have
not been measured, so results made with and without `roi_subset` should not be mixed in one
comparison.
