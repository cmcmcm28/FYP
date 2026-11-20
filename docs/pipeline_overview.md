# Stage 1 Pipeline: High-Level Overview

## In one sentence

You give the pipeline chest CT scans, and for each scan it produces a set of **masks**: 3D "stencils"
marking where the lungs, airways, heart and blood vessels are. The later stages of the project
(Frangi filter, artery/vein separation, evaluation) need these masks as inputs.

> **What is a mask?** A 3D image exactly the same size as the CT, where every voxel is either
> **1** ("this voxel is lung") or **0** ("this voxel is not lung"). One mask per structure.

---

## What happens when you run it

You type one command:

```
python scripts/run_stage1.py --dataset all
```

These six steps then happen, in order, for every scan:

```
① Find the scans → ② Make them readable → ③ AI segmentation → ④ Build extra masks → ⑤ Check quality → ⑥ Save & mark done
```

### ① Find the scans

**File:** [`scripts/run_stage1.py`](../scripts/run_stage1.py), the starting point you run.

It reads the settings, looks inside the `Datasets` folder, and lists every scan it finds
(currently 7: 2 from PARSE2022 and 5 from HiPaS). It then works through the list one scan at a time.

The settings live in [`configs/default.yaml`](../configs/default.yaml): where the data is,
where results go, which organs to ask for, and so on. To change behaviour, edit the settings file,
not the code.

### ② Make the scan readable

**File:** [`src/prepare.py`](../src/prepare.py), which finds and converts the scans (using the
file helpers in [`src/io.py`](../src/io.py)).

- **PARSE2022** scans are already in NIfTI format (`.nii.gz`), the standard medical-image format
  that stores voxel size and orientation. They are used as-is.
- **HiPaS** scans are `.npz` files: just a block of numbers with **no** voxel size or
  orientation. This step adds that information (voxel size from the HiPaS `metadata.xlsx` on
  Zenodo, orientation worked out by comparison with PARSE) and saves a proper NIfTI copy into
  `data_converted/`.

The original data in `Datasets/` is never modified.

### ③ AI segmentation

**File:** [`src/totalseg_runner.py`](../src/totalseg_runner.py), which runs TotalSegmentator.

TotalSegmentator is a pre-trained deep-learning model. The pipeline runs it **three times** on each
scan, each time looking for different things:

| Run | What it finds |
|---|---|
| `total` | 5 lung lobes, trachea, heart, aorta, pulmonary vein, superior vena cava |
| `lung_vessels_LEGACY` | all vessels inside the lungs (arteries and veins **mixed together**), plus the bronchi |
| `lung_vessels` (newer model) | arteries and veins **separately**, plus airways and airway walls |

This is the slow part: about **30 minutes per scan** on the laptop CPU.

### ④ Build extra masks

**File:** [`src/masks.py`](../src/masks.py), which combines masks.

The AI gives the five lobes separately, but whole lungs are also needed, so this step combines them:

| New mask | Made from |
|---|---|
| left lung | 2 left lobes |
| right lung | 3 right lobes |
| whole lung | all 5 lobes |
| airway | trachea + bronchi |

It also re-saves every mask with the CT's own position information, so the masks line up
exactly with the CT when both are opened in 3D Slicer.

### ⑤ Check quality

**File:** [`src/qc_output.py`](../src/qc_output.py), an automatic sanity check.

For every mask it asks:

- Is it the same size as the CT, and does it line up with it?
- Is it empty?
- What is its volume in mL?
- Is the lung one solid piece, or broken into several?
- Is the total lung volume realistic (1.5–9 L)?
- Is the right lung larger than the left, as it normally is?
- Do the lung vessels actually sit inside the lungs?

Anything unusual is **flagged** in the report. The QC step never changes a mask; it only reports.

### ⑥ Save and mark done

**File:** [`src/summary.py`](../src/summary.py). The order of the steps for one scan is in
`process_case()` in [`scripts/run_stage1.py`](../scripts/run_stage1.py).

When everything succeeds, it writes
a "done" file (`stage1_done.json`). If the laptop crashes halfway through a batch, the next run sees
which scans have no "done" file and continues from there instead of starting over.

---

## How the files relate

```
scripts/run_stage1.py        ← you run this; main() loops over all scans,
        │                      process_case() does steps ②–⑥ for ONE scan
        │
        ├── src/prepare.py           ①② find / convert scans (file helpers in src/io.py)
        ├── src/qc_input.py          QC 1: check the prepared scan and labels
        ├── src/totalseg_runner.py   ③ run the AI
        ├── src/masks.py             ④ combine masks
        ├── src/qc_output.py         ⑤ check quality (QC 2)
        └── src/summary.py           ⑥ save & mark done, summary table

configs/default.yaml         ← settings, read by all of the above
```

### Supporting files (not part of the main run)

| File | Purpose |
|---|---|
| [`scripts/inspect_data.py`](../scripts/inspect_data.py) | "Look before you build": lists what is in the datasets (sizes, voxel spacing, label values). Produces no masks. |
| [`src/viz.py`](../src/viz.py) | Draws pictures of masks overlaid on the CT, for the notebooks. |
| [`src/config.py`](../src/config.py) | Reads the settings file. |
| [`notebooks/`](../notebooks/) | The same pipeline run on a single scan, with pictures, for exploring. |
| [`scripts/slurm_stage1.sh`](../scripts/slurm_stage1.sh) | Template for running the batch on the university cluster. |
| `src/frangi.py`, `src/av_separation.py`, `src/evaluation.py` | Empty placeholders for the later stages. |

---

## What you get at the end

For each scan, a folder such as `results/parse2022/PA000005/` containing:

| Item | Contents |
|---|---|
| `masks/` | lungs, lobes, airway, heart, aorta, combined vessels, etc. |
| `candidate_av/` | the newer model's separate arteries and veins, kept for the later artery/vein stage |
| `totalseg_raw/` | the untouched TotalSegmentator output |
| `qc.csv` / `qc.json` | the quality-check results (`qc.csv` opens in Excel) |
| `ct_metadata.json` | size, voxel spacing and orientation of the CT |
| `stage1.log` | a diary of what happened for this scan |
| `stage1_done.json` | marks the scan as finished |

Across all scans:

- `results/stage1_summary.csv` has one row per processed scan.
- `results/logs/` holds one log per run, listing the software versions used at the top.

---

## Important points found while building it

1. **HiPaS 001 and 002 are the same scans as PARSE PA000005 and PA000016.** Their artery
   labels were drawn separately, so they differ. They must not be counted as independent cases
   when evaluating.
2. **The `vessels_combined` mask contains arteries and veins together.** It must never be treated
   as an artery mask. It also covers only vessels *inside* the lungs, not the large central vessels.
3. **TotalSegmentator 2.18 has no `pulmonary_artery` class** in the `total` task, so it is not used.
4. **On the laptop, only one worker process is used** when saving masks. With more, the laptop
   ran out of memory.

---

## Test results so far

| Case | Time (CPU, `--fast`) | Whole-lung volume | Right/left ratio | QC |
|---|---|---|---|---|
| PARSE PA000005 | 31 min | 3.56 L | 1.11 | passed |
| HiPaS 003 | 26 min | 3.44 L | 1.35 | passed |

`--fast` lowers the resolution of the `total` task only and is for testing. Final results should be
run without it.
