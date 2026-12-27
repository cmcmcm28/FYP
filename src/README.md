# What each file in `src/` does

One line per file. All paths are inside `src/`. For how to run the pipeline, see the [main README](../README.md).

The three runners, in order: `scripts/run_stage1.py` (preparation, TotalSegmentator, QC) first, then
`scripts/run_frangi.py` and `scripts/run_av_seg.py`, which need its masks. "Every runner" means all three.

## `common/`: used by both stages

| File | What it does | When it runs |
|---|---|---|
| `config.py` | Reads the YAML settings and turns relative paths into full paths. | At the start of every runner. |
| `io.py` | Reads CTs and masks; saves masks and maps on the CT's own grid. | Whenever a file is read or saved. |
| `summary.py` | Case folders, logs and step times; writes `stage1_done.json` and `stage1_summary.csv`. | Logs: every runner. Done file and table: last step of `run_stage1.py`. |
| `method_records.py` | Done file, software versions and summary table for Frangi and Simple_AV_seg. | Start and last step of `run_frangi.py` and `run_av_seg.py`. |
| `viz.py` | Draws masks over CT slices. | Only in the notebooks. |

## `stage1/`: CT in, checked vessel masks out

| File | What it does | When it runs |
|---|---|---|
| `step1_prepare/prepare.py` | Finds the cases, converts HiPaS and AirRC data, records the CT's geometry. | First step of `run_stage1.py`; every runner uses it to list cases. |
| `step1_prepare/qc1_input.py` | QC 1: spacing, orientation, HU and labels; later, lung coverage and left/right. | `run_stage1.py`, before segmentation and again after QC 2. |
| `step2_segment/totalseg_runner.py` | Method 1: runs TotalSegmentator (`total` and `lung_vessels`). | `run_stage1.py`, after QC 1. |
| `step2_segment/masks.py` | Combines the TotalSegmentator output into lung, airway and vessel masks. | `run_stage1.py`, right after TotalSegmentator; `rebuild_stage1_masks.py`. |
| `step2_segment/totalseg_inputs.py` | Checks that `run_stage1.py` finished for a case, and finds its CT and masks. | First step of `run_frangi.py` and `run_av_seg.py`; `rebuild_stage1_masks.py`. |
| `step2_segment/frangi.py` | Method 2: Frangi vesselness (arteries and veins together, CPU). | `run_frangi.py`. |
| `step2_segment/av_separation.py` | Method 3: Simple_AV_seg (arteries and veins separately, GPU). | `run_av_seg.py`. |
| `step3_qc/qc2_masks.py` | QC 2 on the TotalSegmentator masks. | `run_stage1.py`, after `masks.py`; `rebuild_stage1_masks.py`. |
| `step3_qc/qc2_methods.py` | QC 2 on the Frangi and Simple_AV_seg masks. | `run_frangi.py` and `run_av_seg.py`, after the masks are saved. |

## `stage2/`: masks in, scores and measurements out

| File | What it does | When it runs |
|---|---|---|
| `step4_validate/evaluation.py` | Will compare the masks with the expert labels. | Not written yet. |
| `step5_measure/` | Will measure TBV, BV5 and PA/aorta. | Not written yet. |

Every folder also has an `__init__.py` with one line of description and no code. It makes the folder importable.

"stage1" in script and output names means only the `run_stage1.py` part of Stage 1; see "Older names that
were kept" in the main README.
