# Handoff: label alignment is already checked – do not re-check it in the pipeline

Written 21 Nov 2026 for Claude Code. From: Ooi Chin Ming (FYP), with Claude (chat).

## What to do

1. **Do not implement or run a label-alignment check in the segmentation/measurement pipeline.** Both datasets were checked before the pipeline was built (details below).
2. **Remove the "mean HU inside the label < −300 → misaligned" check**, or keep it only as a logged number with no pass/fail and do not call it an alignment check. Reason in "Why the −300 check is not used" below.
3. **Select cases from the existing QC results** (lists below), instead of deciding alignment again.
4. Do not write, move or delete anything inside `E:\FYP\Dataset`. Ask the user before changing scope. Mark anything you have not verified as unverified.

## Why the −300 check is not used (checked on HiPaS, 6 Nov 2026)

The same idea (HU inside the whole label) was tested in the HiPaS contrast check as the "whole-label score"
(`E:\FYP\Scripts\contrast_check\contrast_check.py`, column `whole_orig` = median, in `hipas_contrast_table.csv`). It was rejected:

- It would have flagged 146 of 249 cases (`CONTRAST_CHECK_REPORT.md`).
- With a fixed −300 limit on the median: 6 aligned cases fall below −300 (201, 217, 221, 237, 244, 248: −303 to −480),
  while case **199, a real head–feet flip, scores −56 and would pass**.
- Cause: many label voxels are vessel edges or small vessels mixed with lung (partial volume), so the whole-label value
  is low even for correct labels; and a flipped label still lands partly on mediastinal soft tissue, so it is not low enough.
  The mean is pulled down even more than the median (case 107: pipeline mean −86 HU, contrast-check median +15 HU).

## What has already been done

### HiPaS (contrast + alignment check, 6 Nov 2026; reviewed 14 Nov)
- Script: `E:\FYP\Scripts\contrast_check\contrast_check.py`, `decide.py`; rules in `CUTOFFS.md`; report `CONTRAST_CHECK_REPORT.md`.
- Alignment test: **edge test over 16 orientations** (flips of z, y, x and an x–y swap). Edge score = median HU inside the
  artery label − median HU of a 1-voxel shell 1 voxel outside it. Flag if stored score ≤ 200 or stored − best wrong < 50 HU.
  Validated with planted flips.
- 9 cases flagged (082, 241, 099, 153, 199, 201, 215, 217, 245); all reviewed in 3D Slicer.
  **Only 199 is genuinely misaligned** (head–feet flip; the label is correct, the CT needs a z-flip). All others aligned.
- **Not tested on HiPaS:** small shifts (a few mm). A shift scan did not exist yet. Risk judged low (HiPaS CT and labels are
  stored as same-shape arrays without separate headers), but unverified. A separate task (not the pipeline) will run the
  AirRC protocol v2 checks on HiPaS.

### AirRC (protocol v2, 15–20 Nov 2026)
- Script: `E:\FYP\Dataset\AirRC\Script\Edge Test and Contrast Check\airrc_check.py`; rules and change log in `CUTOFFS_AIRRC.md`.
- CT (.mhd) and label (.nii.gz) are on different grids; the CT is resampled onto the 1 mm label grid by physical position
  (linear). The label is never resampled.
- Checks per case: header box (corners within 2 mm, same direction); **lung-only edge test** (16 orientations, only label and
  shell voxels inside a lung mask; stored ≥ 150, gap ≥ 150); **shift scan** (label moved −6..+6 mm per axis; peak within ±2 mm).
- Validated with planted errors: flips scored 0–5, 5 mm shifts were found at exactly −5 mm.
- Result: 253 of 254 aligned automatically (all real scores 295–644, gaps ≥ 287, best shift 0,0,0; empty region 20–295 to planted errors);
  case 118 could not be scored (lung mask failed) and was confirmed aligned by eye in 3D Slicer.

## Which cases to use

### HiPaS (folders under `E:\FYP\Dataset\HiPas\CT Scan`, labels in `HiPas\annotation\{artery,vein}`)
| Folder | Cases | Use |
|---|---|---|
| `Unenhanced Scan` | 101 | non-contrast set |
| `Enhanced Scan (Consistent with CTPA)` | 23 | enhanced |
| `…\Phase unclear` | 7 | enhanced, phase unclear |
| `…\CTPA (PARSE match)` | 102 | CTPA set |
| `Misalligned` | 199 | **exclude** unless the user has applied the z-flip fix |
Also excluded: 15 clipped twin copies (`HiPas\Excluded (Clipped copies)`), case 018 (unreadable).

### AirRC (`E:\FYP\Dataset\AirRC\Script\Edge Test and Contrast Check\airrc_contrast_table.csv`, column `category`)
- **Non-contrast set: 167 cases** = category "unenhanced appearance" (164) + 118 + 003 + 142 (accepted after manual review).
- Enhanced: 70 "consistent with CTPA" + 10 "arteries much brighter" + 5 "veins brighter" + 247 (faint, after review) = 86.
- **Exclude 129** (borderline contrast).
- Manual review notes: `airrc_contrast_summary_with_notes.xlsx` (same folder).
- Resampled CT on the label grid for each case: `E:\FYP\Dataset\AirRC\With labels\<Series UID>\CT scan\<Series UID> (Resampled).nii.gz`.
  It has the label's origin, spacing and direction, so CT and label match voxel for voxel.

## Open decision for the pipeline (ask the user)
Segmentation tools may run on the original CT grid. Their output must then be brought onto the AirRC label grid for
evaluation (the expert label stays unchanged). The method for resampling a predicted label (nearest neighbour,
label-Gaussian, or distance-based) has not been decided yet.
