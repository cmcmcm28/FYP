"""Stage 1, QC (step 5 of scripts/run_stage1.py) - QC 2: checks on the saved TotalSegmentator masks.

What: did every TotalSegmentator task write all its outputs? For every mask: same grid as
      the CT, empty or not, binary, volume, number of connected pieces; then case-level
      plausibility: lung volume, right/left ratio, lungs in one piece, vessel volume inside
      the lung and its share of lung volume, airway volume. The share of each vessel mask that
      lies inside the lung is reported but not flagged (the model includes central vessels).
      Every flag is one of two types, decided by its cause:
        technical -> the run went wrong (output missing, a whole task empty, wrong grid): RERUN;
        quality   -> technically valid but poor/implausible mask: record it, pass it on, never rerun.
Why:  to catch broken or implausible segmentations before later steps use them.
      Checks only READ masks and raise flags; they never change a mask. Checks run on
      the files as saved on disk (not in-memory arrays), so they test exactly what will
      be opened in Slicer or by later steps.
In:   results/<dataset>/<case>/masks/ and candidate_av/; the CT; the "qc2" config block.
Out:  qc2.json (everything) and qc2.csv (one row per mask) in the case folder.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

log = logging.getLogger(__name__)

# Masks whose fragmentation is informative: lungs should be one piece per side,
# vessel trees should be few large pieces (many fragments = broken/noisy tree).
COMPONENT_MASKS = {"lung_whole", "lung_left", "lung_right", "vessels_combined",
                   "totalseg_lung_arteries", "totalseg_lung_veins"}
VESSEL_MASKS = ["vessels_combined", "totalseg_lung_arteries", "totalseg_lung_veins"]
# No "vessels outside the lung" flag: the lung_vessels model also segments the central pulmonary
# arteries/veins (trunk, hilum, left atrium inflow), which correctly lie outside the lung mask
# (in PARSE PA000005, 45% of the ground-truth artery itself is outside the lungs). The fraction
# inside is still reported, and the "% of lung volume" check uses only the volume inside the lung.
STRUCT_26 = ndimage.generate_binary_structure(3, 3)  # 26-connectivity: diagonal neighbours touch

# Flag types, decided by CAUSE (not by which structure it is):
#   technical -> the run itself went wrong (task output missing, ALL masks of a task empty,
#                mask not on the CT grid / not binary): flag for RERUN.
#   quality   -> the task ran and produced output, but one structure is empty, implausible
#                or poor: record it and pass the mask on (it is a result for validation); never rerun.
TECHNICAL, QUALITY = "technical", "quality"


def source_tasks(mask: str) -> set[str]:
    """TotalSegmentator task(s) a saved mask is built from (see masks.py)."""
    if mask.startswith("totalseg_"):
        return {"lung_vessels"}
    if mask == "vessels_combined":
        return {"lung_vessels"}
    if mask == "airway":
        return {"total", "lung_vessels"}
    return {"total"}


def check_task_outputs(raw_dir: Path, expected: dict[str, list[str]]) -> dict:
    """For each task: is its output folder there, is every expected class file there, are ALL empty?"""
    out = {}
    for task, classes in expected.items():
        folder = raw_dir / task
        rec = {"folder_exists": folder.is_dir(), "missing": [], "empty": []}
        if rec["folder_exists"]:
            for c in classes:
                path = folder / f"{c}.nii.gz"
                if not path.exists():
                    rec["missing"].append(c)
                elif not np.asanyarray(nib.load(str(path)).dataobj).any():
                    rec["empty"].append(c)
        present = [c for c in classes if c not in rec["missing"]]
        rec["all_empty"] = rec["folder_exists"] and bool(present) and len(rec["empty"]) == len(present)
        rec["failed"] = not rec["folder_exists"] or bool(rec["missing"]) or rec["all_empty"]
        out[task] = rec
    return out


def components(mask: np.ndarray, voxel_ml: float, min_ml: float) -> dict:
    """Connected-component summary of a binary mask."""
    labels, n = ndimage.label(mask, structure=STRUCT_26)
    if n == 0:
        return {"n_components": 0, "n_components_ge_min": 0, "largest_component_share": None}
    sizes = np.bincount(labels.ravel())[1:]
    return {
        "n_components": int(n),
        # Components above min_ml; tiny specks are common and usually harmless.
        "n_components_ge_min": int((sizes * voxel_ml >= min_ml).sum()),
        "largest_component_share": round(float(sizes.max() / sizes.sum()), 4),
    }


def check_mask(path: Path, ct: nib.Nifti1Image, min_component_ml: float) -> tuple[dict, np.ndarray]:
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj) > 0
    voxel_ml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0  # mm^3 -> mL
    rec = {
        "mask": path.name.removesuffix(".nii.gz"),
        "folder": path.parent.name,
        "shape_match": img.shape[:3] == ct.shape[:3],
        "spacing_match": bool(np.allclose(img.header.get_zooms()[:3], ct.header.get_zooms()[:3], atol=1e-5)),
        "affine_match": bool(np.allclose(img.affine, ct.affine, atol=1e-5)),
        "values": sorted(int(v) for v in np.unique(np.asanyarray(img.dataobj))),
        "voxels": int(arr.sum()),
        "volume_ml": round(float(arr.sum()) * voxel_ml, 2),
    }
    rec["empty"] = rec["voxels"] == 0
    if rec["mask"] in COMPONENT_MASKS:
        rec.update(components(arr, voxel_ml, min_component_ml))
    return rec, arr


def run_qc2(case_dir: Path, ct: nib.Nifti1Image, qc2_cfg: dict, expected_outputs: dict[str, list[str]]) -> dict:
    """QC every mask in masks/ and candidate_av/, then add case-level plausibility flags.

    expected_outputs = {task: [class names]} that TotalSegmentator should have written
    (totalseg_runner.expected_outputs). Every flag is also sorted into technical or quality.
    """
    rows, arrays = [], {}
    for folder in ("masks", "candidate_av"):
        for path in sorted((case_dir / folder).glob("*.nii.gz")):
            rec, arr = check_mask(path, ct, qc2_cfg["min_component_ml"])
            rows.append(rec)
            arrays[rec["mask"]] = arr
    by_name = {r["mask"]: r for r in rows}
    flags: list[str] = []
    typed: dict[str, list[str]] = {TECHNICAL: [], QUALITY: []}

    def add(kind: str, message: str) -> None:
        flags.append(message)
        typed[kind].append(message)

    tasks = check_task_outputs(case_dir / "totalseg_raw", expected_outputs)
    failed_tasks = {t for t, r in tasks.items() if r["failed"]}

    for r in rows:
        if not (r["shape_match"] and r["spacing_match"] and r["affine_match"]):
            add(TECHNICAL, f"{r['mask']}: geometry differs from CT")
        if r["empty"]:
            # Empty because its whole task failed -> technical; task worked but this structure is empty -> quality.
            add(TECHNICAL if source_tasks(r["mask"]) & failed_tasks else QUALITY, f"{r['mask']}: EMPTY")
        if not set(r["values"]) <= {0, 1}:
            add(TECHNICAL, f"{r['mask']}: non-binary values {r['values']}")

    lung = by_name.get("lung_whole")
    if lung:
        lo, hi = qc2_cfg["lung_volume_ml"]
        if not lo <= lung["volume_ml"] <= hi:
            add(QUALITY, f"lung_whole volume {lung['volume_ml']:.0f} mL outside {lo}-{hi} mL")
    left, right = by_name.get("lung_left"), by_name.get("lung_right")
    ratio = None
    if left and right and left["volume_ml"] > 0:
        ratio = right["volume_ml"] / left["volume_ml"]
        lo, hi = qc2_cfg["right_left_ratio"]
        if not lo <= ratio <= hi:
            add(QUALITY, f"right/left lung volume ratio {ratio:.2f} outside {lo}-{hi}")
    for side in ("lung_left", "lung_right"):
        r = by_name.get(side)
        if r and r.get("n_components_ge_min", 1) > 1:
            add(QUALITY, f"{side}: {r['n_components_ge_min']} components >= {qc2_cfg['min_component_ml']} mL (expected 1)")

    # Vessel volume inside the lung (plain lung_whole mask, not dilated) -> volume_in_lung_ml and
    # percent_of_lung_volume (= inside-lung volume / lung volume). The model also marks central
    # vessels outside the lung, so the whole-mask volume would overstate the lung's vessel share.
    # fraction_inside_lung (reported only, no flag) uses the lung mask dilated by 3 voxels, as before,
    # because hilar vessels sit right at the lung boundary; it stays comparable with older runs.
    vessel_inside, vessel_in_lung_ml = {}, {}
    if "lung_whole" in arrays:
        voxel_ml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0
        lung_dil = ndimage.binary_dilation(arrays["lung_whole"], iterations=3)
        for v in VESSEL_MASKS:
            if v in arrays and arrays[v].any():
                frac = round(float((arrays[v] & lung_dil).sum() / arrays[v].sum()), 4)
                in_lung = round(float((arrays[v] & arrays["lung_whole"]).sum()) * voxel_ml, 2)
                vessel_inside[v], vessel_in_lung_ml[v] = frac, in_lung
                by_name[v]["fraction_inside_lung"] = frac
                by_name[v]["volume_in_lung_ml"] = in_lung
                by_name[v]["percent_of_lung_volume"] = round(100 * in_lung / max(lung["volume_ml"], 1e-6), 2)

    # --- added checks (thresholds under qc2: in the config are PROVISIONAL) ---
    v = by_name.get("vessels_combined")
    if v and "percent_of_lung_volume" in v:
        lo, hi = qc2_cfg["vessel_percent_of_lung"]
        if not lo <= v["percent_of_lung_volume"] <= hi:
            add(QUALITY, f"vessels_combined inside the lung is {v['percent_of_lung_volume']:.1f}% of lung volume, "
                         f"outside {lo}-{hi}%")
    airway = by_name.get("airway")
    if airway and not airway["empty"]:
        lo, hi = qc2_cfg["airway_volume_ml"]
        if not lo <= airway["volume_ml"] <= hi:
            add(QUALITY, f"airway volume {airway['volume_ml']:.0f} mL outside {lo}-{hi} mL")
    # No vessel-airway overlap check: vessels_combined and the bronchi in "airway" (lung_airways) come
    # from one lung_vessels label map (one class per voxel), so they cannot overlap. The trachea part of
    # "airway" comes from the "total" model, but the trachea lies outside the lungs, away from the lung
    # vessels, so an overlap there is not expected either.

    for t, r in tasks.items():
        if not r["folder_exists"]:
            add(TECHNICAL, f"totalseg_raw/{t}: output folder missing")
        elif r["missing"]:
            add(TECHNICAL, f"totalseg_raw/{t}: output files missing: {r['missing']}")
        elif r["all_empty"]:
            add(TECHNICAL, f"totalseg_raw/{t}: ALL outputs empty")

    return {"masks": rows, "right_left_ratio": round(ratio, 3) if ratio else None,
            "vessel_fraction_inside_lung": vessel_inside, "vessel_volume_in_lung_ml": vessel_in_lung_ml,
            "flags": flags, "passed": not flags,
            "technical_flags": typed[TECHNICAL], "quality_flags": typed[QUALITY],
            "needs_rerun": bool(typed[TECHNICAL]), "task_outputs": tasks}


def save_qc2(qc2: dict, case_dir: Path) -> None:
    """Write qc2.json (everything) and qc2.csv (one row per mask, for spreadsheets); log the flags."""
    for kind in (TECHNICAL, QUALITY):
        for f in qc2[f"{kind}_flags"]:
            log.warning("  QC flag (%s%s): %s", kind, ", rerun" if kind == TECHNICAL else "", f)
    (case_dir / "qc2.json").write_text(json.dumps(qc2, indent=2))
    cols = ["folder", "mask", "voxels", "volume_ml", "empty", "shape_match", "spacing_match", "affine_match",
            "values", "n_components", "n_components_ge_min", "largest_component_share",
            "fraction_inside_lung", "percent_of_lung_volume", "volume_in_lung_ml"]
    with open(case_dir / "qc2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(qc2["masks"])
