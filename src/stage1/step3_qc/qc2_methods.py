"""Stage 1, QC 2 for the other two methods (Frangi, Simple_AV_seg) - checks on each method's saved outputs.

What: for one method's output folder:
        * every expected file is there (technical if not);
        * binary masks: same grid as the CT, only 0/1, empty or not, volume (mL), connected
          pieces, % of the lung volume, fraction of voxels inside the (slightly dilated) lung;
        * continuous maps (vesselness, logits): same grid as the CT, finite values, inside the
          expected range, not all zero.
      Flags have the same two types as QC 2 (src/stage1/step3_qc/qc2_masks.py), decided by cause:
        technical -> the run went wrong (file missing, wrong grid, not 0/1, NaN, the method's
                     continuous output all zero, or ALL masks of the method empty): RERUN;
        quality   -> the method ran but a mask is empty or implausible (volume, outside the lung,
                     artery and vein sharing many voxels): record it and keep the mask; never rerun.
Why:  the same "is this output usable?" check as for the TotalSegmentator masks, before Stage 2 uses these masks.
      Like QC 2, it only READS the files as saved on disk; it never changes a mask and never
      stops the run.
In:   the method's output folder, the CT, masks/lung_whole.nii.gz, the "qc_stage2" config block (old name, kept).
Out:  qc.json (everything) and qc.csv (one row per file) in the method's output folder.
"""
from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from src.stage1.step3_qc import qc2_masks
from src.stage1.step3_qc.qc2_masks import QUALITY, TECHNICAL

log = logging.getLogger(__name__)


def _grid_ok(img: nib.Nifti1Image, ct: nib.Nifti1Image) -> bool:
    return (img.shape[:3] == ct.shape[:3]
            and np.allclose(img.header.get_zooms()[:3], ct.header.get_zooms()[:3], atol=1e-5)
            and np.allclose(img.affine, ct.affine, atol=1e-5))


def check_float_map(path: Path, ct: nib.Nifti1Image, value_range: tuple[float, float] | None) -> dict:
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj)
    finite = np.isfinite(arr)
    rec = {"file": path.name.removesuffix(".nii.gz"), "kind": "continuous", "grid_match": _grid_ok(img, ct),
           "all_finite": bool(finite.all()),
           "min": round(float(arr[finite].min()), 4) if finite.any() else None,
           "max": round(float(arr[finite].max()), 4) if finite.any() else None,
           "nonzero_voxels": int(np.count_nonzero(arr))}
    rec["in_range"] = (value_range is None or rec["min"] is None
                       or (value_range[0] - 1e-6 <= rec["min"] and rec["max"] <= value_range[1] + 1e-6))
    return rec


def run_qc(out_dir: Path, case_dir: Path, ct: nib.Nifti1Image, mask_names: list[str], float_maps: dict[str, tuple | None],
           qcfg: dict, percent_of_lung_range: list[float] | None, flag_outside_lung: bool) -> dict:
    """QC one method's outputs. float_maps = {file name: (min, max) expected range, or None}.

    percent_of_lung_range: plausible mask volume as % of lung volume (quality flag outside it);
    flag_outside_lung: raise a quality flag when < qcfg["min_inside_lung"] of a mask is in the lung
    (true for Frangi, which is restricted to the lung; false for methods that also segment the
    central, extra-pulmonary vessels).
    """
    flags: list[str] = []
    typed: dict[str, list[str]] = {TECHNICAL: [], QUALITY: []}

    def add(kind: str, message: str) -> None:
        flags.append(message)
        typed[kind].append(message)

    rows: list[dict] = []
    voxel_ml = float(np.prod(ct.header.get_zooms()[:3])) / 1000.0
    lung = np.asanyarray(nib.load(str(case_dir / "masks" / "lung_whole.nii.gz")).dataobj) > 0
    lung_ml = float(lung.sum()) * voxel_ml
    lung_dil = ndimage.binary_dilation(lung, iterations=3)  # same 3-voxel allowance as QC 2

    float_ok = []
    for name, rng in float_maps.items():
        path = out_dir / f"{name}.nii.gz"
        if not path.exists():
            add(TECHNICAL, f"{name}: output file missing")
            continue
        rec = check_float_map(path, ct, rng)
        rows.append(rec)
        if not rec["grid_match"]:
            add(TECHNICAL, f"{name}: geometry differs from CT")
        if not rec["all_finite"]:
            add(TECHNICAL, f"{name}: contains NaN/inf")
        if not rec["in_range"]:
            add(TECHNICAL, f"{name}: values {rec['min']}..{rec['max']} outside expected {rng}")
        if rec["nonzero_voxels"] == 0:
            add(TECHNICAL, f"{name}: ALL zero (the method produced no output)")
        float_ok.append(rec["nonzero_voxels"] > 0)
    method_output_empty = bool(float_maps) and not any(float_ok)

    masks_present = []
    for name in mask_names:
        path = out_dir / f"{name}.nii.gz"
        if not path.exists():
            add(TECHNICAL, f"{name}: output file missing")
            continue
        rec, arr = qc2_masks.check_mask(path, ct, qcfg["min_component_ml"])
        rec = {"file": rec.pop("mask"), "kind": "binary", **rec}
        rec.pop("folder", None)
        rec["grid_match"] = rec["shape_match"] and rec["spacing_match"] and rec["affine_match"]
        rec.update(qc2_masks.components(arr, voxel_ml, qcfg["min_component_ml"]))
        if arr.any():
            rec["fraction_inside_lung"] = round(float((arr & lung_dil).sum() / arr.sum()), 4)
            rec["percent_of_lung_volume"] = round(100 * rec["volume_ml"] / max(lung_ml, 1e-6), 2)
        rows.append(rec)
        masks_present.append(rec)
        if not rec["grid_match"]:
            add(TECHNICAL, f"{name}: geometry differs from CT")
        if not set(rec["values"]) <= {0, 1}:
            add(TECHNICAL, f"{name}: non-binary values {rec['values']}")

    all_masks_empty = len(masks_present) > 1 and all(r["empty"] for r in masks_present)
    for rec in masks_present:
        name = rec["file"]
        if rec["empty"]:
            # Empty because the method produced nothing at all -> technical; it ran but this mask is empty -> quality.
            add(TECHNICAL if (method_output_empty or all_masks_empty) else QUALITY, f"{name}: EMPTY")
            continue
        if percent_of_lung_range:
            lo, hi = percent_of_lung_range
            if not lo <= rec["percent_of_lung_volume"] <= hi:
                add(QUALITY, f"{name} is {rec['percent_of_lung_volume']:.1f}% of lung volume, outside {lo}-{hi}%")
        if flag_outside_lung and rec["fraction_inside_lung"] < qcfg["min_inside_lung"]:
            add(QUALITY, f"{name}: only {rec['fraction_inside_lung']:.0%} of voxels inside the lung mask")

    return {"files": rows, "lung_whole_ml": round(lung_ml, 2), "flags": flags, "passed": not flags,
            "technical_flags": typed[TECHNICAL], "quality_flags": typed[QUALITY],
            "needs_rerun": bool(typed[TECHNICAL])}


def add_overlap_check(qc: dict, out_dir: Path, name_a: str, name_b: str, max_percent: float) -> None:
    """Two masks that should not share voxels (artery, vein): record the overlap (mL, % of the smaller
    mask) in qc["overlap"] and add a QUALITY flag above max_percent. Reads the masks as saved."""
    a = np.asanyarray(nib.load(str(out_dir / f"{name_a}.nii.gz")).dataobj) > 0
    b = np.asanyarray(nib.load(str(out_dir / f"{name_b}.nii.gz")).dataobj) > 0
    voxel_ml = float(np.prod(nib.load(str(out_dir / f"{name_a}.nii.gz")).header.get_zooms()[:3])) / 1000.0
    both = int((a & b).sum())
    smaller = int(min(a.sum(), b.sum()))
    pct = 100 * both / smaller if smaller else 0.0
    qc["overlap"] = {"masks": [name_a, name_b], "voxels": both, "volume_ml": round(both * voxel_ml, 3),
                     "percent_of_smaller_mask": round(pct, 3)}
    if pct > max_percent:
        msg = f"{name_a} and {name_b} share {both * voxel_ml:.1f} mL ({pct:.1f}% of the smaller mask, limit {max_percent}%)"
        qc["flags"].append(msg)
        qc["quality_flags"].append(msg)
        qc["passed"] = False


def save_qc(qc: dict, out_dir: Path) -> None:
    """Write qc.json and qc.csv in the method's folder; log the flags."""
    for kind in (TECHNICAL, QUALITY):
        for f in qc[f"{kind}_flags"]:
            log.warning("  QC flag (%s%s): %s", kind, ", rerun" if kind == TECHNICAL else "", f)
    (out_dir / "qc.json").write_text(json.dumps(qc, indent=2))
    cols = ["file", "kind", "grid_match", "voxels", "volume_ml", "empty", "values", "n_components",
            "n_components_ge_min", "largest_component_share", "fraction_inside_lung", "percent_of_lung_volume",
            "all_finite", "min", "max", "nonzero_voxels", "in_range"]
    with open(out_dir / "qc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(qc["files"])
