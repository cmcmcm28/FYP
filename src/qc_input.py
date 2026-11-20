"""Step 2 - QC 1: checks on the prepared CT and ground-truth labels.

What: checks that the prepared CT is in Hounsfield units (HU), has a plausible voxel
      spacing that matches its source, has the expected orientation, and that every
      ground-truth label sits on the same grid as the CT and lines up with it.
      Two "QC 1 checks that need masks" run later, once TotalSegmentator has produced
      the lung/heart/trachea masks: anatomical coverage (lungs not cut off at the top or
      bottom) and an anatomical orientation check (heart on the patient's left,
      trachea above the lungs).
Why:  a wrong spacing, a flipped axis or a shifted label silently spoils every later
      measurement. A QC 1 flag points back to that dataset's PREPARATION step
      (prepare.py, the spacing table, hipas_affine), not to the segmentation.
      Flags never stop the pipeline and never change any image or mask.
In:   the prepared NIfTI CT and labels; the "qc_input" config block; for the
      mask-based checks, masks/lung_whole, heart, trachea.
Out:  results/<dataset>/<case>/qc_input.json; QC 1 fields in stage1_done.json and
      stage1_summary.csv.

All thresholds live in configs/*.yaml under "qc_input" and are PROVISIONAL.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from . import io
from .prepare import Case, load_spacing_table

log = logging.getLogger(__name__)


def _flag(flags: list[dict], check: str, message: str) -> None:
    """QC 1 flags always point to the preparation step."""
    flags.append({"type": "prep", "check": check, "message": message})


# ----------------------------------------------------------------------------
# Checks that need only the prepared CT and labels (run before TotalSegmentator)
# ----------------------------------------------------------------------------
def check_spacing(cfg: dict, case: Case, ct: nib.Nifti1Image, flags: list[dict]) -> dict:
    qcfg = cfg["qc_input"]
    spacing = [float(s) for s in ct.header.get_zooms()[:3]]
    rec: dict = {"spacing_mm": [round(s, 6) for s in spacing]}
    lo, hi = qcfg["spacing_inplane_mm"]
    if not all(lo <= s <= hi for s in spacing[:2]):
        _flag(flags, "spacing", f"in-plane spacing {spacing[:2]} mm outside {lo}-{hi} mm")
    lo, hi = qcfg["spacing_slice_mm"]
    if not lo <= spacing[2] <= hi:
        _flag(flags, "spacing", f"slice spacing {spacing[2]} mm outside {lo}-{hi} mm")

    # Does the NIfTI spacing match the source the spacing came from?
    if case.fmt == "npz" and case.dataset == "hipas":
        table = load_spacing_table(cfg["paths"]["project_root"] / cfg["datasets"]["hipas"]["spacing_csv"])
        source = table.get(case.case_id)
        rec["source_spacing_mm"] = list(source) if source else None
        rec["spacing_source"] = cfg["datasets"]["hipas"]["spacing_csv"]
        tol = qcfg["spacing_source_tolerance_mm"]
        if source is None or not np.allclose(spacing, source, atol=tol):
            _flag(flags, "spacing_vs_source", f"NIfTI spacing {spacing} differs from source {source}")
    else:
        rec["spacing_source"] = "n/a (source file is NIfTI; its header is the source)"
    return rec


def check_orientation(cfg: dict, case: Case, ct: nib.Nifti1Image, flags: list[dict]) -> dict:
    found = "".join(nib.aff2axcodes(ct.affine))
    expected = cfg["datasets"][case.dataset].get("expected_orientation")
    if expected and found != expected:
        _flag(flags, "orientation", f"orientation {found}, expected {expected} for {case.dataset}")
    return {"orientation": found, "expected_orientation": expected}


def check_hu(cfg: dict, ct_arr: np.ndarray, flags: list[dict]) -> dict:
    """Is the CT in Hounsfield units? Air is about -1000 HU, water 0, bone up to ~+2000.

    Voxels at or below `padding_below_hu` are treated as padding (filler outside the scanned
    field of view; HiPaS uses -3000) and left out of the air check. Statistics use every
    2nd voxel along each axis, which is plenty for percentiles and 8x less memory.
    """
    qcfg = cfg["qc_input"]
    sub = ct_arr[::2, ::2, ::2]
    pad = sub <= qcfg["padding_below_hu"]
    body = sub[~pad]
    rec = {
        "min": int(ct_arr.min()), "max": int(ct_arr.max()),
        "padding_fraction": round(float(pad.mean()), 4),
        "padding_threshold_hu": qcfg["padding_below_hu"],
    }
    if body.size:
        p1, p50, p999 = np.percentile(body, [1, 50, 99.9])
        rec.update({"p1_non_padding": float(p1), "median_non_padding": float(p50), "p99.9_non_padding": float(p999)})
    if rec["min"] >= 0:
        _flag(flags, "hu", f"CT minimum is {rec['min']} (no negative values): probably not in HU (offset missing?)")
    if body.size and rec["p1_non_padding"] > qcfg["air_p1_max_hu"]:
        _flag(flags, "hu", f"1st percentile {rec['p1_non_padding']:.0f} HU > {qcfg['air_p1_max_hu']} HU: no air found, "
                           "values may not be HU")
    if not body.size:
        _flag(flags, "hu", "every voxel is padding")
    return rec


def check_labels(cfg: dict, case: Case, ct: nib.Nifti1Image, ct_arr: np.ndarray, flags: list[dict]) -> dict:
    """Each ground-truth label: on the CT grid, non-empty, binary, and lying on blood, not air.

    Alignment check: blood is about +40 HU (+200 HU or more with contrast) and aerated lung
    about -850 HU. A label that is shifted or flipped against the CT lands mostly on lung
    air, so its mean HU drops. The limit is low because thin vessels are blurred with the
    air around them (partial-volume effect).
    """
    qcfg = cfg["qc_input"]
    tol = qcfg["label_affine_tolerance"]
    out = {}
    for name, path in case.labels.items():
        rec: dict = {"path": str(path)}
        out[name] = rec
        try:
            img = io.load_nifti(path)
            arr = np.asanyarray(img.dataobj)
        except Exception as e:  # unreadable label: record it, don't stop the case
            _flag(flags, "label_read", f"label {name}: could not be read ({type(e).__name__}: {e})")
            continue
        rec["shape_match"] = img.shape[:3] == ct.shape[:3]
        rec["affine_match"] = bool(np.allclose(img.affine, ct.affine, atol=tol))
        rec["values"] = sorted(int(v) for v in np.unique(arr))
        if not (rec["shape_match"] and rec["affine_match"]):
            _flag(flags, "label_grid", f"label {name}: not on the CT grid (shape {img.shape[:3]} vs {ct.shape[:3]}, "
                                       f"affine match {rec['affine_match']})")
            continue
        mask = arr > 0
        rec["voxels"] = int(mask.sum())
        if not rec["voxels"]:
            _flag(flags, "label_empty", f"label {name}: EMPTY")
            continue
        if not set(rec["values"]) <= {0, 1}:
            _flag(flags, "label_values", f"label {name}: non-binary values {rec['values']}")
        rec["mean_hu_inside"] = round(float(ct_arr[mask].mean()), 1)
        if rec["mean_hu_inside"] < qcfg["label_min_mean_hu"]:
            _flag(flags, "label_alignment", f"label {name}: mean CT value inside it is {rec['mean_hu_inside']:.0f} HU "
                                            f"(< {qcfg['label_min_mean_hu']}): label may be shifted/flipped vs the CT")
    return out


def run_qc_input(cfg: dict, case: Case, nifti_case: Case, ct: nib.Nifti1Image, case_dir: Path) -> dict:
    """QC 1 on the prepared CT and labels. Saves qc_input.json and returns the result."""
    flags: list[dict] = []
    ct_arr = np.asanyarray(ct.dataobj)
    result = {
        "before_segmentation": {
            "spacing": check_spacing(cfg, case, ct, flags),
            "orientation": check_orientation(cfg, case, ct, flags),
            "hu": check_hu(cfg, ct_arr, flags),
            "labels": check_labels(cfg, nifti_case, ct, ct_arr, flags),
        },
        "flags": flags,
    }
    save_qc_input(result, case_dir)
    _log_flags(flags)
    return result


# ----------------------------------------------------------------------------
# QC 1 checks that need masks (run after TotalSegmentator)
# ----------------------------------------------------------------------------
def _load_mask(case_dir: Path, name: str) -> np.ndarray | None:
    path = case_dir / "masks" / f"{name}.nii.gz"
    if not path.exists():
        return None
    arr = np.asanyarray(nib.load(str(path)).dataobj) > 0
    return arr if arr.any() else None


def _centroid_world(mask: np.ndarray, affine: np.ndarray) -> np.ndarray:
    """Centre of a mask in world coordinates (RAS, mm: +x = patient's Right, +y = Anterior, +z = Superior)."""
    ijk = np.array([idx.mean() for idx in np.nonzero(mask)])
    return affine[:3, :3] @ ijk + affine[:3, 3]


def check_coverage(cfg: dict, ct: nib.Nifti1Image, lung: np.ndarray | None, flags: list[dict]) -> dict:
    """Is the whole lung inside the scan, from apex (top) to base (bottom)?

    If the lung mask reaches the first or last slice along the head-foot axis, the scan
    (or the prepared volume) has probably cut part of the lung off.
    """
    if lung is None:
        return {"checked": False, "reason": "lung_whole mask missing or empty"}
    codes = nib.aff2axcodes(ct.affine)
    axis = next(i for i, c in enumerate(codes) if c in ("S", "I"))
    present = np.nonzero(lung.any(axis=tuple(a for a in range(3) if a != axis)))[0]
    n = lung.shape[axis]
    spacing = float(ct.header.get_zooms()[axis])
    margin_lo, margin_hi = int(present[0]), int(n - 1 - present[-1])
    rec = {
        "checked": True, "head_foot_axis": axis, "n_slices": n,
        "lung_first_slice": int(present[0]), "lung_last_slice": int(present[-1]),
        "margin_slices": [margin_lo, margin_hi],
        "lung_extent_mm": round((present[-1] - present[0] + 1) * spacing, 1),
    }
    min_margin = cfg["qc_input"]["coverage_min_margin_slices"]
    if min(margin_lo, margin_hi) < min_margin:
        _flag(flags, "coverage", f"lung reaches the edge of the scan along the head-foot axis "
                                 f"(margins {margin_lo}/{margin_hi} slices): lung may be cut off")
    return rec


def check_anatomical_orientation(ct: nib.Nifti1Image, lung: np.ndarray | None, heart: np.ndarray | None,
                                 trachea: np.ndarray | None, flags: list[dict]) -> dict:
    """Do the world coordinates put organs where anatomy says they are?

    Heart centre should lie to the patient's LEFT of the lung centre (smaller RAS x),
    trachea centre ABOVE it (larger RAS z). A left-right or head-foot flip in the affine
    reverses these. (Exception: situs inversus, a rare mirror-image anatomy.)
    """
    if lung is None:
        return {"checked": False, "reason": "lung_whole mask missing or empty"}
    c_lung = _centroid_world(lung, ct.affine)
    rec: dict = {"checked": True, "lung_centre_ras_mm": [round(float(v), 1) for v in c_lung]}
    if heart is not None:
        c = _centroid_world(heart, ct.affine)
        rec["heart_left_of_lung_centre_mm"] = round(float(c_lung[0] - c[0]), 1)
        if rec["heart_left_of_lung_centre_mm"] <= 0:
            _flag(flags, "orientation_anatomy", "heart is not on the patient's left: possible left-right flip")
    if trachea is not None:
        c = _centroid_world(trachea, ct.affine)
        rec["trachea_above_lung_centre_mm"] = round(float(c[2] - c_lung[2]), 1)
        if rec["trachea_above_lung_centre_mm"] <= 0:
            _flag(flags, "orientation_anatomy", "trachea is not above the lungs: possible head-foot flip")
    return rec


def run_mask_checks(cfg: dict, ct: nib.Nifti1Image, case_dir: Path, qc1: dict) -> dict:
    """Add the "QC 1 checks that need masks" to the QC 1 result and re-save qc_input.json."""
    lung = _load_mask(case_dir, "lung_whole")
    n_before = len(qc1["flags"])
    qc1["needs_masks"] = {
        "note": "QC 1 checks that need masks: run after TotalSegmentator, but a flag here points to preparation",
        "coverage": check_coverage(cfg, ct, lung, qc1["flags"]),
        "anatomical_orientation": check_anatomical_orientation(
            ct, lung, _load_mask(case_dir, "heart"), _load_mask(case_dir, "trachea"), qc1["flags"]),
    }
    save_qc_input(qc1, case_dir)
    _log_flags(qc1["flags"][n_before:])
    return qc1


def save_qc_input(qc1: dict, case_dir: Path) -> None:
    """Write qc_input.json (passed = no QC 1 flags so far)."""
    qc1["passed"] = not qc1["flags"]
    (case_dir / "qc_input.json").write_text(json.dumps(qc1, indent=2))


def _log_flags(flags: list[dict]) -> None:
    for f in flags:
        log.warning("  QC 1 flag (points to preparation): %s", f["message"])
