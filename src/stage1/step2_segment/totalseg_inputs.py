"""Shared by the Frangi and Simple_AV_seg methods - find and check a case's TotalSegmentator results.

In this file "Stage 1 done" / "Stage 1 masks" (names, messages, stage1_done.json) mean the
TotalSegmentator part of Stage 1, i.e. scripts/run_stage1.py. The wording is older than the
current stage definition and is kept because result files and logs use it.

What: checks that run_stage1.py finished for a case (stage1_done.json) and that the masks the
      method needs exist; finds the case's NIfTI CT even when ct_metadata.json was written on
      another machine (e.g. UM DICC paths read on the laptop).
Why:  Frangi and Simple_AV_seg must run only on cases whose TotalSegmentator masks are
      complete, and on exactly the same CT grid. ct_metadata.json stores ABSOLUTE paths, which
      break when results are copied between DICC and the laptop. The CT is found in this order:
        1. the stored path, if it exists on this machine;
        2. the stored path with a known root swapped for the local one (config "path_map");
        3. rebuilt from the raw data with prepare.prepare_case (for HiPaS this writes the NIfTI
           copy into converted_root), then checked: shape and affine must match ct_metadata.json.
      The TotalSegmentator results themselves are not changed.
In:   results/<dataset>/<case>/ct_metadata.json, stage1_done.json, masks/*.nii.gz; config.
Out:  a Stage1Inputs record (CT image, its path, how it was found, Stage 1 info). Writes nothing,
      except the NIfTI copy that prepare.prepare_case makes in converted_root in case 3.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import nibabel as nib
import numpy as np

from src.common import io
from src.stage1.step1_prepare import prepare

log = logging.getLogger(__name__)

AFFINE_TOLERANCE = 1e-4  # ct_metadata.json stores the affine rounded to 6 decimals


@dataclass
class Stage1Inputs:
    case_dir: Path
    meta: dict              # ct_metadata.json
    stage1_done: dict       # stage1_done.json
    ct: nib.Nifti1Image
    ct_path: Path
    ct_found_by: str        # "stored path" | "path_map" | "rebuilt with prepare_case"


class Stage1NotReady(RuntimeError):
    """Stage 1 is not finished for this case, or a mask the method needs is missing."""


def _remap(stored: str, path_map: dict, project_root: Path) -> Path | None:
    """Swap a stored root prefix for the local one (first matching entry of path_map).

    Prefixes are compared as plain path parts, so a path written on Linux (DICC, '/') is matched
    on Windows ('\\') too. A relative local prefix is taken from the project root, like config paths.
    """
    pure = PureWindowsPath(stored) if "\\" in stored or ":" in stored[:3] else PurePosixPath(stored)
    parts = pure.parts
    for old, new in (path_map or {}).items():
        old_parts = (PureWindowsPath(old) if "\\" in old or ":" in old[:3] else PurePosixPath(old)).parts
        if parts[:len(old_parts)] == old_parts:
            local = Path(new)
            if not local.is_absolute():
                local = project_root / local
            return local.joinpath(*parts[len(old_parts):])
    return None


def _same_grid(ct: nib.Nifti1Image, meta: dict) -> bool:
    return (list(ct.shape[:3]) == list(meta["shape"])[:3]
            and np.allclose(ct.affine, np.array(meta["affine"]), atol=AFFINE_TOLERANCE))


def resolve_ct(cfg: dict, case: prepare.Case, meta: dict) -> tuple[Path, str]:
    """Find the CT that Stage 1 used for this case (see the module header for the order)."""
    stored = meta["ct_nifti"]
    if Path(stored).exists():
        return Path(stored), "stored path"
    mapped = _remap(stored, cfg.get("path_map") or {}, cfg["paths"]["project_root"])
    if mapped is not None and mapped.exists():
        return mapped, "path_map"
    log.info("  stored CT path not found on this machine (%s)%s; rebuilding with prepare.prepare_case",
             stored, f" nor after path_map ({mapped})" if mapped else "")
    return prepare.prepare_case(cfg, case).image, "rebuilt with prepare_case"


def load_stage1_inputs(cfg: dict, case: prepare.Case, case_dir: Path, required_masks: list[str]) -> Stage1Inputs:
    """Check Stage 1 is done and complete for the case, then load its CT on the Stage 1 grid.

    Raises Stage1NotReady (the case is then logged as failed and retried next run) when
    stage1_done.json, ct_metadata.json or a required mask is missing. Raises ValueError when the
    CT found does not have the shape/affine recorded by Stage 1: masks would not line up.
    """
    done_path, meta_path = case_dir / "stage1_done.json", case_dir / "ct_metadata.json"
    if not done_path.exists():
        raise Stage1NotReady(f"Stage 1 not done for {case.dataset}/{case.case_id} ({done_path} missing): "
                             f"run scripts/run_stage1.py first")
    if not meta_path.exists():
        raise Stage1NotReady(f"{meta_path} missing")
    missing = [m for m in required_masks if not mask_path(case_dir, m).exists()]
    if missing:
        raise Stage1NotReady(f"Stage 1 masks missing in {case_dir}: {missing}")

    meta = json.loads(meta_path.read_text())
    ct_path, found_by = resolve_ct(cfg, case, meta)
    ct = io.load_nifti(ct_path)
    if not _same_grid(ct, meta):
        raise ValueError(f"CT {ct_path} (found by {found_by}) has shape {list(ct.shape)} / affine "
                         f"{ct.affine.round(4).tolist()}, but Stage 1 recorded shape {meta['shape']} / affine "
                         f"{meta['affine']}: it is not the CT Stage 1 used")
    log.info("  CT: %s (found by %s; shape and affine match ct_metadata.json)", ct_path, found_by)
    return Stage1Inputs(case_dir, meta, json.loads(done_path.read_text()), ct, ct_path, found_by)


def mask_path(case_dir: Path, name: str) -> Path:
    """masks/<name>.nii.gz, or <folder>/<file>.nii.gz when name has a folder (e.g. "candidate_av/...")."""
    return case_dir / (f"{name}.nii.gz" if "/" in name else f"masks/{name}.nii.gz")


def load_mask(case_dir: Path, name: str, ct: nib.Nifti1Image) -> np.ndarray:
    """Load masks/<name>.nii.gz (or <folder>/<file>.nii.gz, see mask_path) as a boolean array,
    checking it is on the CT grid."""
    img = nib.load(str(mask_path(case_dir, name)))
    if img.shape[:3] != ct.shape[:3] or not np.allclose(img.affine, ct.affine, atol=1e-5):
        raise ValueError(f"masks/{name}.nii.gz is not on the CT grid")
    return np.asanyarray(img.dataobj) > 0
