"""Derived masks - combine TotalSegmentator outputs into lung, airway and vessel masks.

What: copies the lobes and central structures, builds left/right/whole lung as unions of
      lobes, airway = trachea + bronchi (lumen), and the combined lung-vessel mask
      (arteries + veins); keeps the lung_vessels model's artery/vein/airway output separately
      as one of the artery/vein candidates compared in Stage 2.
Why:  the later steps (Frangi, QC, Stage 2) need whole-lung, airway and vessel masks, not 20 separate model classes.
      Every mask is re-saved with the CT's own affine and header (io.save_mask_like), so all
      outputs overlay the CT exactly in 3D Slicer, whatever header TotalSegmentator wrote.
In:   the CT image; {task: raw output folder} from totalseg_runner.run_all_tasks.
Out:  results/<dataset>/<case>/masks/*.nii.gz and candidate_av/*.nii.gz.
"""
from __future__ import annotations

import logging
from pathlib import Path

import nibabel as nib
import numpy as np

from src.common import io

log = logging.getLogger(__name__)

LOBES_LEFT = ["lung_upper_lobe_left", "lung_lower_lobe_left"]
LOBES_RIGHT = ["lung_upper_lobe_right", "lung_middle_lobe_right", "lung_lower_lobe_right"]
CENTRAL = ["trachea", "heart", "pulmonary_vein", "aorta", "superior_vena_cava"]

# lung_vessels model outputs -> file names in candidate_av/. Prefixed with "totalseg_"
# because they are one *candidate* artery/vein method to be evaluated later, not ground truth.
# (The older lung_vessels_LEGACY model is no longer used; see docs/stage1_code_guide.md.)
NEW_MODEL_CLASSES = ["lung_arteries", "lung_veins", "lung_airways", "lung_airways_wall"]


def load_class(seg_dir: Path, name: str, ref: nib.Nifti1Image) -> np.ndarray | None:
    """Load one TotalSegmentator class as a boolean array, or None if it wasn't produced."""
    path = seg_dir / f"{name}.nii.gz"
    if not path.exists():
        return None
    arr = np.asanyarray(nib.load(str(path)).dataobj) > 0
    if arr.shape != ref.shape[:3]:
        raise ValueError(f"{path.name}: shape {arr.shape} differs from CT {ref.shape[:3]}")
    return arr


def union(arrays: list[np.ndarray | None]) -> np.ndarray | None:
    present = [a for a in arrays if a is not None]
    return np.logical_or.reduce(present) if present else None


def build_stage1_masks(ct: nib.Nifti1Image, raw_dirs: dict[str, Path], case_dir: Path) -> dict:
    """Create all TotalSegmentator-based masks for one case.

    raw_dirs maps TotalSegmentator task name -> its raw output folder
    (keys: "total" and "lung_vessels").
    Returns {mask_name: {"path": ..., "source": ...}} describing what was written.
    """
    masks_dir, cand_dir = case_dir / "masks", case_dir / "candidate_av"
    written: dict[str, dict] = {}

    def save(name: str, arr: np.ndarray | None, source: str, folder: Path = masks_dir) -> None:
        if arr is None:
            log.warning("  %s: no input available, not written", name)
            return
        path = folder / f"{name}.nii.gz"
        io.save_mask_like(arr, ct, path)
        written[name] = {"path": str(path), "source": source}

    total = raw_dirs["total"]
    lobes = {n: load_class(total, n, ct) for n in LOBES_LEFT + LOBES_RIGHT}

    # Lobes individually: needed later for per-lobe vessel statistics.
    for n, arr in lobes.items():
        save(n, arr, f"total:{n}")

    # Left/right/whole lung = unions of lobes. Built from lobes (not a separate model)
    # so that left + right = whole exactly.
    save("lung_left", union([lobes[n] for n in LOBES_LEFT]), "union of left lobes")
    save("lung_right", union([lobes[n] for n in LOBES_RIGHT]), "union of right lobes")
    save("lung_whole", union(list(lobes.values())), "union of 5 lobes")

    central = {n: load_class(total, n, ct) for n in CENTRAL}
    for n, arr in central.items():
        if arr is not None:
            save(n, arr, f"total:{n}")

    # Airway = trachea (total task) + lung_airways (lung_vessels task). Both include the trachea,
    # but the "total" model marks it more fully; lung_airways follows the bronchi down into the
    # lungs. The union keeps both, counting the overlap once. Only the lumen (the air inside) is
    # used: lung_airways_wall is NOT added, because the Frangi method (frangi.py) treats the airway as the
    # lumen and handles the wall itself (see configs/default.yaml, frangi.airway_exclusion).
    new = raw_dirs.get("lung_vessels")
    lung_airways = load_class(new, "lung_airways", ct) if new else None
    save("airway", union([central["trachea"], lung_airways]), "total:trachea | lung_vessels:lung_airways")

    # Combined lung vessel mask = arteries + veins of the lung_vessels model. It contains arteries
    # AND veins (no separation) and is named "vessels_combined" so it is never mistaken for an artery
    # mask. This model also marks the central vessels (pulmonary trunk, hilum), which lie outside
    # the lung mask; QC 2 reports the volume inside the lung separately.
    if new:
        save("vessels_combined", union([load_class(new, "lung_arteries", ct), load_class(new, "lung_veins", ct)]),
             "lung_vessels:lung_arteries | lung_veins")

    # New model outputs, kept separately for the later artery/vein evaluation stage.
    if new:
        for n in NEW_MODEL_CLASSES:
            save(f"totalseg_{n}", load_class(new, n, ct), f"lung_vessels:{n}", cand_dir)

    return written
