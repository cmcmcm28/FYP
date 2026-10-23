"""Volume I/O and dataset discovery.

nibabel is used for all NIfTI reading/writing so that the affine (voxel -> world
mapping) is handled the same way everywhere. Keeping the CT's affine on every mask
is what makes masks line up with the CT in 3D Slicer.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np


@dataclass
class Case:
    """One CT case and its optional ground-truth label files."""
    dataset: str
    case_id: str
    image: Path
    labels: dict[str, Path] = field(default_factory=dict)  # e.g. {"artery": path}
    fmt: str = "nifti"  # "nifti" or "npz"


# ----------------------------------------------------------------------------
# Discovery: one function per dataset, because each has its own folder layout.
# ----------------------------------------------------------------------------
def find_parse2022(root: Path) -> list[Case]:
    """PARSE2022 layout: <case>/image/<case>.nii.gz and <case>/label/<case>.nii.gz."""
    cases = []
    for case_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        img = case_dir / "image" / f"{case_dir.name}.nii.gz"
        lab = case_dir / "label" / f"{case_dir.name}.nii.gz"
        if img.exists():
            labels = {"artery": lab} if lab.exists() else {}
            cases.append(Case("parse2022", case_dir.name, img, labels, "nifti"))
    return cases


def find_hipas(root: Path, ct_dir: str = "Ct Scans", artery_dir: str = "Annotations/Artery",
               vein_dir: str = "Annotations/Vein") -> list[Case]:
    """HiPaS layout: <ct_dir>/<id>.npz, <artery_dir>/<id>.npz, <vein_dir>/<id>.npz.

    Sub-folder names are parameters because the local copy and the Zenodo/Drive copy
    name them differently ("Ct Scans" vs "ct_scan").
    """
    cases = []
    for img in sorted((root / ct_dir).glob("*.npz")):
        labels = {}
        for name, sub in (("artery", artery_dir), ("vein", vein_dir)):
            lab = root / sub / img.name
            if lab.exists():
                labels[name] = lab
        cases.append(Case("hipas", img.stem, img, labels, "npz"))
    return cases


DISCOVERERS = {"parse2022": find_parse2022, "hipas": find_hipas}


def find_cases(dataset: str, dcfg: dict, raw_root: Path) -> list[Case]:
    """Discover cases for one dataset using its config block."""
    root = raw_root / dcfg["folder"]
    if dataset == "hipas":
        return find_hipas(root, **dcfg.get("layout", {}))
    return DISCOVERERS[dataset](root)


# ----------------------------------------------------------------------------
# HiPaS .npz -> NIfTI conversion
# ----------------------------------------------------------------------------
def load_spacing_table(csv_path: Path) -> dict[str, tuple[float, float, float]]:
    """Read the per-case spacing table (from HiPaS metadata.xlsx) into {case_id: (sx, sy, sz)}."""
    table = {}
    for line in Path(csv_path).read_text().splitlines():
        if not line or line.startswith("#") or line.startswith("case_id"):
            continue
        case_id, sx, sy, sz = line.split(",")
        table[case_id.strip()] = (float(sx), float(sy), float(sz))
    return table


def hipas_affine(spacing: tuple[float, float, float]) -> np.ndarray:
    """Voxel -> world (RAS, mm) affine for a HiPaS array.

    Established during data inspection: HiPaS 001/002 are voxel-identical to PARSE
    PA000005/PA000016 with the first two array axes swapped. PARSE is LPS, so HiPaS
    array axes point to Posterior, Left, Superior ("PLS"). In RAS world coordinates
    "towards P" is -y and "towards L" is -x. The origin is unknown, so it is set to 0;
    this only shifts the volume in Slicer and does not affect any measurement.
    """
    s0, s1, s2 = spacing
    return np.array([
        [0.0, -s1, 0.0, 0.0],   # world x (R) comes from array axis 1 (points to L)
        [-s0, 0.0, 0.0, 0.0],   # world y (A) comes from array axis 0 (points to P)
        [0.0, 0.0, s2, 0.0],    # world z (S) comes from array axis 2 (points to S)
        [0.0, 0.0, 0.0, 1.0],
    ])


def convert_hipas_case(case: Case, spacing: tuple[float, float, float], out_dir: Path) -> Case:
    """Write NIfTI copies of a HiPaS CT and its labels into out_dir (never into the raw folder).

    The voxel array is stored unchanged; orientation is encoded only in the affine,
    so ground-truth labels stay voxel-aligned with the CT. Returns a Case pointing
    at the NIfTI copies. Existing copies are reused.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    aff = hipas_affine(spacing)
    ct_out = out_dir / "ct.nii.gz"
    if not ct_out.exists():
        img = nib.Nifti1Image(load_npz_array(case.image).astype(np.int16), aff)
        img.header.set_xyzt_units("mm", "sec")
        img.set_qform(aff, code=1)  # code 1 = scanner coordinates, so Slicer uses this geometry
        img.set_sform(aff, code=1)
        nib.save(img, str(ct_out))
    ref = load_nifti(ct_out)
    labels = {}
    for name, lpath in case.labels.items():
        lab_out = out_dir / f"gt_{name}.nii.gz"
        if not lab_out.exists():
            save_mask_like(load_npz_array(lpath) > 0, ref, lab_out)
        labels[name] = lab_out
    return Case(case.dataset, case.case_id, ct_out, labels, "nifti")


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def load_nifti(path: Path) -> nib.Nifti1Image:
    """Load a NIfTI image (data stays lazy until get_fdata/dataobj is accessed)."""
    return nib.load(str(path))


def load_npz_array(path: Path) -> np.ndarray:
    """Load the single array stored in a HiPaS .npz file.

    HiPaS files hold exactly one array (key 'data') with no spacing/orientation,
    so this returns voxels only; geometry must come from elsewhere.
    """
    with np.load(path) as z:
        keys = list(z.keys())
        if len(keys) != 1:
            raise ValueError(f"{path}: expected one array, found keys {keys}")
        return z[keys[0]]


def npz_keys(path: Path) -> list[str]:
    """List array names inside an .npz without loading the data."""
    with zipfile.ZipFile(path) as z:
        return [n.removesuffix(".npy") for n in z.namelist()]


def image_metadata(img: nib.Nifti1Image) -> dict:
    """Geometry needed to reproduce the image space: shape, spacing, origin, orientation."""
    aff = img.affine
    return {
        "shape": list(img.shape),
        "spacing_mm": [round(float(s), 4) for s in img.header.get_zooms()[:3]],
        "origin_mm": [round(float(v), 3) for v in aff[:3, 3]],
        # Axis codes e.g. ('L','P','S') = voxel axes increase toward Left, Posterior, Superior.
        "orientation": "".join(nib.aff2axcodes(aff)),
        "dtype": str(img.get_data_dtype()),
        "qform_code": int(img.header["qform_code"]),
        "sform_code": int(img.header["sform_code"]),
    }


# ----------------------------------------------------------------------------
# Writing
# ----------------------------------------------------------------------------
def save_mask_like(mask: np.ndarray, reference: nib.Nifti1Image, path: Path) -> None:
    """Save a binary/label mask using the reference CT's affine AND header.

    Copying the header (not just the affine) keeps qform/sform codes identical,
    which is what 3D Slicer uses to place the volume in world space.
    """
    if mask.shape != reference.shape[:3]:
        raise ValueError(f"mask shape {mask.shape} != reference {reference.shape[:3]}")
    header = reference.header.copy()
    header.set_data_dtype(np.uint8)
    # Reset intensity scaling: a CT may store slope/intercept, which must not apply to masks.
    header.set_slope_inter(1, 0)
    out = nib.Nifti1Image(mask.astype(np.uint8), reference.affine, header)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(out, str(path))
