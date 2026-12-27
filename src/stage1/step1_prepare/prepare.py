"""Stage 1, prepare (step 1 of scripts/run_stage1.py) - Find and prepare cases (ingest and harmonise).

What: finds every CT case of a dataset on disk, converts non-NIfTI data (HiPaS .npz)
      into NIfTI with the correct voxel spacing and orientation, and records the CT's
      geometry in ct_metadata.json.
Why:  every later step (TotalSegmentator, masks, QC) expects one NIfTI CT per case, in
      Hounsfield units, whose header says how big a voxel is and which way is
      left/front/up. Datasets arrive in different layouts and formats; this step is the
      only place that knows about those differences.
In:   the raw dataset folders under paths.raw_root (READ-ONLY, never written to),
      configs/hipas_spacing.csv for HiPaS voxel spacing, configs/airrc_cases.csv for AirRC case numbers.
Out:  Case records; NIfTI copies of HiPaS CT/labels in converted_root/hipas/<case>/;
      AirRC artery/vein labels split into converted_root/airrc/<case>/;
      results/<dataset>/<case>/ct_metadata.json.
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from src.common import io
from src.common.config import PROJECT_ROOT


@dataclass
class Case:
    """One CT case and its optional ground-truth label files."""
    dataset: str
    case_id: str
    image: Path
    labels: dict[str, Path] = field(default_factory=dict)  # e.g. {"artery": path}
    fmt: str = "nifti"  # "nifti" or "npz"


# ----------------------------------------------------------------------------
# Finding cases: one function per dataset, because each has its own folder layout.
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


def load_airrc_table(csv_path: Path) -> list[tuple[str, str]]:
    """Read configs/airrc_cases.csv into [(case_id, series_uid)], in case-number order."""
    rows = []
    for line in Path(csv_path).read_text().splitlines():
        if not line or line.startswith("#") or line.startswith("case_id"):
            continue
        case_id, uid = line.split(",")[:2]
        rows.append((case_id.strip(), uid.strip()))
    return rows


def find_airrc(root: Path, cases_csv: Path) -> list[Case]:
    """AirRC layout: <series_uid>/CT scan/<series_uid> (Resampled).nii.gz and <series_uid>/Label/<series_uid>.nii.gz.

    Case ids are the short numbers from cases_csv (001-254), not the long folder names.
    The CT used is the "(Resampled)" copy made by airrc_check.py: the original .mhd CT
    resampled onto the label's 1 mm grid, so the label is used without any resampling.
    Cases whose folder is missing (e.g. only some uploaded to the cluster) are skipped.
    The label holds several structures in one file; prepare_case splits it.
    """
    cases = []
    for case_id, uid in load_airrc_table(cases_csv):
        img = root / uid / "CT scan" / f"{uid} (Resampled).nii.gz"
        lab = root / uid / "Label" / f"{uid}.nii.gz"
        if img.exists():
            cases.append(Case("airrc", case_id, img, {"multilabel": lab} if lab.exists() else {}, "nifti"))
    return cases


DISCOVERERS = {"parse2022": find_parse2022, "hipas": find_hipas, "airrc": find_airrc}


def find_cases(dataset: str, dcfg: dict, raw_root: Path) -> list[Case]:
    """Discover cases for one dataset using its config block."""
    root = raw_root / dcfg["folder"]
    if dataset == "hipas":
        return find_hipas(root, **dcfg.get("layout", {}))
    if dataset == "airrc":
        return find_airrc(root, PROJECT_ROOT / dcfg["cases_csv"])
    return DISCOVERERS[dataset](root)


def select_cases(cfg: dict, dataset: str, case_id: str | None, index: int | None) -> list[Case]:
    """Cases chosen on the command line (--dataset, --case, --case-index). Exits with a message if none match."""
    names = list(cfg["datasets"]) if dataset == "all" else [dataset]
    unknown = [n for n in names if n not in cfg["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; choose from {list(cfg['datasets'])} or 'all'")
    cases = [c for n in names for c in find_cases(n, cfg["datasets"][n], cfg["paths"]["raw_root"])]
    if case_id:
        cases = [c for c in cases if c.case_id == case_id]
        if not cases:
            sys.exit(f"case '{case_id}' not found in {names}")
    if index is not None:
        if not 0 <= index < len(cases):
            sys.exit(f"--case-index {index} out of range (0..{len(cases) - 1})")
        cases = [cases[index]]
    return cases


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
        img = nib.Nifti1Image(io.load_npz_array(case.image).astype(np.int16), aff)
        img.header.set_xyzt_units("mm", "sec")
        img.set_qform(aff, code=1)  # code 1 = scanner coordinates, so Slicer uses this geometry
        img.set_sform(aff, code=1)
        nib.save(img, str(ct_out))
    ref = io.load_nifti(ct_out)
    labels = {}
    for name, lpath in case.labels.items():
        lab_out = out_dir / f"gt_{name}.nii.gz"
        if not lab_out.exists():
            io.save_mask_like(io.load_npz_array(lpath) > 0, ref, lab_out)
        labels[name] = lab_out
    return Case(case.dataset, case.case_id, ct_out, labels, "nifti")


# ----------------------------------------------------------------------------
# AirRC: split the multi-value label into one binary file per structure
# ----------------------------------------------------------------------------
def split_airrc_labels(case: Case, label_values: dict[str, int], out_dir: Path) -> Case:
    """Write gt_<name>.nii.gz (label == value) for each structure into out_dir (never into the raw folder).

    The CT is used where it is; only the labels are new files. Existing copies are reused.
    """
    labels = {}
    if "multilabel" in case.labels:
        out_dir.mkdir(parents=True, exist_ok=True)
        lab_img = None
        for name, value in label_values.items():
            lab_out = out_dir / f"gt_{name}.nii.gz"
            if not lab_out.exists():
                if lab_img is None:
                    lab_img = io.load_nifti(case.labels["multilabel"])
                    lab_arr = np.asarray(lab_img.dataobj)
                io.save_mask_like(lab_arr == value, lab_img, lab_out)
            labels[name] = lab_out
    return Case(case.dataset, case.case_id, case.image, labels, "nifti")


# ----------------------------------------------------------------------------
# Per-case preparation
# ----------------------------------------------------------------------------
def prepare_case(cfg: dict, case: Case) -> Case:
    """Return a NIfTI version of the case. Non-NIfTI data is converted into converted_root."""
    if case.dataset == "airrc":
        out = cfg["paths"]["converted_root"] / "airrc" / case.case_id
        return split_airrc_labels(case, cfg["datasets"]["airrc"]["label_values"], out)
    if case.fmt == "nifti":
        return case
    if case.dataset == "hipas":
        dcfg = cfg["datasets"]["hipas"]
        table = load_spacing_table(cfg["paths"]["project_root"] / dcfg["spacing_csv"])
        if case.case_id not in table:
            raise KeyError(f"no spacing for HiPaS case {case.case_id} in {dcfg['spacing_csv']}")
        out = cfg["paths"]["converted_root"] / "hipas" / case.case_id
        return convert_hipas_case(case, table[case.case_id], out)
    raise ValueError(f"don't know how to convert {case.dataset} ({case.fmt})")


def write_ct_metadata(case: Case, nifti_case: Case, ct: nib.Nifti1Image, case_dir: Path) -> dict:
    """Record where the CT came from and its geometry in ct_metadata.json."""
    meta = {
        "dataset": case.dataset, "case_id": case.case_id,
        "source_file": str(case.image), "ct_nifti": str(nifti_case.image),
        "ground_truth": {k: str(v) for k, v in nifti_case.labels.items()},
        **io.image_metadata(ct),
        "affine": ct.affine.round(6).tolist(),
    }
    (case_dir / "ct_metadata.json").write_text(json.dumps(meta, indent=2))
    return meta
