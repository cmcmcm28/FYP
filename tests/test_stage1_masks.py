"""Tests for the TotalSegmentator mask rules (src/stage1/step2_segment/masks.py) and QC 2 vessel checks
(src/stage1/step3_qc/qc2_masks.py), on a tiny synthetic case (20^3 voxels of 1 mm, written as fake TotalSegmentator output). No CT, no model, ~5 s.

Run from the project root:   python tests/test_stage1_masks.py      (or: python -m pytest tests/)

1. airway = trachea + lung_airways (the lumen); the airway wall is NOT part of it.
2. vessels_combined = lung_arteries + lung_veins.
3. candidate_av/ holds the lung_vessels model's 4 classes unchanged.
4. QC 2: vessels outside the lung raise no flag, but the fraction inside is reported; the volume inside
   the plain lung mask is reported; the "% of lung volume" check uses that inside-lung volume.
5. The summary table gets vessels_combined_in_lung_ml as its last column.
6. lung_vessels_LEGACY is gone from the configs and from QC 2's task bookkeeping.
7. StepTimer: one finish time and duration per step, in order, ready for stage1_done.json.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import summary  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.stage1.step2_segment import masks  # noqa: E402
from src.stage1.step3_qc import qc2_masks  # noqa: E402

N = 20
VOXEL_ML = 0.001  # 1 mm^3


def box(x, y, z) -> np.ndarray:
    a = np.zeros((N, N, N), bool)
    a[x[0]:x[1], y[0]:y[1], z[0]:z[1]] = True
    return a


def synthetic() -> dict[str, np.ndarray]:
    """Lungs in y 5..15, z 2..15; airway lumen with a wall around it; arteries partly outside the lung."""
    c = {
        "lung_upper_lobe_left": box((2, 9), (5, 15), (8, 15)), "lung_lower_lobe_left": box((2, 9), (5, 15), (2, 8)),
        "lung_upper_lobe_right": box((11, 18), (5, 15), (10, 15)),
        "lung_middle_lobe_right": box((11, 18), (5, 15), (7, 10)),
        "lung_lower_lobe_right": box((11, 18), (5, 15), (2, 7)),
        "trachea": box((9, 11), (2, 5), (14, 19)), "heart": box((9, 11), (16, 19), (3, 6)),
        "pulmonary_vein": box((0, 1), (0, 1), (0, 1)), "aorta": box((0, 1), (0, 1), (1, 2)),
        "superior_vena_cava": box((0, 1), (0, 1), (2, 3)),
        "lung_airways": box((4, 6), (6, 8), (10, 14)),
        "lung_arteries": box((3, 8), (10, 11), (5, 6)) | box((9, 11), (16, 19), (8, 9)),  # 2nd part outside lung
        "lung_veins": box((12, 17), (12, 13), (5, 6)),
    }
    c["lung_airways_wall"] = box((3, 7), (5, 9), (10, 14)) & ~c["lung_airways"]
    return c


def write_case(tmp: Path) -> tuple[nib.Nifti1Image, dict[str, Path], dict[str, np.ndarray]]:
    ct = nib.Nifti1Image(np.zeros((N, N, N), np.int16), np.eye(4))
    c = synthetic()
    raw = {"total": tmp / "totalseg_raw" / "total", "lung_vessels": tmp / "totalseg_raw" / "lung_vessels"}
    for folder in raw.values():
        folder.mkdir(parents=True)
    for name, arr in c.items():
        folder = raw["lung_vessels"] if name.startswith(("lung_airways", "lung_arteries", "lung_veins")) else raw["total"]
        nib.save(nib.Nifti1Image(arr.astype(np.uint8), np.eye(4)), str(folder / f"{name}.nii.gz"))
    return ct, raw, c


def read(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).dataobj) > 0


QC2_CFG = {"lung_volume_ml": [0, 1e9], "right_left_ratio": [0, 100], "min_component_ml": 0.001,
           "airway_volume_ml": [0, 1e9], "vessel_percent_of_lung": [0.3, 0.7]}
EXPECTED = {"total": [*masks.LOBES_LEFT, *masks.LOBES_RIGHT, *masks.CENTRAL],
            "lung_vessels": masks.NEW_MODEL_CLASSES}


def run_case(tmp: Path):
    ct, raw, c = write_case(tmp)
    written = masks.build_stage1_masks(ct, raw, tmp)
    qc2 = qc2_masks.run_qc2(tmp, ct, QC2_CFG, EXPECTED)
    return ct, c, written, qc2


def test_airway_is_trachea_plus_lumen_without_wall():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, c, written, _ = run_case(tmp)
        airway = read(tmp / "masks" / "airway.nii.gz")
        assert np.array_equal(airway, c["trachea"] | c["lung_airways"])
        assert not (airway & c["lung_airways_wall"]).any(), "the airway wall must not be in the airway mask"
        assert "LEGACY" not in written["airway"]["source"]


def test_vessels_combined_is_arteries_plus_veins():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, c, written, _ = run_case(tmp)
        assert np.array_equal(read(tmp / "masks" / "vessels_combined.nii.gz"), c["lung_arteries"] | c["lung_veins"])
        assert written["vessels_combined"]["source"] == "lung_vessels:lung_arteries | lung_veins"


def test_candidate_av_unchanged():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, c, _, _ = run_case(tmp)
        for n in masks.NEW_MODEL_CLASSES:
            assert np.array_equal(read(tmp / "candidate_av" / f"totalseg_{n}.nii.gz"), c[n]), n


def test_qc2_inside_lung_volume_and_no_outside_flag():
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, c, _, qc2 = run_case(tmp)
        lung = np.logical_or.reduce([c[n] for n in masks.LOBES_LEFT + masks.LOBES_RIGHT])
        vessels = c["lung_arteries"] | c["lung_veins"]
        row = next(r for r in qc2["masks"] if r["mask"] == "vessels_combined")
        in_lung = round((vessels & lung).sum() * VOXEL_ML, 2)
        assert row["volume_in_lung_ml"] == in_lung, (row["volume_in_lung_ml"], in_lung)
        assert qc2["vessel_volume_in_lung_ml"]["vessels_combined"] == in_lung
        assert row["percent_of_lung_volume"] == round(100 * in_lung / (lung.sum() * VOXEL_ML), 2)
        # some vessel voxels are outside the lung: the fraction is reported, but there is no flag about it
        assert row["fraction_inside_lung"] < 1.0
        assert not any("inside the lung mask" in f or "outside the lung" in f for f in qc2["flags"]), qc2["flags"]


def test_percent_check_uses_inside_lung_volume():
    # The range 0.3-0.7 % holds for the inside-lung volume (10 voxels of 1820 = 0.55 %) but not for the
    # whole mask (16 voxels = 0.88 %, it includes the part outside the lung): no "% of lung" flag means
    # the inside volume was used.
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        _, c, _, qc2 = run_case(tmp)
        lung_ml = np.logical_or.reduce([c[n] for n in masks.LOBES_LEFT + masks.LOBES_RIGHT]).sum() * VOXEL_ML
        whole_pct = 100 * (c["lung_arteries"] | c["lung_veins"]).sum() * VOXEL_ML / lung_ml
        assert whole_pct > QC2_CFG["vessel_percent_of_lung"][1], whole_pct  # test set-up check
        assert not any("of lung volume" in f for f in qc2["flags"]), qc2["flags"]


def test_summary_last_column_is_in_lung_volume():
    assert summary.SUMMARY_COLUMNS[-1] == "vessels_combined_in_lung_ml"


def test_legacy_gone_from_configs_and_qc2():
    for name in ("default.yaml", "colab.yaml"):
        cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / name)
        assert cfg["totalseg"]["vessel_tasks"] == ["lung_vessels"], name
        assert "min_vessel_inside_lung" not in cfg["qc2"], name
    for m in ("vessels_combined", "airway", "totalseg_lung_arteries", "lung_whole"):
        assert "lung_vessels_LEGACY" not in qc2_masks.source_tasks(m), m


def test_step_timer_records_each_step():
    import time as _time
    t = summary.StepTimer()
    t.done("1 prepare")
    _time.sleep(0.15)
    t.done("2 QC 1")
    rec = t.record()
    assert list(rec["step_finished"]) == ["1 prepare", "2 QC 1"]
    assert rec["step_seconds"]["2 QC 1"] >= 0.1, rec
    assert len(rec["step_finished"]["2 QC 1"]) == len("2026-12-25 17:00:00")


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}")
            except AssertionError as e:
                failed += 1
                print(f"FAIL {name}: {e}")
    sys.exit(1 if failed else 0)
