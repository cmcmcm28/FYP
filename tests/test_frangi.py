"""Tests for frangi.py and the path mapping in totalseg_inputs.py, both in src/stage1/step2_segment/
(synthetic data, no CT needed, ~1 min).

Run from the project root:   python tests/test_frangi.py      (or: python -m pytest tests/)

1. Scale normalisation: bright tubes of radius 1, 2 and 4 voxels give similar vesselness at their
   centre at sigma = radius in mode "normalised"; plain skimage with the same fixed gamma does not
   (wide tubes fade). This is the property the normalised mode exists for.
2. Slabs: filtering in slabs (with the 6-sigma overlap) equals filtering the whole image.
3. Isotropic resampling: a straight line in an anisotropic block comes back at the same voxels,
   and the round trip keeps the shape.
4. path_map: a DICC (Linux) path is mapped to the local folder, also when read on Windows.
5. airway_exclusion modes: none removes nothing, dilate = airway + X mm, model_wall = airway + wall
   mask (no dilation); the dilation is recorded only in dilate mode; unknown modes are refused.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage1.step2_segment import frangi, totalseg_inputs  # noqa: E402

GAMMA = 0.25  # a larger gamma than the config makes the test more sensitive to missing normalisation


def tube(radius: float, length: int = 24) -> np.ndarray:
    """Solid bright tube (value 1 in 0 background) along axis 0, centred in the cross-section."""
    n = int(12 * radius) + 9
    yy, zz = np.mgrid[:n, :n] - n // 2
    return np.broadcast_to(((yy ** 2 + zz ** 2) <= radius ** 2).astype(np.float32), (length, n, n)).copy()


def centre(v: np.ndarray) -> float:
    return float(v[v.shape[0] // 2, v.shape[1] // 2, v.shape[2] // 2])


def test_tubes_similar_vesselness_in_normalised_mode():
    norm, plain = [], []
    for r in (1.0, 2.0, 4.0):
        t = tube(r)
        norm.append(centre(frangi.vesselness_normalised(t, [r], 0.5, 0.5, GAMMA)))
        plain.append(centre(frangi.vesselness_skimage(t, [r], 0.5, 0.5, GAMMA)))
    print(f"  centre vesselness at sigma = radius (1, 2, 4 voxels): normalised {np.round(norm, 3)}, "
          f"plain skimage with the same fixed gamma {np.round(plain, 3)}")
    assert min(norm) > 0.2, norm
    assert max(norm) - min(norm) < 0.1 and max(norm) / min(norm) < 1.25, f"normalised mode not scale-invariant: {norm}"
    assert plain[2] < 0.5 * plain[0], f"expected plain skimage to suppress wide tubes: {plain}"


def test_slabs_equal_whole_image():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(0.2, 0.05, (40, 44, 90)), 0, 1).astype(np.float32)
    img[18:22, 20:24, :] = 0.9          # a vessel crossing every slab boundary
    img[:, 10:12, 30:33] = 0.8          # and one running across the slab axis
    sig = [1.0, 2.0, 3.0]
    whole = frangi.vesselness_normalised(img, sig, 0.5, 0.5, 0.15, slab_slices=None)
    slabs = frangi.vesselness_normalised(img, sig, 0.5, 0.5, 0.15, slab_slices=16)
    diff = float(np.abs(whole - slabs).max())
    print(f"  slabs vs whole image: max |difference| = {diff:.2e} (vesselness max {whole.max():.3f})")
    assert diff < 1e-5, diff


def test_isotropic_round_trip_keeps_positions():
    spacing = np.array([0.7, 0.7, 1.0])
    block = np.zeros((30, 30, 21), np.float32)
    block[10, :, :] = 1.0  # a plane at voxel 10 along axis 0
    iso = frangi.to_isotropic(block, spacing, 0.7)
    assert iso.shape == frangi.iso_shape(block.shape, spacing, 0.7) == (30, 30, 29), iso.shape
    back = frangi.from_isotropic(iso, spacing, 0.7, block.shape)
    assert back.shape == block.shape
    assert np.allclose(back, block, atol=1e-5), float(np.abs(back - block).max())


def test_path_map_dicc_to_laptop():
    root = Path("C:/proj")
    pm = {"/scr/user/x/fyp_data/converted": "data_converted", "/other": "D:/elsewhere"}
    got = totalseg_inputs._remap("/scr/user/x/fyp_data/converted/hipas/107/ct.nii.gz", pm, root)
    assert got == root / "data_converted" / "hipas" / "107" / "ct.nii.gz", got
    assert totalseg_inputs._remap("/scr/user/y/ct.nii.gz", pm, root) is None
    got = totalseg_inputs._remap("C:\\a\\b\\ct.nii.gz", {"C:\\a": "/mnt/a"}, root)
    assert Path(str(got).replace("\\", "/")).as_posix().endswith("mnt/a/b/ct.nii.gz"), got


def test_airway_exclusion_modes():
    airway = np.zeros((15, 15, 15), bool)
    airway[6:9, 6:9, 2:13] = True
    wall = np.zeros_like(airway)
    wall[5:10, 5:10, 2:13] = True
    wall &= ~airway
    sp = np.array([1.0, 1.0, 1.0])
    assert not frangi.exclusion_zone("none", airway, sp).any()
    assert np.array_equal(frangi.exclusion_zone("dilate", airway, sp, 2.0), frangi.airway_exclusion(airway, sp, 2.0))
    assert np.array_equal(frangi.exclusion_zone("model_wall", airway, sp, None, wall), airway | wall)
    for bad in (lambda: frangi.exclusion_zone("model_wall", airway, sp),        # wall mask missing
                lambda: frangi.exclusion_zone("shell", airway, sp, 2.0)):       # unknown mode
        try:
            bad()
            raise AssertionError("should have raised ValueError")
        except ValueError:
            pass
    from src.common.config import load_config
    fcfg = load_config()["frangi"]
    st = frangi.settings_from_config(fcfg, airway_exclusion="model_wall")
    assert st.airway_exclusion == "model_wall" and st.airway_dilation_mm is None
    st = frangi.settings_from_config(fcfg, airway_exclusion="dilate", airway_dilation_mm=1.0)
    assert st.airway_dilation_mm == 1.0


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
