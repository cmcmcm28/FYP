"""CPU tests for our additions in src/stage1/step2_segment/av_separation.py (orientation, padding,
restoring the CT shape).

The networks themselves need a GPU; their equivalence with the author's code is checked by
tests/avseg_equivalence.py on UM DICC. These tests need only numpy/nibabel.
Run: python tests/test_av_separation.py   (or pytest tests/)
"""
from __future__ import annotations

import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common.config import PROJECT_ROOT, load_config
from src.stage1.step1_prepare import prepare
from src.stage1.step2_segment import av_separation as av


def test_hipas_order_is_unchanged():
    """HiPaS arrays are already in the networks' axis order: nothing may be flipped or swapped."""
    arr = np.random.default_rng(0).integers(-1000, 1000, (8, 6, 4)).astype(np.int16)
    aff = prepare.hipas_affine((0.7, 0.7, 1.0))
    assert "".join(nib.aff2axcodes(aff)) == "PLS"
    out, back = av.to_author_order(arr, aff)
    assert np.array_equal(out, arr) and out.dtype == arr.dtype
    assert np.array_equal(av.from_author_order(out, back), arr)


def test_lps_case_is_reordered_and_restored():
    """An LPS array (PARSE/AirRC style) becomes P, L, S (axes 0 and 1 swapped) and comes back unchanged."""
    arr = np.arange(5 * 7 * 3).reshape(5, 7, 3)
    aff = np.diag([-0.8, -0.8, 1.0, 1.0])            # axis 0 -> L, axis 1 -> P, axis 2 -> S
    assert "".join(nib.aff2axcodes(aff)) == "LPS"
    out, back = av.to_author_order(arr, aff)
    assert out.shape == (7, 5, 3)
    assert np.array_equal(out, arr.transpose(1, 0, 2))
    assert np.array_equal(av.from_author_order(out, back), arr)


def test_flipped_axis_is_restored():
    """An axis pointing the other way (A instead of P) is flipped and flipped back."""
    arr = np.arange(4 * 6 * 2).reshape(4, 6, 2)
    aff = np.diag([0.7, -0.7, 1.0, 1.0])[[1, 0, 2, 3]]   # axis 0 -> A, axis 1 -> L, axis 2 -> S
    assert "".join(nib.aff2axcodes(aff)) == "ALS"
    out, back = av.to_author_order(arr, aff)
    assert np.array_equal(out, arr[::-1])
    assert np.array_equal(av.from_author_order(out, back), arr)


def test_padding_and_dropped_slice_are_undone():
    """Odd sizes: axes 0/1 padded with one air slice, the author drops the last of an odd number of
    slices; afterwards the logits have the input shape, with 0 in the restored slice."""
    x = np.ones((511, 6, 335))
    padded, pads = av.pad_even_xy(x)
    assert padded.shape == (512, 6, 335) and pads == [1, 0]
    assert padded[-1].max() == 0                      # the added slice is air (normalised 0)
    logits = np.full((2, 512, 6, 334), 3.0)           # what the author's steps return (last slice dropped)
    restored = av.back_to_input_shape(logits, padded.shape, pads)
    assert restored.shape == (2, 511, 6, 335)
    assert (restored[:, :, :, -1] == 0).all() and (restored[:, :, :, :-1] == 3.0).all()


def test_even_shape_is_untouched():
    x = np.ones((512, 512, 334))
    padded, pads = av.pad_even_xy(x)
    assert padded is x and pads == [0, 0]
    logits = np.zeros((2, 512, 512, 334))
    assert av.back_to_input_shape(logits, padded.shape, pads).shape == (2, 512, 512, 334)


def test_mask_threshold_is_strictly_greater():
    """The author uses pred > 0.5: a logit of exactly 0.5 is not a vessel."""
    a, v = av.masks_from_logits(np.array([0.49, 0.5, 0.51]), np.array([1.0, -1.0, 0.5]), 0.5)
    assert a.tolist() == [False, False, True] and v.tolist() == [True, False, False]


def test_repeatable_gpu_runs_are_the_default():
    """On in both configs and when an older config lacks the option; the config or the caller can switch it off."""
    for name in ("default.yaml", "colab.yaml"):
        acfg = load_config(PROJECT_ROOT / "configs" / name)["simple_av_seg"]
        assert acfg["cudnn_deterministic"] is True
        assert av.settings_from_config(acfg, PROJECT_ROOT).as_record()["cudnn_deterministic"] is True
        assert av.settings_from_config(acfg, PROJECT_ROOT, cudnn_deterministic=False).cudnn_deterministic is False
        assert av.settings_from_config({**acfg, "cudnn_deterministic": False}, PROJECT_ROOT).cudnn_deterministic is False
        del acfg["cudnn_deterministic"]
        assert av.settings_from_config(acfg, PROJECT_ROOT).cudnn_deterministic is True


def test_set_cudnn_changes_and_records_the_torch_settings():
    import torch
    cudnn = torch.backends.cudnn
    before = cudnn.deterministic, cudnn.benchmark
    try:
        cudnn.deterministic, cudnn.benchmark = False, True
        av.set_cudnn(False)                               # off: nothing is touched
        assert av.cudnn_record() == {"deterministic": False, "benchmark": True}
        av.set_cudnn(True)
        assert av.cudnn_record() == {"deterministic": True, "benchmark": False}
    finally:
        cudnn.deterministic, cudnn.benchmark = before


def test_no_gpu_gives_a_clear_stop():
    import torch
    if torch.cuda.is_available():
        return  # only meaningful on a machine without a GPU
    try:
        av.require_gpu()
    except av.GPUNotAvailable as e:
        assert "CUDA GPU" in str(e)
    else:
        raise AssertionError("require_gpu did not stop")


if __name__ == "__main__":
    failed = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # report every test, then exit non-zero
                failed += 1
                print("FAIL", name, repr(e))
    sys.exit(1 if failed else 0)
