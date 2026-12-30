"""Stage 1, segmentation method 3 of 3 - artery/vein separation with Simple_AV_seg (GPU).

What: runs the Simple_AV_seg networks ("unofficial implementation" of HiPaS, according to its README;
      https://github.com/Tohsaka194/Simple_AV_seg) on one CT and returns
      the artery and vein logits on the ORIGINAL CT grid. The steps and every constant are the
      author's (prediction.py, commit 5373c8e), in the same order and with the same data types:
        1  HU -> clip((HU + 1000) / 1600, 0, 1)
        2  RED-CNN denoising, slice by slice along array axis 2 (config switch, on by default;
           the author calls it "can help better segmentation"; "off" is a Tier 1 variant)
        3  if the number of slices (axis 2) is odd, the LAST SLICE IS DROPPED            [author]
        4  first pass at half resolution (fp16): lung UNet (softmax > 0.51) and main AV UNet
           (artery = channel 0 > 0.52, vein = channel 1 > 0.52), both upsampled x2
        5  crop to the box of that lung mask, x_min:x_max etc. - the max index itself is
           EXCLUDED, so the last lung row/column/slice on every axis is cut off           [author]
        6  2D GPU Frangi of the crop, sigma 0.5, 1, 1.5 (the author's frangi_gpu.py, unchanged)
        7  prior = artery * 0.25 + vein * 0.75 from step 4
        8  MedNeXt on [CT, prior, Frangi] (sliding window 192 x 192 x 160, fp16) -> 2 channels:
           artery and vein LOGITS (the network's last layer has no activation)
        9  logits pasted back into a zero volume the size of the step-3 volume; mask = logit > 0.5
      The two items marked [author] are kept on purpose (the user's decision: reproduce, do not
      fix) and documented in docs/stage1_methods_guide.md. Our own additions, all outside the
      author's steps, are:
        * orientation: the networks were trained on HiPaS arrays, whose axes point to P, L, S
          (see prepare.hipas_affine). The CT array is reordered/flipped to that order before
          step 1 and back afterwards (nibabel orientation codes). For HiPaS this is the identity,
          so HiPaS results are exactly the author's. For PARSE/AirRC it is OUR ASSUMPTION that the
          networks expect the same anatomical order (not tested against the author).
        * the slice dropped in step 3 is put back as logit 0 (no vessel), so the outputs have
          the CT's shape and affine; voxels outside the step-5 box are 0 too (the author's fill).
        * odd sizes along array axes 0/1 (not in HiPaS: always 512) would crash the author's
          x0.5 -> x2 resampling; one air slice (normalised value 0) is added at the end of that
          axis before step 1 and removed afterwards. Recorded in the done JSON when used.
        * the networks are loaded once per run instead of once per call / per slice (same
          weights, same results).
        * repeatable GPU runs (config cudnn_deterministic, on by default; see set_cudnn).
Why:  arteries and veins separately, for the Tier 1 comparison (Stage 2). Running the author's own steps
      (not a re-trained or re-tuned model) makes the result "Simple_AV_seg as published".
In:   CT (NIfTI, HU) and its affine; the author's repo (models.py, frangi_gpu.py, RED_CNN.ckpt)
      and the Zenodo weights (lung.pth, main_AV.pth, AV_stage_1.pth); a CUDA GPU.
Out:  artery and vein logits (float32) on the CT grid + a record (crop box, steps, timings,
      GPU memory). Saving and QC are done by scripts/run_av_seg.py.

Nothing from the author's repo is copied here: models.py and frangi_gpu.py are imported from
repo_dir at run time and the repo's commit hash is recorded in every result.
No GPU -> GPUNotAvailable with a clear message. There is no CPU path: the author's code is
written for CUDA with half precision (fp16), which is not supported for these layers on CPU
in a usable time.
"""
from __future__ import annotations

import importlib.util
import logging
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

log = logging.getLogger(__name__)

AUTHOR_COMMIT = "5373c8e3c7a72e7b68ab1530a0915c8acb12b13b"   # the commit this wrapper was checked against
AUTHOR_AXCODES = ("P", "L", "S")    # HiPaS array axes (prepare.hipas_affine): the order the networks know
WEIGHT_FILES = ("lung.pth", "main_AV.pth", "AV_stage_1.pth")  # in weights_dir (Zenodo 17073997)
REPO_FILES = ("models.py", "frangi_gpu.py", "RED_CNN.ckpt")    # in repo_dir (git clone)
OUTPUT_FOLDER = "simple_av_seg"     # results/<dataset>/<case>/av/simple_av_seg/
OUTPUT_FOLDER_NO_RED = "simple_av_seg_no_redcnn"   # the RED-CNN-off variant never overwrites the default

# The author's constants (prediction.py). Listed here so the report can cite them; do not tune.
HU_OFFSET, HU_SCALE = 1000.0, 1600.0       # step 1: clip((HU + 1000) / 1600, 0, 1)
LUNG_THRESHOLD, AV_THRESHOLD = 0.51, 0.52  # step 4 softmax cut-offs
FRANGI_SIGMAS = [0.5, 1, 1.5]              # step 6 (in voxels, 2D)
PRIOR_ARTERY, PRIOR_VEIN = 0.25, 0.75      # step 7
AUTHOR_MASK_THRESHOLD = 0.5                # step 9, on the logits
MEDNEXT_KWARGS = dict(in_channels=3, n_classes=2, n_channels=24, kernel_size=3,
                      exp_r=[3, 4, 8, 8, 8, 8, 8, 4, 3], do_res=True,
                      block_counts=[3, 4, 8, 8, 8, 8, 8, 4, 3], deep_supervision=True)


class GPUNotAvailable(RuntimeError):
    """No CUDA GPU: Simple_AV_seg cannot run (no CPU path)."""


@dataclass
class AVSegSettings:
    repo_dir: str
    weights_dir: str
    red_cnn: bool
    mask_threshold: float
    expected_commit: str
    cudnn_deterministic: bool = True

    def as_record(self) -> dict:
        return asdict(self)

    @property
    def output_folder(self) -> str:
        return OUTPUT_FOLDER if self.red_cnn else OUTPUT_FOLDER_NO_RED


def settings_from_config(acfg: dict, project_root: Path, repo_dir: str | None = None,
                         weights_dir: str | None = None, red_cnn: bool | None = None,
                         mask_threshold: float | None = None,
                         cudnn_deterministic: bool | None = None) -> AVSegSettings:
    """Settings from the "simple_av_seg" config block; CLI values override. Relative paths are
    taken from the project root, like the other config paths."""
    def absolute(p: str) -> str:
        path = Path(p)
        return str(path if path.is_absolute() else project_root / path)
    return AVSegSettings(
        repo_dir=absolute(repo_dir or acfg["repo_dir"]),
        weights_dir=absolute(weights_dir or acfg["weights_dir"]),
        red_cnn=bool(acfg["red_cnn"] if red_cnn is None else red_cnn),
        mask_threshold=float(acfg["mask_threshold"] if mask_threshold is None else mask_threshold),
        expected_commit=acfg.get("expected_commit", AUTHOR_COMMIT),
        cudnn_deterministic=bool(acfg.get("cudnn_deterministic", True) if cudnn_deterministic is None
                                 else cudnn_deterministic),
    )


# ----------------------------------------------------------------------------
# Checks before running: GPU, files, the author's commit
# ----------------------------------------------------------------------------
def require_gpu() -> str:
    """Return the GPU name, or stop with a clear message (no silent CPU fallback)."""
    import torch
    if not torch.cuda.is_available():
        raise GPUNotAvailable(
            "Simple_AV_seg needs a CUDA GPU and none is visible to PyTorch "
            f"(torch {torch.__version__}, built for CUDA {torch.version.cuda}). It has no CPU path: the "
            "author's code runs the networks in half precision (fp16) on CUDA. On UM DICC submit it with "
            "scripts/slurm_av_seg.sh (GPU partition); check `nvidia-smi` and that the venv has a CUDA build of torch.")
    return torch.cuda.get_device_name(0)


def set_cudnn(deterministic: bool) -> None:
    """True: cuDNN uses only repeatable algorithms and does not pick them by a speed test, so the same CT
    gives the same masks every time. False: PyTorch's settings are left as they are. Applies to the whole
    process, so in tests/avseg_equivalence.py also to the author's code."""
    import torch
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def cudnn_record() -> dict:
    """The cuDNN settings in use, read back from PyTorch."""
    import torch
    return {"deterministic": torch.backends.cudnn.deterministic, "benchmark": torch.backends.cudnn.benchmark}


def check_files(st: AVSegSettings) -> None:
    missing = [str(Path(st.repo_dir) / f) for f in REPO_FILES if not (Path(st.repo_dir) / f).exists()]
    missing += [str(Path(st.weights_dir) / f) for f in WEIGHT_FILES if not (Path(st.weights_dir) / f).exists()]
    if missing:
        raise FileNotFoundError(
            "Simple_AV_seg files not found: " + ", ".join(missing) + ". Clone the repo to simple_av_seg.repo_dir "
            "and unzip Simple_HiPaS_checkpoint.zip (Zenodo 17073997) to simple_av_seg.weights_dir; see "
            "scripts/download_avseg.sh.")


def repo_commit(repo_dir: str) -> str | None:
    """The author's repo commit hash (git rev-parse HEAD; read from .git if git is not installed)."""
    try:
        out = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30)
        if out.returncode == 0:
            return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    git = Path(repo_dir) / ".git"
    try:
        head = (git / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head
        ref = head.split(maxsplit=1)[1]
        if (git / ref).exists():
            return (git / ref).read_text().strip()
        for line in (git / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        pass
    return None


def repo_is_modified(repo_dir: str) -> bool | None:
    """True if the author's tracked files were changed after cloning (git status), None if unknown."""
    try:
        out = subprocess.run(["git", "-C", repo_dir, "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, timeout=30)
        return bool(out.stdout.strip()) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _import_from(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------
# Orientation and shape (our additions; pure numpy, tested on the CPU in tests/test_av_separation.py)
# ----------------------------------------------------------------------------
def to_author_order(arr: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reorder/flip the array so its axes point to P, L, S like a HiPaS array. Returns the array
    and the orientation transform that undoes it (identity for HiPaS)."""
    current = nib.orientations.io_orientation(affine)
    target = nib.orientations.axcodes2ornt(AUTHOR_AXCODES)
    forward = nib.orientations.ornt_transform(current, target)
    back = nib.orientations.ornt_transform(target, current)
    return nib.orientations.apply_orientation(arr, forward), back


def from_author_order(arr: np.ndarray, back: np.ndarray) -> np.ndarray:
    return nib.orientations.apply_orientation(arr, back)


def pad_even_xy(x: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Add one slice of normalised value 0 (= -1000 HU, air) at the end of axis 0 and/or 1 when that
    size is odd: the author's x0.5 then x2 resampling would otherwise give a size one smaller and
    crash. Axis 2 is not padded: the author drops its last slice instead (step 3)."""
    pads = [x.shape[0] % 2, x.shape[1] % 2]
    if any(pads):
        x = np.pad(x, ((0, pads[0]), (0, pads[1]), (0, 0)), constant_values=0)
    return x, pads


def back_to_input_shape(logits: np.ndarray, padded_shape: tuple[int, ...], pads: list[int]) -> np.ndarray:
    """Undo steps 3 and pad_even_xy on a (2, X, Y, Z') logit array: put the dropped last slice back
    as 0 and remove the padded rows. Result: (2, X, Y, Z) on the (author-order) input grid."""
    dropped = padded_shape[2] - logits.shape[3]
    if dropped:
        logits = np.concatenate([logits, np.zeros(logits.shape[:3] + (dropped,), logits.dtype)], axis=3)
    return logits[:, :padded_shape[0] - pads[0], :padded_shape[1] - pads[1], :]


# ----------------------------------------------------------------------------
# The author's steps (prediction.py), same operations, order and data types
# ----------------------------------------------------------------------------
class SimpleAVSeg:
    """Loads the author's modules and networks once; run() processes one CT."""

    def __init__(self, st: AVSegSettings):
        import torch
        self.torch = torch
        self.st = st
        check_files(st)
        self.gpu_name = require_gpu()
        set_cudnn(st.cudnn_deterministic)
        self.commit = repo_commit(st.repo_dir)
        self.repo_modified = repo_is_modified(st.repo_dir)
        if self.commit != st.expected_commit:
            log.warning("Simple_AV_seg repo is at commit %s, not the checked %s: results may differ from the "
                        "equivalence test", self.commit, st.expected_commit)
        if self.repo_modified:
            log.warning("Simple_AV_seg repo has local changes to tracked files (git status)")
        repo = Path(st.repo_dir)
        self.models = _import_from(repo / "models.py", "simple_av_seg_models")
        self.frangi_gpu = _import_from(repo / "frangi_gpu.py", "simple_av_seg_frangi_gpu").frangi_filter_gpu
        w = Path(st.weights_dir)

        # As in prediction.py: build, load_state_dict, half precision, eval, to the GPU.
        self.model_lung = self.models.UNet(in_channel=1, num_classes=2, active="softmax")
        self.model_lung.load_state_dict(torch.load(w / "lung.pth"))
        self.model_lung.half().eval().cuda()
        self.model_av = self.models.UNet(in_channel=1, num_classes=3, active="softmax")
        self.model_av.load_state_dict(torch.load(w / "main_AV.pth"))
        self.model_av.half().eval().cuda()
        self.model_1 = self.models.MedNext(**MEDNEXT_KWARGS)
        self.model_1.load_state_dict(torch.load(w / "AV_stage_1.pth"), strict=True)
        self.model_1.half().eval().to("cuda")
        self.red = None
        if st.red_cnn:
            # predict_red_img builds the model without .eval(); RED-CNN has no dropout/batch-norm, so
            # train and eval mode give the same output.
            self.red = self.models.RED_CNN()
            self.red.load_state_dict(torch.load(repo / "RED_CNN.ckpt"))
            self.red = self.red.cuda()

    # -- step 2 ---------------------------------------------------------------
    def red_denoise(self, x: np.ndarray) -> np.ndarray:
        """predict_red_scan + predict_red_img (normalization=True), slice by slice along axis 2."""
        torch = self.torch
        out = np.zeros(x.shape)          # float64, as the author
        with torch.no_grad():            # the author has no no_grad: same values, less GPU memory
            for i in range(x.shape[-1]):
                ct_slice = np.clip((x[:, :, i] * 1600) / (3000 + 1000), 0, 1)
                t = torch.tensor(ct_slice[np.newaxis, np.newaxis, :]).to(torch.float).cuda()
                pred = self.red(t).cpu().detach().numpy()[0, 0]
                out[:, :, i] = np.clip((pred * 4000) / 1600, 0, 1)
        return out

    # -- step 4 ---------------------------------------------------------------
    def predict_zoomed(self, ct_array: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = self.torch
        import torch.nn.functional as F
        from monai.inferers import sliding_window_inference
        ct_array = np.clip(ct_array, 0, 1)
        ct_array = torch.tensor(ct_array[np.newaxis, np.newaxis]).to(torch.float).half()
        zoomed_ct = F.interpolate(ct_array, scale_factor=0.5, mode="trilinear", align_corners=False)

        lung_ct = torch.clamp((zoomed_ct * 1600 - 1000 + 600) / 800, 0, 1)
        with torch.no_grad():
            zoom_lung = sliding_window_inference(inputs=lung_ct, predictor=self.model_lung, roi_size=(256, 256, 256),
                                                 sw_batch_size=1, overlap=0.5, mode="gaussian", sigma_scale=0.125,
                                                 progress=False, sw_device="cuda", device="cpu")
        pre_lung = F.interpolate(zoom_lung, scale_factor=2, mode="trilinear", align_corners=False)
        pre_lung = pre_lung.detach().cpu().numpy()[0, 0]
        pre_lung = np.array(pre_lung > LUNG_THRESHOLD, "float32")

        with torch.no_grad():
            pre_av = sliding_window_inference(inputs=zoomed_ct, predictor=self.model_av, roi_size=(256, 256, 256),
                                              sw_batch_size=1, overlap=0.25, mode="gaussian", sigma_scale=0.125,
                                              progress=False, sw_device="cuda", device="cpu")
        pre_av = F.interpolate(pre_av, scale_factor=2, mode="trilinear", align_corners=False)
        pre_av = pre_av.detach().cpu().numpy()[0]
        pre_artery = np.array(pre_av[0] > AV_THRESHOLD, "float32")
        pre_vein = np.array(pre_av[1] > AV_THRESHOLD, "float32")
        return pre_artery, pre_vein, pre_lung

    # -- step 8 ---------------------------------------------------------------
    def predict_intra_av_1(self, scan: np.ndarray) -> np.ndarray:
        torch = self.torch
        from monai.inferers import sliding_window_inference
        input_ct = torch.tensor(scan[np.newaxis]).to(torch.float).half()
        with torch.no_grad():
            pre = sliding_window_inference(inputs=input_ct, predictor=self.model_1, roi_size=(192, 192, 160),
                                           sw_batch_size=2, overlap=0.25, mode="gaussian", sigma_scale=0.125,
                                           progress=False, sw_device="cuda", device="cpu")
        # deep supervision: the network returns 5 outputs; [0] is the full-resolution one
        return pre[0].detach().cpu().numpy()[0]

    # -- steps 3 to 9 -----------------------------------------------------------
    def predict_whole_av(self, ct_array: np.ndarray, info: dict) -> np.ndarray:
        """predict_whole_av: returns the (2, X, Y, Z') logits (Z' = Z or Z - 1) instead of the masks."""
        if ct_array.shape[-1] % 2 == 1:            # step 3 [author]: drop the last slice
            ct_array = ct_array[:, :, :-1]
            info["last_slice_dropped"] = True
        t = time.time()
        artery_p, vein_p, lung = self.predict_zoomed(ct_array)
        info["seconds_first_pass"] = round(time.time() - t, 1)
        info["first_pass_voxels"] = {"lung": int(lung.sum()), "artery": int(artery_p.sum()),
                                        "vein": int(vein_p.sum())}

        new_array = np.clip(ct_array, 0, 1)
        loc = np.array(np.where(lung > 0))
        if loc.size == 0:
            raise RuntimeError("Simple_AV_seg's own lung mask (first pass) is empty: nothing to crop")
        x_min, x_max = np.min(loc[0]), np.max(loc[0])   # step 5 [author]: x_min:x_max EXCLUDES x_max
        y_min, y_max = np.min(loc[1]), np.max(loc[1])
        z_min, z_max = np.min(loc[2]), np.max(loc[2])
        info["crop_box_author_order"] = [[int(x_min), int(x_max)], [int(y_min), int(y_max)], [int(z_min), int(z_max)]]

        t = time.time()
        filtered = self.frangi_gpu(new_array[x_min:x_max, y_min:y_max, z_min:z_max], sigma=FRANGI_SIGMAS,
                                   transfer_device=True, device="cuda")
        prior_1 = np.array(artery_p * PRIOR_ARTERY + vein_p * PRIOR_VEIN)
        input_set_1 = np.concatenate((new_array[x_min:x_max, y_min:y_max, z_min:z_max][np.newaxis],
                                      prior_1[x_min:x_max, y_min:y_max, z_min:z_max][np.newaxis],
                                      filtered[np.newaxis]), axis=0)
        pre_1 = self.predict_intra_av_1(input_set_1)
        info["seconds_second_pass"] = round(time.time() - t, 1)
        pred_1 = np.zeros([2, ct_array.shape[0], ct_array.shape[1], ct_array.shape[2]])
        pred_1[0, x_min:x_max, y_min:y_max, z_min:z_max] = pre_1[0]
        pred_1[1, x_min:x_max, y_min:y_max, z_min:z_max] = pre_1[1]
        return pred_1   # the author then takes pred_1 > 0.5 (step 9; done by the caller)

    # -- whole case ---------------------------------------------------------------
    def run(self, hu: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
        """CT in HU (CT grid) -> artery logits, vein logits (float32, CT grid) and a record."""
        torch = self.torch
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        info: dict = {"last_slice_dropped": False}
        arr, back = to_author_order(hu, affine)
        arr = np.ascontiguousarray(arr)   # a flipped view has negative strides, which torch refuses (no-op for HiPaS)
        info["input_axcodes"] = "".join(nib.aff2axcodes(affine))
        info["reoriented"] = info["input_axcodes"] != "".join(AUTHOR_AXCODES)

        x = np.clip((arr + HU_OFFSET) / HU_SCALE, 0, 1)          # step 1 (float64, as the author)
        x, pads = pad_even_xy(x)
        info["padded_axes_0_1"] = pads
        if self.red is not None:                                  # step 2
            t = time.time()
            x = self.red_denoise(x)
            info["seconds_red_cnn"] = round(time.time() - t, 1)
        padded_shape = x.shape
        logits = self.predict_whole_av(x, info)                   # steps 3-9
        logits = back_to_input_shape(logits, padded_shape, pads)
        artery = from_author_order(logits[0], back).astype(np.float32)
        vein = from_author_order(logits[1], back).astype(np.float32)
        info["seconds_total"] = round(time.time() - t0, 1)
        info["gpu_peak_memory_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        return artery, vein, info


def masks_from_logits(artery_logit: np.ndarray, vein_logit: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    """Step 9: logit > threshold (author: 0.5). The two channels are independent, so a voxel can be
    both artery and vein; the QC reports how many."""
    return artery_logit > threshold, vein_logit > threshold
