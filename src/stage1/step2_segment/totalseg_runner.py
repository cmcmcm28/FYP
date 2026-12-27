"""Stage 1, segmentation method 1 of 3 (steps 3+4 of scripts/run_stage1.py) - TotalSegmentator on one CT.

What: runs the "total" task (lobes, trachea, heart, aorta, pulmonary vein, SVC) and the
      lung-vessel task (lung_vessels; the older lung_vessels_LEGACY is no longer used) and keeps their raw output.
Why:  TotalSegmentator is the pre-trained segmentation model that produces the anatomy this project
      starts from. This thin wrapper around its Python API
        * validates class names against the INSTALLED version (they change between releases),
        * picks the device (GPU if usable, otherwise CPU), falling back to CPU on GPU out-of-memory,
        * records software versions so every run can be reproduced,
        * marks each finished task with a .done file so an interrupted run is redone, not reused.
In:   the prepared NIfTI CT; the "totalseg" config block.
Out:  results/<dataset>/<case>/totalseg_raw/<task>/<class>.nii.gz (untouched model output).
"""
from __future__ import annotations

import importlib.metadata as md
import logging
import platform
import sys
from pathlib import Path

log = logging.getLogger(__name__)

# Tasks whose model has no low-resolution variant: --fast is ignored for them.
NO_FAST_TASKS = {"lung_vessels"}


def software_versions() -> dict:
    """Versions of everything that affects the segmentation result."""
    import torch
    v = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "TotalSegmentator": md.version("TotalSegmentator"),
        "nnunetv2": md.version("nnunetv2"),
        "torch": torch.__version__,
        "cuda (torch build)": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "nibabel": md.version("nibabel"),
    }
    if torch.cuda.is_available():
        v["gpu"] = torch.cuda.get_device_name(0)
        v["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    return v


def resolve_device(preference: str = "auto") -> str:
    """Return "gpu" or "cpu". "auto" uses the GPU only if PyTorch can actually see one."""
    import torch
    if preference == "auto":
        return "gpu" if torch.cuda.is_available() else "cpu"
    if preference == "gpu" and not torch.cuda.is_available():
        raise RuntimeError("--device gpu requested but PyTorch sees no CUDA GPU "
                           "(CPU-only PyTorch build, or no GPU). Use --device cpu or auto.")
    return preference


def task_classes(task: str) -> list[str]:
    """Class names the installed TotalSegmentator produces for a task."""
    from totalsegmentator.map_to_binary import class_map
    return list(class_map[task].values())


def validate_roi_subset(requested: list[str], task: str = "total") -> list[str]:
    """Keep only names that exist in the installed version; warn about the rest."""
    available = set(task_classes(task))
    valid = [c for c in requested if c in available]
    for c in requested:
        if c not in available:
            log.warning("class '%s' not in TotalSegmentator task '%s' (this version); skipped", c, task)
    if not valid:
        raise ValueError(f"none of the requested classes exist in task '{task}'")
    return valid


def run_task(ct_path: Path, out_dir: Path, task: str, device: str, fast: bool = False,
             roi_subset: list[str] | None = None, nr_threads: int = 1) -> Path:
    """Run one TotalSegmentator task, writing one <class>.nii.gz per class into out_dir.

    nr_threads = worker processes for resampling and saving. TotalSegmentator's default (6
    saving workers) each hold a full-resolution volume, which exhausts RAM on a 16 GB laptop;
    1 is slower but safe. Raise it on machines with plenty of RAM.

    A "done" marker is written only after a successful run, so a run interrupted
    half-way is redone rather than silently reused.
    """
    from totalsegmentator.python_api import totalsegmentator

    done = out_dir / ".done"
    if done.exists():
        log.info("  %s: reusing existing outputs in %s", task, out_dir)
        return out_dir
    if fast and task in NO_FAST_TASKS:
        log.info("  %s has no fast model; running at full resolution", task)
        fast = False

    out_dir.mkdir(parents=True, exist_ok=True)
    kwargs = dict(task=task, fast=fast, roi_subset=roi_subset, ml=False, quiet=True,
                  nr_thr_resamp=nr_threads, nr_thr_saving=nr_threads)
    log.info("  running %s (device=%s, fast=%s%s)", task, device, fast,
             f", roi_subset={roi_subset}" if roi_subset else "")
    try:
        totalsegmentator(str(ct_path), str(out_dir), device=device, **kwargs)
    except RuntimeError as e:
        # Small laptop GPUs (e.g. 2 GB) can run out of memory: retry on CPU instead of failing.
        if device == "gpu" and "out of memory" in str(e).lower():
            log.warning("  GPU out of memory in %s; retrying on CPU", task)
            import torch
            torch.cuda.empty_cache()
            totalsegmentator(str(ct_path), str(out_dir), device="cpu", **kwargs)
        else:
            raise
    done.touch()
    return out_dir


def expected_outputs(ts_cfg: dict) -> dict[str, list[str]]:
    """{task: class files it should write}, for QC 2's "is any output missing?" check."""
    available = set(task_classes("total"))
    out = {"total": [c for c in ts_cfg["total_roi_subset"] if c in available]}
    for task in ts_cfg["vessel_tasks"]:
        out[task] = task_classes(task)
    return out


def run_all_tasks(ts_cfg: dict, ct_path: Path, raw_dir: Path, device: str, fast: bool,
                  use_roi_subset: bool = True) -> dict[str, Path]:
    """Run the "total" task and every configured vessel task.

    use_roi_subset=True passes total_roi_subset to TotalSegmentator as roi_subset. False runs "total"
    with roi_subset=None (all classes, whole CT): needed on UM DICC (CentOS 7, glibc 2.17), where
    TotalSegmentator 2.18 segfaults in its roi_subset filtering (nnunet.py, np.isin). Either way the
    later steps use only the total_roi_subset classes and ignore any other files.

    Returns {task name: its raw output folder}, the input for masks.build_stage1_masks.
    """
    roi = validate_roi_subset(ts_cfg["total_roi_subset"], "total")
    log.info("  total-task classes used: %s", roi)
    if not use_roi_subset:
        log.info("  use_roi_subset=false: running 'total' with roi_subset=None (all classes, uncropped)")
    nthr = ts_cfg.get("nr_threads", 1)
    raw_dirs = {"total": run_task(ct_path, raw_dir / "total", "total", device, fast,
                                  roi if use_roi_subset else None, nthr)}
    for task in ts_cfg["vessel_tasks"]:
        log.info("  %s classes: %s", task, task_classes(task))
        raw_dirs[task] = run_task(ct_path, raw_dir / task, task, device, fast, None, nthr)
    return raw_dirs
