"""Equivalence test (GPU, run on UM DICC): our Simple_AV_seg wrapper vs the author's own prediction.py.

What: on one case, runs
        A) the author's prediction.py, minimally patched so that it can be imported (patches below),
           exactly as its __main__ block does: HU -> clip((HU+1000)/1600, 0, 1) -> predict_red_scan
           -> predict_whole_av -> artery and vein masks;
        B) our wrapper (src/stage1/step2_segment/av_separation.py, the same code path as
           scripts/run_av_seg.py);
      and checks that the masks are VOXEL-IDENTICAL. The author's output is one slice shorter when the
      CT has an odd number of slices (the author drops the last slice); there our extra last slice
      must be empty. Both runs get the same HU array (the CT NIfTI that TotalSegmentator and the wrapper use).
      Separately, for HiPaS, it checks that this NIfTI array equals the raw .npz array the author's
      __main__ loads (so the conversion in prepare.py changes nothing either).
Why:  the wrapper re-writes the author's orchestration (to load the networks once, keep the logits
      and map the result back onto the CT grid). This test shows it reproduces the author's output.
In:   a case id; the author's repo (simple_av_seg.repo_dir) and weights (simple_av_seg.weights_dir).
Out:  results/_equivalence/<dataset>_<case>[_no_redcnn]/: equivalence.json, prediction_patched.py,
      prediction.patch (the exact changes made to the author's file). The author's repo is not changed:
      the patched copy is written to the output folder.

The patches (all needed only to import the file; none changes a computation):
  1 `from visualization.view_3D import *`  -> `import os` and `import torch`
       (a plotting module that is not in the repo; os and torch came in through it)
  2 `from .models import *`                -> `from models import *` (the repo is not a package here)
  3 `os.environ["CUDA_VISIBLE_DEVICES"] = "0"` removed (on the cluster SLURM chooses the GPU)
  4 weight paths "./lung.pth", "./main_AV.pth", "./AV_stage_1.pth", "RED_CNN.ckpt" -> absolute paths

Usage (project root, venv active, on a GPU node; takes about 2x one case):
    python tests/avseg_equivalence.py --case 107 --repo-dir /path/Simple_AV_seg --weights-dir /path/Simple_HiPaS
    python tests/avseg_equivalence.py --case 107 --no-red-cnn      # the RED-CNN-off variant
    python tests/avseg_equivalence.py --case 107 --no-deterministic   # PyTorch's default cuDNN settings
Exit code 0 = identical, 1 = differences (see equivalence.json).
"""
from __future__ import annotations

import argparse
import difflib
import importlib.util
import json
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import io
from src.common.config import apply_overrides, load_config
from src.stage1.step1_prepare import prepare
from src.stage1.step2_segment import av_separation


def patch_prediction(repo: Path, weights: Path, out_dir: Path) -> Path:
    src = (repo / "prediction.py").read_text()
    patches = [
        ("from visualization.view_3D import *\n", "import os\nimport torch\n"),
        ("from .models import *\n", "from models import *\n"),
        ('os.environ["CUDA_VISIBLE_DEVICES"] = "0"\n', ""),
        ('torch.load("./lung.pth")', f'torch.load({str(weights / "lung.pth")!r})'),
        ('torch.load("./main_AV.pth")', f'torch.load({str(weights / "main_AV.pth")!r})'),
        ('torch.load("./AV_stage_1.pth")', f'torch.load({str(weights / "AV_stage_1.pth")!r})'),
        ('torch.load("RED_CNN.ckpt")', f'torch.load({str(repo / "RED_CNN.ckpt")!r})'),
    ]
    patched = src
    for old, new in patches:
        if patched.count(old) != 1:
            sys.exit(f"cannot patch prediction.py: expected exactly one {old!r} (different commit?)")
        patched = patched.replace(old, new)
    out = out_dir / "prediction_patched.py"
    out.write_text(patched)
    (out_dir / "prediction.patch").write_text("".join(difflib.unified_diff(
        src.splitlines(keepends=True), patched.splitlines(keepends=True), "prediction.py", "prediction_patched.py")))
    return out


def import_patched(path: Path, repo: Path):
    sys.path.insert(0, str(repo))     # for `from frangi_gpu import ...` and `from models import *`
    spec = importlib.util.spec_from_file_location("author_prediction", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def compare(ours: np.ndarray, author: np.ndarray) -> dict:
    z = author.shape[2]
    same_part = ours[:, :, :z]
    extra = ours[:, :, z:]
    diff = int((same_part != author).sum())
    inter = int((same_part & author).sum())
    total = int(same_part.sum() + author.sum())
    return {"author_shape": list(author.shape), "ours_shape": list(ours.shape),
            "author_voxels": int(author.sum()), "ours_voxels": int(ours.sum()),
            "differing_voxels": diff, "dice": round(2 * inter / total, 6) if total else 1.0,
            "voxels_in_our_extra_slices": int(extra.sum()), "identical": diff == 0 and int(extra.sum()) == 0}


def main() -> None:
    ap = argparse.ArgumentParser(description="Simple_AV_seg: our wrapper vs the author's prediction.py")
    ap.add_argument("--config")
    ap.add_argument("--raw-root")
    ap.add_argument("--results-root")
    ap.add_argument("--converted-root")
    ap.add_argument("--dataset", default="hipas")
    ap.add_argument("--ct-dir")
    ap.add_argument("--case", default="107")
    ap.add_argument("--repo-dir")
    ap.add_argument("--weights-dir")
    ap.add_argument("--no-red-cnn", action="store_true")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=None,
                    help="repeatable cuDNN settings for both runs (default: simple_av_seg.cudnn_deterministic in "
                         "the config, on). With --no-deterministic even the author's code differs from itself")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.raw_root, args.results_root, args.converted_root)
    if args.ct_dir:
        cfg["datasets"]["hipas"]["layout"]["ct_dir"] = args.ct_dir
    st = av_separation.settings_from_config(cfg["simple_av_seg"], cfg["paths"]["project_root"], args.repo_dir,
                                            args.weights_dir, False if args.no_red_cnn else None,
                                            cudnn_deterministic=args.deterministic)
    raw_case = prepare.select_cases(cfg, args.dataset, args.case, None)[0]
    case = prepare.prepare_case(cfg, raw_case)       # the NIfTI CT the pipeline uses (HiPaS: converted copy)
    out_dir = Path(cfg["paths"]["results_root"]) / "_equivalence" / (
        f"{case.dataset}_{case.case_id}" + ("" if st.red_cnn else "_no_redcnn"))
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"dataset": case.dataset, "case_id": case.case_id, "red_cnn": st.red_cnn,
                    "deterministic": st.cudnn_deterministic, "settings": st.as_record()}

    import torch
    av_separation.set_cudnn(st.cudnn_deterministic)      # for the whole process: both runs
    report["cudnn"] = av_separation.cudnn_record()
    ct = io.load_nifti(case.image)
    hu = np.asanyarray(ct.dataobj)
    report["ct_nifti"] = str(case.image)
    report["ct_shape"] = list(hu.shape)
    report["ct_axcodes"] = "".join(nib.aff2axcodes(ct.affine))

    # HiPaS: is the NIfTI array the same as the raw .npz array the author's __main__ loads?
    if raw_case.fmt == "npz":
        raw = io.load_npz_array(raw_case.image)
        report["nifti_equals_raw_npz"] = {"raw_dtype": str(raw.dtype), "nifti_dtype": str(hu.dtype),
                                          "identical_values": bool(raw.shape == hu.shape and np.array_equal(raw, hu))}
        print("NIfTI array == raw .npz array:", report["nifti_equals_raw_npz"])

    # B) our wrapper
    t = time.time()
    model = av_separation.SimpleAVSeg(st)
    a_logit, v_logit, info = model.run(hu, ct.affine)
    ours_a, ours_v = av_separation.masks_from_logits(a_logit, v_logit, st.mask_threshold)
    report["ours"] = {"seconds": round(time.time() - t, 1), "processing": info, "repo_commit": model.commit}
    print(f"ours: {report['ours']['seconds']} s")
    if info["reoriented"]:
        print("NOTE: this CT is not in the HiPaS (PLS) axis order; the author's code gets it as stored, our wrapper "
              "reorients it. The masks are then not expected to match - use a HiPaS case.")
    del model, a_logit, v_logit
    torch.cuda.empty_cache()

    # A) the author's prediction.py, as its __main__ block, on the same HU array
    author = import_patched(patch_prediction(Path(st.repo_dir), Path(st.weights_dir), out_dir), Path(st.repo_dir))
    t = time.time()
    ct_array = np.clip((hu + 1000.0) / 1600, 0, 1)
    if st.red_cnn:
        ct_array = author.predict_red_scan(ct_array)
    a, v, _ = author.predict_whole_av(ct_array)
    report["author"] = {"seconds": round(time.time() - t, 1)}
    print(f"author: {report['author']['seconds']} s")

    report["artery"] = compare(ours_a, a > 0)
    report["vein"] = compare(ours_v, v > 0)
    report["identical"] = report["artery"]["identical"] and report["vein"]["identical"]
    import monai
    report["versions"] = {"torch": torch.__version__, "cuda": torch.version.cuda, "monai": monai.__version__,
                          "gpu": torch.cuda.get_device_name(0)}
    (out_dir / "equivalence.json").write_text(json.dumps(report, indent=2))
    for name in ("artery", "vein"):
        r = report[name]
        print(f"{name}: author {r['author_voxels']} voxels, ours {r['ours_voxels']}; differing {r['differing_voxels']}; "
              f"Dice {r['dice']}; in our restored last slice {r['voxels_in_our_extra_slices']}")
    print(("PASS: voxel-identical" if report["identical"] else "FAIL: masks differ") + f"  ({out_dir / 'equivalence.json'})")
    sys.exit(0 if report["identical"] else 1)


if __name__ == "__main__":
    main()
