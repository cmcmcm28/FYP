"""Inspect the raw datasets (read-only) and report what is actually there.

For every case: file format, shape, voxel spacing, origin, orientation, HU range,
and the label values in each ground-truth file. Writes
results/inspection/inspection.json plus a preview PNG per case (mid axial /
coronal / sagittal slices), so the folder layout and orientation can be checked
by eye before the rest of the pipeline relies on them.

Usage:
    python scripts/inspect_data.py [--config configs/default.yaml]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed (works on the cluster too)
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src` is a package
from src.common import io
from src.common.config import load_config
from src.stage1.step1_prepare import prepare


def intensity_stats(vol: np.ndarray) -> dict:
    """Summarise intensities; percentiles show the real tissue range beyond padding values."""
    p = np.percentile(vol, [0.5, 1, 50, 99, 99.5])
    vmin = float(vol.min())
    return {
        "min": vmin, "max": float(vol.max()),
        "p0.5": float(p[0]), "p1": float(p[1]), "median": float(p[2]),
        "p99": float(p[3]), "p99.5": float(p[4]),
        # Scanners often pad outside the field of view with e.g. -2048/-3024.
        "frac_at_min": round(float((vol == vmin).mean()), 4),
    }


def label_stats(lab: np.ndarray) -> dict:
    values, counts = np.unique(lab, return_counts=True)
    return {"values": {str(int(v)): int(c) for v, c in zip(values, counts)}}


def save_preview(vol: np.ndarray, labs: dict[str, np.ndarray], title: str, path: Path) -> None:
    """Mid slices along each array axis, shown in raw array order (no reorientation),
    so we can see how the stored axes map to anatomy."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax_i, ax in enumerate(axes):
        idx = vol.shape[ax_i] // 2
        sl = np.take(vol, idx, axis=ax_i)
        ax.imshow(sl.T, cmap="gray", vmin=-1000, vmax=400, origin="lower")
        for (name, lab), color in zip(labs.items(), ("Reds", "Blues")):
            m = np.take(lab, idx, axis=ax_i).T > 0
            ax.imshow(np.ma.masked_where(~m, m), cmap=color, alpha=0.6, origin="lower", vmin=0, vmax=1)
        ax.set_title(f"array axis {ax_i} = {idx}")
        ax.axis("off")
    fig.suptitle(title + "  (red=artery, blue=vein; window -1000..400 HU)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    plt.close(fig)


def inspect_case(case: prepare.Case, out_dir: Path) -> dict:
    rec: dict = {"dataset": case.dataset, "case_id": case.case_id,
                 "image_file": str(case.image), "format": case.fmt}
    if case.fmt == "nifti":
        img = io.load_nifti(case.image)
        rec["image"] = io.image_metadata(img)
        rec["affine"] = np.round(img.affine, 4).tolist()
        vol = np.asanyarray(img.dataobj)  # raw stored values (applies scl_slope if set)
    else:
        rec["npz_keys"] = io.npz_keys(case.image)
        vol = io.load_npz_array(case.image)
        rec["image"] = {"shape": list(vol.shape), "dtype": str(vol.dtype),
                        "spacing_mm": None, "orientation": None,
                        "note": "npz has no geometry; spacing/orientation must be supplied"}
    rec["intensity"] = intensity_stats(vol)

    labs = {}
    rec["labels"] = {}
    for name, lpath in case.labels.items():
        if case.fmt == "nifti":
            limg = io.load_nifti(lpath)
            lab = np.asanyarray(limg.dataobj)
            lrec = io.image_metadata(limg)
            lrec["affine_matches_image"] = bool(np.allclose(limg.affine, img.affine, atol=1e-3))
        else:
            lab = io.load_npz_array(lpath)
            lrec = {"shape": list(lab.shape), "dtype": str(lab.dtype)}
        lrec["shape_matches_image"] = list(lab.shape) == list(vol.shape)
        lrec.update(label_stats(lab))
        rec["labels"][name] = lrec
        labs[name] = lab

    save_preview(vol, labs, f"{case.dataset} {case.case_id}", out_dir / f"{case.dataset}_{case.case_id}.png")
    return rec


def print_summary(records: list[dict]) -> None:
    print(f"\n{'dataset':10} {'case':9} {'fmt':5} {'shape':16} {'spacing (mm)':22} {'orient':6} "
          f"{'HU min..max':14} {'p1..p99':12} labels")
    for r in records:
        im, it = r["image"], r["intensity"]
        sp = "x".join(f"{s:g}" for s in im["spacing_mm"]) if im.get("spacing_mm") else "UNKNOWN"
        labs = "; ".join(f"{k}:{list(v['values'])}" for k, v in r["labels"].items())
        print(f"{r['dataset']:10} {r['case_id']:9} {r['format']:5} {str(tuple(im['shape'])):16} {sp:22} "
              f"{im.get('orientation') or '?':6} {it['min']:.0f}..{it['max']:.0f}".ljust(87)
              + f"{it['p1']:.0f}..{it['p99']:.0f}".ljust(13) + labs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out_dir = cfg["paths"]["results_root"] / "inspection"

    # List every file type first: catches anything the discoverers don't know about.
    raw = cfg["paths"]["raw_root"]
    print(f"Raw root (read-only): {raw}")
    for name, dcfg in cfg["datasets"].items():
        root = raw / dcfg["folder"]
        exts: dict[str, int] = {}
        for f in root.rglob("*"):
            if f.is_file():
                ext = "".join(f.suffixes[-2:]) if f.name.endswith(".nii.gz") else f.suffix
                exts[ext] = exts.get(ext, 0) + 1
        print(f"  {name}: {root.name} -> file types {exts}")

    records = []
    for name, dcfg in cfg["datasets"].items():
        for case in prepare.find_cases(name, dcfg, raw):
            print(f"inspecting {name}/{case.case_id} ...", flush=True)
            records.append(inspect_case(case, out_dir))

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "inspection.json").write_text(json.dumps(records, indent=2))
    print_summary(records)
    print(f"\nFull report: {out_dir / 'inspection.json'}\nPreviews:    {out_dir}")


if __name__ == "__main__":
    main()
