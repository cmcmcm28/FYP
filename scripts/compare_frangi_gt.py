"""One-off check: Frangi masks vs the expert labels (artery + vein together), inside the lung.

What: for one case, compares each Frangi result folder (frangi/, frangi_skimage/, frangi_<variant>/)
      with the expert label gt_artery OR gt_vein, counted only inside the TotalSegmentator lung mask.
      Reports recall, precision and Dice, and recall separately for wide (radius >= --wide-mm,
      default 2 mm) and narrow vessels, and for BV5-sized vessels (radius < --bv5-mm, default
      1.26 mm = cross-section < 5 mm^2). TotalSegmentator's lung_vessels model (arteries + veins,
      candidate_av/, inside the lung mask) is added as a reference row. Also:
        * how much expert vessel volume falls in the airway exclusion zone for airway dilations of
          0, 1, 2 and 3 mm and for model_wall (the Frangi mask can never contain those voxels);
        * each Frangi folder's saved vesselness map re-masked with every airway_exclusion mode
          (none, dilate 1 mm, dilate 2 mm, model_wall) at that folder's threshold, using the
          pipeline's own functions (frangi.exclusion_zone, frangi.binary_mask).
Why:  a first look at how much of the expert vessel tree each Frangi setting finds, and whether
      it misses thin or thick vessels. NOT the Tier 1 evaluation (one case, provisional settings).
In:   results/<ds>/<case>/{masks/lung_whole, masks/airway, frangi*/frangi_vessels, frangi*/airway_excluded,
      frangi*/vesselness}.nii.gz, frangi*/frangi_done.json, candidate_av/totalseg_lung_{arteries,veins,airways_wall}
      data_converted/<ds>/<case>/gt_{artery,vein}.nii.gz (same grid as the CT; checked below)
Out:  tables on screen, results/<ds>/<case>/frangi_vs_gt.csv, frangi_vs_gt_airway_exclusion.csv and
      frangi_vs_gt_exclusion_modes.csv

Definitions
  ref       = (gt_artery | gt_vein) & lung
  recall    = |mask & ref| / |ref|          (how much of the expert vessels is found)
  precision = |mask & lung & gt| / |mask & lung|
              (how much of the mask is expert vessel; a mask voxel on an expert vessel just outside
              the lung mask still counts as correct, so a lung-mask edge is not called a false positive)
  Dice      = 2|mask & ref| / (|mask & lung| + |ref|)
  radius    = vessel radius in mm, from the expert label itself: the label is thinned to its
              centreline (skimage skeletonize), the radius at a centreline point is its distance to the
              nearest voxel outside the label (EDT in mm), and every label voxel gets the radius of its
              nearest centreline point. Checked on synthetic tubes at 0.70 x 0.70 x 1.0 mm: a 2 mm tube
              reads 2.1 mm (bias about +0.1 mm at the 2 mm cut; larger, up to +0.4 mm, for < 1.5 mm tubes).
              The whole label is used (not only the part in the lung) so a vessel cut by the lung border
              keeps its true radius.
  BV5       = vessels with cross-section < 5 mm^2, i.e. radius < sqrt(5/pi) = 1.26 mm (the small-vessel
              class of the BV5 measure). Caveat: for radii below ~1.5 mm the radius above reads up to
              0.4 mm too large, so some true BV5 vessels are counted as wider; recall_bv5 is for the
              thinnest part of the BV5 class.
  in_exclusion = share of ref inside that folder's airway exclusion zone: the Frangi mask never
              includes these voxels, so recall cannot exceed 1 - in_exclusion.

Usage (from the project root, venv active):
    python scripts/compare_frangi_gt.py --case-dir results/hipas/107 --gt-dir data_converted/hipas/107
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.stage1.step2_segment.frangi import airway_exclusion, binary_mask, exclusion_zone

AIRWAY_DILATIONS_MM = (0.0, 1.0, 2.0, 3.0)
# (airway_exclusion mode, dilation) pairs compared on the saved vesselness maps
EXCLUSION_VARIANTS = (("none", None), ("dilate", 1.0), ("dilate", 2.0), ("model_wall", None))
COLS = ["mask_ml", "recall", "precision", "dice", "recall_wide", "recall_narrow", "recall_bv5", "in_exclusion"]


def print_and_save(rows: list[dict], first: str, path: Path) -> None:
    print(f"\n{first:48} " + " ".join(f"{c:>13}" for c in COLS))
    for r in rows:
        print(f"{r[first]:48} " + " ".join(f"{r[c]:13.3f}" for c in COLS))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[first, *COLS])
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"saved {path}")


def load(path: Path, ref: nib.Nifti1Image | None = None) -> tuple[np.ndarray, nib.Nifti1Image]:
    img = nib.load(str(path))
    if ref is not None and (img.shape != ref.shape or not np.allclose(img.affine, ref.affine, atol=1e-4)):
        sys.exit(f"{path} is not on the same grid as the lung mask")
    return np.asanyarray(img.dataobj) > 0, img


def bbox(mask: np.ndarray, margin: int = 5) -> tuple[slice, ...]:
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(a, b) for a, b in zip(lo, hi))


def radius_map(gt: np.ndarray, spacing: np.ndarray) -> np.ndarray:
    """Vessel radius (mm) for every label voxel: the radius at its nearest centreline point."""
    edt = ndimage.distance_transform_edt(gt, sampling=spacing)
    skel = skeletonize(gt) > 0
    # index of the nearest centreline voxel for every voxel
    _, idx = ndimage.distance_transform_edt(~skel, sampling=spacing, return_indices=True)
    rad = edt[tuple(idx)]
    rad[~gt] = 0
    return rad.astype(np.float32)


def scores(mask: np.ndarray, gt: np.ndarray, lung: np.ndarray, ref: np.ndarray, wide: np.ndarray,
           bv5: np.ndarray, excluded: np.ndarray | None, voxel_ml: float) -> dict:
    m = mask & lung
    tp = (m & ref).sum()
    narrow = ref & ~wide
    row = {
        "mask_ml": m.sum() * voxel_ml,
        "recall": tp / ref.sum(),
        "precision": (m & gt).sum() / max(m.sum(), 1),
        "dice": 2 * tp / (m.sum() + ref.sum()),
        "recall_wide": (m & wide).sum() / max(wide.sum(), 1),
        "recall_narrow": (m & narrow).sum() / max(narrow.sum(), 1),
        "recall_bv5": (m & bv5).sum() / max(bv5.sum(), 1),
        "in_exclusion": (ref & excluded).sum() / ref.sum() if excluded is not None else float("nan"),
    }
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--case-dir", required=True, type=Path)
    ap.add_argument("--gt-dir", required=True, type=Path)
    ap.add_argument("--wide-mm", type=float, default=2.0, help="radius (mm) at or above which a vessel is 'wide'")
    ap.add_argument("--bv5-mm", type=float, default=float(np.sqrt(5 / np.pi)),
                    help="radius (mm) below which a vessel is BV5-sized (default sqrt(5/pi) = 1.26)")
    args = ap.parse_args()

    lung, lung_img = load(args.case_dir / "masks" / "lung_whole.nii.gz")
    spacing = np.array(lung_img.header.get_zooms()[:3], dtype=float)
    voxel_ml = float(np.prod(spacing)) / 1000
    art, _ = load(args.gt_dir / "gt_artery.nii.gz", lung_img)
    vein, _ = load(args.gt_dir / "gt_vein.nii.gz", lung_img)
    gt_full = art | vein

    # Work in the box around label + lung (saves memory: the nearest-centreline step stores 3 indices per voxel).
    box = bbox(gt_full | lung)
    gt, lung = gt_full[box], lung[box]
    ref = gt & lung
    print(f"expert vessels (artery | vein): {gt_full.sum() * voxel_ml:.1f} mL total, {ref.sum() * voxel_ml:.1f} mL "
          f"inside the lung (artery {(art[box] & lung).sum() * voxel_ml:.1f}, vein {(vein[box] & lung).sum() * voxel_ml:.1f}, "
          f"both {(art[box] & vein[box] & lung).sum() * voxel_ml:.2f})")

    rad = radius_map(gt, spacing)
    wide = ref & (rad >= args.wide_mm)
    print(f"radius >= {args.wide_mm} mm (wide): {wide.sum() * voxel_ml:.1f} mL ({wide.sum() / ref.sum():.0%} of the "
          f"in-lung expert vessels); narrow: {(ref & ~wide).sum() * voxel_ml:.1f} mL")
    bv5 = ref & (rad < args.bv5_mm)
    print(f"radius < {args.bv5_mm:.2f} mm (BV5-sized): {bv5.sum() * voxel_ml:.1f} mL ({bv5.sum() / ref.sum():.0%})")

    rows = []
    for folder in sorted(p for p in args.case_dir.glob("frangi*") if (p / "frangi_vessels.nii.gz").exists()):
        mask, _ = load(folder / "frangi_vessels.nii.gz", lung_img)
        excl, _ = load(folder / "airway_excluded.nii.gz", lung_img)
        rows.append({"result": folder.name, **scores(mask[box], gt, lung, ref, wide, bv5, excl[box], voxel_ml)})
    # Reference: TotalSegmentator lung_vessels model, arteries + veins (scores() counts it inside the lung only)
    cand = args.case_dir / "candidate_av"
    if (cand / "totalseg_lung_arteries.nii.gz").exists() and (cand / "totalseg_lung_veins.nii.gz").exists():
        ts_art, _ = load(cand / "totalseg_lung_arteries.nii.gz", lung_img)
        ts_vein, _ = load(cand / "totalseg_lung_veins.nii.gz", lung_img)
        rows.append({"result": "totalseg lung_vessels art+vein (in lung)",
                     **scores((ts_art | ts_vein)[box], gt, lung, ref, wide, bv5, None, voxel_ml)})
        del ts_art, ts_vein
    print_and_save(rows, "result", args.case_dir / "frangi_vs_gt.csv")

    airway_path = args.case_dir / "masks" / "airway.nii.gz"
    wall_path = cand / "totalseg_lung_airways_wall.nii.gz"
    if not airway_path.exists():
        return
    airway, _ = load(airway_path, lung_img)
    wall = load(wall_path, lung_img)[0] if wall_path.exists() else None

    # Each Frangi folder's vesselness map, re-masked with every airway_exclusion mode at its own threshold
    rows_m = []
    for folder in sorted(p for p in args.case_dir.glob("frangi*")
                         if (p / "vesselness.nii.gz").exists() and (p / "frangi_done.json").exists()):
        thr = json.loads((folder / "frangi_done.json").read_text())["threshold"]
        v = np.asanyarray(nib.load(str(folder / "vesselness.nii.gz")).dataobj).astype(np.float32)
        for mode, d in EXCLUSION_VARIANTS:
            if mode == "model_wall" and wall is None:
                continue
            ex = exclusion_zone(mode, airway, spacing, d, wall)
            # same as the pipeline, but on the box only (the lung, and so the mask, lie inside it)
            mask = binary_mask(v[box], lung, ex[box], thr)
            name = f"{folder.name}: {mode}" + (f" {d:g} mm" if d is not None else "")
            rows_m.append({"result": name, **scores(mask, gt, lung, ref, wide, bv5, ex[box], voxel_ml)})
        del v
    if rows_m:
        print_and_save(rows_m, "result", args.case_dir / "frangi_vs_gt_exclusion_modes.csv")

    # Expert vessels inside the airway exclusion zone, per airway dilation (0 = the airway lumen itself)
    # and for model_wall (airway lumen + the model's airway-wall mask)
    zones = [(f"dilate {d:g} mm", airway_exclusion(airway, spacing, d)) for d in AIRWAY_DILATIONS_MM]
    if wall is not None:
        zones.append(("model_wall", airway | wall))
    rows_ex = []
    for name, zone in zones:
        ex = zone[box]
        rows_ex.append({"exclusion": name, "zone_ml_in_lung": round((ex & lung).sum() * voxel_ml, 2),
                        "expert_ml_in_zone": round((ref & ex).sum() * voxel_ml, 2),
                        "percent_of_expert": round(100 * (ref & ex).sum() / ref.sum(), 2),
                        "percent_of_wide": round(100 * (wide & ex).sum() / max(wide.sum(), 1), 2),
                        "percent_of_bv5": round(100 * (bv5 & ex).sum() / max(bv5.sum(), 1), 2)})
    print("\nexpert vessels (in the lung) inside the airway exclusion zone:")
    print(f"{'exclusion':>12} {'zone_mL':>8} {'expert_mL':>9} {'%expert':>8} {'%wide':>6} {'%BV5':>6}")
    for r in rows_ex:
        print(f"{r['exclusion']:>12} {r['zone_ml_in_lung']:8.2f} {r['expert_ml_in_zone']:9.2f} "
              f"{r['percent_of_expert']:8.2f} {r['percent_of_wide']:6.2f} {r['percent_of_bv5']:6.2f}")
    out2 = args.case_dir / "frangi_vs_gt_airway_exclusion.csv"
    with open(out2, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_ex[0]))
        w.writeheader()
        w.writerows(rows_ex)
    print(f"saved {out2}")


if __name__ == "__main__":
    main()
