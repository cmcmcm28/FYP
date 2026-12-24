"""Compare Stage 1 masks from the old code (main) and the new code
(stage1-restructure-qc), voxel by voxel.

Usage (PowerShell, from the Pipeline folder):
    .venv\Scripts\python.exe scripts\compare_masks.py <old_case_folder> <new_case_folder>

It finds every .nii.gz file under the old folder, looks for a file with the
same name under the new folder, and reports for each pair:
  - whether the image grid (shape and affine) is the same
  - whether every voxel is the same
  - if not, how many voxels differ and the Dice between the two masks
"""
import sys
from pathlib import Path

import numpy as np
import nibabel as nib


def index_by_name(folder):
    files = {}
    for p in Path(folder).rglob("*.nii.gz"):
        if p.name in files:
            print(f"  warning: two files named {p.name} under {folder}; using {files[p.name]}")
            continue
        files[p.name] = p
    return files


def compare(old_path, new_path):
    old_img, new_img = nib.load(old_path), nib.load(new_path)
    if old_img.shape != new_img.shape:
        return f"DIFFERENT GRID  shape {old_img.shape} vs {new_img.shape}"
    if not np.allclose(old_img.affine, new_img.affine, atol=1e-4):
        return "DIFFERENT GRID  affine differs (orientation, spacing or origin)"

    old, new = np.asanyarray(old_img.dataobj), np.asanyarray(new_img.dataobj)
    if np.array_equal(old, new):
        return f"IDENTICAL       ({int((old > 0).sum())} voxels in mask)"

    a, b = old > 0, new > 0
    n_diff = int((old != new).sum())
    dice = 2 * (a & b).sum() / max(a.sum() + b.sum(), 1)
    return (f"DIFFERS         {n_diff} voxels differ; "
            f"old {int(a.sum())} vs new {int(b.sum())} mask voxels; Dice {dice:.4f}")


def main(old_folder, new_folder):
    old_files, new_files = index_by_name(old_folder), index_by_name(new_folder)
    common = sorted(set(old_files) & set(new_files))
    if not common:
        print("No files with matching names. Check the two folders.")
        return

    width = max(len(n) for n in common)
    n_identical = 0
    for name in common:
        result = compare(old_files[name], new_files[name])
        n_identical += result.startswith("IDENTICAL")
        print(f"{name:<{width}}  {result}")

    print(f"\n{n_identical}/{len(common)} matching files are identical.")
    only_old = sorted(set(old_files) - set(new_files))
    only_new = sorted(set(new_files) - set(old_files))
    if only_old:
        print("Only in OLD output (not compared):", ", ".join(only_old))
    if only_new:
        print("Only in NEW output (not compared):", ", ".join(only_new))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
