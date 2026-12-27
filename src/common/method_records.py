"""Shared by the Frangi and Simple_AV_seg runners - output folder, done marker, versions and summary CSV.

What: the same record-keeping as run_stage1.py (src/common/summary.py), for one method's output folder
      inside the case folder (e.g. results/<dataset>/<case>/frangi/):
        * a method is finished for a case when its done JSON exists (written last);
        * --overwrite deletes ONLY that method's folder, never the TotalSegmentator results;
        * software versions are recorded in every done JSON and at the top of the run log;
        * one row per processed case is appended to the method's own summary CSV
          (e.g. results/frangi_summary.csv); results/stage1_summary.csv is never touched.
Why:  batches must resume after a crash and every result must say which software and settings
      made it. summary.py is left unchanged (its table is specific to run_stage1.py).
In:   the method's output folder; the case record.
Out:  <method folder>/<name>_done.json; results/<method>_summary.csv.
"""
from __future__ import annotations

import csv
import importlib.metadata as md
import json
import platform
import shutil
import sys
import time
from pathlib import Path


def is_done(out_dir: Path, done_name: str) -> bool:
    return (out_dir / done_name).exists()


def load_done(out_dir: Path, done_name: str) -> dict:
    return json.loads((out_dir / done_name).read_text())


def start_out_dir(out_dir: Path, overwrite: bool) -> None:
    """Create the method's folder. With overwrite, delete that folder first (and nothing else).
    A folder left by a crashed run (no done JSON) is reused; its files are overwritten."""
    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)  # only this method's own output folder inside results/
    out_dir.mkdir(parents=True, exist_ok=True)


def _version(pkg: str) -> str | None:
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return None


def base_versions(extra_packages: tuple[str, ...] = ()) -> dict:
    """Versions of the packages that affect a Frangi or Simple_AV_seg result."""
    v = {"python": sys.version.split()[0], "platform": platform.platform()}
    for pkg in ("numpy", "scipy", "scikit-image", "nibabel", *extra_packages):
        v[pkg] = _version(pkg)
    return v


def write_done(out_dir: Path, done_name: str, record: dict) -> None:
    """Write the done JSON. Call it LAST: if anything before failed, the case is retried next run."""
    (out_dir / done_name).write_text(json.dumps(record, indent=2))


def append_csv(path: Path, columns: list[str], row: dict, list_columns: tuple[str, ...] = ()) -> None:
    """Append one row; list values are joined with "; ". A CSV with a different header (from an
    older version of the code) is renamed, not lost, and a new file is started."""
    if path.exists():
        with open(path, newline="") as f:
            header = next(csv.reader(f), [])
        if header != columns:
            path.rename(path.with_name(f"{path.stem}_old_{time.strftime('%Y%m%d_%H%M%S')}.csv"))
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row,
                    **{c: "; ".join(row.get(c) or []) for c in list_columns}})
