"""Step 6 - Record results: case folders, logs, the "done" marker and the summary table.

What: decides where a case's results go, whether it is already finished (so a crashed
      batch can resume), keeps a per-case log, writes stage1_done.json, and appends one
      row per case to results/stage1_summary.csv.
Why:  long batch runs (30 min per case on a laptop) must be resumable and traceable:
      every result should say which software made it and whether QC raised flags.
In:   the case, the QC result, the list of masks written, software versions.
Out:  results/<dataset>/<case>/stage1_done.json and stage1.log,
      results/stage1_summary.csv, results/logs/stage1_<time>.log.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from . import totalseg_runner
from .prepare import Case

SUMMARY_COLUMNS = ["time", "dataset", "case_id", "status", "seconds", "device", "fast", "qc_passed",
                   "lung_whole_ml", "vessels_combined_ml", "qc_flags", "error"]


# ----------------------------------------------------------------------------
# Case folder and resume
# ----------------------------------------------------------------------------
def case_dir_for(cfg: dict, case: Case) -> Path:
    return cfg["paths"]["results_root"] / case.dataset / case.case_id


def is_done(cfg: dict, case: Case) -> bool:
    """A case is finished when its stage1_done.json exists (written last)."""
    return (case_dir_for(cfg, case) / "stage1_done.json").exists()


def load_done(case_dir: Path) -> dict:
    return json.loads((case_dir / "stage1_done.json").read_text())


def start_case_dir(case_dir: Path, overwrite: bool) -> None:
    """Create the case folder; with overwrite, delete the old one first."""
    if overwrite and case_dir.exists():
        shutil.rmtree(case_dir)  # only ever our own results folder, never raw data
    case_dir.mkdir(parents=True, exist_ok=True)


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------
def setup_run_logging(results_root: Path) -> Path:
    """One log file per run in results/logs/, plus output to the screen."""
    log_dir = results_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"stage1_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)])
    return log_file


@contextmanager
def case_log(case_dir: Path):
    """While active, everything logged is also written to <case_dir>/stage1.log."""
    handler = logging.FileHandler(case_dir / "stage1.log", mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        yield
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()


def root_cause(e: BaseException) -> str:
    """Describe the first exception in a chain. Clean-up errors (e.g. Windows temp-folder locks)
    can otherwise hide the real failure, such as a MemoryError."""
    chain = [e]
    while chain[-1].__cause__ or chain[-1].__context__:
        chain.append(chain[-1].__cause__ or chain[-1].__context__)
    first = chain[-1]
    return f"{type(first).__name__}: {first}" + (f" (then: {type(e).__name__}: {e})" if first is not e else "")


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------
def _mask_volume(qc: dict, name: str) -> float | None:
    return next((m["volume_ml"] for m in qc["masks"] if m["mask"] == name), None)


def write_case_summary(case: Case, case_dir: Path, device: str, fast: bool, seconds: float,
                       qc: dict, written: dict) -> dict:
    """Build the case summary and save it as stage1_done.json.

    Written last: if anything before this failed, the case is not marked done and is retried.
    """
    summary = {
        "dataset": case.dataset, "case_id": case.case_id, "status": "done",
        "seconds": round(seconds, 1), "device": device, "fast": fast,
        "qc_passed": qc["passed"], "qc_flags": qc["flags"],
        "lung_whole_ml": _mask_volume(qc, "lung_whole"),
        "vessels_combined_ml": _mask_volume(qc, "vessels_combined"),
        "masks": written, "versions": totalseg_runner.software_versions(),
    }
    (case_dir / "stage1_done.json").write_text(json.dumps(summary, indent=2))
    return summary


def append_summary(results_root: Path, row: dict) -> None:
    """One line per processed case across all runs, so batch progress is easy to review."""
    path = results_root / "stage1_summary.csv"
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row,
                    "qc_flags": "; ".join(row.get("qc_flags", []))})
