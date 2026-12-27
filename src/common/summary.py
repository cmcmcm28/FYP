"""Shared (step 6 of scripts/run_stage1.py) - Record results: case folders, logs, the "done" marker and the summary table.

What: decides where a case's results go, whether it is already finished (so a crashed
      batch can resume), keeps a per-case log, logs when each step finishes (StepTimer),
      writes stage1_done.json, and appends one row per case to results/stage1_summary.csv.
Why:  long batch runs (30 min per case on a laptop) must be resumable and traceable:
      every result should say which software made it and whether QC raised flags.
In:   the case, the QC 1 and QC 2 results, the list of masks written, software versions.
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

from src.stage1.step1_prepare.prepare import Case
from src.stage1.step2_segment import totalseg_runner

log = logging.getLogger(__name__)

SUMMARY_COLUMNS = ["time", "dataset", "case_id", "status", "seconds", "device", "fast", "qc2_passed",
                   "lung_whole_ml", "vessels_combined_ml", "qc2_flags", "error",
                   # added with QC 1 / QC 2 flag types (appended so existing columns keep their position)
                   "qc1_passed", "qc1_flags", "qc2_needs_rerun", "qc2_technical_flags", "qc2_quality_flags",
                   # added with totalseg.use_roi_subset (appended for the same reason)
                   "use_roi_subset",
                   # added when lung_vessels_LEGACY was dropped: vessels_combined volume inside lung_whole
                   "vessels_combined_in_lung_ml"]
LIST_COLUMNS = ["qc2_flags", "qc1_flags", "qc2_technical_flags", "qc2_quality_flags"]  # joined with "; " in the CSV
# Older summary CSVs used "qc_" for the QC 2 columns; they are renamed when the header is upgraded.
OLD_COLUMN_NAMES = {"qc_passed": "qc2_passed", "qc_flags": "qc2_flags", "qc_needs_rerun": "qc2_needs_rerun",
                    "qc_technical_flags": "qc2_technical_flags", "qc_quality_flags": "qc2_quality_flags"}


# ----------------------------------------------------------------------------
# Step times
# ----------------------------------------------------------------------------
class StepTimer:
    """Logs the clock time when each step of a case finishes and how long it took.

    Why: every log line already has a timestamp, but a case's steps take from seconds (masks) to
    half an hour (TotalSegmentator); one explicit line per finished step makes it easy to see where
    the time goes and where a crashed case stopped. The times also go into stage1_done.json
    (step_finished, step_seconds) for the steps before the done marker is written.
    """

    def __init__(self) -> None:
        self._last = time.time()
        self.finished: dict[str, str] = {}
        self.seconds: dict[str, float] = {}

    def done(self, step: str) -> None:
        now = time.time()
        self.finished[step] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))
        self.seconds[step] = round(now - self._last, 1)
        self._last = now
        log.info("  step %s finished at %s (took %.1f s)", step, self.finished[step][11:], self.seconds[step])

    def record(self) -> dict:
        return {"step_finished": dict(self.finished), "step_seconds": dict(self.seconds)}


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
def setup_run_logging(results_root: Path, name: str = "stage1") -> Path:
    """One log file per run in results/logs/<name>_<time>.log, plus output to the screen.
    name lets the other runners (e.g. "frangi") use the same logging without mixing their logs with run_stage1.py's."""
    log_dir = results_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)])
    return log_file


@contextmanager
def case_log(case_dir: Path, name: str = "stage1"):
    """While active, everything logged is also written to <case_dir>/<name>.log (default stage1.log)."""
    handler = logging.FileHandler(case_dir / f"{name}.log", mode="a")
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
def _mask_volume(qc2: dict, name: str) -> float | None:
    return next((m["volume_ml"] for m in qc2["masks"] if m["mask"] == name), None)


def write_case_summary(case: Case, case_dir: Path, device: str, fast: bool, seconds: float,
                       qc1: dict, qc2: dict, written: dict, use_roi_subset: bool = True,
                       steps: StepTimer | None = None) -> dict:
    """Build the case summary and save it as stage1_done.json.

    Written last: if anything before this failed, the case is not marked done and is retried.
    qc2_passed / qc2_flags cover all QC 2 flags (either type); the QC 1 result and the
    technical/quality split are extra fields.
    """
    summary = {
        "dataset": case.dataset, "case_id": case.case_id, "status": "done",
        "seconds": round(seconds, 1), "device": device, "fast": fast,
        "use_roi_subset": use_roi_subset,
        "qc2_passed": qc2["passed"], "qc2_flags": qc2["flags"],
        "qc1_passed": qc1["passed"], "qc1_flags": [f["message"] for f in qc1["flags"]],
        "qc2_needs_rerun": qc2["needs_rerun"],
        "qc2_technical_flags": qc2["technical_flags"], "qc2_quality_flags": qc2["quality_flags"],
        "lung_whole_ml": _mask_volume(qc2, "lung_whole"),
        "vessels_combined_ml": _mask_volume(qc2, "vessels_combined"),
        "vessels_combined_in_lung_ml": qc2.get("vessel_volume_in_lung_ml", {}).get("vessels_combined"),
        "masks": written, "versions": totalseg_runner.software_versions(),
        # When each step finished and how long it took (step 6 itself is only in the log).
        **(steps.record() if steps else {}),
    }
    (case_dir / "stage1_done.json").write_text(json.dumps(summary, indent=2))
    return summary


def append_summary(results_root: Path, row: dict) -> None:
    """One line per processed case across all runs, so batch progress is easy to review."""
    path = results_root / "stage1_summary.csv"
    _upgrade_summary_header(path)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row,
                    **{c: "; ".join(row.get(c, [])) for c in LIST_COLUMNS}})


def _upgrade_summary_header(path: Path) -> None:
    """A summary CSV written before new columns were added (or before the QC 2 columns were renamed
    from "qc_" to "qc2_") gets the new header; old rows keep their values and get empty new columns.
    A CSV with an unexpected header is renamed, not lost."""
    if not path.exists():
        return
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        header, rows = reader.fieldnames or [], list(reader)
    if header == SUMMARY_COLUMNS:
        return
    renamed = [OLD_COLUMN_NAMES.get(c, c) for c in header]
    rows = [{OLD_COLUMN_NAMES.get(k, k): v for k, v in r.items()} for r in rows]
    if renamed != SUMMARY_COLUMNS[:len(renamed)]:
        path.rename(path.with_name(f"stage1_summary_old_{time.strftime('%Y%m%d_%H%M%S')}.csv"))
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_COLUMNS)
        w.writeheader()
        w.writerows(rows)
