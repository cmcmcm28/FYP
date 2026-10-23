"""Stage 1 batch runner: TotalSegmentator lung / airway / vessel masks for every case.

Examples (run from the project root, with the venv active):
    # one case, quick CPU test
    python scripts/run_stage1.py --dataset parse2022 --case PA000005 --fast
    # whole dataset; finished cases are skipped, so re-running resumes a crashed batch
    python scripts/run_stage1.py --dataset all
    # SLURM job array: one case per array task
    python scripts/run_stage1.py --dataset all --case-index $SLURM_ARRAY_TASK_ID
    # list the cases and their index numbers
    python scripts/run_stage1.py --dataset all --list
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src` is a package
from src import io, stage1, totalseg_runner
from src.config import apply_overrides, load_config


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--raw-root", help="override paths.raw_root")
    ap.add_argument("--results-root", help="override paths.results_root")
    ap.add_argument("--converted-root", help="override paths.converted_root")
    ap.add_argument("--dataset", default="all", help="parse2022 | hipas | all")
    ap.add_argument("--case", help="process a single case id, e.g. PA000005 or 001")
    ap.add_argument("--case-index", type=int, help="process the N-th case (0-based) of the selection; for SLURM arrays")
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], help="default from config (auto)")
    ap.add_argument("--fast", action="store_true", default=None, help="3 mm 'total' model (quick tests only)")
    ap.add_argument("--overwrite", action="store_true", default=None, help="redo cases that are already done")
    ap.add_argument("--list", action="store_true", help="list selected cases and exit")
    return ap.parse_args()


def select_cases(cfg: dict, dataset: str, case_id: str | None, index: int | None) -> list[io.Case]:
    names = list(cfg["datasets"]) if dataset == "all" else [dataset]
    unknown = [n for n in names if n not in cfg["datasets"]]
    if unknown:
        sys.exit(f"unknown dataset(s) {unknown}; choose from {list(cfg['datasets'])} or 'all'")
    cases = [c for n in names for c in io.find_cases(n, cfg["datasets"][n], cfg["paths"]["raw_root"])]
    if case_id:
        cases = [c for c in cases if c.case_id == case_id]
        if not cases:
            sys.exit(f"case '{case_id}' not found in {names}")
    if index is not None:
        if not 0 <= index < len(cases):
            sys.exit(f"--case-index {index} out of range (0..{len(cases) - 1})")
        cases = [cases[index]]
    return cases


def setup_logging(results_root: Path) -> Path:
    log_dir = results_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / f"stage1_{time.strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(log_file)])
    return log_file


def append_summary(results_root: Path, row: dict) -> None:
    """One line per processed case across all runs, so batch progress is easy to review."""
    path = results_root / "stage1_summary.csv"
    cols = ["time", "dataset", "case_id", "status", "seconds", "device", "fast", "qc_passed",
            "lung_whole_ml", "vessels_combined_ml", "qc_flags", "error"]
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **row,
                    "qc_flags": "; ".join(row.get("qc_flags", []))})


def root_cause(e: BaseException) -> str:
    """Describe the first exception in a chain. Clean-up errors (e.g. Windows temp-folder locks)
    can otherwise hide the real failure, such as a MemoryError."""
    chain = [e]
    while chain[-1].__cause__ or chain[-1].__context__:
        chain.append(chain[-1].__cause__ or chain[-1].__context__)
    first = chain[-1]
    return f"{type(first).__name__}: {first}" + (f" (then: {type(e).__name__}: {e})" if first is not e else "")


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.raw_root, args.results_root, args.converted_root)
    cases = select_cases(cfg, args.dataset, args.case, args.case_index)
    if args.list:
        for i, c in enumerate(cases):
            print(f"{i:4d}  {c.dataset:10} {c.case_id:10} {'done' if stage1.is_done(cfg, c) else ''}")
        return

    fast = cfg["totalseg"]["fast"] if args.fast is None else args.fast
    overwrite = cfg["run"]["overwrite"] if args.overwrite is None else args.overwrite
    log_file = setup_logging(cfg["paths"]["results_root"])
    log = logging.getLogger("run_stage1")
    device = totalseg_runner.resolve_device(args.device or cfg["totalseg"]["device"])

    # Versions go at the top of every run log so results can be traced to exact software.
    log.info("software versions: %s", json.dumps(totalseg_runner.software_versions()))
    log.info("raw_root (read-only): %s", cfg["paths"]["raw_root"])
    log.info("results_root: %s | %d case(s) | device=%s fast=%s overwrite=%s",
             cfg["paths"]["results_root"], len(cases), device, fast, overwrite)
    if fast:
        log.warning("fast mode: 'total' masks are lower resolution; use only for testing")

    n_ok = n_fail = n_skip = 0
    for case in cases:
        if stage1.is_done(cfg, case) and not overwrite:
            n_skip += 1
            log.info("[%s/%s] already done, skipping", case.dataset, case.case_id)
            continue
        try:
            summary = stage1.process_case(cfg, case, device, fast=fast, overwrite=overwrite)
            append_summary(cfg["paths"]["results_root"], summary)
            n_ok += 1
        except Exception as e:  # keep the batch going; the failed case stays "not done" and is retried next run
            n_fail += 1
            log.error("[%s/%s] FAILED: %s\n%s", case.dataset, case.case_id, root_cause(e), traceback.format_exc())
            append_summary(cfg["paths"]["results_root"],
                           {"dataset": case.dataset, "case_id": case.case_id, "status": "failed", "error": root_cause(e)})

    log.info("finished: %d done, %d skipped, %d failed. Log: %s", n_ok, n_skip, n_fail, log_file)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
