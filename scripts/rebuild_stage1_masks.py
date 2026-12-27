"""Rebuild the derived masks and QC of run_stage1.py from saved TotalSegmentator output, without rerunning it.

What: for every selected case that run_stage1.py finished in --from-root, copies its raw TotalSegmentator
      output (totalseg_raw/<task> for "total" and each configured vessel task), ct_metadata.json and
      qc1.json into a NEW results folder (--results-root), then runs the same code as run_stage1.py from the
      masks step on:
        masks.py        derived masks (lungs, airway, vessels_combined, candidate_av/)
        qc2_masks.py    QC 2 on the saved masks
        qc1_input.py    the "QC 1 checks that need masks" (coverage, orientation)
        summary.py      stage1_done.json (written last, with "rebuilt_from") and a row in
                        <results-root>/stage1_summary.csv
Why:  the rule for a derived mask changed (lung_vessels_LEGACY dropped: vessels_combined = lung_arteries
      + lung_veins, airway = trachea + lung_airways). TotalSegmentator takes ~30 min per case and its
      raw output is already saved, so only the cheap steps are redone. The old results folder is only
      READ, so old and new results can be compared side by side.
In:   <from-root>/<dataset>/<case>/{stage1_done.json, ct_metadata.json, qc1.json, totalseg_raw/<task>/};
      the case's NIfTI CT, found as run_frangi.py does (stored path -> path_map -> rebuilt from raw data).
Out:  <results-root>/<dataset>/<case>/ with the same layout as a run_stage1.py case folder;
      <results-root>/logs/stage1_rebuild_<time>.log.
      The QC 1 checks made BEFORE segmentation are copied from the old qc1.json (they depend only on
      the CT and labels, which did not change); the checks that need masks are redone.

Examples (project root, venv active):
    python scripts/rebuild_stage1_masks.py --dataset hipas --case 107 --results-root results_lungvessels
    python scripts/rebuild_stage1_masks.py --dataset all --results-root results_lungvessels      # every done case
"""
from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src` is a package
from src.common import summary
from src.common.config import apply_overrides, load_config
from src.stage1.step1_prepare import prepare, qc1_input
from src.stage1.step2_segment import masks, totalseg_inputs, totalseg_runner
from src.stage1.step3_qc import qc2_masks

log = logging.getLogger("rebuild_stage1")

# QC 1 flags made by run_mask_checks (redone here); all other QC 1 flags are kept from the old run.
MASK_CHECK_FLAGS = {"coverage", "orientation_anatomy"}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--raw-root", help="override paths.raw_root (only used to list cases / rebuild a missing CT)")
    ap.add_argument("--converted-root", help="override paths.converted_root")
    ap.add_argument("--from-root", help="results folder to READ the old Stage 1 output from (default paths.results_root)")
    ap.add_argument("--results-root", required=True, help="NEW results folder to write into (must differ from --from-root)")
    ap.add_argument("--dataset", default="all", help="parse2022 | hipas | airrc | all")
    ap.add_argument("--ct-dir", help="override datasets.hipas.layout.ct_dir (as for run_stage1.py)")
    ap.add_argument("--case", help="a single case id, e.g. 107")
    ap.add_argument("--case-index", type=int, help="the N-th case (0-based) of the selection")
    ap.add_argument("--overwrite", action="store_true", help="redo cases already rebuilt in --results-root")
    return ap.parse_args()


def copy_inputs(src: Path, dst: Path, tasks: list[str]) -> None:
    """Copy the raw TotalSegmentator folders that are used, plus ct_metadata.json and qc1.json."""
    for task in tasks:
        folder = src / "totalseg_raw" / task
        if not (folder / ".done").exists():
            raise FileNotFoundError(f"{folder} is missing or unfinished (no .done marker): run Stage 1 for this case")
        shutil.copytree(folder, dst / "totalseg_raw" / task, dirs_exist_ok=True)
    for name in ("ct_metadata.json", "qc1.json"):
        shutil.copy2(src / name, dst / name)


def rebuild_case(cfg: dict, from_root: Path, case: prepare.Case) -> dict:
    src = from_root / case.dataset / case.case_id
    dst = summary.case_dir_for(cfg, case)
    summary.start_case_dir(dst, overwrite=True)  # only reached when not done or --overwrite
    with summary.case_log(dst):
        t0 = time.time()
        steps = summary.StepTimer()
        log.info("[%s/%s] rebuild from %s (no TotalSegmentator run)", case.dataset, case.case_id, src)
        old_done = json.loads((src / "stage1_done.json").read_text())
        tasks = ["total", *cfg["totalseg"]["vessel_tasks"]]
        copy_inputs(src, dst, tasks)
        steps.done("copy totalseg_raw")

        # The CT, on the grid recorded by run_stage1.py (needed to save masks with its exact affine/header)
        inp = totalseg_inputs.load_stage1_inputs(cfg, case, src, [])
        raw_dirs = {t: dst / "totalseg_raw" / t for t in tasks}
        steps.done("find CT")

        # Derived masks, then QC 2, then the QC 1 checks that need masks (same code as run_stage1.py)
        written = masks.build_stage1_masks(inp.ct, raw_dirs, dst)
        steps.done("derived masks")
        qc2 = qc2_masks.run_qc2(dst, inp.ct, cfg["qc2"], totalseg_runner.expected_outputs(cfg["totalseg"]))
        qc2_masks.save_qc2(qc2, dst)
        qc1 = json.loads((dst / "qc1.json").read_text())
        qc1.pop("needs_masks", None)
        qc1["flags"] = [f for f in qc1["flags"] if f.get("check") not in MASK_CHECK_FLAGS]
        qc1 = qc1_input.run_mask_checks(cfg, inp.ct, dst, qc1)
        steps.done("5 QC 2 + QC 1 mask checks")

        # Summary + done marker (written last). Device/fast/roi_subset describe the TotalSegmentator
        # run that made totalseg_raw, so they are copied from the old record.
        result = summary.write_case_summary(case, dst, old_done.get("device"), old_done.get("fast"),
                                            time.time() - t0, qc1, qc2, written,
                                            old_done.get("use_roi_subset", True), steps)
        result["rebuilt_from"] = {"case_dir": str(src), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                                  "tasks_copied": tasks, "ct_nifti": str(inp.ct_path), "ct_found_by": inp.ct_found_by,
                                  "totalseg_versions": old_done.get("versions")}
        (dst / "stage1_done.json").write_text(json.dumps(result, indent=2))
        steps.done("6 summary")
        log.info("[%s/%s] rebuilt in %.0f s, QC 1 %s, QC 2 %s", case.dataset, case.case_id, result["seconds"],
                 "passed" if qc1["passed"] else f"{len(qc1['flags'])} flag(s)",
                 "passed" if qc2["passed"] else f"{len(qc2['technical_flags'])} technical / "
                                                f"{len(qc2['quality_flags'])} quality flag(s)")
        return result


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.raw_root, args.results_root, args.converted_root)
    from_root = Path(args.from_root).resolve() if args.from_root else load_config(args.config)["paths"]["results_root"]
    results_root = cfg["paths"]["results_root"]
    if Path(from_root).resolve() == Path(results_root).resolve():
        sys.exit("--results-root must be a NEW folder, not the one read from (old results are never overwritten)")
    if args.ct_dir:
        cfg["datasets"]["hipas"]["layout"]["ct_dir"] = args.ct_dir
    cases = prepare.select_cases(cfg, args.dataset, args.case, args.case_index)
    log_file = summary.setup_run_logging(results_root, "stage1_rebuild")
    log.info("software versions: %s", json.dumps(totalseg_runner.software_versions()))
    log.info("rebuild: from %s -> %s | %d case(s) | vessel tasks %s | overwrite=%s", from_root, results_root,
             len(cases), cfg["totalseg"]["vessel_tasks"], args.overwrite)

    n_ok = n_fail = n_skip = 0
    for case in cases:
        if not (Path(from_root) / case.dataset / case.case_id / "stage1_done.json").exists():
            n_skip += 1
            log.info("[%s/%s] Stage 1 not done in %s, skipping", case.dataset, case.case_id, from_root)
            continue
        if summary.is_done(cfg, case) and not args.overwrite:
            n_skip += 1
            log.info("[%s/%s] already rebuilt, skipping", case.dataset, case.case_id)
            continue
        try:
            summary.append_summary(results_root, rebuild_case(cfg, Path(from_root), case))
            n_ok += 1
        except Exception as e:  # keep the batch going; the case stays "not done" and is retried next run
            n_fail += 1
            log.error("[%s/%s] rebuild FAILED: %s\n%s", case.dataset, case.case_id, summary.root_cause(e),
                      traceback.format_exc())
            summary.append_summary(results_root, {"dataset": case.dataset, "case_id": case.case_id,
                                                  "status": "failed", "error": summary.root_cause(e)})
    log.info("finished: %d rebuilt, %d skipped, %d failed. Log: %s", n_ok, n_skip, n_fail, log_file)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
