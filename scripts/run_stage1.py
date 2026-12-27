"""Stage 1 runner, method 1 of 3: preparation, QC 1, TotalSegmentator masks and QC 2 for every case.

The other two Stage 1 methods run after this one: scripts/run_frangi.py and scripts/run_av_seg.py.
The name "stage1" (this script, stage1_done.json, stage1_summary.csv, the logs) covers this part only.

Read this file top to bottom: main() is the batch (config -> cases -> loop) and
process_case() is the list of steps for one case. Each step lives in its own file in
src/common/ or src/stage1/ (the numbers are this script's own steps, as in its log, not the folder numbers):
    1 prepare.py          find cases, convert HiPaS .npz to NIfTI, record CT metadata
    2 qc1_input.py        QC 1: checks on the prepared CT and labels (flag points to preparation)
    3+4 totalseg_runner.py  TotalSegmentator: anatomy ("total") and lung vessels
      masks.py            combine model outputs into lung / airway / vessel masks
    5 qc2_masks.py        QC 2: checks on the saved masks; technical (rerun) vs quality flags.
                          Then qc1_input.py's "QC 1 checks that need masks" (coverage, orientation)
                          QC flags never stop the run and never edit a mask.
    6 summary.py          done marker, logs, results/stage1_summary.csv

Examples (run from the project root, with the venv active):
    # one case, quick CPU test
    python scripts/run_stage1.py --dataset parse2022 --case PA000053 --fast
    # whole dataset; finished cases are skipped, so re-running resumes a crashed batch
    python scripts/run_stage1.py --dataset all
    # SLURM job array: one case per array task
    python scripts/run_stage1.py --dataset all --case-index $SLURM_ARRAY_TASK_ID
    # list the cases and their index numbers
    python scripts/run_stage1.py --dataset all --list
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src` is a package
from src.common import io, summary
from src.common.config import apply_overrides, load_config
from src.stage1.step1_prepare import prepare, qc1_input
from src.stage1.step2_segment import masks, totalseg_runner
from src.stage1.step3_qc import qc2_masks

log = logging.getLogger("run_stage1")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--raw-root", help="override paths.raw_root")
    ap.add_argument("--results-root", help="override paths.results_root")
    ap.add_argument("--converted-root", help="override paths.converted_root")
    ap.add_argument("--dataset", default="all", help="parse2022 | hipas | airrc | all")
    ap.add_argument("--ct-dir", help="override datasets.hipas.layout.ct_dir (the one HiPaS CT folder read this run), "
                                     "e.g. 'CT Scan/Enhanced Scan (Consistent with CTPA)/CTPA (Exact PARSE match)'")
    ap.add_argument("--case", help="process a single case id, e.g. PA000053 or 107")
    ap.add_argument("--case-index", type=int, help="process the N-th case (0-based) of the selection; for SLURM arrays")
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], help="default from config (auto)")
    ap.add_argument("--fast", action="store_true", default=None, help="3 mm 'total' model (quick tests only)")
    ap.add_argument("--no-roi-subset", dest="use_roi_subset", action="store_false", default=None,
                    help="run 'total' without roi_subset (sets totalseg.use_roi_subset=false; needed on UM DICC)")
    ap.add_argument("--overwrite", action="store_true", default=None, help="redo cases that are already done")
    ap.add_argument("--list", action="store_true", help="list selected cases and exit")
    return ap.parse_args()


def process_case(cfg: dict, case: prepare.Case, device: str, fast: bool = False, overwrite: bool = False,
                 use_roi_subset: bool | None = None) -> dict:
    """Preparation, TotalSegmentator, masks and QC for one case. Returns its summary (also saved as stage1_done.json).
    use_roi_subset=None takes totalseg.use_roi_subset from the config (default true)."""
    if use_roi_subset is None:
        use_roi_subset = cfg["totalseg"].get("use_roi_subset", True)
    case_dir = summary.case_dir_for(cfg, case)
    if summary.is_done(cfg, case) and not overwrite:
        log.info("[%s/%s] already done, skipping", case.dataset, case.case_id)
        return summary.load_done(case_dir)
    summary.start_case_dir(case_dir, overwrite)

    with summary.case_log(case_dir):
        t0 = time.time()
        steps = summary.StepTimer()  # logs "step ... finished at hh:mm:ss (took N s)" after each step
        log.info("[%s/%s] start (device=%s, fast=%s, use_roi_subset=%s)", case.dataset, case.case_id, device, fast,
                 use_roi_subset)

        # 1. Prepare: NIfTI CT (HiPaS converted) + metadata
        nifti_case = prepare.prepare_case(cfg, case)
        ct = io.load_nifti(nifti_case.image)
        meta = prepare.write_ct_metadata(case, nifti_case, ct, case_dir)
        log.info("  CT shape=%s spacing=%s orientation=%s", meta["shape"], meta["spacing_mm"], meta["orientation"])
        steps.done("1 prepare")

        # 2. QC 1 on the prepared CT and labels (flags only, never stops the run)
        qc1 = qc1_input.run_qc1(cfg, case, nifti_case, ct, case_dir)
        steps.done("2 QC 1")

        # 3+4. TotalSegmentator: anatomy ("total") and lung vessels
        raw_dirs = totalseg_runner.run_all_tasks(cfg["totalseg"], nifti_case.image, case_dir / "totalseg_raw",
                                                 device, fast, use_roi_subset)
        steps.done("3+4 TotalSegmentator")

        # Derived masks: lungs, airway, vessels
        written = masks.build_stage1_masks(ct, raw_dirs, case_dir)
        steps.done("derived masks")

        # 5. QC 2 on the saved masks (flags only), then the QC 1 checks that need masks
        qc2 = qc2_masks.run_qc2(case_dir, ct, cfg["qc2"], totalseg_runner.expected_outputs(cfg["totalseg"]))
        qc2_masks.save_qc2(qc2, case_dir)
        qc1 = qc1_input.run_mask_checks(cfg, ct, case_dir, qc1)
        steps.done("5 QC 2 + QC 1 mask checks")

        # 6. Summary + done marker (written last)
        result = summary.write_case_summary(case, case_dir, device, fast, time.time() - t0, qc1, qc2, written,
                                            use_roi_subset, steps)
        steps.done("6 summary")
        log.info("[%s/%s] done in %.0f s, QC 1 %s, QC 2 %s", case.dataset, case.case_id, result["seconds"],
                 "passed" if qc1["passed"] else f"{len(qc1['flags'])} flag(s)",
                 "passed" if qc2["passed"] else f"{len(qc2['technical_flags'])} technical (rerun) / "
                                                f"{len(qc2['quality_flags'])} quality flag(s)")
        return result


def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.raw_root, args.results_root, args.converted_root)
    if args.ct_dir:  # HiPaS CTs are split into folders by contrast; only one is read per run
        cfg["datasets"]["hipas"]["layout"]["ct_dir"] = args.ct_dir
    cases = prepare.select_cases(cfg, args.dataset, args.case, args.case_index)
    if args.list:
        for i, c in enumerate(cases):
            print(f"{i:4d}  {c.dataset:10} {c.case_id:10} {'done' if summary.is_done(cfg, c) else ''}")
        return

    fast = cfg["totalseg"]["fast"] if args.fast is None else args.fast
    use_roi_subset = cfg["totalseg"].get("use_roi_subset", True) if args.use_roi_subset is None else args.use_roi_subset
    overwrite = cfg["run"]["overwrite"] if args.overwrite is None else args.overwrite
    results_root = cfg["paths"]["results_root"]
    log_file = summary.setup_run_logging(results_root)
    device = totalseg_runner.resolve_device(args.device or cfg["totalseg"]["device"])

    # Versions go at the top of every run log so results can be traced to exact software.
    log.info("software versions: %s", json.dumps(totalseg_runner.software_versions()))
    log.info("raw_root (read-only): %s", cfg["paths"]["raw_root"])
    log.info("results_root: %s | %d case(s) | device=%s fast=%s use_roi_subset=%s overwrite=%s",
             results_root, len(cases), device, fast, use_roi_subset, overwrite)
    if fast:
        log.warning("fast mode: 'total' masks are lower resolution; use only for testing")

    n_ok = n_fail = n_skip = 0
    for case in cases:
        if summary.is_done(cfg, case) and not overwrite:
            n_skip += 1
            log.info("[%s/%s] already done, skipping", case.dataset, case.case_id)
            continue
        try:
            summary.append_summary(results_root, process_case(cfg, case, device, fast=fast, overwrite=overwrite,
                                                               use_roi_subset=use_roi_subset))
            n_ok += 1
        except Exception as e:  # keep the batch going; the failed case stays "not done" and is retried next run
            n_fail += 1
            log.error("[%s/%s] FAILED: %s\n%s", case.dataset, case.case_id, summary.root_cause(e), traceback.format_exc())
            summary.append_summary(results_root, {"dataset": case.dataset, "case_id": case.case_id,
                                                  "status": "failed", "error": summary.root_cause(e)})

    log.info("finished: %d done, %d skipped, %d failed. Log: %s", n_ok, n_skip, n_fail, log_file)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
