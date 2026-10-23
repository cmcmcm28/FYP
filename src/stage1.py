"""Stage 1 for one case: prepare CT -> TotalSegmentator -> derived masks -> QC.

Used by both scripts/run_stage1.py (batch / cluster) and the notebooks, so the
processing logic lives in exactly one place.

Output layout, per case:
    results/<dataset>/<case_id>/
        ct_metadata.json       geometry of the input CT + where it came from
        totalseg_raw/<task>/   untouched TotalSegmentator outputs (one file per class)
        masks/                 Stage 1 masks, all with the CT's affine/header
        candidate_av/          new lung_vessels model's artery/vein/airway output (for later A/V stage)
        qc.json, qc.csv        quality checks
        stage1.log             log for this case
        stage1_done.json       written last; its presence means the case is finished
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path

from . import io, masks, qc, totalseg_runner

log = logging.getLogger(__name__)


def case_dir_for(cfg: dict, case: io.Case) -> Path:
    return cfg["paths"]["results_root"] / case.dataset / case.case_id


def is_done(cfg: dict, case: io.Case) -> bool:
    return (case_dir_for(cfg, case) / "stage1_done.json").exists()


def prepare_case(cfg: dict, case: io.Case) -> io.Case:
    """Return a NIfTI version of the case. Non-NIfTI data is converted into converted_root."""
    if case.fmt == "nifti":
        return case
    if case.dataset == "hipas":
        dcfg = cfg["datasets"]["hipas"]
        table = io.load_spacing_table(cfg["paths"]["project_root"] / dcfg["spacing_csv"])
        if case.case_id not in table:
            raise KeyError(f"no spacing for HiPaS case {case.case_id} in {dcfg['spacing_csv']}")
        out = cfg["paths"]["converted_root"] / "hipas" / case.case_id
        return io.convert_hipas_case(case, table[case.case_id], out)
    raise ValueError(f"don't know how to convert {case.dataset} ({case.fmt})")


def process_case(cfg: dict, case: io.Case, device: str, fast: bool = False, overwrite: bool = False) -> dict:
    """Run Stage 1 on one case and return its summary (also saved as stage1_done.json)."""
    case_dir = case_dir_for(cfg, case)
    if is_done(cfg, case) and not overwrite:
        log.info("[%s/%s] already done, skipping", case.dataset, case.case_id)
        return json.loads((case_dir / "stage1_done.json").read_text())
    if overwrite and case_dir.exists():
        shutil.rmtree(case_dir)  # only ever our own results folder, never raw data
    case_dir.mkdir(parents=True, exist_ok=True)

    # Per-case log file in addition to the run-level log.
    handler = logging.FileHandler(case_dir / "stage1.log", mode="a")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger().addHandler(handler)
    t0 = time.time()
    try:
        log.info("[%s/%s] start (device=%s, fast=%s)", case.dataset, case.case_id, device, fast)
        nifti_case = prepare_case(cfg, case)
        ct = io.load_nifti(nifti_case.image)
        meta = {
            "dataset": case.dataset, "case_id": case.case_id,
            "source_file": str(case.image), "ct_nifti": str(nifti_case.image),
            "ground_truth": {k: str(v) for k, v in nifti_case.labels.items()},
            **io.image_metadata(ct),
            "affine": ct.affine.round(6).tolist(),
        }
        (case_dir / "ct_metadata.json").write_text(json.dumps(meta, indent=2))
        log.info("  CT shape=%s spacing=%s orientation=%s", meta["shape"], meta["spacing_mm"], meta["orientation"])

        ts = cfg["totalseg"]
        roi = totalseg_runner.validate_roi_subset(ts["total_roi_subset"], "total")
        log.info("  total-task classes used: %s", roi)
        raw = case_dir / "totalseg_raw"
        nthr = ts.get("nr_threads", 1)
        raw_dirs = {"total": totalseg_runner.run_task(nifti_case.image, raw / "total", "total", device, fast, roi, nthr)}
        for task in ts["vessel_tasks"]:
            log.info("  %s classes: %s", task, totalseg_runner.task_classes(task))
            raw_dirs[task] = totalseg_runner.run_task(nifti_case.image, raw / task, task, device, fast, None, nthr)

        written = masks.build_stage1_masks(ct, raw_dirs, case_dir)
        result = qc.run_qc(case_dir, ct, cfg["qc"])
        qc.save_qc(result, case_dir)
        for f in result["flags"]:
            log.warning("  QC flag: %s", f)

        summary = {
            "dataset": case.dataset, "case_id": case.case_id, "status": "done",
            "seconds": round(time.time() - t0, 1), "device": device, "fast": fast,
            "qc_passed": result["passed"], "qc_flags": result["flags"],
            "lung_whole_ml": next((m["volume_ml"] for m in result["masks"] if m["mask"] == "lung_whole"), None),
            "vessels_combined_ml": next((m["volume_ml"] for m in result["masks"] if m["mask"] == "vessels_combined"), None),
            "masks": written, "versions": totalseg_runner.software_versions(),
        }
        # Written last: if anything above failed, the case is not marked done and will be retried.
        (case_dir / "stage1_done.json").write_text(json.dumps(summary, indent=2))
        log.info("[%s/%s] done in %.0f s, QC %s", case.dataset, case.case_id, summary["seconds"],
                 "passed" if result["passed"] else f"{len(result['flags'])} flag(s)")
        return summary
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
