"""Stage 1 runner, method 2 of 3: Frangi vesselness (arteries + veins together), for every case that
scripts/run_stage1.py (TotalSegmentator) has finished.

Read this file top to bottom: main() is the batch (config -> cases -> loop) and process_case()
is the list of steps for one case. Each step lives in src/common/ or src/stage1/:
    1 totalseg_inputs.py run_stage1.py done? lung/airway masks there? find the CT (path_map / rebuild)
    2 frangi.py          crop, HU window, isotropic resampling, vesselness, back to the CT grid
    3 frangi.py          binary mask: threshold, inside the lung, outside the airway exclusion zone
                         (airway_exclusion: none | dilate | model_wall, see configs/default.yaml)
    4 qc2_methods.py     QC: technical (rerun) vs quality flags. Never stops the run, never edits a mask.
    5 method_records.py  frangi_done.json (written last), results/frangi_summary.csv
Runs on the CPU. Settings: "frangi" block of the config (PROVISIONAL values marked there).

Examples (run from the project root, with the venv active):
    # one case, default (scale-normalised) mode -> results/hipas/107/frangi/
    python scripts/run_frangi.py --dataset hipas --case 107
    # plain skimage.filters.frangi for comparison -> results/hipas/107/frangi_skimage/
    python scripts/run_frangi.py --dataset hipas --case 107 --mode skimage
    # both modes
    python scripts/run_frangi.py --dataset hipas --case 107 --mode both
    # new threshold / airway exclusion from the saved vesselness map (seconds, no filtering)
    python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --threshold 0.15
    python scripts/run_frangi.py --dataset hipas --case 107 --rethreshold --airway-exclusion dilate --airway-dilation-mm 1
    # test run with another sigma list, kept apart -> results/hipas/107/frangi_smallsigma/
    python scripts/run_frangi.py --dataset hipas --case 107 --sigmas-mm 0.5 0.75 1.25 2 3 4 --variant smallsigma
    # whole dataset; finished cases are skipped, so re-running resumes a crashed batch
    python scripts/run_frangi.py --dataset hipas
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root, so `src` is a package
from src.common import io, method_records, summary
from src.common.config import apply_overrides, load_config
from src.stage1.step1_prepare import prepare
from src.stage1.step2_segment import frangi, totalseg_inputs
from src.stage1.step3_qc import qc2_methods

log = logging.getLogger("run_frangi")

DONE_NAME = "frangi_done.json"
SUMMARY_CSV = "frangi_summary.csv"
CSV_COLUMNS = ["time", "dataset", "case_id", "status", "mode", "variant", "seconds", "threshold", "gamma",
               "airway_exclusion", "airway_dilation_mm", "vessels_ml", "percent_of_lung", "n_components", "qc_passed",
               "qc_needs_rerun", "qc_technical_flags", "qc_quality_flags", "ct_found_by", "error"]
LIST_COLUMNS = ("qc_technical_flags", "qc_quality_flags")
MASK_NAME, MAP_NAME, EXCLUDED_NAME = "frangi_vessels", "vesselness", "airway_excluded"


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--raw-root", help="override paths.raw_root")
    ap.add_argument("--results-root", help="override paths.results_root")
    ap.add_argument("--converted-root", help="override paths.converted_root")
    ap.add_argument("--dataset", default="all", help="parse2022 | hipas | airrc | all")
    ap.add_argument("--ct-dir", help="override datasets.hipas.layout.ct_dir (as for run_stage1.py)")
    ap.add_argument("--case", help="process a single case id, e.g. PA000053 or 107")
    ap.add_argument("--case-index", type=int, help="process the N-th case (0-based) of the selection; for SLURM arrays")
    ap.add_argument("--mode", choices=[*frangi.MODES, "both"], help="default from config (normalised)")
    ap.add_argument("--rethreshold", action="store_true",
                    help="rebuild the binary mask from the saved vesselness map (no filtering)")
    ap.add_argument("--threshold", type=float, help="override frangi.threshold for the chosen mode")
    ap.add_argument("--airway-exclusion", choices=frangi.AIRWAY_EXCLUSION_MODES,
                    help="override frangi.airway_exclusion (none | dilate | model_wall)")
    ap.add_argument("--airway-dilation-mm", type=float,
                    help="override frangi.airway_dilation_mm (only used with airway_exclusion = dilate)")
    ap.add_argument("--sigmas-mm", type=float, nargs="+", help="override frangi.sigmas_mm (use with --variant)")
    ap.add_argument("--variant", help="name of a test run: output goes to frangi_<variant>/ (or "
                                      "frangi_skimage_<variant>/) so the default result is not overwritten")
    ap.add_argument("--overwrite", action="store_true", default=None, help="redo cases that are already done")
    ap.add_argument("--list", action="store_true", help="list selected cases and exit")
    return ap.parse_args()


# ----------------------------------------------------------------------------
# Steps shared by a full run and a re-threshold
# ----------------------------------------------------------------------------
def make_mask_and_qc(cfg: dict, inp: totalseg_inputs.Stage1Inputs, out_dir: Path, vesselness: np.ndarray,
                     st: frangi.FrangiSettings) -> dict:
    """Steps 3 + 4: binary mask (threshold, lung, airway exclusion), saved; then QC on the saved files."""
    spacing = np.asarray(inp.ct.header.get_zooms()[:3], float)
    lung = totalseg_inputs.load_mask(inp.case_dir, "lung_whole", inp.ct)
    wall = (totalseg_inputs.load_mask(inp.case_dir, frangi.WALL_MASK, inp.ct)
            if st.airway_exclusion == "model_wall" else None)
    excluded = frangi.exclusion_zone(st.airway_exclusion, totalseg_inputs.load_mask(inp.case_dir, "airway", inp.ct),
                                     spacing, st.airway_dilation_mm, wall)
    io.save_mask_like(excluded, inp.ct, out_dir / f"{EXCLUDED_NAME}.nii.gz")
    io.save_mask_like(frangi.binary_mask(vesselness, lung, excluded, st.threshold), inp.ct,
                      out_dir / f"{MASK_NAME}.nii.gz")
    qc = qc2_methods.run_qc(out_dir, inp.case_dir, inp.ct, [MASK_NAME], {MAP_NAME: (0.0, 1.0)}, cfg["qc_stage2"],
                          cfg["qc_stage2"]["frangi_percent_of_lung"], flag_outside_lung=True)
    qc2_methods.save_qc(qc, out_dir)
    return qc


def case_record(case: prepare.Case, inp: totalseg_inputs.Stage1Inputs, st: frangi.FrangiSettings, qc: dict,
                seconds: float, processing: dict, out_dir: Path, history: list | None = None) -> dict:
    """Everything needed to trace the result: settings, inputs, QC, versions. Saved as frangi_done.json."""
    mask = next((r for r in qc["files"] if r["file"] == MASK_NAME), {})
    s1 = inp.stage1_done
    return {
        "dataset": case.dataset, "case_id": case.case_id, "status": "done", "method": "frangi",
        "seconds": round(seconds, 1),
        # The settings that define the mask (also the ones to freeze together after tuning).
        "mode": st.mode, "variant": st.variant, "gamma": st.gamma, "sigmas_mm": st.sigmas_mm, "hu_window": list(st.hu_window),
        "threshold": st.threshold, "alpha": st.alpha, "beta": st.beta,
        "airway_exclusion": st.airway_exclusion, "airway_dilation_mm": st.airway_dilation_mm,
        "settings": st.as_record(), "processing": processing,
        "ct_nifti": str(inp.ct_path), "ct_found_by": inp.ct_found_by,
        "stage1": {"device": s1.get("device"), "fast": s1.get("fast"), "use_roi_subset": s1.get("use_roi_subset"),
                   "TotalSegmentator": (s1.get("versions") or {}).get("TotalSegmentator")},
        "vessels_ml": mask.get("volume_ml"), "percent_of_lung": mask.get("percent_of_lung_volume"),
        "n_components": mask.get("n_components"),
        "qc_passed": qc["passed"], "qc_needs_rerun": qc["needs_rerun"],
        "qc_technical_flags": qc["technical_flags"], "qc_quality_flags": qc["quality_flags"],
        "outputs": {n: str(out_dir / f"{n}.nii.gz") for n in (MAP_NAME, MASK_NAME, EXCLUDED_NAME)},
        "rethreshold_history": history or [],
        "versions": method_records.base_versions(),
    }


# ----------------------------------------------------------------------------
# One case
# ----------------------------------------------------------------------------
def process_case(cfg: dict, case: prepare.Case, st: frangi.FrangiSettings, overwrite: bool = False) -> dict:
    """Frangi for one case (one mode). Returns its record (also saved as frangi_done.json)."""
    case_dir = summary.case_dir_for(cfg, case)
    out_dir = case_dir / frangi.output_folder(st)
    if method_records.is_done(out_dir, DONE_NAME) and not overwrite:
        log.info("[%s/%s] frangi %s already done, skipping", case.dataset, case.case_id, st.mode)
        return method_records.load_done(out_dir, DONE_NAME)
    method_records.start_out_dir(out_dir, overwrite)

    with summary.case_log(out_dir, "frangi"):
        t0 = time.time()
        log.info("[%s/%s] frangi start (mode=%s, gamma=%s, threshold=%s)", case.dataset, case.case_id,
                 st.mode, st.gamma, st.threshold)

        # 1. TotalSegmentator results: done marker, masks, CT on the same grid
        inp = totalseg_inputs.load_stage1_inputs(cfg, case, case_dir, required_masks(st))
        spacing = np.asarray(inp.ct.header.get_zooms()[:3], float)
        ct = np.asanyarray(inp.ct.dataobj)  # HU, as stored (int16 for HiPaS)

        # 2. Vesselness (crop -> HU window -> isotropic -> filter -> back to the CT grid), saved before masking
        lung = totalseg_inputs.load_mask(case_dir, "lung_whole", inp.ct)
        vesselness, processing = frangi.compute_vesselness(ct, spacing, lung, st)
        del ct, lung
        io.save_float_like(vesselness, inp.ct, out_dir / f"{MAP_NAME}.nii.gz")
        processing["filter_seconds"] = round(time.time() - t0, 1)

        # 3 + 4. Binary mask and QC (flags only)
        qc = make_mask_and_qc(cfg, inp, out_dir, vesselness, st)

        # 5. Done marker (written last)
        record = case_record(case, inp, st, qc, time.time() - t0, processing, out_dir)
        method_records.write_done(out_dir, DONE_NAME, record)
        log.info("[%s/%s] frangi %s done in %.0f s: %s mL (%s%% of lung), QC %s", case.dataset, case.case_id,
                 st.mode, record["seconds"], record["vessels_ml"], record["percent_of_lung"],
                 "passed" if qc["passed"] else f"{len(qc['technical_flags'])} technical (rerun) / "
                                               f"{len(qc['quality_flags'])} quality flag(s)")
        return record


def required_masks(st: frangi.FrangiSettings) -> list[str]:
    """TotalSegmentator masks this run reads (the airway-wall mask only for airway_exclusion = model_wall)."""
    return ["lung_whole", "airway"] + ([frangi.WALL_MASK] if st.airway_exclusion == "model_wall" else [])


def rethreshold_case(cfg: dict, case: prepare.Case, st: frangi.FrangiSettings) -> dict:
    """New binary mask from the saved vesselness map with st.threshold / st.airway_exclusion
    (/ st.airway_dilation_mm).
    The filter is not run again; the previous threshold is kept in rethreshold_history."""
    case_dir = summary.case_dir_for(cfg, case)
    out_dir = case_dir / frangi.output_folder(st)
    if not method_records.is_done(out_dir, DONE_NAME):
        raise FileNotFoundError(f"no finished frangi {st.mode} run in {out_dir}: run without --rethreshold first")
    old = method_records.load_done(out_dir, DONE_NAME)
    # These settings made the saved map; re-thresholding cannot change them, so the record keeps
    # the saved map's values (with a warning if the config has changed since).
    for key in ("gamma", "sigmas_mm", "hu_window", "alpha", "beta"):
        current = getattr(st, key)
        if (list(current) if isinstance(current, (list, tuple)) else current) != old[key]:
            log.warning("  config %s=%s differs from the saved map's %s=%s; the saved map's value is kept",
                        key, current, key, old[key])
        setattr(st, key, tuple(old[key]) if key == "hu_window" else old[key])
    with summary.case_log(out_dir, "frangi"):
        t0 = time.time()
        # Records written before airway_exclusion existed always used a dilation.
        old_exclusion = old.get("airway_exclusion", "dilate")
        log.info("[%s/%s] frangi %s re-threshold: threshold %s -> %s, airway exclusion %s (%s mm) -> %s (%s mm)",
                 case.dataset, case.case_id, st.mode, old["threshold"], st.threshold, old_exclusion,
                 old["airway_dilation_mm"], st.airway_exclusion, st.airway_dilation_mm)
        inp = totalseg_inputs.load_stage1_inputs(cfg, case, case_dir, required_masks(st))
        vesselness = np.asanyarray(io.load_nifti(out_dir / f"{MAP_NAME}.nii.gz").dataobj).astype(np.float32)
        qc = make_mask_and_qc(cfg, inp, out_dir, vesselness, st)
        history = old.get("rethreshold_history", []) + [{
            "time": time.strftime("%Y-%m-%d %H:%M:%S"), "previous_threshold": old["threshold"],
            "previous_airway_exclusion": old_exclusion, "previous_airway_dilation_mm": old["airway_dilation_mm"], "previous_vessels_ml": old["vessels_ml"]}]
        record = case_record(case, inp, st, qc, old["seconds"], old["processing"], out_dir, history)
        record["status"] = "rethresholded"
        method_records.write_done(out_dir, DONE_NAME, record)
        log.info("[%s/%s] re-threshold done in %.0f s: %s mL", case.dataset, case.case_id, time.time() - t0,
                 record["vessels_ml"])
        return record


def main() -> None:
    args = parse_args()
    if args.sigmas_mm and not args.variant:
        sys.exit("--sigmas-mm needs --variant NAME, so a test sigma list never overwrites the default result")
    cfg = apply_overrides(load_config(args.config), args.raw_root, args.results_root, args.converted_root)
    if args.airway_dilation_mm is not None:
        # A dilation only means something in dilate mode: imply it, refuse a contradiction.
        if args.airway_exclusion not in (None, "dilate"):
            sys.exit(f"--airway-dilation-mm is only used with --airway-exclusion dilate, not {args.airway_exclusion}")
        args.airway_exclusion = "dilate"
    if args.ct_dir:
        cfg["datasets"]["hipas"]["layout"]["ct_dir"] = args.ct_dir
    cases = prepare.select_cases(cfg, args.dataset, args.case, args.case_index)
    modes = list(frangi.MODES) if args.mode == "both" else [args.mode or cfg["frangi"]["mode"]]
    if args.list:
        for i, c in enumerate(cases):
            cdir = summary.case_dir_for(cfg, c)
            state = " ".join(f"{m}:done" for m in frangi.MODES
                             if method_records.is_done(cdir / frangi.OUTPUT_FOLDERS[m], DONE_NAME))
            print(f"{i:4d}  {c.dataset:10} {c.case_id:10} {'stage1:done' if summary.is_done(cfg, c) else '':12} {state}")
        return

    overwrite = cfg["run"]["overwrite"] if args.overwrite is None else args.overwrite
    results_root = cfg["paths"]["results_root"]
    log_file = summary.setup_run_logging(results_root, "frangi")
    log.info("software versions: %s", json.dumps(method_records.base_versions()))
    log.info("results_root: %s | %d case(s) | modes=%s overwrite=%s rethreshold=%s", results_root, len(cases),
             modes, overwrite, args.rethreshold)

    n_ok = n_fail = n_skip = 0
    for mode in modes:
        def settings():
            return frangi.settings_from_config(cfg["frangi"], mode, args.threshold, args.airway_dilation_mm,
                                               args.sigmas_mm, args.variant, args.airway_exclusion)
        st_template = settings()
        log.info("frangi settings (%s): %s", mode, json.dumps(st_template.as_record()))
        for case in cases:
            st = settings()
            out_dir = summary.case_dir_for(cfg, case) / frangi.output_folder(st)
            if not args.rethreshold and method_records.is_done(out_dir, DONE_NAME) and not overwrite:
                n_skip += 1
                log.info("[%s/%s] frangi %s already done, skipping", case.dataset, case.case_id, mode)
                continue
            try:
                record = (rethreshold_case(cfg, case, st) if args.rethreshold
                          else process_case(cfg, case, st, overwrite=overwrite))
                method_records.append_csv(results_root / SUMMARY_CSV, CSV_COLUMNS, record, LIST_COLUMNS)
                n_ok += 1
            except Exception as e:  # keep the batch going; the failed case stays "not done" and is retried next run
                n_fail += 1
                log.error("[%s/%s] frangi %s FAILED: %s\n%s", case.dataset, case.case_id, mode, summary.root_cause(e),
                          traceback.format_exc())
                method_records.append_csv(results_root / SUMMARY_CSV, CSV_COLUMNS,
                                          {"dataset": case.dataset, "case_id": case.case_id, "status": "failed",
                                           "mode": mode, "variant": args.variant, "error": summary.root_cause(e)}, LIST_COLUMNS)

    log.info("finished: %d done, %d skipped, %d failed. Log: %s", n_ok, n_skip, n_fail, log_file)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
