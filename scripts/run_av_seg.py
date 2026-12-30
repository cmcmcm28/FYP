"""Stage 1 runner, method 3 of 3: artery/vein separation with Simple_AV_seg (GPU), for every case that
scripts/run_stage1.py (TotalSegmentator) has finished.

Read this file top to bottom: main() is the batch (config -> GPU check -> cases -> loop) and
process_case() is the list of steps for one case. Each step lives in src/common/ or src/stage1/:
    1 totalseg_inputs.py run_stage1.py done? lung mask there? find the CT (path_map / rebuild)
    2 av_separation.py   the author's steps (RED-CNN, first pass, crop, GPU Frangi, MedNeXt) -> logits
    3 io.py              logits (float) and masks (logit > 0.5, the author's cut-off) with the CT's header
    4 qc2_methods.py     QC: technical (rerun) vs quality flags, artery/vein overlap. Never stops the run.
    5 method_records.py  av_done.json (written last), results/av_simple_av_seg_summary.csv
Needs a CUDA GPU (stops with a clear message if there is none) and the extra packages in
requirements-avseg.txt. Settings: "simple_av_seg" block of the config.

Output per case: results/<dataset>/<case>/av/simple_av_seg/
    artery.nii.gz, vein.nii.gz               masks (0/1), logit > mask_threshold (author: 0.5)
    artery_logit.nii.gz, vein_logit.nii.gz   the network's output before the cut-off (float32);
                                             0 outside the crop box and in a dropped slice
    qc.json, qc.csv, av_seg.log, av_done.json
With --no-red-cnn the folder is av/simple_av_seg_no_redcnn/ (Tier 1 variant).

Examples (project root, venv active, on a GPU node):
    python scripts/run_av_seg.py --dataset hipas --case 107
    python scripts/run_av_seg.py --dataset hipas --case 107 --no-red-cnn
    python scripts/run_av_seg.py --dataset hipas --case-index 5 --repo-dir /path/Simple_AV_seg --weights-dir /path/Simple_HiPaS
    python scripts/run_av_seg.py --dataset hipas --list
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
from src.stage1.step2_segment import av_separation, totalseg_inputs
from src.stage1.step3_qc import qc2_methods

log = logging.getLogger("run_av_seg")

DONE_NAME = "av_done.json"
SUMMARY_CSV = "av_simple_av_seg_summary.csv"
CSV_COLUMNS = ["time", "dataset", "case_id", "status", "red_cnn", "seconds", "mask_threshold", "artery_ml", "vein_ml",
               "overlap_ml", "artery_percent_of_lung", "vein_percent_of_lung", "last_slice_dropped", "reoriented",
               "gpu_peak_memory_gb", "qc_passed", "qc_needs_rerun", "qc_technical_flags", "qc_quality_flags",
               "ct_found_by", "repo_commit", "error"]
LIST_COLUMNS = ("qc_technical_flags", "qc_quality_flags")
MASKS = ("artery", "vein")
LOGITS = ("artery_logit", "vein_logit")


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 1, method 3 of 3: Simple_AV_seg artery/vein separation (GPU)")
    ap.add_argument("--config", help="YAML config (default: configs/default.yaml)")
    ap.add_argument("--raw-root", help="override paths.raw_root")
    ap.add_argument("--results-root", help="override paths.results_root")
    ap.add_argument("--converted-root", help="override paths.converted_root")
    ap.add_argument("--dataset", default="all", help="parse2022 | hipas | airrc | all")
    ap.add_argument("--ct-dir", help="override datasets.hipas.layout.ct_dir (as for run_stage1.py)")
    ap.add_argument("--case", help="process a single case id, e.g. PA000053 or 107")
    ap.add_argument("--case-index", type=int, help="process the N-th case (0-based) of the selection; for SLURM arrays")
    ap.add_argument("--repo-dir", help="override simple_av_seg.repo_dir (the author's git clone)")
    ap.add_argument("--weights-dir", help="override simple_av_seg.weights_dir (unzipped Zenodo weights)")
    ap.add_argument("--no-red-cnn", action="store_true", help="skip RED-CNN denoising (Tier 1 variant; own folder)")
    ap.add_argument("--overwrite", action="store_true", default=None, help="redo cases that are already done")
    ap.add_argument("--list", action="store_true", help="list selected cases and exit")
    return ap.parse_args()


def versions(model: av_separation.SimpleAVSeg) -> dict:
    import torch
    v = method_records.base_versions(("torch", "monai"))
    v.update({"cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(), "gpu": model.gpu_name,
              "simple_av_seg_commit": model.commit, "simple_av_seg_repo_modified": model.repo_modified})
    return v


# ----------------------------------------------------------------------------
# One case
# ----------------------------------------------------------------------------
def process_case(cfg: dict, case: prepare.Case, model: av_separation.SimpleAVSeg, overwrite: bool = False) -> dict:
    """Simple_AV_seg for one case. Returns its record (also saved as av_done.json)."""
    st = model.st
    case_dir = summary.case_dir_for(cfg, case)
    out_dir = case_dir / "av" / st.output_folder
    if method_records.is_done(out_dir, DONE_NAME) and not overwrite:
        log.info("[%s/%s] %s already done, skipping", case.dataset, case.case_id, st.output_folder)
        return method_records.load_done(out_dir, DONE_NAME)
    method_records.start_out_dir(out_dir, overwrite)

    with summary.case_log(out_dir, "av_seg"):
        t0 = time.time()
        log.info("[%s/%s] Simple_AV_seg (red_cnn=%s) -> %s", case.dataset, case.case_id, st.red_cnn, out_dir)
        # 1 TotalSegmentator results (the lung mask is only used by the QC; the method finds its own lung)
        inp = totalseg_inputs.load_stage1_inputs(cfg, case, case_dir, ["lung_whole"])
        hu = np.asanyarray(inp.ct.dataobj)          # the stored HU array (HiPaS: as in the .npz)
        # 2 the author's steps -> logits on the CT grid
        artery_logit, vein_logit, info = model.run(hu, inp.ct.affine)
        log.info("  done in %.0f s (first pass %s s, second pass %s s, RED-CNN %s s); GPU peak %.1f GB; "
                 "last slice dropped: %s; reoriented from %s: %s", info["seconds_total"], info["seconds_first_pass"],
                 info["seconds_second_pass"], info.get("seconds_red_cnn", "-"), info["gpu_peak_memory_gb"],
                 info["last_slice_dropped"], info["input_axcodes"], info["reoriented"])
        # 3 save: logits (float) and the author's masks (logit > 0.5)
        io.save_float_like(artery_logit, inp.ct, out_dir / "artery_logit.nii.gz")
        io.save_float_like(vein_logit, inp.ct, out_dir / "vein_logit.nii.gz")
        artery, vein = av_separation.masks_from_logits(artery_logit, vein_logit, st.mask_threshold)
        io.save_mask_like(artery, inp.ct, out_dir / "artery.nii.gz")
        io.save_mask_like(vein, inp.ct, out_dir / "vein.nii.gz")
        # 4 QC on the files as saved. No "outside the lung" flag: the method also labels the central
        # (extra-pulmonary) arteries and veins, which lie outside the lung mask by design.
        qcfg = cfg["qc_stage2"]
        qc = qc2_methods.run_qc(out_dir, case_dir, inp.ct, list(MASKS), {n: None for n in LOGITS}, qcfg,
                              qcfg["av_percent_of_lung"], flag_outside_lung=False)
        qc2_methods.add_overlap_check(qc, out_dir, "artery", "vein", qcfg["av_max_overlap_percent"])
        qc2_methods.save_qc(qc, out_dir)
        # 5 record, written last
        files = {r["file"]: r for r in qc["files"]}
        record = {
            "dataset": case.dataset, "case_id": case.case_id, "status": "done", "method": "simple_av_seg",
            "seconds": round(time.time() - t0, 1), "red_cnn": st.red_cnn, "mask_threshold": st.mask_threshold,
            "settings": st.as_record(), "cudnn": av_separation.cudnn_record(), "processing": info,
            "repo_commit": model.commit, "repo_matches_checked_commit": model.commit == st.expected_commit,
            "ct_nifti": str(inp.ct_path), "ct_found_by": inp.ct_found_by,
            "artery_ml": files.get("artery", {}).get("volume_ml"), "vein_ml": files.get("vein", {}).get("volume_ml"),
            "artery_percent_of_lung": files.get("artery", {}).get("percent_of_lung_volume"),
            "vein_percent_of_lung": files.get("vein", {}).get("percent_of_lung_volume"),
            "overlap_ml": qc["overlap"]["volume_ml"],
            "last_slice_dropped": info["last_slice_dropped"], "reoriented": info["reoriented"],
            "gpu_peak_memory_gb": info["gpu_peak_memory_gb"],
            "qc_passed": qc["passed"], "qc_needs_rerun": qc["needs_rerun"],
            "qc_technical_flags": qc["technical_flags"], "qc_quality_flags": qc["quality_flags"],
            "outputs": {n: str(out_dir / f"{n}.nii.gz") for n in (*MASKS, *LOGITS)},
            "versions": versions(model),
        }
        method_records.write_done(out_dir, DONE_NAME, record)
        log.info("[%s/%s] done in %.0f s: artery %s mL, vein %s mL, overlap %s mL", case.dataset, case.case_id,
                 record["seconds"], record["artery_ml"], record["vein_ml"], record["overlap_ml"])
        return record


# ----------------------------------------------------------------------------
# Batch
# ----------------------------------------------------------------------------
def main() -> None:
    args = parse_args()
    cfg = apply_overrides(load_config(args.config), args.raw_root, args.results_root, args.converted_root)
    if args.ct_dir:
        cfg["datasets"]["hipas"]["layout"]["ct_dir"] = args.ct_dir
    st = av_separation.settings_from_config(cfg["simple_av_seg"], cfg["paths"]["project_root"], args.repo_dir,
                                            args.weights_dir, False if args.no_red_cnn else None)
    cases = prepare.select_cases(cfg, args.dataset, args.case, args.case_index)
    if args.list:
        for i, c in enumerate(cases):
            cdir = summary.case_dir_for(cfg, c)
            state = " ".join(f"{f}:done" for f in (av_separation.OUTPUT_FOLDER, av_separation.OUTPUT_FOLDER_NO_RED)
                             if method_records.is_done(cdir / "av" / f, DONE_NAME))
            print(f"{i:4d}  {c.dataset:10} {c.case_id:10} {'stage1:done' if summary.is_done(cfg, c) else '':12} {state}")
        return

    overwrite = cfg["run"]["overwrite"] if args.overwrite is None else args.overwrite
    results_root = cfg["paths"]["results_root"]
    log_file = summary.setup_run_logging(results_root, "av_seg")
    out_dirs = {(c.dataset, c.case_id): summary.case_dir_for(cfg, c) / "av" / st.output_folder for c in cases}
    todo = [c for c in cases if overwrite or not method_records.is_done(out_dirs[(c.dataset, c.case_id)], DONE_NAME)]
    n_skip = len(cases) - len(todo)
    for c in cases:
        if c not in todo:
            log.info("[%s/%s] %s already done, skipping", c.dataset, c.case_id, st.output_folder)
    if not todo:
        log.info("nothing to do: %d case(s) already done. Log: %s", n_skip, log_file)
        return

    # Load the author's code and networks once; stop here (not per case) if there is no GPU or a file is missing.
    try:
        model = av_separation.SimpleAVSeg(st)
    except (av_separation.GPUNotAvailable, FileNotFoundError) as e:
        log.error("%s", e)
        sys.exit(2)
    log.info("software versions: %s", json.dumps(versions(model)))
    log.info("settings: %s", json.dumps(st.as_record()))
    log.info("results_root: %s | %d case(s) to run, %d already done | overwrite=%s", results_root, len(todo),
             n_skip, overwrite)

    n_ok = n_fail = 0
    for case in todo:
        try:
            record = process_case(cfg, case, model, overwrite=overwrite)
            method_records.append_csv(results_root / SUMMARY_CSV, CSV_COLUMNS, record, LIST_COLUMNS)
            n_ok += 1
        except Exception as e:  # keep the batch going; the failed case stays "not done" and is retried next run
            n_fail += 1
            log.error("[%s/%s] Simple_AV_seg FAILED: %s\n%s", case.dataset, case.case_id, summary.root_cause(e),
                      traceback.format_exc())
            method_records.append_csv(results_root / SUMMARY_CSV, CSV_COLUMNS,
                                      {"dataset": case.dataset, "case_id": case.case_id, "status": "failed",
                                       "red_cnn": st.red_cnn, "error": summary.root_cause(e)}, LIST_COLUMNS)
            try:
                import torch
                torch.cuda.empty_cache()   # a GPU out-of-memory error should not spoil the next case
            except Exception:
                pass

    log.info("finished: %d done, %d skipped, %d failed. Log: %s", n_ok, n_skip, n_fail, log_file)
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
