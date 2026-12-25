#!/bin/bash
# SLURM template for Stage 2b (Simple_AV_seg, GPU): one job (or one array task) = one CT case.
# Same layout as scripts/slurm_stage1.sh; edit the lines marked TODO the same way.
#
# Before the first job (project root, login node, internet needed):
#   bash scripts/check_avseg_install.sh       # DRY RUN: would MONAI change torch/numpy/nibabel in ~/envs/fyp?
#   ~/envs/fyp/bin/pip install -r requirements-avseg.txt   # only if the verdict is SAFE; otherwise a
#                                             # separate env (guide section 8.5) and VENV=<that env>
#   bash scripts/download_avseg.sh            # author's code + weights -> external/ (or pass a folder)
# Stage 1 must be done for the case (the QC uses its lung mask).
#
# FIRST: the equivalence test on one HiPaS case (our wrapper vs the author's prediction.py):
#   sbatch --export=ALL,CASE=107,EQUIV=1 scripts/slurm_av_seg.sh
#   -> prints PASS/FAIL; details in <results>/_equivalence/hipas_107/equivalence.json
# One case:
#   sbatch --export=ALL,CASE=107 scripts/slurm_av_seg.sh
# RED-CNN off (Tier 1 variant, own folder):
#   sbatch --export=ALL,CASE=107,NO_RED=1 scripts/slurm_av_seg.sh
# Whole dataset as a job array:
#   python scripts/run_av_seg.py --dataset hipas --list
#   sbatch --array=0-100 scripts/slurm_av_seg.sh

#SBATCH --job-name=fyp_avseg
#SBATCH --partition=gpu-v100s        # UM DICC partition with V100S GPUs (32 GB each)
#SBATCH --gpus=1                     # GPU memory needed: NOT MEASURED YET (guess >= 16 GB, so a 32 GB V100S
                                     # should be enough); av_done.json records the peak after the first run.
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G                    # CPU RAM: a 512x512x334 CT needs a few GB (logits are float64 at one point)
#SBATCH --time=01:00:00              # guess (not measured); the equivalence test runs the method twice
#SBATCH --output=logs/avseg_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"               # submit from the project root

DATASET="${DATASET:-hipas}"
CASE="${CASE:-}"                     # case id, e.g. 107; empty = use the array index
CT_DIR="${CT_DIR:-}"                 # as in slurm_stage1.sh
EQUIV="${EQUIV:-}"                   # 1 = run the equivalence test instead of the pipeline
NO_RED="${NO_RED:-}"                 # 1 = RED-CNN off
# TODO: where download_avseg.sh put the author's code and weights
AVSEG_REPO="${AVSEG_REPO:-external/Simple_AV_seg}"
AVSEG_WEIGHTS="${AVSEG_WEIGHTS:-external/Simple_HiPaS}"

# Python environment: ~/envs/fyp, or a separate one for MONAI, e.g. --export=ALL,VENV=$HOME/envs/fyp-avseg
VENV="${VENV:-$HOME/envs/fyp}"
# TODO: load your cluster's Python/CUDA modules if the env needs them.
# module load python/3.10 cuda/12.1
# The env's Python is called by its full path (not `source activate` + `python`), so the job can never
# pick up another Python from the module system or PATH.
PY="$VENV/bin/python"
[[ -x "$PY" ]] || { echo "no Python at $PY (set VENV=...)"; exit 2; }
"$PY" -c "import torch, monai; print('torch', torch.__version__, 'monai', monai.__version__)"
nvidia-smi || true                   # shows the GPU and its memory in the log

COMMON=(--dataset "$DATASET" --repo-dir "$AVSEG_REPO" --weights-dir "$AVSEG_WEIGHTS"
        --raw-root "/path/to/Dataset" --results-root "/path/to/results")   # TODO: cluster paths, as for Stage 1
if [[ -n "$CT_DIR" ]]; then
    COMMON+=(--ct-dir "$CT_DIR")
fi
if [[ -n "$NO_RED" ]]; then
    COMMON+=(--no-red-cnn)
fi

if [[ -n "$EQUIV" ]]; then
    "$PY" tests/avseg_equivalence.py --case "${CASE:?EQUIV=1 needs CASE=<id>}" "${COMMON[@]}"
    exit $?
fi

if [[ -n "$CASE" ]]; then
    SELECT=(--case "$CASE")
else
    SELECT=(--case-index "${SLURM_ARRAY_TASK_ID:?submit with --array, or set CASE=<id>}")
fi
"$PY" scripts/run_av_seg.py "${SELECT[@]}" "${COMMON[@]}"
