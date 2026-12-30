#!/bin/bash -l
# SLURM job for Stage 1, method 3 of 3 (Simple_AV_seg, GPU) on UM DICC: one job (or one array task) = one CT case.
# Paths and layout follow the TotalSegmentator (run_stage1.py) job actually used on DICC (~/fyp/jobs/stage1_hipas.sh).
# Submit from anywhere: the job changes to the code folder ~/fyp/code itself.
#
# Before the first job (project root, login node, internet needed):
#   bash scripts/check_avseg_install.sh       # DRY RUN: would MONAI change torch/numpy/nibabel in ~/envs/fyp?
#   ~/envs/fyp/bin/pip install -r requirements-avseg.txt   # only if the verdict is SAFE; otherwise a
#                                             # separate env (guide section 8.5) and VENV=<that env>
#   bash scripts/download_avseg.sh            # author's code + weights -> external/ (or pass a folder)
# run_stage1.py (TotalSegmentator) must be done for the case (the QC uses its lung mask).
#
# FIRST: the equivalence test on one HiPaS case (our wrapper vs the author's prediction.py):
#   sbatch --export=ALL,CASE=107,EQUIV=1 scripts/slurm_av_seg.sh
#   -> prints PASS/FAIL; details in $RESULTS/_equivalence/hipas_107/equivalence.json
# One case:
#   sbatch --export=ALL,CASE=107 scripts/slurm_av_seg.sh
# RED-CNN off (Tier 1 variant, own folder):
#   sbatch --export=ALL,CASE=107,NO_RED=1 scripts/slurm_av_seg.sh
# Whole dataset as a job array:
#   ~/envs/fyp/bin/python scripts/run_av_seg.py --dataset hipas --list --raw-root /scr/user/chinming/fyp_data/Dataset \
#       --results-root /home/user/chinming/fyp/results/stage1_fullres_noroi
#   sbatch --array=0-100 scripts/slurm_av_seg.sh

#SBATCH --job-name=fyp_avseg
#SBATCH --partition=gpu-v100s        # UM DICC partition with V100S GPUs (32 GB each)
#SBATCH --gpus=1                     # GPU memory needed: NOT MEASURED YET (guess >= 16 GB, so a 32 GB V100S
                                     # should be enough); av_done.json records the peak after the first run.
#SBATCH --ntasks=4                   # as in the TotalSegmentator job
#SBATCH --mem=32G                    # CPU RAM: a 512x512x334 CT needs a few GB (logits are float64 at one point)
#SBATCH --time=01:00:00              # guess (not measured); the equivalence test runs the method twice
#SBATCH --output=/home/user/chinming/fyp/logs/%x_%j.out    # as in the TotalSegmentator job
#SBATCH --error=/home/user/chinming/fyp/logs/%x_%j.err

set -euo pipefail
cd ~/fyp/code                        # the repo on DICC (as in the TotalSegmentator job)

DATASET="${DATASET:-hipas}"
CASE="${CASE:-}"                     # case id, e.g. 107; empty = use the array index
CT_DIR="${CT_DIR:-}"                 # as in slurm_stage1.sh
EQUIV="${EQUIV:-}"                   # 1 = run the equivalence test instead of the pipeline
NO_RED="${NO_RED:-}"                 # 1 = RED-CNN off
# Where download_avseg.sh put the author's code and weights (relative to ~/fyp/code; its default)
AVSEG_REPO="${AVSEG_REPO:-external/Simple_AV_seg}"
AVSEG_WEIGHTS="${AVSEG_WEIGHTS:-external/Simple_HiPaS}"

# Python environment: ~/envs/fyp, or a separate one for MONAI, e.g. --export=ALL,VENV=$HOME/envs/fyp-avseg
VENV="${VENV:-$HOME/envs/fyp}"
# No module loads: the TotalSegmentator job runs ~/envs/fyp/bin/python without any.
# The env's Python is called by its full path (not `source activate` + `python`), so the job can never
# pick up another Python from the module system or PATH.
PY="$VENV/bin/python"
[[ -x "$PY" ]] || { echo "no Python at $PY (set VENV=...)"; exit 2; }
source scripts/dicc_node_setup.sh    # avoids the NumPy crash on the GPU nodes; no core files
"$PY" -c "import torch, monai; print('torch', torch.__version__, 'monai', monai.__version__)"
echo "=== case ${CASE:-array ${SLURM_ARRAY_TASK_ID:-?}} | ct_dir: ${CT_DIR:-default} | commit: $(git log -1 --oneline)"
nvidia-smi || true                   # shows the GPU and its memory in the log

# DICC data paths, the same as the TotalSegmentator job. RESULTS is its results folder: Simple_AV_seg
# reads each case's TotalSegmentator lung mask there and writes into <case>/av/ next to it.
RAW_ROOT="/scr/user/chinming/fyp_data/Dataset"
CONVERTED_ROOT="/scr/user/chinming/fyp_data/converted"
RESULTS="${RESULTS:-/home/user/chinming/fyp/results/stage1_fullres_noroi}"

COMMON=(--dataset "$DATASET" --repo-dir "$AVSEG_REPO" --weights-dir "$AVSEG_WEIGHTS"
        --raw-root "$RAW_ROOT" --converted-root "$CONVERTED_ROOT" --results-root "$RESULTS")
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
