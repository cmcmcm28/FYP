#!/bin/bash -l
# The 10 development cases (split = dev in configs/dev_cases.csv) on UM DICC, one array task per case.
#   sbatch --export=ALL,STEP=stage1 scripts/slurm_dev_set.sh     # 1st: TotalSegmentator (run_stage1.py)
#   sbatch --export=ALL,STEP=avseg  scripts/slurm_dev_set.sh     # 2nd: Simple_AV_seg (needs STEP=stage1 done)
# Both write to one new results folder, so all 10 cases come from the same code version.
#SBATCH --job-name=fyp_dev
#SBATCH --partition=gpu-v100s
#SBATCH --gpus=1
#SBATCH --ntasks=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --array=1-10%2
#SBATCH --output=/home/user/chinming/fyp/logs/%x_%A_%a.out
#SBATCH --error=/home/user/chinming/fyp/logs/%x_%A_%a.err
set -euo pipefail
cd "${CODE_DIR:-$HOME/fyp/code}"
PY="$HOME/envs/fyp/bin/python"
source scripts/dicc_node_setup.sh    # avoids the NumPy crash on the GPU nodes; no core files

STEP="${STEP:?use --export=ALL,STEP=stage1 or STEP=avseg}"
export RESULTS="${RESULTS:-/home/user/chinming/fyp/results/dev10}"
LINE=$(tr -d '\r' < configs/dev_cases.csv | awk -F, '$4 == "dev"' | sed -n "${SLURM_ARRAY_TASK_ID}p")
[[ -n "$LINE" ]] || { echo "no dev case number $SLURM_ARRAY_TASK_ID in configs/dev_cases.csv"; exit 2; }
export DATASET=$(echo "$LINE" | cut -d, -f1)
export CASE=$(echo "$LINE" | cut -d, -f2)
echo "=== $STEP | $DATASET/$CASE | $(git log -1 --oneline)"

if [[ "$STEP" == "stage1" ]]; then
    export TOTALSEG_HOME_DIR="$HOME/.totalsegmentator"
    ~/envs/fyp/bin/python scripts/run_stage1.py --dataset "$DATASET" --case "$CASE" --device gpu --no-roi-subset \
        --raw-root /scr/user/chinming/fyp_data/Dataset --converted-root /scr/user/chinming/fyp_data/converted \
        --results-root "$RESULTS"
elif [[ "$STEP" == "avseg" ]]; then
    bash scripts/slurm_av_seg.sh        # uses DATASET, CASE, RESULTS (and VENV if set) from here
else
    echo "unknown STEP=$STEP"; exit 2
fi
echo "=== DONE $STEP $DATASET/$CASE"
