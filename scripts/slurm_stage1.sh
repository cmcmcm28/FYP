#!/bin/bash
# SLURM job-array template for Stage 1: one array task = one CT case.
# TEMPLATE: partition, GPU request syntax, module names and paths depend on your
# university cluster. Check its documentation and edit the lines marked TODO.
#
# Find the number of cases first:  python scripts/run_stage1.py --dataset all --list
# Submit (e.g. 7 cases -> indices 0-6):  sbatch --array=0-6 scripts/slurm_stage1.sh

#SBATCH --job-name=fyp_stage1
#SBATCH --partition=gpu              # TODO: your cluster's GPU partition name
#SBATCH --gres=gpu:1                 # TODO: some clusters use --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G                    # resampling a 512x512x300 CT plus models needs ~16-32 GB RAM
#SBATCH --time=02:00:00
#SBATCH --output=logs/stage1_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"               # submit from the project root
mkdir -p logs

# TODO: load your cluster's Python/CUDA modules, or activate a conda env instead.
# module load python/3.10 cuda/12.1
source .venv/bin/activate

# Model weights are downloaded once to this folder; put it somewhere shared and persistent.
export TOTALSEG_HOME_DIR="${TOTALSEG_HOME_DIR:-$HOME/.totalsegmentator}"

python scripts/run_stage1.py \
    --dataset all \
    --case-index "$SLURM_ARRAY_TASK_ID" \
    --device gpu \
    --raw-root "/path/to/Datasets" \
    --results-root "/path/to/results"       # TODO: cluster paths
