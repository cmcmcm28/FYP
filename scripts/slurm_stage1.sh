#!/bin/bash
# SLURM template for run_stage1.py (Stage 1, method 1 of 3: preparation + TotalSegmentator + QC): one job (or one array task) = one CT case.
# TEMPLATE: partition, GPU request syntax, module names and paths depend on your
# university cluster. Check its documentation and edit the lines marked TODO.
#
# Before the first job (run from the project root, on the login node):
#   bash scripts/download_weights.sh     # compute nodes may have no internet
#   (logs/ comes with the repo; SLURM needs it to exist before the job starts)
#
# One case (test run):
#   sbatch --export=ALL,CASE=107 scripts/slurm_stage1.sh
# Whole dataset as a job array (find the number of cases first):
#   python scripts/run_stage1.py --dataset hipas --list
#   sbatch --array=0-100 scripts/slurm_stage1.sh
# Other datasets: add DATASET=all (or parse2022), e.g.
#   sbatch --export=ALL,DATASET=all --array=0-N scripts/slurm_stage1.sh

#SBATCH --job-name=fyp_stage1
#SBATCH --partition=gpu              # TODO: your cluster's GPU partition name
#SBATCH --gres=gpu:1                 # TODO: some clusters use --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G                    # resampling a 512x512x300 CT plus models needs ~16-32 GB RAM
#SBATCH --time=02:00:00
#SBATCH --output=logs/stage1_%A_%a.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"               # submit from the project root

# hipas = only HiPaS is uploaded so far. Change to "all" (here or with --export) once
# every dataset is on the cluster: "all" stops with an error if a dataset folder is missing.
DATASET="${DATASET:-hipas}"
CASE="${CASE:-}"                     # case id, e.g. 107; empty = use the array index
# HiPaS CT folder for this job; empty = ct_dir from the config ("CT Scan/Unenhanced Scan").
# Cases in another folder, e.g. 003:
#   sbatch --export=ALL,CASE=003,CT_DIR="CT Scan/Enhanced Scan (Consistent with CTPA)/CTPA (Exact PARSE match)" scripts/slurm_stage1.sh
CT_DIR="${CT_DIR:-}"

# TODO: load your cluster's Python/CUDA modules, or activate a conda env instead.
# module load python/3.10 cuda/12.1
source .venv/bin/activate
python --version                     # tested with 3.10
PY=python
source scripts/dicc_node_setup.sh    # avoids the NumPy crash on the DICC GPU nodes; no core files

# Model weights: same folder as used by scripts/download_weights.sh; somewhere persistent.
export TOTALSEG_HOME_DIR="${TOTALSEG_HOME_DIR:-$HOME/.totalsegmentator}"

if [[ -n "$CASE" ]]; then
    SELECT=(--case "$CASE")
else
    SELECT=(--case-index "${SLURM_ARRAY_TASK_ID:?submit with --array, or set CASE=<id>}")
fi
if [[ -n "$CT_DIR" ]]; then
    SELECT+=(--ct-dir "$CT_DIR")
fi

python scripts/run_stage1.py \
    --dataset "$DATASET" \
    "${SELECT[@]}" \
    --device gpu \
    --raw-root "/path/to/Dataset" \
    --results-root "/path/to/results"       # TODO: cluster paths (raw-root = folder that contains "HiPas")
