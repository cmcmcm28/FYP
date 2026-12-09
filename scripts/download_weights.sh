#!/bin/bash
# Download the TotalSegmentator model weights Stage 1 needs, once, before any SLURM job.
# Run on the login node (or any node with internet), from the project root, venv active:
#   bash scripts/download_weights.sh
# Compute nodes often have no internet, so the jobs must find the weights already on disk.
# Downloading only uses the network and disk (no GPU), so it is fine on a login node.
set -euo pipefail

# Must be the same folder the SLURM jobs use (see scripts/slurm_stage1.sh).
export TOTALSEG_HOME_DIR="${TOTALSEG_HOME_DIR:-$HOME/.totalsegmentator}"
echo "weights folder: $TOTALSEG_HOME_DIR"

# total               full-resolution anatomy model; also includes the 6 mm model used for cropping
# total_fast          3 mm model, only needed for --fast test runs
# lung_vessels_LEGACY arteries+veins together, trachea/bronchia
# lung_vessels        airways, airway wall, arteries, veins (newer model)
for task in total total_fast lung_vessels_LEGACY lung_vessels; do
    echo "== $task"
    totalseg_download_weights -t "$task"
done
echo "done"
