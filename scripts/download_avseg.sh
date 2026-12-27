#!/bin/bash
# Get Simple_AV_seg (code + weights) for Stage 1 method 3 of 3, once, before any SLURM job.
# Run on the login node (needs internet), from the project root:
#   bash scripts/download_avseg.sh                  # into external/ (git-ignored)
#   bash scripts/download_avseg.sh /path/to/folder  # somewhere else; then pass --repo-dir/--weights-dir
# The author's code and weights are NOT part of this repo; they stay in their own folder and the
# pipeline records the repo's commit hash in every result.
set -euo pipefail

DEST="${1:-external}"
COMMIT="5373c8e3c7a72e7b68ab1530a0915c8acb12b13b"     # the commit the wrapper was checked against
ZIP_URL="https://zenodo.org/records/17073997/files/Simple_HiPaS_checkpoint.zip?download=1"
ZIP_MD5="5ab0f103d8aadf58988933ea3b7356b1"            # as listed on the Zenodo record
mkdir -p "$DEST"

# 1 code (includes RED_CNN.ckpt, 7 MB)
if [[ ! -d "$DEST/Simple_AV_seg/.git" ]]; then
    git clone https://github.com/Tohsaka194/Simple_AV_seg "$DEST/Simple_AV_seg"
fi
git -C "$DEST/Simple_AV_seg" checkout --quiet "$COMMIT"
echo "Simple_AV_seg at commit $(git -C "$DEST/Simple_AV_seg" rev-parse HEAD)"

# 2 weights (222 MB zip -> Simple_HiPaS/lung.pth, main_AV.pth, AV_stage_1.pth, CARVE.pth)
if [[ ! -f "$DEST/Simple_HiPaS/AV_stage_1.pth" ]]; then
    wget -O "$DEST/Simple_HiPaS_checkpoint.zip" "$ZIP_URL"
    echo "$ZIP_MD5  $DEST/Simple_HiPaS_checkpoint.zip" | md5sum -c -
    unzip -o "$DEST/Simple_HiPaS_checkpoint.zip" -d "$DEST"
    rm "$DEST/Simple_HiPaS_checkpoint.zip"
fi
ls -l "$DEST/Simple_HiPaS"
echo "done. repo_dir=$DEST/Simple_AV_seg  weights_dir=$DEST/Simple_HiPaS"
