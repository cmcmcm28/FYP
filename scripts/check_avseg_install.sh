#!/bin/bash
# DRY RUN: what would `pip install -r requirements-avseg.txt` change in an environment? Installs NOTHING.
# Run on the DICC login node, from the project root:
#   bash scripts/check_avseg_install.sh                 # checks ~/envs/fyp
#   bash scripts/check_avseg_install.sh ~/envs/other    # another env
# Prints pip's own dry-run output, then a verdict: SAFE if torch, numpy and nibabel would stay as they are.
# If it says WOULD CHANGE, do not install into that env: make a separate env (docs/stage1_methods_guide.md, 8.5).
set -euo pipefail

ENV_DIR="${1:-$HOME/envs/fyp}"
PY="$ENV_DIR/bin/python"
[[ -x "$PY" ]] || { echo "no python at $PY"; exit 1; }
"$PY" -m pip --version                     # --dry-run and --report need pip >= 22.2
echo "== installed now in $ENV_DIR"
"$PY" -m pip list 2>/dev/null | grep -iE '^(torch|numpy|nibabel|monai) ' || true

REPORT="$(mktemp --suffix=.json)"
echo "== pip install --dry-run -r requirements-avseg.txt"
"$PY" -m pip install --dry-run --report "$REPORT" -r requirements-avseg.txt

"$PY" - "$REPORT" <<'PYEOF'
import importlib.metadata as md
import json
import sys

report = json.load(open(sys.argv[1]))
would = {i["metadata"]["name"].lower(): i["metadata"]["version"] for i in report.get("install", [])}
print("\n== pip would install or change:", ", ".join(f"{k}=={v}" for k, v in sorted(would.items())) or "nothing")
changes = []
for pkg in ("torch", "numpy", "nibabel"):
    try:
        current = md.version(pkg)
    except md.PackageNotFoundError:
        current = None
    if pkg in would and would[pkg] != current:
        changes.append(f"{pkg} {current} -> {would[pkg]}")
if changes:
    print("VERDICT: WOULD CHANGE " + "; ".join(changes) + "  -> do NOT install here; use a separate env")
else:
    print("VERDICT: SAFE - torch, numpy and nibabel stay unchanged")
PYEOF
rm -f "$REPORT"
