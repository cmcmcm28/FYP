"""Pick the 10 development cases and move them into "<Dataset>/develop dataset".

What: takes HiPaS 107 plus the first eligible cases of a fixed random order (4 HiPaS + 6 AirRC, all
      non-contrast) and moves their CT and labels into "develop dataset", keeping the SAME sub-folder
      layout as the main dataset. The pipeline can then read them with --raw-root "<that folder>".
      Also writes configs/dev_cases.csv, the list that the job script and later the evaluation read.
Why:  these cases are used to tune Frangi and to set the "good enough" gate, so they must never be
      counted in the final test. Outside the main folders they cannot be picked up by accident.
Random order: random.Random(2026).shuffle, drawn on 27 Dec 2026 before any result was seen.
      HiPaS drawn from the 130 cases with no PARSE copy (without 107 and 199); eligible = in "Unenhanced Scan".
      AirRC drawn from 001-254 (without 118 and 129); eligible = "unenhanced appearance" in
      airrc_contrast_table.csv, or 003/142 (accepted after manual review).

Safe by default: without --go it only prints what it would do. Every move is logged, and --undo puts
everything back. Nothing is deleted or overwritten.

    python scripts/make_dev_set.py            # preview
    python scripts/make_dev_set.py --go       # move
    python scripts/make_dev_set.py --undo     # move back
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
N_HIPAS, N_AIRRC = 4, 6
HIPAS_FIXED = ["107"]
HIPAS_ORDER = ["139", "099", "205", "129", "122", "121", "186", "119", "239", "204", "232", "225"]
AIRRC_ORDER = ["213", "047", "164", "098", "068", "206", "158", "169", "245", "091",
               "078", "121", "008", "248", "171", "014", "040", "192", "073", "050"]
AIRRC_REVIEWED = {"003", "142"}
# Not development cases, but their results were already looked at, so the final test must skip them too.
SEEN = [("hipas", "003", "ctpa", "evaluated in Dec 2026 (TotalSegmentator)"),
        ("hipas", "001", "ctpa", "same scan as PARSE PA000005 used for the Frangi recheck")]
UID = re.compile(r"\d+(?:\.\d+){5,}")
CT_DIR = Path("HiPas/CT Scan/Unenhanced Scan")
TABLE = Path("AirRC/Script/Edge Test and Contrast Check/airrc_contrast_table.csv")


def airrc_uids() -> dict[str, str]:
    out = {}
    for line in (PROJECT / "configs/airrc_cases.csv").read_text().splitlines():
        if line and not line.startswith(("#", "case_id")):
            case, uid = line.split(",")[:2]
            out[case.strip()] = uid.strip()
    return out


def unenhanced_airrc(root: Path, uids: dict[str, str]) -> set[str]:
    """Case numbers whose IMAGE looks unenhanced. (Not the metadata column of airrc_cases.csv: it was often wrong.)"""
    with open(root / TABLE, newline="", encoding="utf-8-sig", errors="replace") as f:
        rows = list(csv.DictReader(f))
    if not rows or "category" not in rows[0]:
        sys.exit(f"no 'category' column in {root / TABLE}")
    by_uid = {u: c for c, u in uids.items()}
    good, unmatched = set(), 0
    for r in rows:
        if (r["category"] or "").strip().lower() != "unenhanced appearance":
            continue
        found = {by_uid[u] for v in r.values() if v for u in UID.findall(str(v)) if u in by_uid}
        if len(found) == 1:
            good |= found
        else:
            unmatched += 1
    if unmatched or not good:
        sys.exit(f"could not match {unmatched} unenhanced row(s) of the AirRC table to a case number "
                 f"(columns: {list(rows[0])}). Nothing was moved.")
    print(f"AirRC table: {len(good)} cases with unenhanced appearance (expected 164)")
    return good | AIRRC_REVIEWED


def choose(root: Path):
    n = len(list((root / CT_DIR).glob("*.npz")))
    print(f"HiPaS Unenhanced Scan: {n} cases (expected 101)")
    if not n:
        sys.exit(f"no .npz files in {root / CT_DIR}")
    hipas = list(HIPAS_FIXED)
    for c in HIPAS_ORDER:
        if len(hipas) == N_HIPAS:
            break
        ok = (root / CT_DIR / f"{c}.npz").exists()
        print(f"  HiPaS {c}: {'take' if ok else 'skip (not in Unenhanced Scan)'}")
        if ok:
            hipas.append(c)
    uids = airrc_uids()
    good, airrc = unenhanced_airrc(root, uids), []
    for c in AIRRC_ORDER:
        if len(airrc) == N_AIRRC:
            break
        print(f"  AirRC {c}: {'take' if c in good else 'skip (not non-contrast)'}")
        if c in good:
            airrc.append(c)
    if len(hipas) < N_HIPAS or len(airrc) < N_AIRRC:
        sys.exit("the random order ran out of eligible cases; nothing was moved")
    items = []
    for c in hipas:
        items += [CT_DIR / f"{c}.npz", Path(f"HiPas/annotation/artery/{c}.npz"), Path(f"HiPas/annotation/vein/{c}.npz")]
    for c in airrc:
        u, base = uids[c], Path("AirRC/With labels") / uids[c]
        for need in (base / "CT scan" / f"{u} (Resampled).nii.gz", base / "Label" / f"{u}.nii.gz"):
            if not (root / need).exists():
                sys.exit(f"missing: {root / need}. Nothing was moved.")
        items.append(base)                      # the whole case folder
    return hipas, airrc, uids, items


def move_all(pairs: list[tuple[Path, Path]]) -> None:
    """Rename every pair; if one fails (e.g. a file is open in Slicer), put the earlier ones back."""
    done = []
    try:
        for src, dst in pairs:
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.rename(src, dst)                 # same drive: instant, no copy
            done.append((src, dst))
    except OSError as e:
        for src, dst in reversed(done):
            os.rename(dst, src)
        sys.exit(f"could not move {src}: {e}\nEverything was put back. Close 3D Slicer and try again.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset-root", type=Path, default=Path("E:/FYP/Dataset"))
    ap.add_argument("--go", action="store_true", help="really move the files")
    ap.add_argument("--undo", action="store_true", help="move everything back")
    a = ap.parse_args()
    root, dev = a.dataset_root, a.dataset_root / "develop dataset"
    log, out_csv = dev / "moved_files.csv", PROJECT / "configs/dev_cases.csv"

    if a.undo:
        if not log.exists():
            sys.exit(f"nothing to undo ({log} not found)")
        with open(log, newline="", encoding="utf-8") as f:
            rels = [r["path"] for r in csv.DictReader(f)]
        pairs = [(dev / r, root / r) for r in rels]
        bad = [str(s) for s, d in pairs if not s.exists() or d.exists()]
        if bad:
            sys.exit("cannot undo; missing, or already back in the main folder:\n  " + "\n  ".join(bad))
        move_all(pairs)
        log.rename(dev / "moved_files_undone.csv")
        print(f"{len(pairs)} items moved back. configs/dev_cases.csv was left as it is.")
        return

    if log.exists():
        sys.exit(f"already done (see {log}). Use --undo first if you want to redo it.")
    hipas, airrc, uids, items = choose(root)
    pairs = [(root / r, dev / r) for r in items]
    bad = [f"missing: {s}" for s, _ in pairs if not s.exists()] + [f"already there: {d}" for _, d in pairs if d.exists()]
    if bad:
        sys.exit("\n".join(bad) + "\nNothing was moved.")
    print(f"\nHiPaS: {', '.join(hipas)}\nAirRC: {', '.join(airrc)}\n")
    for r in items:
        print(f"  {'MOVE' if a.go else 'would move'}  {r}")
    if not a.go:
        print("\nPreview only, nothing was moved. Run again with --go to move.")
        return

    dev.mkdir(exist_ok=True)
    with open(log, "w", newline="", encoding="utf-8") as f:     # written first, so a crash can still be traced
        w = csv.writer(f)
        w.writerow(["path"])
        w.writerows([r.as_posix()] for r in items)
    try:
        move_all(pairs)
    except SystemExit:
        log.unlink()
        raise
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["dataset", "case_id", "contrast", "split", "note"])
        for c in hipas:
            w.writerow(["hipas", c, "non-contrast", "dev", "fixed: already evaluated" if c in HIPAS_FIXED else "random (seed 2026)"])
        for c in airrc:
            w.writerow(["airrc", c, "non-contrast", "dev", f"random (seed 2026) {uids[c]}"])
        for ds, c, contrast, why in SEEN:
            w.writerow([ds, c, contrast, "seen", why])
    print(f"\n{len(pairs)} items moved to {dev}\nlog:       {log}\ncase list: {out_csv}")


if __name__ == "__main__":
    main()
