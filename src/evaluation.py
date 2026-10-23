"""Stage 4 (not implemented yet): evaluation against ground truth.

Ground-truth paths are recorded in each case's ct_metadata.json ("ground_truth").
PARSE2022 has artery labels only; HiPaS has artery and vein labels.
IMPORTANT: HiPaS 001/002 are the same scans as PARSE PA000005/PA000016 (see the
"duplicates" block in configs/default.yaml). Don't count them as independent cases.
"""
