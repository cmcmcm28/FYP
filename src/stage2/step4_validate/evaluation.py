"""Stage 2, step 4 (not implemented yet): validation of the masks against ground truth.

Ground-truth paths are recorded in each case's ct_metadata.json ("ground_truth").
PARSE2022 has artery labels only; HiPaS has artery and vein labels.
IMPORTANT: HiPaS 001/002 are the same scans as PARSE PA000005/PA000016. The PARSE copies
have been removed from the dataset (record in the "duplicates" comment in
configs/default.yaml). If both copies are ever used again, don't count them as independent cases.
"""
