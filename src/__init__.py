"""Reusable code for the FYP pulmonary vessel pipeline.

Stage 1 step modules (called in this order by scripts/run_stage1.py):
    prepare.py         - 1: find cases, convert HiPaS .npz to NIfTI, record CT metadata
    qc_input.py        - 2: QC 1, checks on the prepared CT and labels (+ checks that need masks)
    totalseg_runner.py - 3+4: TotalSegmentator calls (anatomy + lung vessels)
    masks.py           - derived masks (whole lung, L/R lung, airway, vessels)
    qc_output.py       - 5: QC 2, quality checks on the saved masks
    summary.py         - 6: done marker, logs, summary CSV
Shared helpers:
    io.py              - loading/saving volumes (nibabel)
    config.py          - YAML config + path resolution
    viz.py             - slice overlays for the notebooks
Later stages (placeholders): frangi.py, av_separation.py, evaluation.py

Always import as a package (``from src import io``), never put ``src/`` itself on
sys.path; otherwise ``src/io.py`` would shadow Python's built-in ``io`` module.
"""
