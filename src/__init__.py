"""Reusable code for the FYP pulmonary vessel pipeline.

Stage modules:
    io.py              - loading/saving volumes (nibabel), dataset discovery
    totalseg_runner.py - Stage 1: TotalSegmentator calls
    masks.py           - Stage 1: derived masks (whole lung, L/R lung, airway)
    qc.py              - Stage 1: quality checks
    (later) frangi.py, av_separation.py, evaluation.py

Always import as a package (``from src import io``), never put ``src/`` itself on
sys.path; otherwise ``src/io.py`` would shadow Python's built-in ``io`` module.
"""
