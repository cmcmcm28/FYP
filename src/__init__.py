"""Reusable code for the FYP pulmonary vessel pipeline.

    common/   used by both stages: settings, reading/saving volumes, logs and records, plots
    stage1/   CT in -> checked vessel masks out (prepare, three segmentation methods, QC)
    stage2/   masks in -> scores and measurements out (validation, measurement)

One line per file, and when each file runs: src/README.md.

Always import as a package (``from src.common import io``), never put ``src/`` or one of its
folders on sys.path; otherwise ``src/common/io.py`` would shadow Python's built-in ``io`` module.
The ``__init__.py`` files hold no imports: common/summary.py imports from stage1/, so importing
modules here could create a circular import.
"""
