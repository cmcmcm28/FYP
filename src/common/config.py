"""Load the YAML config and resolve paths relative to the project root."""
from __future__ import annotations

from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]  # src/common/config.py -> project root
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"


def load_config(path: str | Path | None = None) -> dict:
    cfg = yaml.safe_load(Path(path or DEFAULT_CONFIG).read_text())
    # Resolve relative paths against the project root so scripts work from any cwd
    # (important for SLURM jobs, which often start in a different directory).
    for key, value in cfg["paths"].items():
        p = Path(value)
        cfg["paths"][key] = p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    cfg["paths"]["project_root"] = PROJECT_ROOT
    return cfg


def apply_overrides(cfg: dict, raw_root=None, results_root=None, converted_root=None) -> dict:
    """Let CLI arguments override config paths (used on Colab / the cluster)."""
    for key, value in (("raw_root", raw_root), ("results_root", results_root), ("converted_root", converted_root)):
        if value:
            cfg["paths"][key] = Path(value).resolve()
    return cfg
