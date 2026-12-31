"""Configurable path resolution for SAFE-MedSAM.

Avoids hardcoding personal filesystem paths across source modules.
Supports overrides via environment variables or ``configs/local_paths.json``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _load_local_overrides(project_root: Path) -> dict:
    local_cfg = project_root / "configs" / "local_paths.json"
    if local_cfg.exists():
        with local_cfg.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    return {}


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved paths for code, upstream MedSAM, checkpoints, data, and results."""

    project_root: Path
    medsam_repo: Path
    medsam_checkpoint: Path
    data_root: Path
    raw_data_dir: Path
    prostate_raw_dir: Path
    prostate_corrected_dir: Path
    processed_data_dir: Path
    embeddings_dir: Path
    splits_dir: Path
    checkpoints_dir: Path
    results_dir: Path
    logs_dir: Path
    metrics_dir: Path
    figures_dir: Path
    demo_dir: Path


def get_paths(project_root: Optional[Path | str] = None) -> ProjectPaths:
    """Resolve SAFE-MedSAM paths from environment variables, local JSON, or defaults."""
    root = Path(project_root).resolve() if project_root else _default_project_root()
    overrides = _load_local_overrides(root)

    def _resolve(env_key: str, json_key: str, default_path: Path) -> Path:
        raw = os.environ.get(env_key) or overrides.get(json_key)
        return Path(raw).expanduser().resolve() if raw else default_path

    # Default upstream MedSAM and Ubuntu research_data locations relative to HOME in WSL
    home = Path.home()
    default_medsam_repo = home / "projects" / "MedSAM-TTA" / "MedSAM"
    medsam_repo = _resolve("SAFE_MEDSAM_MEDSAM_REPO", "medsam_repo", default_medsam_repo)

    default_ckpt = medsam_repo / "work_dir" / "MedSAM" / "medsam_vit_b.pth"
    medsam_checkpoint = _resolve(
        "SAFE_MEDSAM_CHECKPOINT", "medsam_checkpoint", default_ckpt
    )

    default_data_root = home / "projects" / "MedSAM-TTA" / "research_data"
    data_root = _resolve("SAFE_MEDSAM_DATA_DIR", "data_root", default_data_root)

    checkpoints_dir = _resolve(
        "SAFE_MEDSAM_CHECKPOINTS_DIR", "checkpoints_dir", root / "checkpoints"
    )
    results_dir = _resolve("SAFE_MEDSAM_RESULTS_DIR", "results_dir", root / "results")

    default_prostate_raw = home / "SAFE-MedSAM" / "data" / "raw" / "prostate"
    if not default_prostate_raw.is_dir():
        default_prostate_raw = data_root / "raw" / "prostate"

    return ProjectPaths(
        project_root=root,
        medsam_repo=medsam_repo,
        medsam_checkpoint=medsam_checkpoint,
        data_root=data_root,
        raw_data_dir=_resolve("SAFE_MEDSAM_RAW_DIR", "raw_data_dir", data_root / "raw"),
        prostate_raw_dir=_resolve(
            "SAFE_MEDSAM_PROSTATE_RAW_DIR", "prostate_raw_dir", default_prostate_raw
        ),
        prostate_corrected_dir=_resolve(
            "SAFE_MEDSAM_PROSTATE_CORRECTED_DIR",
            "prostate_corrected_dir",
            data_root / "processed" / "prostate_corrected",
        ),
        processed_data_dir=_resolve(
            "SAFE_MEDSAM_PROCESSED_DIR",
            "processed_data_dir",
            data_root / "processed",
        ),
        embeddings_dir=_resolve(
            "SAFE_MEDSAM_EMBEDDINGS_DIR", "embeddings_dir", data_root / "embeddings"
        ),
        splits_dir=_resolve(
            "SAFE_MEDSAM_SPLITS_DIR", "splits_dir", root / "data" / "splits"
        ),
        checkpoints_dir=checkpoints_dir,
        results_dir=results_dir,
        logs_dir=results_dir / "logs",
        metrics_dir=results_dir / "metrics",
        figures_dir=results_dir / "figures",
        demo_dir=results_dir / "demo",
    )
