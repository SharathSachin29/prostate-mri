"""V4 TTA selection: explicitly handles non-positive source-validation gain.

Diagnostic finding (source-only, v3-003/BIDMC, zero target labels):
  All 12 TTA grid configs produced negative patient-macro source-val gain (best: -0.000064).
  V3 argmax still selected steps=1, lr=5e-5 for B15 instead of falling back to no-TTA.
  V4 records the best active candidate (for B11/B12 diagnostics) AND sets
  source_tta_beneficial=False so B15/deploy cleanly skips adaptation (steps=0).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class NoTTAConfig:
    steps: int = 0
    lr: float = 0.0
    lambda_e: float = 0.0
    lambda_c: float = 0.0
    lambda_r: float = 0.0
    roi: bool = True
    seed: int = 42


def _patient_gains(records: Sequence[Dict]) -> List[float]:
    by_pat: Dict[str, List[float]] = {}
    for r in records:
        val = 0.0 if r.get("catastrophic") else float(r["gain"])
        by_pat.setdefault(r["patient_id"], []).append(val)
    return [float(np.mean(v)) for v in by_pat.values()]


def select_tta_config_v4(cfgs, data_per_cfg, *, min_gain: float = 0.0) -> Dict:
    """Select TTA config strictly on source-val patient-macro gain with no-TTA guard."""
    if not cfgs or len(cfgs) != len(data_per_cfg):
        raise ValueError("cfgs and data_per_cfg must be non-empty and equal length")
    if not data_per_cfg[0]:
        raise RuntimeError("No source candidates; calibration blocked")

    grid = []
    for cfg, rows in zip(cfgs, data_per_cfg):
        pg = np.asarray(_patient_gains(rows), dtype=np.float64)
        mean_g = float(pg.mean())
        se_g = float(pg.std(ddof=1) / np.sqrt(len(pg))) if len(pg) > 1 else 0.0
        wins = int((pg > 0).sum())
        losses = int((pg < 0).sum())
        ties = int((pg == 0).sum())
        grid.append({
            "config": asdict(cfg),
            "source_gain": mean_g,
            "patient_se": se_g,
            "patient_wins": wins,
            "patient_losses": losses,
            "patient_ties": ties,
            "n_patients": int(len(pg)),
        })

    best_idx = max(range(len(grid)), key=lambda k: grid[k]["source_gain"])
    best_entry = grid[best_idx]
    beneficial = bool(best_entry["source_gain"] > min_gain)

    return {
        "best_active_index": int(best_idx),
        "best_active_config": best_entry["config"],
        "best_active_source_gain": best_entry["source_gain"],
        "source_tta_beneficial": beneficial,
        "effective_deploy_config": (
            best_entry["config"] if beneficial else asdict(NoTTAConfig())
        ),
        "selection_reason": (
            "positive_source_gain" if beneficial else "no_tta_nonpositive_source_gain"
        ),
        "grid": grid,
    }
