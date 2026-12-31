"""V4 adapter generalization utilities: site-OOF source prompts & dual-metric selection.

Diagnostic findings (source-only, v3-003 HK & BIDMC, zero target labels):
  1. In V3, mode='predicted' used in-sample source locator boxes (cleaner/tighter than
     unseen-hospital shifted boxes), inflating source-val selection bias.
  2. V3 selected the adapter solely by clean-box source-val patient Dice, ignoring
     robustness under shifted/expanded bounding boxes.
"""
from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np


def build_site_oof_splits(train_records: Sequence[Dict]) -> List[Tuple[str, List[Dict], List[Dict]]]:
    """Leave-one-source-site-out folds strictly inside source_train for OOF locator prompts.

    Ensures zero patient or site overlap between the sub-locator training set and the
    patient receiving predicted prompt boxes.
    """
    sites = sorted({r["site"] for r in train_records})
    if len(sites) < 2:
        raise ValueError("Need at least 2 source sites for site-OOF locator prompts")
    folds = []
    for held in sites:
        tr = [r for r in train_records if r["site"] != held]
        va = [r for r in train_records if r["site"] == held]
        tr_pids = {r["patient_id"] for r in tr}
        va_pids = {r["patient_id"] for r in va}
        if tr_pids & va_pids:
            raise ValueError(f"Patient overlap in site-OOF fold {held}")
        if any(r["site"] == held for r in tr):
            raise ValueError(f"Site leak in site-OOF fold {held}")
        folds.append((held, tr, va))
    return folds


def sample_prompt_v4(
    mode: str,
    oracle_box: Tuple[int, int, int, int],
    oof_pred_box,
    hw: Tuple[int, int],
    rng: np.random.Generator,
    perturb_fn,
) -> Tuple[int, int, int, int]:
    """Four controlled prompt modes using OOF predicted boxes (never in-sample)."""
    if mode == "oracle_perturbed":
        return perturb_fn(oracle_box, hw, 0.08, 0.08, rng)
    if mode == "noisy":
        return perturb_fn(oracle_box, hw, 0.35, 0.35, rng)
    if mode == "predicted_oof":
        if oof_pred_box is not None:
            return oof_pred_box
        return perturb_fn(oracle_box, hw, 0.35, 0.35, rng)
    if mode == "mix_robust":
        u = float(rng.random())
        if u < 0.35 and oof_pred_box is not None:
            return oof_pred_box
        if u < 0.70:
            return perturb_fn(oracle_box, hw, 0.35, 0.35, rng)
        return perturb_fn(oracle_box, hw, 0.08, 0.08, rng)
    raise ValueError(f"Unknown V4 prompt mode: {mode!r}")


def select_adapter_v4(
    reports: Dict[str, Dict],
    *,
    w_clean: float = 0.50,
    w_shifted: float = 0.50,
) -> Dict:
    """Rank adapter prompt modes on clean + deterministically shifted source-val boxes."""
    if not reports:
        raise ValueError("Empty adapter reports")
    if not (abs((w_clean + w_shifted) - 1.0) < 1e-6):
        raise ValueError("Weights must sum to 1.0")
    scored = {}
    for mode, r in reports.items():
        clean = float(r["patient_dice_clean"])
        shifted = float(r["patient_dice_shifted"])
        scored[mode] = {
            **r,
            "robust_selection_score": float(w_clean * clean + w_shifted * shifted),
        }
    best = max(scored, key=lambda m: (scored[m]["robust_selection_score"], scored[m]["patient_dice_shifted"]))
    return {
        "selected_mode": best,
        "criterion": f"{w_clean:.2f}*clean+{w_shifted:.2f}*shifted",
        "reports": scored,
    }
