"""Label-free safety indicators, acceptance rules, and exact adapter rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Sequence

import numpy as np


@dataclass(frozen=True)
class SafetyIndicators:
    """Label-free indicators computed from pre/post predictions and adapter state."""

    is_finite: bool
    pre_entropy: float
    post_entropy: float
    entropy_delta: float
    post_prompt_consistency_l2: float
    pre_fg_ratio: float
    post_fg_ratio: float
    relative_fg_change: float
    is_empty_mask: bool
    is_all_foreground: bool
    pre_post_dice: float
    adapter_l2_drift: float


@dataclass
class SafetyThresholds:
    """Configurable safety acceptance thresholds (calibrated only on source val)."""

    min_fg_ratio: float = 1e-4
    max_fg_ratio: float = 0.85
    max_relative_fg_change: float = 0.60
    min_pre_post_dice: float = 0.50
    max_prompt_consistency_l2: float = 0.15
    max_adapter_drift: float = 5.0
    min_post_entropy: float = 0.0
    max_post_entropy: float = 0.65


@dataclass(frozen=True)
class SafetyDecision:
    """Recorded acceptance/rejection outcome and rollback status."""

    accepted: bool
    rolled_back: bool
    reasons: List[str]
    indicators: Dict[str, Any]


def compute_safety_indicators(
    pre_probs: np.ndarray,
    post_probs: np.ndarray,
    pre_entropy: float,
    post_entropy: float,
    post_prompt_consistency_l2: float,
    adapter_l2_drift: float,
    is_finite: bool,
    threshold: float = 0.5,
) -> SafetyIndicators:
    """Compute strictly label-free safety indicators comparing pre vs post adaptation."""
    pre_mask = np.asarray(pre_probs) > threshold
    post_mask = np.asarray(post_probs) > threshold

    pre_fg_ratio = float(np.mean(pre_mask))
    post_fg_ratio = float(np.mean(post_mask))
    rel_fg_change = abs(post_fg_ratio - pre_fg_ratio) / max(pre_fg_ratio, 1e-6)

    inter = int(np.logical_and(pre_mask, post_mask).sum())
    union = int(pre_mask.sum()) + int(post_mask.sum())
    pre_post_dice = (2.0 * inter / float(union)) if union > 0 else 1.0

    return SafetyIndicators(
        is_finite=bool(is_finite and np.isfinite(post_probs).all()),
        pre_entropy=float(pre_entropy),
        post_entropy=float(post_entropy),
        entropy_delta=float(post_entropy - pre_entropy) if np.isfinite(post_entropy) else float("nan"),
        post_prompt_consistency_l2=float(post_prompt_consistency_l2),
        pre_fg_ratio=pre_fg_ratio,
        post_fg_ratio=post_fg_ratio,
        relative_fg_change=float(rel_fg_change),
        is_empty_mask=int(post_mask.sum()) == 0,
        is_all_foreground=post_fg_ratio >= 0.99,
        pre_post_dice=float(pre_post_dice),
        adapter_l2_drift=float(adapter_l2_drift),
    )


def calibrate_thresholds_from_source_val(
    source_val_indicators: Sequence[SafetyIndicators],
    quantile: float = 0.95,
) -> SafetyThresholds:
    """Calibrate safety bounds from permitted source-validation indicators only.

    Target-domain labels or held-out target statistics must never be passed here.
    """
    if not source_val_indicators:
        return SafetyThresholds()

    rel_changes = [ind.relative_fg_change for ind in source_val_indicators if ind.is_finite]
    cons_l2 = [
        ind.post_prompt_consistency_l2 for ind in source_val_indicators if ind.is_finite
    ]
    drifts = [ind.adapter_l2_drift for ind in source_val_indicators if ind.is_finite]
    stabilities = [ind.pre_post_dice for ind in source_val_indicators if ind.is_finite]
    entropies = [ind.post_entropy for ind in source_val_indicators if ind.is_finite]

    return SafetyThresholds(
        max_relative_fg_change=float(np.quantile(rel_changes, quantile))
        if rel_changes
        else 0.60,
        max_prompt_consistency_l2=float(np.quantile(cons_l2, quantile))
        if cons_l2
        else 0.15,
        max_adapter_drift=float(np.quantile(drifts, quantile)) if drifts else 5.0,
        min_pre_post_dice=float(np.quantile(stabilities, 1.0 - quantile))
        if stabilities
        else 0.50,
        max_post_entropy=float(np.quantile(entropies, quantile)) if entropies else 0.65,
    )


class SafetyGate:
    """Evaluates label-free safety indicators and triggers exact rollback on failure."""

    def __init__(self, thresholds: SafetyThresholds | None = None) -> None:
        self.thresholds = thresholds or SafetyThresholds()

    def check_indicators(self, ind: SafetyIndicators) -> List[str]:
        """Return list of failed safety rule names (empty if safe)."""
        reasons: List[str] = []
        th = self.thresholds

        if not ind.is_finite:
            reasons.append("non_finite_output")
        if ind.is_empty_mask or ind.post_fg_ratio < th.min_fg_ratio:
            reasons.append("empty_or_undersegmented_mask")
        if ind.is_all_foreground or ind.post_fg_ratio > th.max_fg_ratio:
            reasons.append("all_foreground_collapse")
        if ind.relative_fg_change > th.max_relative_fg_change:
            reasons.append("excessive_foreground_area_change")
        if ind.pre_post_dice < th.min_pre_post_dice:
            reasons.append("low_pre_post_prediction_stability")
        if (
            np.isfinite(ind.post_prompt_consistency_l2)
            and ind.post_prompt_consistency_l2 > th.max_prompt_consistency_l2
        ):
            reasons.append("poor_prompt_consistency")
        if ind.adapter_l2_drift > th.max_adapter_drift:
            reasons.append("excessive_adapter_parameter_drift")
        if np.isfinite(ind.post_entropy):
            if ind.post_entropy > th.max_post_entropy:
                reasons.append("high_post_adaptation_entropy")
            if ind.post_entropy < th.min_post_entropy:
                reasons.append("entropy_below_minimum_bound")
        return reasons

    def apply(
        self,
        tta_engine: Any,
        tta_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Accept adapted prediction or restore exact pre-adaptation state and prediction."""
        ind = compute_safety_indicators(
            pre_probs=tta_result["pre_probs"],
            post_probs=tta_result["post_probs"],
            pre_entropy=tta_result["pre_entropy"],
            post_entropy=tta_result["post_entropy"],
            post_prompt_consistency_l2=tta_result["post_prompt_consistency_l2"],
            adapter_l2_drift=tta_result["adapter_l2_drift"],
            is_finite=tta_result["is_finite"],
        )
        failed_reasons = self.check_indicators(ind)
        accepted = len(failed_reasons) == 0

        if not accepted:
            tta_engine.restore_state(tta_result["pre_snapshot"])
            final_probs = tta_result["pre_probs"]
            final_mask = tta_result["pre_mask"]
            rolled_back = True
            reasons = failed_reasons
        else:
            final_probs = tta_result["post_probs"]
            final_mask = tta_result["post_mask"]
            rolled_back = False
            reasons = ["all_safety_checks_passed"]

        decision = SafetyDecision(
            accepted=accepted,
            rolled_back=rolled_back,
            reasons=reasons,
            indicators=asdict(ind),
        )
        return {
            "final_probs": final_probs,
            "final_mask": final_mask,
            "decision": decision,
        }
