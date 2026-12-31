"""SAFE-MedSAM V2: Patient/site-balanced source calibration, catastrophe guards (B7),
and interpretable risk-aware safety gating (B8).

Preserves V1 (src/safety/gate.py) completely untouched for full backwards compatibility.
Target-domain data and labels are strictly forbidden from all calibration functions.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.safety.gate import SafetyDecision, SafetyGate, SafetyIndicators, SafetyThresholds


CALIBRATION_V2_VERSION = "safe_medsam_v2.0"


@dataclass(frozen=True)
class SafetyIndicatorsV2:
    """Strictly label-free V2 indicators (includes pre/post context & prompt confidence)."""

    is_finite: bool
    losses_finite: bool
    has_invalid_adapter_params: bool
    pre_entropy: float
    post_entropy: float
    entropy_delta: float
    relative_entropy_delta: float
    entropy_increased: bool
    pre_prompt_consistency_l2: float
    post_prompt_consistency_l2: float
    consistency_delta: float
    pre_fg_ratio: float
    post_fg_ratio: float
    relative_fg_change: float
    pre_is_empty: bool
    post_is_empty: bool
    is_all_foreground: bool
    pre_post_dice: float
    prediction_disagreement: float
    adapter_l2_drift: float
    box_area_ratio: float = 0.0
    locator_mean_prob: float = float("nan")
    locator_max_prob: float = float("nan")

    def to_base_v1(self) -> SafetyIndicators:
        """Convert to V1 SafetyIndicators for B6 (corrected-calibration V1 gate)."""
        return SafetyIndicators(
            is_finite=self.is_finite,
            pre_entropy=self.pre_entropy,
            post_entropy=self.post_entropy,
            entropy_delta=self.entropy_delta,
            post_prompt_consistency_l2=self.post_prompt_consistency_l2,
            pre_fg_ratio=self.pre_fg_ratio,
            post_fg_ratio=self.post_fg_ratio,
            relative_fg_change=self.relative_fg_change,
            is_empty_mask=self.post_is_empty,
            is_all_foreground=self.is_all_foreground,
            pre_post_dice=self.pre_post_dice,
            adapter_l2_drift=self.adapter_l2_drift,
        )


def compute_safety_indicators_v2(
    pre_probs: np.ndarray,
    post_probs: np.ndarray,
    pre_entropy: float,
    post_entropy: float,
    pre_prompt_consistency_l2: float,
    post_prompt_consistency_l2: float,
    adapter_l2_drift: float,
    is_finite: bool,
    losses_finite: bool = True,
    has_invalid_adapter_params: bool = False,
    box_area_ratio: float = 0.0,
    locator_mean_prob: float = float("nan"),
    locator_max_prob: float = float("nan"),
    threshold: float = 0.5,
) -> SafetyIndicatorsV2:
    """Compute strictly label-free V2 safety indicators from pre/post states."""
    pre_mask = np.asarray(pre_probs) > threshold
    post_mask = np.asarray(post_probs) > threshold

    pre_fg_ratio = float(np.mean(pre_mask))
    post_fg_ratio = float(np.mean(post_mask))
    rel_fg_change = (
        abs(post_fg_ratio - pre_fg_ratio) / max(pre_fg_ratio, 1e-6)
        if pre_fg_ratio > 0 or post_fg_ratio > 0
        else 0.0
    )

    inter = int(np.logical_and(pre_mask, post_mask).sum())
    union = int(pre_mask.sum()) + int(post_mask.sum())
    pre_post_dice = (2.0 * inter / float(union)) if union > 0 else 1.0

    ent_finite = np.isfinite(pre_entropy) and np.isfinite(post_entropy)
    ent_delta = float(post_entropy - pre_entropy) if ent_finite else float("nan")
    rel_ent_delta = (
        float((post_entropy - pre_entropy) / max(pre_entropy, 1e-6))
        if ent_finite
        else float("nan")
    )
    cons_finite = np.isfinite(pre_prompt_consistency_l2) and np.isfinite(post_prompt_consistency_l2)
    cons_delta = (
        float(post_prompt_consistency_l2 - pre_prompt_consistency_l2)
        if cons_finite
        else float("nan")
    )

    return SafetyIndicatorsV2(
        is_finite=bool(is_finite and np.isfinite(post_probs).all() and np.isfinite(pre_probs).all()),
        losses_finite=bool(losses_finite),
        has_invalid_adapter_params=bool(has_invalid_adapter_params),
        pre_entropy=float(pre_entropy),
        post_entropy=float(post_entropy),
        entropy_delta=ent_delta,
        relative_entropy_delta=rel_ent_delta,
        entropy_increased=bool(ent_finite and post_entropy > pre_entropy),
        pre_prompt_consistency_l2=float(pre_prompt_consistency_l2),
        post_prompt_consistency_l2=float(post_prompt_consistency_l2),
        consistency_delta=cons_delta,
        pre_fg_ratio=pre_fg_ratio,
        post_fg_ratio=post_fg_ratio,
        relative_fg_change=float(rel_fg_change),
        pre_is_empty=int(pre_mask.sum()) == 0,
        post_is_empty=int(post_mask.sum()) == 0,
        is_all_foreground=post_fg_ratio >= 0.99,
        pre_post_dice=float(pre_post_dice),
        prediction_disagreement=float(1.0 - pre_post_dice),
        adapter_l2_drift=float(adapter_l2_drift),
        box_area_ratio=float(box_area_ratio),
        locator_mean_prob=float(locator_mean_prob),
        locator_max_prob=float(locator_max_prob),
    )


def compute_balanced_sample_weights(
    records: Sequence[Dict[str, Any]],
    site_key: str = "site",
    patient_key: str = "patient_id",
) -> np.ndarray:
    """Deterministic patient- and site-balanced weights summing to 1.0.

    Each source site gets equal total weight ``1 / n_sites``; within each site,
    each patient gets equal weight; within each patient, each slice gets equal weight.
    """
    n = len(records)
    if n == 0:
        return np.zeros((0,), dtype=np.float64)

    site_to_patients: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for i, r in enumerate(records):
        site_to_patients[str(r[site_key])][str(r[patient_key])].append(i)

    n_sites = len(site_to_patients)
    weights = np.zeros((n,), dtype=np.float64)
    for site, pat_map in site_to_patients.items():
        site_w = 1.0 / float(n_sites)
        pat_w = site_w / float(len(pat_map))
        for pid, idxs in pat_map.items():
            sl_w = pat_w / float(len(idxs))
            for idx in idxs:
                weights[idx] = sl_w
    return weights


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """Compute linear-interpolated weighted quantile ``q in [0, 1]`` deterministically."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[mask], w[mask]
    if v.size == 0:
        return float("nan")
    if v.size == 1:
        return float(v[0])
    order = np.argsort(v, kind="mergesort")
    v_sorted = v[order]
    w_sorted = w[order]
    cdf = np.cumsum(w_sorted) - 0.5 * w_sorted
    cdf /= np.sum(w_sorted)
    return float(np.interp(q, cdf, v_sorted))


def assert_target_excluded(
    records: Sequence[Dict[str, Any]],
    held_out_target_site: str,
    site_key: str = "site",
    patient_key: str = "patient_id",
) -> None:
    """Raise AssertionError if any held-out target site record leaks into calibration."""
    target = str(held_out_target_site).strip()
    leaked = [
        f"{r.get(site_key)}/{r.get(patient_key)}"
        for r in records
        if str(r.get(site_key, "")).strip() == target
        or str(r.get(patient_key, "")).startswith(f"{target}_")
    ]
    if leaked:
        raise AssertionError(
            f"TARGET DATA LEAKAGE DETECTED in calibration records for held-out site '{target}': "
            f"{sorted(set(leaked))[:5]}"
        )


def build_calibration_coverage_metadata(
    records: Sequence[Dict[str, Any]],
    held_out_target_site: str,
    prompt_mode: str,
    method_label: str,
    weighting: str = "patient_and_site_balanced",
    site_key: str = "site",
    patient_key: str = "patient_id",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build reproducible coverage metadata after asserting target exclusion."""
    assert_target_excluded(records, held_out_target_site, site_key=site_key, patient_key=patient_key)
    site_slices: Dict[str, int] = defaultdict(int)
    site_patients: Dict[str, set[str]] = defaultdict(set)
    pat_slices: Dict[str, int] = defaultdict(int)
    for r in records:
        s = str(r[site_key])
        p = str(r[patient_key])
        site_slices[s] += 1
        site_patients[s].add(p)
        pat_slices[p] += 1
    meta: Dict[str, Any] = {
        "version": CALIBRATION_V2_VERSION,
        "method": method_label,
        "held_out_target_site": held_out_target_site,
        "target_excluded_verified": True,
        "prompt_mode": prompt_mode,
        "weighting": weighting,
        "n_slices": len(records),
        "n_patients": len(pat_slices),
        "n_sites": len(site_slices),
        "site_slice_counts": dict(sorted(site_slices.items())),
        "site_patient_counts": {s: len(ps) for s, ps in sorted(site_patients.items())},
        "patient_slice_counts": dict(sorted(pat_slices.items())),
    }
    if extra:
        meta.update(extra)
    return meta


def calibrate_v1_thresholds_balanced(
    records: Sequence[Dict[str, Any]],
    indicators: Sequence[SafetyIndicatorsV2],
    held_out_target_site: str,
    prompt_mode: str,
    quantile: float = 0.90,
) -> Tuple[SafetyThresholds, Dict[str, Any]]:
    """B6: Calibrate V1 SafetyThresholds across ALL balanced source_val slices."""
    assert_target_excluded(records, held_out_target_site)
    if len(records) != len(indicators):
        raise ValueError("records and indicators must have equal length.")
    weights = compute_balanced_sample_weights(records)

    rel_fg = [ind.relative_fg_change for ind in indicators]
    cons_l2 = [ind.post_prompt_consistency_l2 for ind in indicators]
    drifts = [ind.adapter_l2_drift for ind in indicators]
    stabs = [ind.pre_post_dice for ind in indicators]
    ents = [ind.post_entropy for ind in indicators]

    th = SafetyThresholds(
        min_fg_ratio=1e-4,
        max_fg_ratio=0.85,
        max_relative_fg_change=weighted_quantile(rel_fg, weights, quantile),
        max_prompt_consistency_l2=weighted_quantile(cons_l2, weights, quantile),
        max_adapter_drift=weighted_quantile(drifts, weights, quantile),
        min_pre_post_dice=weighted_quantile(stabs, weights, 1.0 - quantile),
        min_post_entropy=0.0,
        max_post_entropy=weighted_quantile(ents, weights, quantile),
    )
    meta = build_calibration_coverage_metadata(
        records,
        held_out_target_site=held_out_target_site,
        prompt_mode=prompt_mode,
        method_label="B6",
        extra={"quantile": quantile, "thresholds": asdict(th)},
    )
    return th, meta


@dataclass
class CatastropheThresholds:
    """B7: Hard physical/numerical catastrophe guard thresholds (calibrated on source tails)."""

    min_baseline_fg_for_collapse_guard: float = 1e-4
    collapse_min_ratio_of_pre: float = 0.15
    max_expansion_mult_of_pre: float = 3.0
    max_fg_ratio: float = 0.85
    max_adapter_drift: float = 0.50


def calibrate_catastrophe_thresholds_balanced(
    records: Sequence[Dict[str, Any]],
    indicators: Sequence[SafetyIndicatorsV2],
    held_out_target_site: str,
    prompt_mode: str,
    drift_quantile: float = 0.99,
    drift_margin: float = 1.5,
) -> Tuple[CatastropheThresholds, Dict[str, Any]]:
    """Calibrate B7 hard catastrophe bounds strictly on source_val extreme tails."""
    assert_target_excluded(records, held_out_target_site)
    weights = compute_balanced_sample_weights(records)
    drifts = [ind.adapter_l2_drift for ind in indicators if ind.is_finite]
    w_finite = [w for ind, w in zip(indicators, weights) if ind.is_finite]
    q99_drift = weighted_quantile(drifts, w_finite, drift_quantile) if drifts else 0.5
    max_drift = float(max(0.35, q99_drift * drift_margin)) if np.isfinite(q99_drift) else 0.50

    cth = CatastropheThresholds(
        min_baseline_fg_for_collapse_guard=1e-4,
        collapse_min_ratio_of_pre=0.15,
        max_expansion_mult_of_pre=3.0,
        max_fg_ratio=0.85,
        max_adapter_drift=round(max_drift, 6),
    )
    meta = build_calibration_coverage_metadata(
        records,
        held_out_target_site=held_out_target_site,
        prompt_mode=prompt_mode,
        method_label="B7",
        extra={"drift_quantile": drift_quantile, "drift_margin": drift_margin, "thresholds": asdict(cth)},
    )
    return cth, meta


class CatastropheGuardGate:
    """B7: Rejects only genuine numerical, parameter, collapse, or explosion failures.

    Legitimate empty-to-empty slices (``pre_is_empty=True`` and ``post_is_empty=True``)
    are explicitly NOT classified as failures.
    """

    def __init__(self, thresholds: CatastropheThresholds | None = None) -> None:
        self.thresholds = thresholds or CatastropheThresholds()

    def check_indicators(self, ind: SafetyIndicatorsV2) -> List[str]:
        reasons: List[str] = []
        th = self.thresholds

        if not ind.is_finite:
            reasons.append("non_finite_output")
        if not ind.losses_finite:
            reasons.append("non_finite_loss")
        if ind.has_invalid_adapter_params:
            reasons.append("invalid_adapter_params")

        # Empty / collapse guard conditioned on baseline context
        if (not ind.pre_is_empty) and ind.post_is_empty:
            reasons.append("catastrophic_empty_collapse")
        elif (
            ind.pre_fg_ratio >= th.min_baseline_fg_for_collapse_guard
            and ind.post_fg_ratio < th.collapse_min_ratio_of_pre * ind.pre_fg_ratio
        ):
            reasons.append("catastrophic_area_collapse")

        # Extreme foreground expansion guard
        if ind.is_all_foreground or ind.post_fg_ratio > th.max_fg_ratio:
            reasons.append("all_foreground_collapse")
        elif (
            ind.pre_fg_ratio >= th.min_baseline_fg_for_collapse_guard
            and ind.post_fg_ratio > th.max_expansion_mult_of_pre * ind.pre_fg_ratio
        ):
            reasons.append("catastrophic_foreground_expansion")

        if not np.isfinite(ind.adapter_l2_drift) or ind.adapter_l2_drift > th.max_adapter_drift:
            reasons.append("catastrophic_adapter_drift")

        return reasons

    def apply(
        self,
        tta_engine: Any,
        tta_result: Dict[str, Any],
        ind: SafetyIndicatorsV2,
    ) -> Dict[str, Any]:
        failed = self.check_indicators(ind)
        accepted = len(failed) == 0
        if not accepted:
            tta_engine.restore_state(tta_result["pre_snapshot"])
            final_probs = tta_result["pre_probs"]
            final_mask = tta_result["pre_mask"]
            rolled_back = True
            reasons = failed
        else:
            final_probs = tta_result["post_probs"]
            final_mask = tta_result["post_mask"]
            rolled_back = False
            reasons = ["all_catastrophe_guards_passed"]
        return {
            "final_probs": final_probs,
            "final_mask": final_mask,
            "decision": SafetyDecision(
                accepted=accepted,
                rolled_back=rolled_back,
                reasons=reasons,
                indicators=asdict(ind),
            ),
        }


@dataclass
class RiskModelV2Config:
    """Simple, interpretable standardized linear risk model for B8 (SAFE-MedSAM V2).

    Risk score = ``sum_i weight_i * ((feature_i - mean_i) / std_i) + intercept``.
    Higher risk score indicates higher predicted probability of harmful adaptation.
    """

    feature_names: List[str]
    means: List[float]
    stds: List[float]
    weights: List[float]
    intercept: float = 0.0
    risk_threshold: float = 0.0
    model_type: str = "standardized_linear"
    catastrophe: CatastropheThresholds = field(default_factory=CatastropheThresholds)
    calibration_version: str = CALIBRATION_V2_VERSION


def extract_feature_value(ind: SafetyIndicatorsV2, name: str) -> float:
    val = getattr(ind, name)
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    return float(val)


class RiskAwareSafetyGateV2:
    """B8: Hard catastrophe guards (B7) + interpretable source-calibrated risk threshold."""

    def __init__(self, config: RiskModelV2Config) -> None:
        self.config = config
        self.catastrophe_gate = CatastropheGuardGate(config.catastrophe)

    def score_risk(self, ind: SafetyIndicatorsV2) -> float:
        cfg = self.config
        if not cfg.feature_names:
            return 0.0
        total = float(cfg.intercept)
        for fname, mu, sd, w in zip(cfg.feature_names, cfg.means, cfg.stds, cfg.weights):
            x = extract_feature_value(ind, fname)
            if not np.isfinite(x):
                return float("inf")
            denom = sd if sd > 1e-12 else 1.0
            total += float(w) * ((x - float(mu)) / denom)
        return float(total)

    def evaluate(self, ind: SafetyIndicatorsV2) -> Tuple[bool, float, List[str]]:
        cat_reasons = self.catastrophe_gate.check_indicators(ind)
        risk = self.score_risk(ind)
        reasons = list(cat_reasons)
        if not np.isfinite(risk):
            reasons.append("non_finite_risk_score")
        elif self.config.feature_names and risk > self.config.risk_threshold:
            reasons.append("elevated_predicted_harm_risk")
        return len(reasons) == 0, risk, reasons

    def apply(
        self,
        tta_engine: Any,
        tta_result: Dict[str, Any],
        ind: SafetyIndicatorsV2,
    ) -> Dict[str, Any]:
        accepted, risk, reasons = self.evaluate(ind)
        if not accepted:
            tta_engine.restore_state(tta_result["pre_snapshot"])
            final_probs = tta_result["pre_probs"]
            final_mask = tta_result["pre_mask"]
            rolled_back = True
            out_reasons = reasons
        else:
            final_probs = tta_result["post_probs"]
            final_mask = tta_result["post_mask"]
            rolled_back = False
            out_reasons = ["all_v2_safety_checks_passed"]

        ind_dict = asdict(ind)
        ind_dict["v2_risk_score"] = risk
        ind_dict["v2_risk_threshold"] = self.config.risk_threshold
        return {
            "final_probs": final_probs,
            "final_mask": final_mask,
            "risk_score": risk,
            "decision": SafetyDecision(
                accepted=accepted,
                rolled_back=rolled_back,
                reasons=out_reasons,
                indicators=ind_dict,
            ),
        }


def check_adapter_params_finite(model: Any) -> bool:
    """Return True iff all adapter parameters are finite tensors."""
    for p in model.adapter.parameters():
        if not bool(torch.isfinite(p).all().item()):
            return False
    return True


def save_calibration_json(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_calibration_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
