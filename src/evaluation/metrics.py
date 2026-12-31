"""Segmentation, adaptation gain, harm, and failure-detection metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage, stats
from sklearn.metrics import roc_auc_score


def compute_dice(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    empty_both_value: float = 1.0,
) -> Dict[str, Any]:
    """Compute binary Dice similarity coefficient with explicit empty-mask handling."""
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs gt={gt.shape}")

    pred_sum = int(pred.sum())
    gt_sum = int(gt.sum())
    if pred_sum == 0 and gt_sum == 0:
        return {"dice": float(empty_both_value), "empty_status": "both_empty"}
    if pred_sum == 0:
        return {"dice": 0.0, "empty_status": "pred_empty"}
    if gt_sum == 0:
        return {"dice": 0.0, "empty_status": "gt_empty"}

    inter = int(np.logical_and(pred, gt).sum())
    dice = (2.0 * inter) / float(pred_sum + gt_sum)
    return {"dice": float(dice), "empty_status": "non_empty"}


def _extract_surface(mask: np.ndarray) -> np.ndarray:
    """Extract 1-voxel surface border using connectivity-1 binary erosion."""
    struct = ndimage.generate_binary_structure(mask.ndim, 1)
    eroded = ndimage.binary_erosion(mask, structure=struct, border_value=0)
    return np.logical_xor(mask, eroded)


def compute_hd95(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    voxel_spacing: Sequence[float] = (1.0, 1.0, 1.0),
) -> Dict[str, Any]:
    """Compute 95th-percentile Hausdorff Distance using physical voxel spacing."""
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    if pred.shape != gt.shape:
        raise ValueError(f"Shape mismatch: pred={pred.shape} vs gt={gt.shape}")

    pred_empty = not bool(pred.any())
    gt_empty = not bool(gt.any())
    if pred_empty and gt_empty:
        return {"hd95": 0.0, "empty_status": "both_empty"}
    if pred_empty:
        return {"hd95": float("nan"), "empty_status": "pred_empty"}
    if gt_empty:
        return {"hd95": float("nan"), "empty_status": "gt_empty"}

    spacing = tuple(float(s) for s in voxel_spacing[: pred.ndim])
    if len(spacing) != pred.ndim:
        raise ValueError(
            f"voxel_spacing length {len(spacing)} does not match mask ndim={pred.ndim}"
        )

    pred_surf = _extract_surface(pred)
    gt_surf = _extract_surface(gt)

    dt_gt = ndimage.distance_transform_edt(~gt_surf, sampling=spacing)
    dt_pred = ndimage.distance_transform_edt(~pred_surf, sampling=spacing)

    d_pred_to_gt = dt_gt[pred_surf]
    d_gt_to_pred = dt_pred[gt_surf]
    all_dists = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    hd95 = float(np.percentile(all_dists, 95))
    return {"hd95": hd95, "empty_status": "non_empty"}


def compute_adaptation_gain(
    adapted_scores: Sequence[float],
    baseline_scores: Sequence[float],
) -> np.ndarray:
    """Compute per-case adaptation gain (adapted - baseline)."""
    a = np.asarray(adapted_scores, dtype=np.float64)
    b = np.asarray(baseline_scores, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: adapted={a.shape} vs baseline={b.shape}")
    return a - b


def compute_negative_transfer_rate(
    gains: Sequence[float],
    harm_threshold: float = 0.0,
) -> float:
    """Fraction of cases degraded by more than ``harm_threshold``."""
    arr = np.asarray(gains, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.mean(arr < -abs(harm_threshold)))


def paired_adaptation_harm_summary(
    baseline_scores: Sequence[float],
    adapted_scores: Sequence[float],
    harm_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Compute paired gain, negative-transfer rate, and Wilcoxon test summary."""
    b = np.asarray(baseline_scores, dtype=np.float64)
    a = np.asarray(adapted_scores, dtype=np.float64)
    gains = compute_adaptation_gain(a, b)
    n = int(gains.size)
    if n == 0:
        return {"n": 0}

    improved = int(np.sum(gains > abs(harm_threshold)))
    harmed = int(np.sum(gains < -abs(harm_threshold)))
    unchanged = n - improved - harmed

    wilcoxon_p: Optional[float] = None
    if n >= 2 and np.any(gains != 0):
        try:
            _, p_val = stats.wilcoxon(gains)
            wilcoxon_p = float(p_val)
        except ValueError:
            wilcoxon_p = None

    return {
        "n": n,
        "mean_baseline": float(np.mean(b)),
        "mean_adapted": float(np.mean(a)),
        "mean_gain": float(np.mean(gains)),
        "median_gain": float(np.median(gains)),
        "std_gain": float(np.std(gains, ddof=1)) if n > 1 else 0.0,
        "min_gain": float(np.min(gains)),
        "max_gain": float(np.max(gains)),
        "improved_count": improved,
        "unchanged_count": unchanged,
        "harmed_count": harmed,
        "negative_transfer_rate": compute_negative_transfer_rate(
            gains, harm_threshold=harm_threshold
        ),
        "wilcoxon_p_value": wilcoxon_p,
    }


def compute_failure_detection_auroc(
    risk_scores: Sequence[float],
    is_failure: Sequence[bool | int],
) -> Optional[float]:
    """Compute AUROC for detecting degraded/failed adaptations; returns None if single-class."""
    scores = np.asarray(risk_scores, dtype=np.float64)
    labels = np.asarray(is_failure, dtype=np.int32)
    if scores.size == 0 or scores.shape != labels.shape:
        return None
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def aggregate_patient_metrics(
    records: Iterable[Dict[str, Any]],
    metric_keys: Sequence[str] = ("dice", "hd95"),
) -> Dict[str, Any]:
    """Aggregate per-structure or per-case records to patient-level means and cohort summary."""
    by_patient: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_patient[str(rec["patient_id"])].append(rec)

    patient_summaries: Dict[str, Dict[str, float]] = {}
    cohort_values: Dict[str, List[float]] = {k: [] for k in metric_keys}

    for pid, items in sorted(by_patient.items()):
        p_summary: Dict[str, float] = {}
        for k in metric_keys:
            vals = [float(it[k]) for it in items if k in it and not np.isnan(float(it[k]))]
            p_mean = float(np.mean(vals)) if vals else float("nan")
            p_summary[k] = p_mean
            if not np.isnan(p_mean):
                cohort_values[k].append(p_mean)
        patient_summaries[pid] = p_summary

    cohort_summary: Dict[str, Dict[str, float]] = {}
    for k, vals in cohort_values.items():
        if vals:
            cohort_summary[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median": float(np.median(vals)),
                "n_patients": float(len(vals)),
            }
        else:
            cohort_summary[k] = {
                "mean": float("nan"),
                "std": float("nan"),
                "median": float("nan"),
                "n_patients": 0.0,
            }

    return {
        "per_patient": patient_summaries,
        "cohort_summary": cohort_summary,
    }
