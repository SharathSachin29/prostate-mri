"""V4 locator configuration, recall-aware source selection, and conservative 2-gap L3 recovery.

Diagnostic findings (source-only, v3-003 HK & BIDMC, zero target labels):
  1. L1/L2 (192x192 with intensity+flip aug) were still climbing at epoch 12 while already
     reducing source-val HD95 by 6.4-7.1 mm on BIDMC vs L0 (18.0 -> 10.9-11.6 mm).
  2. V3 ranking (0.7*coverage + 0.3*precision) selected th=0.45 on BIDMC source val,
     reducing headroom for recall under domain shift.
  3. Extended L3 allows recovering 1- or 2-slice interior gaps strictly when bounding
     detections agree and weak image evidence supports every recovered slice. Never
     extrapolates at volume edges or fabricates boxes on confident background.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

from src.v3.geometry import area, box_iou

LOCATOR_THRESHOLDS_V4: Tuple[float, ...] = (0.15, 0.20, 0.25, 0.35, 0.45, 0.50)
LOCATOR_MAX_EPOCHS_V4: int = 25
LOCATOR_PATIENCE_V4: int = 6
LOCATOR_BATCH_SIZE_V4: int = 32
LOCATOR_MIN_SOURCE_RECALL: float = 0.90


def locator_score_v4(
    recall: float,
    coverage: float,
    precision: float,
    *,
    w_recall: float = 0.50,
    w_coverage: float = 0.30,
    w_precision: float = 0.20,
) -> float:
    """Recall-aware source-validation ranking score."""
    if not (abs((w_recall + w_coverage + w_precision) - 1.0) < 1e-6):
        raise ValueError("Weights must sum to 1.0")
    return float(w_recall * recall + w_coverage * coverage + w_precision * precision)


def select_locator_v4(
    reports: Sequence[Dict],
    *,
    min_recall: float = LOCATOR_MIN_SOURCE_RECALL,
) -> Dict:
    """Select locator strictly on source-val metrics, prioritizing recall >= min_recall."""
    if not reports:
        raise ValueError("Empty locator reports")
    scored = []
    for r in reports:
        s = locator_score_v4(
            float(r["foreground_recall"]),
            float(r["mean_coverage"]),
            float(r["foreground_precision"]),
        )
        scored.append({**r, "score_v4": s})

    feasible = [r for r in scored if float(r["foreground_recall"]) >= min_recall]
    pool = feasible if feasible else scored
    best = max(pool, key=lambda r: (r["score_v4"], r["foreground_recall"], r["mean_coverage"]))
    l0_candidates = [
        r for r in scored if r["variant"] == "L0" and abs(r["threshold"] - 0.35) < 1e-6 and not r["recover"]
    ]
    l0_ref = l0_candidates[0] if l0_candidates else scored[0]
    spec = lambda x: {k: x[k] for k in ("variant", "threshold", "recover")}
    return {
        "L0": spec(l0_ref),
        "selected": spec(best),
        "recall_constraint_met": bool(feasible),
        "min_recall_target": float(min_recall),
        "reports": scored,
    }


def recover_boxes_v4(
    boxes: Sequence[Optional[Tuple[int, int, int, int]]],
    confidence: Sequence[float],
    weak_boxes: Sequence[Optional[Tuple[int, int, int, int]]],
    *,
    min_conf: float = 0.20,
    neighbor_iou_1gap: float = 0.35,
    neighbor_iou_2gap: float = 0.50,
    min_weak_iou: float = 0.20,
) -> Tuple[List[Optional[Tuple[int, int, int, int]]], List[str]]:
    """Conservative 1- and 2-slice interior gap recovery using image-only evidence."""
    n = len(boxes)
    if not (n == len(confidence) == len(weak_boxes)):
        raise ValueError("Inconsistent volume length")
    out = list(boxes)
    status = ["detected" if b is not None else "absent_or_unreliable" for b in boxes]

    # Pass 1: single interior gap (identical semantics to V3)
    for z in range(1, n - 1):
        a, b = boxes[z - 1], boxes[z + 1]
        if out[z] is not None or not math.isfinite(confidence[z]) or confidence[z] < min_conf:
            continue
        if a is None or b is None or box_iou(a, b) < neighbor_iou_1gap:
            continue
        c = tuple(round((x + y) / 2) for x, y in zip(a, b))
        if area(c) > 0 and box_iou(c, weak_boxes[z]) >= min_weak_iou:
            out[z] = c
            status[z] = "recovered_uncertain_1gap"

    # Pass 2: 2-slice interior gap only with tighter neighbor IoU and weak evidence on BOTH slices
    for z in range(1, n - 2):
        if out[z] is not None or out[z + 1] is not None:
            continue
        a, b = boxes[z - 1], boxes[z + 2]
        if a is None or b is None or box_iou(a, b) < neighbor_iou_2gap:
            continue
        if not (math.isfinite(confidence[z]) and math.isfinite(confidence[z + 1])):
            continue
        if confidence[z] < min_conf or confidence[z + 1] < min_conf:
            continue
        c1 = tuple(round((2 * x + y) / 3) for x, y in zip(a, b))
        c2 = tuple(round((x + 2 * y) / 3) for x, y in zip(a, b))
        if (
            area(c1) > 0
            and area(c2) > 0
            and box_iou(c1, weak_boxes[z]) >= min_weak_iou
            and box_iou(c2, weak_boxes[z + 1]) >= min_weak_iou
        ):
            out[z] = c1
            out[z + 1] = c2
            status[z] = "recovered_uncertain_2gap"
            status[z + 1] = "recovered_uncertain_2gap"

    return out, status
