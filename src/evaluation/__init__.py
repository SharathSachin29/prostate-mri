"""Evaluation metrics for 2D/3D medical segmentation and TTA safety analysis."""

from .benchmark import (
    calibrate_safety_from_source_val,
    load_adapter_weights,
    run_benchmark_suite,
)
from .metrics import (
    aggregate_patient_metrics,
    compute_adaptation_gain,
    compute_dice,
    compute_failure_detection_auroc,
    compute_hd95,
    compute_negative_transfer_rate,
    paired_adaptation_harm_summary,
)

__all__ = [
    "aggregate_patient_metrics",
    "calibrate_safety_from_source_val",
    "compute_adaptation_gain",
    "compute_dice",
    "compute_failure_detection_auroc",
    "compute_hd95",
    "compute_negative_transfer_rate",
    "load_adapter_weights",
    "paired_adaptation_harm_summary",
    "run_benchmark_suite",
]
