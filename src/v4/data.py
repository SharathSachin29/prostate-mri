"""V4 CPU-testable preprocessing & provenance-tagged embedding cache helpers.

Does NOT touch or overwrite V3 caches. Encodes explicit preprocess_tag in every
provenance sidecar so skimage and cv2 caches can never silently mix.
"""
from __future__ import annotations

import numpy as np


def preprocess_slice_cv2(slice_2d: np.ndarray, target_size: int = 1024) -> np.ndarray:
    """Fast CPU bicubic resize (cv2.INTER_CUBIC) matching upstream MedSAM uint8 scaling.

    Returns float32 tensor array of shape (3, target_size, target_size) in [0, 1].
    """
    import cv2

    from src.preprocessing.nifti_utils import normalize_mri_slice

    sl = normalize_mri_slice(slice_2d, as_uint8=True)
    rgb = np.repeat(sl[:, :, None], 3, axis=-1)
    resized = cv2.resize(rgb, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32)
    mn = float(arr.min())
    mx = float(arr.max())
    denom = max(mx - mn, 1e-8)
    norm = (arr - mn) / denom
    return np.ascontiguousarray(norm.transpose(2, 0, 1), dtype=np.float32)


def make_embedding_identity_v4(
    fold_identity: dict,
    *,
    image_sha256: str,
    patient_id: str,
    site: str,
    slice_idx: int,
    shape,
    preprocess_tag: str = "cv2_inter_cubic_p0.5-99.5_uint8_1024_fp16",
) -> dict:
    """Explicit provenance identity preventing cross-backend or cross-fold cache mixing."""
    if preprocess_tag not in (
        "cv2_inter_cubic_p0.5-99.5_uint8_1024_fp16",
        "skimage_bicubic_p0.5-99.5_uint8_1024_fp16",
    ):
        raise ValueError(f"Unsupported preprocess_tag: {preprocess_tag!r}")
    return {
        **fold_identity,
        "schema": 4,
        "image_sha256": image_sha256,
        "patient_id": patient_id,
        "site": site,
        "slice": int(slice_idx),
        "shape": list(shape),
        "dtype": "float16",
        "preprocess_tag": preprocess_tag,
    }


def estimate_storage_gib(
    n_unique_slices: int,
    *,
    bytes_per_embedding: int = 2 * 1024 * 1024,
    n_folds: int = 6,
    shared_or_cleaned: bool = True,
    predictions_overhead_gib: float = 0.5,
) -> dict:
    """Estimate derived cache + artifact storage honestly before any GPU run."""
    per_fold_gib = (n_unique_slices * bytes_per_embedding) / (1024 ** 3)
    if shared_or_cleaned:
        peak_cache_gib = per_fold_gib
    else:
        peak_cache_gib = per_fold_gib * n_folds
    return {
        "n_unique_slices": int(n_unique_slices),
        "per_fold_cache_gib": round(per_fold_gib, 2),
        "peak_cache_gib": round(peak_cache_gib, 2),
        "estimated_total_peak_gib": round(peak_cache_gib + predictions_overhead_gib, 2),
        "mode": "rolling_cleanup_per_fold" if shared_or_cleaned else "retain_all_folds",
    }
