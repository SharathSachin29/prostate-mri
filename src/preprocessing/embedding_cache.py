"""Frozen MedSAM embedding cache utilities and physical storage budget estimator."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch

from src.models.medsam_loader import preprocess_image_for_medsam


def estimate_embedding_cache_bytes(
    num_slices: int,
    dtype: str = "float16",
    emb_shape: Tuple[int, int, int] = (256, 64, 64),
    overhead_factor: float = 1.05,
) -> Dict[str, float]:
    """Estimate disk bytes required to cache frozen MedSAM ``(256, 64, 64)`` embeddings."""
    bytes_per_elem = {"float16": 2, "bfloat16": 2, "float32": 4}.get(dtype)
    if bytes_per_elem is None:
        raise ValueError(f"Unsupported embedding cache dtype: {dtype}")

    elems_per_slice = int(np.prod(emb_shape))
    raw_bytes_per_slice = elems_per_slice * bytes_per_elem
    total_bytes = num_slices * raw_bytes_per_slice * overhead_factor
    return {
        "num_slices": float(num_slices),
        "bytes_per_slice": float(raw_bytes_per_slice),
        "mb_per_slice": float(raw_bytes_per_slice / (1024**2)),
        "estimated_total_bytes": float(total_bytes),
        "estimated_total_gb": float(total_bytes / (1024**3)),
    }


def check_storage_budget(
    target_dir: Path | str,
    estimated_bytes: float,
    min_free_reserve_gb: float = 10.0,
) -> Dict[str, Any]:
    """Verify whether target filesystem has enough space while keeping a safety reserve."""
    path = Path(target_dir)
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    reserve_bytes = min_free_reserve_gb * (1024**3)
    fits = (usage.free - estimated_bytes) >= reserve_bytes
    return {
        "probe_path": str(probe),
        "free_gb": float(usage.free / (1024**3)),
        "estimated_gb": float(estimated_bytes / (1024**3)),
        "reserve_gb": float(min_free_reserve_gb),
        "fits_within_budget": bool(fits),
    }


@torch.no_grad()
def extract_and_save_embedding(
    medsam_model: torch.nn.Module,
    image_2d: np.ndarray,
    out_path: Path | str,
    dtype: str = "float16",
    cast_uint8: bool = True,
) -> Path:
    """Compute frozen ViT-B image embedding for one slice and save to ``.pt``."""
    device = next(medsam_model.parameters()).device
    tensor, _ = preprocess_image_for_medsam(image_2d, cast_uint8=cast_uint8)
    emb = medsam_model.image_encoder(tensor.to(device)).squeeze(0).detach().cpu()
    if dtype == "float16":
        emb = emb.half()
    elif dtype == "float32":
        emb = emb.float()
    else:
        raise ValueError(f"Unsupported embedding dtype: {dtype}")

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(emb, dest)
    return dest
