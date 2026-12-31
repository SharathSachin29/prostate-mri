"""Reproducible NIfTI loading, alignment checks, slice normalization, and prompt prep."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from skimage import transform


@dataclass(frozen=True)
class LoadedVolume:
    """Canonical-oriented NIfTI volume paired with physical voxel spacing."""

    data: np.ndarray
    voxel_spacing: Tuple[float, float, float]
    affine: np.ndarray
    orig_axcodes: Tuple[str, ...]
    canonical_axcodes: Tuple[str, ...]


def load_nifti_volume(path: Path | str, canonical: bool = True) -> LoadedVolume:
    """Load a NIfTI file, optionally reorienting to canonical RAS+ axes."""
    nii = nib.load(str(path))
    orig_axcodes = tuple(nib.aff2axcodes(nii.affine))
    if canonical:
        nii = nib.as_closest_canonical(nii)
    canonical_axcodes = tuple(nib.aff2axcodes(nii.affine))
    data = nii.get_fdata(dtype=np.float32)
    zooms = nii.header.get_zooms()
    spacing = (float(zooms[0]), float(zooms[1]), float(zooms[2]) if len(zooms) > 2 else 1.0)
    return LoadedVolume(
        data=data,
        voxel_spacing=spacing,
        affine=np.asarray(nii.affine, dtype=np.float64),
        orig_axcodes=orig_axcodes,
        canonical_axcodes=canonical_axcodes,
    )


def verify_image_label_alignment(
    image_vol: LoadedVolume,
    label_vol: LoadedVolume,
    affine_atol: float = 1e-3,
) -> None:
    """Verify spatial shape, voxel spacing, and affine alignment between image and label."""
    if image_vol.data.shape[:3] != label_vol.data.shape[:3]:
        raise ValueError(
            f"Spatial shape mismatch: image={image_vol.data.shape[:3]} vs "
            f"label={label_vol.data.shape[:3]}"
        )
    if image_vol.data.ndim == 4 and label_vol.data.ndim == 4:
        if image_vol.data.shape[3] != label_vol.data.shape[3]:
            raise ValueError(
                f"Time-frame count mismatch: image={image_vol.data.shape[3]} vs "
                f"label={label_vol.data.shape[3]}"
            )
    if not np.allclose(image_vol.voxel_spacing, label_vol.voxel_spacing, atol=affine_atol):
        raise ValueError(
            f"Voxel spacing mismatch: image={image_vol.voxel_spacing} vs "
            f"label={label_vol.voxel_spacing}"
        )
    if not np.allclose(image_vol.affine, label_vol.affine, atol=affine_atol):
        raise ValueError("Image and label affine matrices are misaligned.")


def extract_cardiac_phase(volume: np.ndarray, phase_idx: Optional[int] = None) -> np.ndarray:
    """Extract a 3D ``(H, W, Z)`` volume from a 3D or 4D ``(H, W, Z, T)`` cine array."""
    if volume.ndim == 3:
        return volume
    if volume.ndim == 4:
        if phase_idx is None:
            raise ValueError("phase_idx must be specified for 4D cine volumes.")
        if not (0 <= phase_idx < volume.shape[3]):
            raise IndexError(
                f"phase_idx={phase_idx} out of range for T={volume.shape[3]}"
            )
        return volume[..., phase_idx]
    raise ValueError(f"Expected 3D or 4D volume, got shape {volume.shape}")


def normalize_mri_slice(
    slice_2d: np.ndarray,
    lower_pct: float = 0.5,
    upper_pct: float = 99.5,
    as_uint8: bool = True,
) -> np.ndarray:
    """Clip MRI intensity outliers by percentiles and rescale to ``[0, 255]`` or ``[0, 1]``."""
    arr = np.asarray(slice_2d, dtype=np.float32)
    nonzero = arr[arr > 0]
    ref = nonzero if nonzero.size >= 16 else arr.ravel()
    lo = float(np.percentile(ref, lower_pct))
    hi = float(np.percentile(ref, upper_pct))
    if hi <= lo:
        hi = lo + 1e-6
    clipped = np.clip(arr, lo, hi)
    norm01 = (clipped - lo) / (hi - lo)
    if as_uint8:
        return np.round(norm01 * 255.0).astype(np.uint8)
    return norm01.astype(np.float32)


def resize_slice_and_label(
    slice_2d: np.ndarray,
    label_2d: Optional[np.ndarray] = None,
    target_size: int = 1024,
    cast_uint8: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Resize 2D MRI slice to 3-channel ``target_size`` and label with nearest-neighbor.

    Labels strictly use ``order=0`` (nearest-neighbor) so discrete class IDs are preserved.
    """
    if slice_2d.ndim == 2:
        img_3c = np.repeat(slice_2d[:, :, None], 3, axis=-1)
    elif slice_2d.ndim == 3 and slice_2d.shape[2] == 3:
        img_3c = slice_2d
    else:
        raise ValueError(f"Unsupported slice shape: {slice_2d.shape}")

    img_resized = transform.resize(
        img_3c,
        (target_size, target_size),
        order=3,
        preserve_range=True,
        anti_aliasing=True,
    )
    if cast_uint8:
        img_resized = np.clip(img_resized, 0, 255).astype(np.uint8)
    else:
        img_resized = img_resized.astype(np.float32)

    if label_2d is None:
        return img_resized, None

    lbl_resized = transform.resize(
        np.asarray(label_2d),
        (target_size, target_size),
        order=0,
        preserve_range=True,
        anti_aliasing=False,
    ).astype(np.int64)
    return img_resized, lbl_resized


def compute_oracle_box_from_mask(
    mask_2d: np.ndarray,
    padding_px: int = 0,
) -> Optional[Tuple[int, int, int, int]]:
    """Compute annotation-derived oracle bounding box ``(x_min, y_min, x_max, y_max)``.

    NOTE: Any experiment using this function must be explicitly labeled as
    ``prompt_mode="oracle"`` because it derives prompts from ground-truth masks.
    """
    ys, xs = np.where(mask_2d > 0)
    if ys.size == 0 or xs.size == 0:
        return None
    h, w = mask_2d.shape[:2]
    x_min = max(0, int(xs.min()) - padding_px)
    y_min = max(0, int(ys.min()) - padding_px)
    x_max = min(w - 1, int(xs.max()) + padding_px)
    y_max = min(h - 1, int(ys.max()) + padding_px)
    return (x_min, y_min, x_max, y_max)


def perturb_bounding_box(
    box: Sequence[float],
    image_hw: Tuple[int, int],
    max_shift_frac: float = 0.08,
    max_scale_frac: float = 0.08,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, int, int, int]:
    """Perturb a bounding box within valid image bounds for realistic/consistency prompts."""
    if rng is None:
        rng = np.random.default_rng()
    h, w = int(image_hw[0]), int(image_hw[1])
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(2.0, x2 - x1)
    bh = max(2.0, y2 - y1)

    dx1 = rng.uniform(-max_shift_frac, max_shift_frac) * bw
    dy1 = rng.uniform(-max_shift_frac, max_shift_frac) * bh
    dx2 = rng.uniform(-max_scale_frac, max_scale_frac) * bw
    dy2 = rng.uniform(-max_scale_frac, max_scale_frac) * bh

    nx1 = int(np.clip(round(x1 + dx1), 0, w - 2))
    ny1 = int(np.clip(round(y1 + dy1), 0, h - 2))
    nx2 = int(np.clip(round(x2 + dx2), nx1 + 1, w - 1))
    ny2 = int(np.clip(round(y2 + dy2), ny1 + 1, h - 1))
    return (nx1, ny1, nx2, ny2)
