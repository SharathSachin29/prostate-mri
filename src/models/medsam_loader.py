"""Reusable MedSAM loader and inference utilities for SAFE-MedSAM.

Reuses the upstream ``segment_anything`` implementation without duplicating or
modifying the upstream MedSAM repository.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from skimage import transform

from configs.paths import get_paths

EXPECTED_MEDSAM_VIT_B_SIZE = 375049145


def ensure_medsam_on_path(medsam_repo: Optional[Path | str] = None) -> Path:
    """Add the upstream MedSAM repository to ``sys.path`` if needed."""
    repo_path = (
        Path(medsam_repo).expanduser().resolve()
        if medsam_repo is not None
        else get_paths().medsam_repo
    )
    if not (repo_path / "segment_anything").is_dir():
        raise FileNotFoundError(
            f"Upstream segment_anything directory not found under: {repo_path}"
        )
    repo_str = str(repo_path)
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    return repo_path


def count_parameters(model: torch.nn.Module) -> Dict[str, Any]:
    """Return total, trainable, frozen parameter counts and trainable percentage."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    trainable_pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "total": int(total),
        "trainable": int(trainable),
        "frozen": int(frozen),
        "trainable_pct": float(trainable_pct),
    }


def _build_sam_no_checkpoint(model_type: str) -> torch.nn.Module:
    """Instantiate upstream SAM architecture without triggering upstream disk load.

    Upstream MedSAM's ``_build_sam`` unconditionally passes ``checkpoint`` to
    ``Path(checkpoint)`` and calls ``torch.load(..., weights_only=True)`` absent.
    Building the module directly preserves the upstream repo unmodified while
    allowing strict ``weights_only=True`` loading in ``load_medsam_model``.
    """
    from functools import partial
    from segment_anything.modeling import (  # type: ignore
        ImageEncoderViT,
        MaskDecoder,
        PromptEncoder,
        Sam,
        TwoWayTransformer,
    )

    specs = {
        "vit_b": (768, 12, 12, [2, 5, 8, 11]),
        "vit_l": (1024, 24, 16, [5, 11, 17, 23]),
        "vit_h": (1280, 32, 16, [7, 15, 23, 31]),
        "default": (1280, 32, 16, [7, 15, 23, 31]),
    }
    if model_type not in specs:
        raise ValueError(f"Unsupported SAM model_type: {model_type!r}")
    embed_dim, depth, num_heads, global_attn = specs[model_type]
    prompt_embed_dim = 256
    image_size = 1024
    vit_patch_size = 16
    image_embedding_size = image_size // vit_patch_size
    return Sam(
        image_encoder=ImageEncoderViT(
            depth=depth,
            embed_dim=embed_dim,
            img_size=image_size,
            mlp_ratio=4,
            norm_layer=partial(torch.nn.LayerNorm, eps=1e-6),
            num_heads=num_heads,
            patch_size=vit_patch_size,
            qkv_bias=True,
            use_rel_pos=True,
            global_attn_indexes=global_attn,
            window_size=14,
            out_chans=prompt_embed_dim,
        ),
        prompt_encoder=PromptEncoder(
            embed_dim=prompt_embed_dim,
            image_embedding_size=(image_embedding_size, image_embedding_size),
            input_image_size=(image_size, image_size),
            mask_in_chans=16,
        ),
        mask_decoder=MaskDecoder(
            num_multimask_outputs=3,
            transformer=TwoWayTransformer(
                depth=2,
                embedding_dim=prompt_embed_dim,
                mlp_dim=2048,
                num_heads=8,
            ),
            transformer_dim=prompt_embed_dim,
            iou_head_depth=3,
            iou_head_hidden_dim=256,
        ),
        pixel_mean=[123.675, 116.28, 103.53],
        pixel_std=[58.395, 57.12, 57.375],
    )


def load_medsam_model(
    checkpoint_path: Optional[Path | str] = None,
    medsam_repo: Optional[Path | str] = None,
    device: Optional[str | torch.device] = None,
    model_type: str = "vit_b",
    verify_size: bool = True,
    freeze_all: bool = False,
) -> torch.nn.Module:
    """Load the pretrained MedSAM model with strict ``weights_only=True`` loading.

    Args:
        checkpoint_path: Path to ``medsam_vit_b.pth``. Defaults to configured path.
        medsam_repo: Path to upstream MedSAM repo. Defaults to configured path.
        device: Target PyTorch device (e.g. ``"cuda:0"`` or ``"cpu"``).
        model_type: SAM backbone variant (default ``"vit_b"``).
        verify_size: Verify expected byte size for ``medsam_vit_b.pth`` when applicable.
        freeze_all: If True, disable ``requires_grad`` on all pretrained weights.
    """
    ensure_medsam_on_path(medsam_repo)

    ckpt = (
        Path(checkpoint_path).expanduser().resolve()
        if checkpoint_path is not None
        else get_paths().medsam_checkpoint
    )
    if not ckpt.is_file():
        raise FileNotFoundError(f"MedSAM checkpoint not found: {ckpt}")

    if verify_size and ckpt.name == "medsam_vit_b.pth":
        actual_size = ckpt.stat().st_size
        if actual_size != EXPECTED_MEDSAM_VIT_B_SIZE:
            raise ValueError(
                f"Unexpected checkpoint size for {ckpt}: "
                f"got {actual_size} bytes, expected {EXPECTED_MEDSAM_VIT_B_SIZE} bytes."
            )

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"

    model = _build_sam_no_checkpoint(model_type)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    model.eval()

    if freeze_all:
        for param in model.parameters():
            param.requires_grad_(False)

    return model


def preprocess_image_for_medsam(
    image: np.ndarray,
    target_size: int = 1024,
    cast_uint8: bool = True,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Convert an image array to a normalized ``(1, 3, 1024, 1024)`` MedSAM tensor.

    Args:
        image: 2D grayscale or 3D RGB/single-channel image array.
        target_size: Spatial size expected by MedSAM (default ``1024``).
        cast_uint8: When ``True`` (default), reproduces upstream ``MedSAM_Inference.py``
            preprocessing by casting the bicubic-resized image to ``uint8`` prior to
            min-max normalization. Set ``False`` to retain floating-point precision
            after bicubic resampling (non-default alternative configuration).
    """
    if image.ndim == 2:
        img_3c = np.repeat(image[:, :, None], 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] == 1:
        img_3c = np.repeat(image, 3, axis=-1)
    elif image.ndim == 3 and image.shape[2] >= 3:
        img_3c = image[:, :, :3]
    else:
        raise ValueError(f"Unsupported image shape for MedSAM: {image.shape}")

    orig_h, orig_w = img_3c.shape[:2]
    img_resized = transform.resize(
        img_3c,
        (target_size, target_size),
        order=3,
        preserve_range=True,
        anti_aliasing=True,
    )
    if cast_uint8:
        img_resized = img_resized.astype(np.uint8)
    denom = float(np.clip(img_resized.max() - img_resized.min(), a_min=1e-8, a_max=None))
    img_norm = (img_resized - img_resized.min()) / denom
    tensor = (
        torch.from_numpy(img_norm)
        .float()
        .permute(2, 0, 1)
        .unsqueeze(0)
        .contiguous()
    )
    return tensor, (orig_h, orig_w)


def scale_box_to_1024(
    box: Sequence[float], orig_h: int, orig_w: int, target_size: int = 1024
) -> np.ndarray:
    """Scale ``[x_min, y_min, x_max, y_max]`` from original image coords to 1024x1024."""
    box_arr = np.asarray(box, dtype=np.float32).reshape(-1, 4)
    scale = np.array([orig_w, orig_h, orig_w, orig_h], dtype=np.float32)
    return (box_arr / scale) * float(target_size)


@torch.no_grad()
def predict_medsam_mask(
    medsam_model: torch.nn.Module,
    image: np.ndarray,
    box: Sequence[float],
    threshold: float = 0.5,
    cast_uint8: bool = True,
) -> Dict[str, Any]:
    """Run zero-shot MedSAM inference on a single image and bounding box."""
    device = next(medsam_model.parameters()).device
    img_tensor, (orig_h, orig_w) = preprocess_image_for_medsam(
        image, cast_uint8=cast_uint8
    )
    img_tensor = img_tensor.to(device)

    box_1024 = scale_box_to_1024(box, orig_h, orig_w)
    box_torch = torch.as_tensor(box_1024, dtype=torch.float32, device=device)[:, None, :]

    image_embedding = medsam_model.image_encoder(img_tensor)
    sparse_embeddings, dense_embeddings = medsam_model.prompt_encoder(
        points=None,
        boxes=box_torch,
        masks=None,
    )
    low_res_logits, iou_preds = medsam_model.mask_decoder(
        image_embeddings=image_embedding,
        image_pe=medsam_model.prompt_encoder.get_dense_pe(),
        sparse_prompt_embeddings=sparse_embeddings,
        dense_prompt_embeddings=dense_embeddings,
        multimask_output=False,
    )

    probs = F.interpolate(
        torch.sigmoid(low_res_logits),
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    )
    prob_np = probs.squeeze().cpu().numpy()
    mask_np = (prob_np > threshold).astype(np.uint8)
    return {
        "mask": mask_np,
        "probs": prob_np,
        "low_res_logits": low_res_logits.detach().cpu(),
        "image_embedding": image_embedding.detach().cpu(),
        "iou_pred": float(iou_preds.squeeze().item()),
    }
