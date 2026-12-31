"""Lightweight residual feature adapters and SafeMedSAM wrapper."""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .medsam_loader import count_parameters


class ResidualBottleneckAdapter(nn.Module):
    """Lightweight residual bottleneck adapter on ``(B, 256, 64, 64)`` MedSAM embeddings.

    Uses a 1x1 bottleneck projection, GroupNorm, GELU, 3x3 spatial refinement conv,
    and a zero-initialized 1x1 output projection so the adapter starts as an exact
    identity mapping (``adapter(x) == x``).
    """

    def __init__(
        self,
        in_channels: int = 256,
        bottleneck_dim: int = 64,
        num_groups: int = 8,
    ) -> None:
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
        groups = min(num_groups, bottleneck_dim)
        while bottleneck_dim % groups != 0 and groups > 1:
            groups -= 1

        self.in_channels = int(in_channels)
        self.bottleneck_dim = int(bottleneck_dim)

        self.down = nn.Conv2d(in_channels, bottleneck_dim, kernel_size=1, bias=False)
        self.norm1 = nn.GroupNorm(groups, bottleneck_dim)
        self.act1 = nn.GELU()
        self.spatial = nn.Conv2d(
            bottleneck_dim, bottleneck_dim, kernel_size=3, padding=1, bias=True
        )
        self.norm2 = nn.GroupNorm(groups, bottleneck_dim)
        self.act2 = nn.GELU()
        self.up = nn.Conv2d(bottleneck_dim, in_channels, kernel_size=1, bias=True)

        # Identity-preserving initialization: zero residual output at step 0
        nn.init.zeros_(self.up.weight)
        if self.up.bias is not None:
            nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act1(self.norm1(self.down(x)))
        h = self.act2(self.norm2(self.spatial(h)))
        residual = self.up(h)
        return x + residual


class SafeMedSAMModel(nn.Module):
    """MedSAM ViT-B wrapper with frozen backbone and trainable embedding adapter."""

    def __init__(
        self,
        medsam_model: nn.Module,
        adapter: Optional[ResidualBottleneckAdapter] = None,
        bottleneck_dim: int = 64,
    ) -> None:
        super().__init__()
        self.medsam = medsam_model
        for param in self.medsam.parameters():
            param.requires_grad_(False)
        self.medsam.eval()

        if adapter is None:
            adapter = ResidualBottleneckAdapter(
                in_channels=256, bottleneck_dim=bottleneck_dim
            )
        self.adapter = adapter
        device = next(self.medsam.parameters()).device
        self.adapter.to(device)

    def train(self, mode: bool = True) -> "SafeMedSAMModel":
        """Keep pretrained MedSAM in eval mode while toggling adapter train/eval."""
        super().train(mode)
        self.medsam.eval()
        self.adapter.train(mode)
        return self

    @torch.no_grad()
    def encode_image(self, image_1024: torch.Tensor) -> torch.Tensor:
        """Extract frozen ViT-B image embeddings ``(B, 256, 64, 64)``."""
        return self.medsam.image_encoder(image_1024)

    def forward_from_embeddings(
        self,
        image_embeddings: torch.Tensor,
        box_1024: torch.Tensor,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Adapt frozen embeddings and decode segmentation logits with grad flow."""
        if box_1024.ndim == 2:
            box_torch = box_1024[:, None, :]
        elif box_1024.ndim == 3:
            box_torch = box_1024
        else:
            raise ValueError(f"Expected 2D or 3D box_1024 tensor, got {box_1024.shape}")

        adapted_embeddings = self.adapter(image_embeddings)

        with torch.no_grad():
            sparse_embeddings, dense_embeddings = self.medsam.prompt_encoder(
                points=None,
                boxes=box_torch.float(),
                masks=None,
            )
            image_pe = self.medsam.prompt_encoder.get_dense_pe()

        low_res_logits, iou_preds = self.medsam.mask_decoder(
            image_embeddings=adapted_embeddings,
            image_pe=image_pe,
            sparse_prompt_embeddings=sparse_embeddings,
            dense_prompt_embeddings=dense_embeddings,
            multimask_output=False,
        )

        out: Dict[str, torch.Tensor] = {
            "low_res_logits": low_res_logits,
            "iou_preds": iou_preds,
            "adapted_embeddings": adapted_embeddings,
        }
        if output_size is not None:
            out["logits"] = F.interpolate(
                low_res_logits,
                size=output_size,
                mode="bilinear",
                align_corners=False,
            )
        else:
            out["logits"] = low_res_logits
        return out

    def forward(
        self,
        image_1024: torch.Tensor,
        box_1024: torch.Tensor,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> Dict[str, torch.Tensor]:
        """Full forward pass from ``(B, 3, 1024, 1024)`` image and ``box_1024``."""
        image_embeddings = self.encode_image(image_1024)
        return self.forward_from_embeddings(
            image_embeddings=image_embeddings,
            box_1024=box_1024,
            output_size=output_size,
        )

    def snapshot_adapter_state(self) -> OrderedDict[str, torch.Tensor]:
        """Return an exact detached CPU clone of the adapter parameters."""
        return OrderedDict(
            (k, v.detach().cpu().clone()) for k, v in self.adapter.state_dict().items()
        )

    def restore_adapter_state(self, snapshot: Dict[str, torch.Tensor]) -> None:
        """Restore adapter parameters identically from a saved snapshot."""
        device = next(self.adapter.parameters()).device
        restored = OrderedDict(
            (k, v.detach().to(device=device, dtype=self.adapter.state_dict()[k].dtype).clone())
            for k, v in snapshot.items()
        )
        self.adapter.load_state_dict(restored, strict=True)

    def parameter_summary(self) -> Dict[str, Any]:
        """Report total, frozen, adapter, and trainable parameter statistics."""
        overall = count_parameters(self)
        adapter_stats = count_parameters(self.adapter)
        return {
            "total": overall["total"],
            "trainable": overall["trainable"],
            "frozen": overall["frozen"],
            "adapter_params": adapter_stats["total"],
            "trainable_pct": overall["trainable_pct"],
        }
