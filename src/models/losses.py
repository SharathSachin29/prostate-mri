"""Supervised segmentation losses for source-domain adapter training."""

from __future__ import annotations

import torch
import torch.nn as nn


class BinaryDiceLoss(nn.Module):
    """Soft binary Dice loss operating on segmentation logits."""

    def __init__(self, smooth: float = 1e-5) -> None:
        super().__init__()
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        targets_f = targets.float()
        dims = tuple(range(1, probs.ndim))
        intersection = (probs * targets_f).sum(dim=dims)
        union = probs.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice.mean()


class CombinedDiceBCELoss(nn.Module):
    """Weighted sum of Binary Dice loss and BCEWithLogitsLoss."""

    def __init__(
        self,
        dice_weight: float = 1.0,
        bce_weight: float = 1.0,
        smooth: float = 1e-5,
    ) -> None:
        super().__init__()
        self.dice_weight = float(dice_weight)
        self.bce_weight = float(bce_weight)
        self.dice = BinaryDiceLoss(smooth=smooth)
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        return self.dice_weight * self.dice(logits, targets_f) + self.bce_weight * self.bce(
            logits, targets_f
        )
