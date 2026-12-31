"""Lightweight source-only coarse prostate locator for target-label-free box prompts.

Trained exclusively on source-domain MRI slices and masks so that target-domain
bounding-box prompts can be generated without ever accessing target ground truth.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage import transform

from src.models.losses import CombinedDiceBCELoss
from src.preprocessing.nifti_utils import normalize_mri_slice


class CoarseProstateUNet(nn.Module):
    """Compact 2D U-Net (~136K params) operating at 128x128 for coarse prostate ROI detection."""

    def __init__(self, base_ch: int = 16) -> None:
        super().__init__()
        self.enc1 = self._block(1, base_ch)
        self.enc2 = self._block(base_ch, base_ch * 2)
        self.enc3 = self._block(base_ch * 2, base_ch * 4)
        self.bottleneck = self._block(base_ch * 4, base_ch * 8)

        self.up3 = nn.ConvTranspose2d(base_ch * 8, base_ch * 4, kernel_size=2, stride=2)
        self.dec3 = self._block(base_ch * 8, base_ch * 4)
        self.up2 = nn.ConvTranspose2d(base_ch * 4, base_ch * 2, kernel_size=2, stride=2)
        self.dec2 = self._block(base_ch * 4, base_ch * 2)
        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch, kernel_size=2, stride=2)
        self.dec1 = self._block(base_ch * 2, base_ch)
        self.head = nn.Conv2d(base_ch, 1, kernel_size=1)

    @staticmethod
    def _block(in_c: int, out_c: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


def _prepare_128_slice(slice_2d: np.ndarray) -> np.ndarray:
    norm = normalize_mri_slice(slice_2d, as_uint8=False)
    resized = transform.resize(
        norm, (128, 128), order=1, preserve_range=True, anti_aliasing=True
    ).astype(np.float32)
    return resized


def train_coarse_locator(
    train_volume_records: List[Dict[str, str]],
    val_volume_records: List[Dict[str, str]],
    out_ckpt: Path,
    epochs: int = 12,
    lr: float = 1e-3,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Train CoarseProstateUNet strictly on source-domain train/val volumes."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def _collect(recs: List[Dict[str, str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for r in recs:
            img_3d = nib.as_closest_canonical(nib.load(r["image_path"])).get_fdata(dtype=np.float32)
            seg_3d = nib.as_closest_canonical(nib.load(r["label_path"])).get_fdata(dtype=np.float32)
            for z in range(img_3d.shape[2]):
                xs.append(_prepare_128_slice(img_3d[:, :, z]))
                m = (seg_3d[:, :, z] > 0).astype(np.float32)
                m_128 = transform.resize(
                    m, (128, 128), order=0, preserve_range=True, anti_aliasing=False
                ).astype(np.float32)
                ys.append(m_128)
        x_t = torch.from_numpy(np.stack(xs, axis=0)).unsqueeze(1)
        y_t = torch.from_numpy(np.stack(ys, axis=0)).unsqueeze(1)
        return x_t, y_t

    x_tr, y_tr = _collect(train_volume_records)
    x_va, y_va = _collect(val_volume_records)

    model = CoarseProstateUNet(base_ch=16).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    crit = CombinedDiceBCELoss(dice_weight=1.0, bce_weight=1.0)

    best_val_dice = -1.0
    batch_size = 32
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(x_tr.shape[0])
        for i in range(0, x_tr.shape[0], batch_size):
            idx = perm[i : i + batch_size]
            xb = x_tr[idx].to(dev)
            yb = y_tr[idx].to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            val_preds = []
            for i in range(0, x_va.shape[0], batch_size):
                val_preds.append(torch.sigmoid(model(x_va[i : i + batch_size].to(dev))).cpu())
            vp = (torch.cat(val_preds, dim=0) > 0.5).float()
            inter = (vp * y_va).sum().item()
            union = vp.sum().item() + y_va.sum().item()
            val_dice = (2.0 * inter / union) if union > 0 else 1.0

        if val_dice > best_val_dice:
            best_val_dice = val_dice
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "best_val_dice": best_val_dice,
                    "epoch": epoch,
                },
                out_ckpt,
            )

    return {
        "checkpoint": str(out_ckpt),
        "best_val_dice": round(best_val_dice, 4),
        "train_slices": int(x_tr.shape[0]),
        "val_slices": int(x_va.shape[0]),
    }


@torch.no_grad()
def predict_volume_boxes(
    locator: CoarseProstateUNet,
    img_3d: np.ndarray,
    prob_thresh: float = 0.35,
    min_area_128: int = 20,
    pad_px: int = 12,
    device: Optional[torch.device] = None,
) -> List[Optional[Tuple[int, int, int, int]]]:
    """Predict per-slice prostate bounding boxes strictly from unlabeled MRI slices."""
    dev = device or next(locator.parameters()).device
    locator.eval()
    h, w, num_z = img_3d.shape
    xs = torch.from_numpy(
        np.stack([_prepare_128_slice(img_3d[:, :, z]) for z in range(num_z)], axis=0)
    ).unsqueeze(1).to(dev)

    probs = torch.sigmoid(locator(xs)).squeeze(1).cpu().numpy()
    boxes: List[Optional[Tuple[int, int, int, int]]] = []
    sx = w / 128.0
    sy = h / 128.0

    for z in range(num_z):
        mask_128 = probs[z] > prob_thresh
        if int(mask_128.sum()) < min_area_128:
            boxes.append(None)
            continue
        ys, xs_idx = np.where(mask_128)
        x1 = max(0, int(np.floor(xs_idx.min() * sx)) - pad_px)
        y1 = max(0, int(np.floor(ys.min() * sy)) - pad_px)
        x2 = min(w - 1, int(np.ceil(xs_idx.max() * sx)) + pad_px)
        y2 = min(h - 1, int(np.ceil(ys.max() * sy)) + pad_px)
        if x2 <= x1 + 2 or y2 <= y1 + 2:
            boxes.append(None)
        else:
            boxes.append((x1, y1, x2, y2))
    return boxes
