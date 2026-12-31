"""Source-domain adapter trainer with checkpointing, resumption, and VRAM logging."""

from __future__ import annotations

import csv
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .adapters import SafeMedSAMModel
from .losses import CombinedDiceBCELoss


def set_reproducible_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """Configuration for source-domain adapter training."""

    epochs: int = 10
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_accum_steps: int = 4
    max_grad_norm: float = 1.0
    use_amp: bool = True
    patience: int = 5
    dice_weight: float = 1.0
    bce_weight: float = 1.0
    seed: int = 42
    use_cached_embeddings: bool = True


class SourceAdapterTrainer:
    """Supervised trainer for SafeMedSAM adapter weights on source-domain data."""

    def __init__(
        self,
        model: SafeMedSAMModel,
        config: TrainConfig,
        output_dir: Path | str,
        device: Optional[str | torch.device] = None,
    ) -> None:
        self.model = model
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(
            device if device is not None else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        self.model.to(self.device)

        trainable_params = [p for p in self.model.adapter.parameters() if p.requires_grad]
        if not trainable_params:
            raise ValueError("No trainable adapter parameters found.")

        self.optimizer = torch.optim.AdamW(
            trainable_params, lr=config.lr, weight_decay=config.weight_decay
        )
        self.criterion = CombinedDiceBCELoss(
            dice_weight=config.dice_weight, bce_weight=config.bce_weight
        )
        self.amp_enabled = bool(config.use_amp and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp_enabled)

        self.start_epoch = 1
        self.best_val_dice = -1.0
        self.epochs_without_improve = 0
        self.history: List[Dict[str, Any]] = []

    def _compute_batch_logits(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        boxes = batch["box_1024"].to(self.device, non_blocking=True)
        targets = batch["mask"].to(self.device, non_blocking=True)
        target_hw = (targets.shape[-2], targets.shape[-1])

        if self.config.use_cached_embeddings and "image_embedding" in batch:
            emb = batch["image_embedding"].to(self.device, non_blocking=True)
            out = self.model.forward_from_embeddings(
                image_embeddings=emb, box_1024=boxes, output_size=target_hw
            )
        else:
            img = batch["image_1024"].to(self.device, non_blocking=True)
            out = self.model(
                image_1024=img, box_1024=boxes, output_size=target_hw
            )
        return out["logits"]

    @staticmethod
    def _hard_dice(logits: torch.Tensor, targets: torch.Tensor) -> float:
        preds = (torch.sigmoid(logits) > 0.5).float()
        targets_f = (targets > 0.5).float()
        dims = tuple(range(1, preds.ndim))
        inter = (preds * targets_f).sum(dim=dims)
        union = preds.sum(dim=dims) + targets_f.sum(dim=dims)
        dice = torch.where(union > 0, (2.0 * inter) / union.clamp_min(1e-8), torch.ones_like(union))
        return float(dice.mean().item())

    def save_checkpoint(self, path: Path, epoch: int, is_best: bool = False) -> None:
        payload = {
            "epoch": epoch,
            "adapter_state_dict": self.model.adapter.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_dice": self.best_val_dice,
            "epochs_without_improve": self.epochs_without_improve,
            "history": self.history,
            "config": asdict(self.config),
            "is_best": is_best,
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: Path | str) -> int:
        ckpt = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.model.adapter.load_state_dict(ckpt["adapter_state_dict"], strict=True)
        self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scaler_state_dict" in ckpt:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.best_val_dice = float(ckpt.get("best_val_dice", -1.0))
        self.epochs_without_improve = int(ckpt.get("epochs_without_improve", 0))
        self.history = list(ckpt.get("history", []))
        self.start_epoch = int(ckpt["epoch"]) + 1
        return self.start_epoch

    def _write_logs(self) -> None:
        json_path = self.output_dir / "training_history.json"
        csv_path = self.output_dir / "training_history.csv"
        with json_path.open("w", encoding="utf-8") as f:
            json.dump(
                {"config": asdict(self.config), "history": self.history},
                f,
                indent=2,
            )
        if self.history:
            fieldnames = list(self.history[0].keys())
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(self.history)

    def _run_epoch(self, loader: DataLoader, train: bool) -> Dict[str, float]:
        self.model.train(train)
        total_loss = 0.0
        total_dice = 0.0
        steps = 0

        if train:
            self.optimizer.zero_grad(set_to_none=True)

        num_batches = len(loader)
        for idx, batch in enumerate(loader):
            targets = batch["mask"].to(self.device, non_blocking=True)
            ctx = torch.enable_grad() if train else torch.no_grad()
            with ctx:
                with torch.amp.autocast(
                    "cuda", enabled=self.amp_enabled
                ):
                    logits = self._compute_batch_logits(batch)
                    loss = self.criterion(logits, targets)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss encountered: {loss.item()}")
                    scaled_loss = (
                        loss / max(1, self.config.grad_accum_steps) if train else loss
                    )

            if train:
                self.scaler.scale(scaled_loss).backward()
                if ((idx + 1) % self.config.grad_accum_steps == 0) or (idx + 1 == num_batches):
                    if self.config.max_grad_norm > 0:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(
                            self.model.adapter.parameters(), self.config.max_grad_norm
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad(set_to_none=True)

            total_loss += float(loss.item())
            total_dice += self._hard_dice(logits.detach(), targets.detach())
            steps += 1

        return {
            "loss": total_loss / max(1, steps),
            "dice": total_dice / max(1, steps),
        }

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        resume_from: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Run supervised training with validation, early stopping, and VRAM tracking."""
        set_reproducible_seed(self.config.seed)
        if resume_from is not None:
            self.load_checkpoint(resume_from)

        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        best_ckpt = self.output_dir / "adapter_best.pth"
        last_ckpt = self.output_dir / "adapter_last.pth"
        stopped_early = False

        for epoch in range(self.start_epoch, self.config.epochs + 1):
            t0 = time.perf_counter()
            train_metrics = self._run_epoch(train_loader, train=True)
            val_metrics = (
                self._run_epoch(val_loader, train=False)
                if val_loader is not None
                else {"loss": train_metrics["loss"], "dice": train_metrics["dice"]}
            )
            elapsed = time.perf_counter() - t0

            peak_alloc_mb = (
                torch.cuda.max_memory_allocated(self.device) / (1024**2)
                if self.device.type == "cuda"
                else 0.0
            )
            peak_res_mb = (
                torch.cuda.max_memory_reserved(self.device) / (1024**2)
                if self.device.type == "cuda"
                else 0.0
            )

            is_best = val_metrics["dice"] > self.best_val_dice
            if is_best:
                self.best_val_dice = val_metrics["dice"]
                self.epochs_without_improve = 0
            else:
                self.epochs_without_improve += 1

            record = {
                "epoch": epoch,
                "train_loss": round(train_metrics["loss"], 6),
                "train_dice": round(train_metrics["dice"], 6),
                "val_loss": round(val_metrics["loss"], 6),
                "val_dice": round(val_metrics["dice"], 6),
                "best_val_dice": round(self.best_val_dice, 6),
                "epoch_sec": round(elapsed, 3),
                "peak_alloc_mb": round(peak_alloc_mb, 2),
                "peak_reserved_mb": round(peak_res_mb, 2),
            }
            self.history.append(record)
            self.save_checkpoint(last_ckpt, epoch=epoch, is_best=is_best)
            if is_best:
                self.save_checkpoint(best_ckpt, epoch=epoch, is_best=True)
            self._write_logs()

            if self.config.patience > 0 and self.epochs_without_improve >= self.config.patience:
                stopped_early = True
                break

        return {
            "best_val_dice": self.best_val_dice,
            "best_checkpoint": str(best_ckpt),
            "last_checkpoint": str(last_ckpt),
            "stopped_early": stopped_early,
            "epochs_completed": len(self.history),
            "history": self.history,
        }
