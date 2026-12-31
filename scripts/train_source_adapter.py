"""Source-domain adapter training CLI with overfitting sanity check and loss plots."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.models import (
    SafeMedSAMModel,
    SourceAdapterTrainer,
    TrainConfig,
    load_medsam_model,
)
from src.models.dataset import CardiacSliceDataset


def plot_training_curves(history: list, out_png: Path) -> None:
    """Save training/validation loss and Dice curves to PNG."""
    if not history:
        return
    epochs = [r["epoch"] for r in history]
    train_loss = [r["train_loss"] for r in history]
    val_loss = [r["val_loss"] for r in history]
    train_dice = [r["train_dice"] for r in history]
    val_dice = [r["val_dice"] for r in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_title("Adapter Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dice + BCE Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, train_dice, marker="o", label="Train Dice")
    axes[1].plot(epochs, val_dice, marker="s", label="Val Dice")
    axes[1].set_title("Adapter Training & Validation Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAFE-MedSAM residual adapter.")
    parser.add_argument("--train-csv", type=str, required=True)
    parser.add_argument("--val-csv", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--figure-out", type=str, default=None)
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt-mode", type=str, default="perturbed", choices=["perturbed", "oracle"])
    parser.add_argument("--no-cached-embeddings", action="store_true")
    parser.add_argument("--overfit-sanity", type=int, default=0, help="Run small-subset sanity check with N samples.")
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume from.")
    args = parser.parse_args()

    paths = get_paths()
    out_dir = Path(args.output_dir) if args.output_dir else paths.checkpoints_dir
    use_cached = not args.no_cached_embeddings

    train_ds = CardiacSliceDataset(
        args.train_csv,
        use_cached_embeddings=use_cached,
        prompt_mode=args.prompt_mode,
        seed=args.seed,
    )
    val_ds = CardiacSliceDataset(
        args.val_csv,
        use_cached_embeddings=use_cached,
        prompt_mode=args.prompt_mode,
        seed=args.seed + 1000,
    )

    if args.overfit_sanity > 0:
        n = min(args.overfit_sanity, len(train_ds))
        train_ds = Subset(train_ds, list(range(n)))
        val_ds = Subset(val_ds, list(range(min(n, len(val_ds)))))

    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    medsam = load_medsam_model(freeze_all=True)
    model = SafeMedSAMModel(medsam, bottleneck_dim=args.bottleneck_dim)
    print("Model parameter summary:", json.dumps(model.parameter_summary(), indent=2))

    cfg = TrainConfig(
        epochs=args.epochs,
        lr=args.lr,
        grad_accum_steps=args.grad_accum,
        patience=args.patience,
        seed=args.seed,
        use_cached_embeddings=use_cached,
    )
    trainer = SourceAdapterTrainer(model, cfg, output_dir=out_dir)
    result = trainer.fit(train_loader, val_loader, resume_from=args.resume)

    fig_path = (
        Path(args.figure_out)
        if args.figure_out
        else paths.figures_dir / "training_curves.png"
    )
    plot_training_curves(result["history"], fig_path)
    print("Training complete:", json.dumps({k: v for k, v in result.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
