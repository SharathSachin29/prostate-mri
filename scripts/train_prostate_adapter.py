"""Phase 4: Source-domain adapter training on validated multi-site prostate MRI."""

from __future__ import annotations

import argparse
import json
import shutil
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
from src.models.prostate_dataset import ProstateSliceDataset


def plot_training_curves(history: list, out_png: Path) -> None:
    if not history:
        return
    epochs = [r["epoch"] for r in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [r["train_loss"] for r in history], marker="o", label="Train Loss")
    axes[0].plot(epochs, [r["val_loss"] for r in history], marker="s", label="Val Loss")
    axes[0].set_title("Prostate Source Adapter Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Dice + BCE Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [r["train_dice"] for r in history], marker="o", label="Train Dice")
    axes[1].plot(epochs, [r["val_dice"] for r in history], marker="s", label="Val Dice")
    axes[1].set_title("Prostate Source Adapter Dice")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SAFE-MedSAM prostate source adapter.")
    parser.add_argument("--target-site", type=str, default="HK")
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overfit-sanity", type=int, default=0)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--run-id", required=True, help="New versioned run; do not overwrite historical weights.")
    args = parser.parse_args()

    paths = get_paths()
    fold_dir = paths.splits_dir / "prostate" / f"lovo_{args.target_site}"
    train_csv = fold_dir / "source_train_slices.csv"
    val_csv = fold_dir / "source_val_slices.csv"

    train_ds = ProstateSliceDataset(
        train_csv, use_cached_embeddings=True, prompt_mode="perturbed", perturb_frac=0.08, seed=args.seed
    )
    val_ds = ProstateSliceDataset(
        val_csv, use_cached_embeddings=True, prompt_mode="perturbed", perturb_frac=0.05, seed=args.seed + 1000
    )

    if args.overfit_sanity > 0:
        n = min(args.overfit_sanity, len(train_ds))
        train_ds = Subset(train_ds, list(range(n)))
        val_ds = Subset(val_ds, list(range(min(n, len(val_ds)))))
        out_dir = paths.checkpoints_dir / f"prostate_{args.target_site}_sanity"
    else:
        out_dir = paths.checkpoints_dir / f"prostate_{args.target_site}"

    from src.v3.integrity import safe_id
    out_dir = paths.project_root / "runs" / "legacy_adapter" / safe_id(args.run_id) / safe_id(args.target_site)
    if out_dir.exists() and not args.resume:
        raise FileExistsError(out_dir)
    if args.resume and Path(args.resume).resolve() != (out_dir / "adapter_last.pth").resolve():
        raise ValueError("Resume checkpoint must belong to this versioned run.")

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
        use_cached_embeddings=True,
    )
    trainer = SourceAdapterTrainer(model, cfg, output_dir=out_dir)
    res = trainer.fit(train_loader, val_loader, resume_from=args.resume)

    plot_training_curves(res["history"], out_dir / "training_curves.png")

    print("Training result:", json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
