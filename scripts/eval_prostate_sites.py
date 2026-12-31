"""Generate per-site validation vs held-out target site comparison chart (Phase 6)."""

from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.evaluation import compute_dice, load_adapter_weights
from src.models import SafeMedSAMModel, load_medsam_model
from src.models.prostate_dataset import ProstateSliceDataset


def main() -> None:
    paths = get_paths()
    fold_dir = paths.splits_dir / "prostate" / "lovo_HK"
    val_csv = fold_dir / "source_val_slices.csv"
    ckpt = paths.checkpoints_dir / "prostate_HK" / "adapter_best.pth"

    val_ds = ProstateSliceDataset(
        val_csv, use_cached_embeddings=True, prompt_mode="perturbed", seed=42
    )
    medsam = load_medsam_model(freeze_all=True)
    device = next(medsam.parameters()).device
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    b1_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    load_adapter_weights(b1_model, ckpt)

    # Accumulate 3D patient slices per (site, patient_id)
    patient_slices: Dict[tuple[str, str], Dict[str, Dict[int, np.ndarray]]] = defaultdict(
        lambda: {"b0": {}, "b1": {}}
    )
    patient_gt: Dict[tuple[str, str], str] = {}

    for idx in range(len(val_ds)):
        row = val_ds.rows[idx]
        site = row["site"]
        pid = row["patient_id"]
        z = int(row["slice_idx"])
        h, w = int(row["orig_h"]), int(row["orig_w"])
        patient_gt[(site, pid)] = row["label_path"]

        item = val_ds[idx]
        emb = item["image_embedding"].unsqueeze(0).to(device)
        box_t = item["box_1024"].unsqueeze(0).to(device)

        with torch.no_grad():
            m0 = (
                torch.sigmoid(
                    b0_model.forward_from_embeddings(emb, box_t, output_size=(h, w))["logits"]
                ).squeeze().cpu().numpy()
                > 0.5
            ).astype(np.uint8)
            m1 = (
                torch.sigmoid(
                    b1_model.forward_from_embeddings(emb, box_t, output_size=(h, w))["logits"]
                ).squeeze().cpu().numpy()
                > 0.5
            ).astype(np.uint8)
        patient_slices[(site, pid)]["b0"][z] = m0
        patient_slices[(site, pid)]["b1"][z] = m1

    site_dices: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: {"B0": [], "B1": []})
    for (site, pid), preds in sorted(patient_slices.items()):
        gt_3d = (
            nib.as_closest_canonical(nib.load(patient_gt[(site, pid)])).get_fdata(dtype=np.float32) > 0
        ).astype(np.uint8)
        num_z = gt_3d.shape[2]
        v0 = np.stack([preds["b0"].get(z, np.zeros(gt_3d.shape[:2], dtype=np.uint8)) for z in range(num_z)], axis=-1)
        v1 = np.stack([preds["b1"].get(z, np.zeros(gt_3d.shape[:2], dtype=np.uint8)) for z in range(num_z)], axis=-1)
        site_dices[site]["B0"].append(compute_dice(v0, gt_3d)["dice"])
        site_dices[site]["B1"].append(compute_dice(v1, gt_3d)["dice"])

    # Also read HK label-free results
    hk_summary_p = paths.metrics_dir / "prostate_HK_label_free" / "method_comparison_summary.json"
    hk_extra = {}
    if hk_summary_p.is_file():
        hk_json = json.loads(hk_summary_p.read_text(encoding="utf-8"))
        for row in hk_json.get("summary", []):
            hk_extra[row["method"]] = row["mean_3d_dice"]

    rows = []
    for site in sorted(site_dices.keys()):
        rows.append(
            {
                "site": site,
                "role": "Source Val",
                "n_patients": len(site_dices[site]["B0"]),
                "B0_mean_3d_dice": round(float(np.mean(site_dices[site]["B0"])), 4),
                "B1_mean_3d_dice": round(float(np.mean(site_dices[site]["B1"])), 4),
            }
        )
    if "B0" in hk_extra and "B1" in hk_extra:
        rows.append(
            {
                "site": "HK (Unseen)",
                "role": "Target Test (Label-Free)",
                "n_patients": 12,
                "B0_mean_3d_dice": hk_extra["B0"],
                "B1_mean_3d_dice": hk_extra["B1"],
            }
        )

    out_csv = paths.metrics_dir / "prostate_HK_label_free" / "sitewise_comparison.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    x = np.arange(len(rows))
    w_bar = 0.35
    ax.bar(x - w_bar / 2, [r["B0_mean_3d_dice"] for r in rows], w_bar, label="B0 (MedSAM Zero-Shot)")
    ax.bar(x + w_bar / 2, [r["B1_mean_3d_dice"] for r in rows], w_bar, label="B1 (Source-Trained Adapter)")
    ax.set_xticks(x)
    ax.set_xticklabels([r["site"] for r in rows])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean 3D Dice")
    ax.set_title("Site-Wise 3D Prostate Dice (5 Source Val Sites vs Unseen HK Target)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    plt.tight_layout()
    out_png = paths.figures_dir / "prostate_sitewise_comparison.png"
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("Site-wise summary:", json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
