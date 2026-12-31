"""Phases 3, 5, 6: Target-label-free B0-B5 evaluation & visualizations on unseen site."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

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
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import (
    aggregate_patient_metrics,
    compute_dice,
    compute_failure_detection_auroc,
    compute_hd95,
    load_adapter_weights,
    paired_adaptation_harm_summary,
)
from src.models import SafeMedSAMModel, load_medsam_model
from src.models.prostate_dataset import ProstateSliceDataset
from src.preprocessing.nifti_utils import normalize_mri_slice
from src.safety import (
    SafetyGate,
    SafetyIndicators,
    SafetyThresholds,
    calibrate_thresholds_from_source_val,
    compute_safety_indicators,
)


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    pred = np.asarray(pred_mask) > 0
    gt = np.asarray(gt_mask) > 0
    inter = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    if union == 0:
        return 1.0
    return float(inter) / float(union)


def calibrate_prostate_safety_from_source_val(
    safe_model: SafeMedSAMModel,
    val_csv: Path,
    tta_config: TTAConfig,
    max_cases: int = 80,
    quantile: float = 0.90,
) -> SafetyThresholds:
    """Calibrate safety thresholds strictly on source_val (never target labels)."""
    val_ds = ProstateSliceDataset(
        val_csv, use_cached_embeddings=True, prompt_mode="perturbed", seed=tta_config.seed
    )
    tta = EpisodicTTAAdapter(safe_model, tta_config)
    indicators: List[SafetyIndicators] = []

    limit = min(len(val_ds), max_cases)
    for idx in range(limit):
        item = val_ds[idx]
        if "image_embedding" in item:
            emb = item["image_embedding"].unsqueeze(0)
        else:
            with torch.no_grad():
                emb = safe_model.encode_image(
                    item["image_1024"].unsqueeze(0).to(tta.device)
                )
        out = tta.adapt_case(
            emb,
            item["box_1024"],
            output_size=(item["orig_h"], item["orig_w"]),
            case_seed=tta_config.seed + idx,
        )
        ind = compute_safety_indicators(
            out["pre_probs"],
            out["post_probs"],
            out["pre_entropy"],
            out["post_entropy"],
            out["post_prompt_consistency_l2"],
            out["adapter_l2_drift"],
            out["is_finite"],
        )
        indicators.append(ind)
        tta.reset_to_source()

    return calibrate_thresholds_from_source_val(indicators, quantile=quantile)


def _save_case_comparison_overlay(
    slice_img: np.ndarray,
    gt_mask: np.ndarray,
    masks_by_method: Dict[str, np.ndarray],
    box: Optional[List[float]],
    title: str,
    out_png: Path,
) -> None:
    cols = 2 + len(masks_by_method)
    fig, axes = plt.subplots(1, cols, figsize=(3.4 * cols, 3.6))
    axes[0].imshow(slice_img, cmap="gray")
    if box is not None:
        x1, y1, x2, y2 = box
        axes[0].add_patch(
            plt.Rectangle((x1, y1), x2 - x1, y2 - y1, edgecolor="cyan", facecolor="none", lw=1.8)
        )
    axes[0].set_title("Input + Box")
    axes[0].axis("off")

    axes[1].imshow(slice_img, cmap="gray")
    axes[1].contour(gt_mask > 0, levels=[0.5], colors="lime", linewidths=1.5)
    axes[1].set_title("Ground Truth")
    axes[1].axis("off")

    for i, (mname, m_arr) in enumerate(masks_by_method.items()):
        ax = axes[2 + i]
        ax.imshow(slice_img, cmap="gray")
        ax.contour(gt_mask > 0, levels=[0.5], colors="lime", linewidths=1.2)
        ax.contour(m_arr > 0, levels=[0.5], colors="red", linewidths=1.2)
        d = compute_dice(m_arr, gt_mask)["dice"]
        ax.set_title(f"{mname} (Dice {d:.3f})")
        ax.axis("off")

    fig.suptitle(title, fontsize=10, fontweight="bold")
    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=140, bbox_inches="tight")
    plt.close(fig)


def evaluate_protocol(
    target_site: str,
    prompt_mode: str,
    adapter_ckpt: Path,
    out_dir: Path,
    tta_steps: int = 3,
    tta_lr: float = 5e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run B0-B5 evaluation on held-out target site without leaking target GT into prompts/TTA."""
    paths = get_paths()
    fold_dir = paths.splits_dir / "prostate" / f"lovo_{target_site}"
    val_csv = fold_dir / "source_val_slices.csv"
    test_csv = fold_dir / "target_test_slices.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    test_ds = ProstateSliceDataset(
        test_csv,
        use_cached_embeddings=True,
        prompt_mode=prompt_mode,
        seed=seed,
        include_mask=False,  # target_ds strictly excludes GT masks during inference/TTA!
    )

    medsam = load_medsam_model(freeze_all=True)
    device = next(medsam.parameters()).device
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    src_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    load_adapter_weights(src_model, adapter_ckpt)

    base_tta_cfg = TTAConfig(num_steps=tta_steps, lr=tta_lr, seed=seed)
    thresholds = calibrate_prostate_safety_from_source_val(
        src_model, val_csv, base_tta_cfg, max_cases=60, quantile=0.90
    )
    gate = SafetyGate(thresholds)

    methods = ("B0", "B1", "B2", "B3", "B4", "B5")
    method_cfgs = {
        "B0": None,
        "B1": None,
        "B2": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=1.0, lambda_consistency=0.0, seed=seed),
        "B3": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=0.0, lambda_consistency=1.0, seed=seed),
        "B4": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=1.0, lambda_consistency=1.0, seed=seed),
        "B5": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=1.0, lambda_consistency=1.0, seed=seed),
    }
    tta_engines = {
        m: EpisodicTTAAdapter(src_model, cfg)
        for m, cfg in method_cfgs.items()
        if cfg is not None
    }

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # Store slice predictions per (method, patient_id)
    pred_vols: Dict[Tuple[str, str], Dict[int, np.ndarray]] = defaultdict(dict)
    slice_meta_events: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    patient_volumes_info: Dict[str, Dict[str, Any]] = {}

    for idx in range(len(test_ds)):
        row = test_ds.rows[idx]
        pid = row["patient_id"]
        z = int(row["slice_idx"])
        h, w = int(row["orig_h"]), int(row["orig_w"])

        if pid not in patient_volumes_info:
            patient_volumes_info[pid] = {
                "image_path": row["image_path"],
                "label_path": row["label_path"],
                "spacing": (
                    float(row["voxel_spacing_x"]),
                    float(row["voxel_spacing_y"]),
                    float(row["voxel_spacing_z"]),
                ),
            }

        # Determine prompt availability strictly by protocol
        if prompt_mode == "source_predicted":
            has_prompt = int(row["has_pred_fg"]) == 1
            raw_box = [
                float(row["pred_box_x1"]),
                float(row["pred_box_y1"]),
                float(row["pred_box_x2"]),
                float(row["pred_box_y2"]),
            ]
        else:
            has_prompt = int(row["has_gt_fg"]) == 1
            raw_box = [
                float(row["box_x1"]),
                float(row["box_y1"]),
                float(row["box_x2"]),
                float(row["box_y2"]),
            ]

        if not has_prompt:
            for m in methods:
                pred_vols[(m, pid)][z] = np.zeros((h, w), dtype=np.uint8)
            continue

        item = test_ds[idx]
        if "image_embedding" in item:
            emb = item["image_embedding"].unsqueeze(0)
        else:
            with torch.no_grad():
                emb = src_model.encode_image(item["image_1024"].unsqueeze(0).to(device))
        box_t = item["box_1024"].unsqueeze(0).to(device)

        for m in methods:
            if m in ("B0", "B1"):
                mdl = b0_model if m == "B0" else src_model
                t0 = time.perf_counter()
                mdl.eval()
                with torch.no_grad():
                    logits = mdl.forward_from_embeddings(
                        emb.to(device), box_t, output_size=(h, w)
                    )["logits"]
                    pred_m = (torch.sigmoid(logits).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
                elapsed = time.perf_counter() - t0
                pred_vols[(m, pid)][z] = pred_m
                slice_meta_events[m].append(
                    {
                        "patient_id": pid,
                        "slice_idx": z,
                        "box": raw_box,
                        "inf_sec": elapsed,
                        "adapt_sec": 0.0,
                        "accepted": True,
                        "rolled_back": False,
                        "risk_score": 0.0,
                    }
                )
            else:
                eng = tta_engines[m]
                t0 = time.perf_counter()
                tta_res = eng.adapt_case(
                    emb, item["box_1024"], output_size=(h, w), case_seed=seed + idx
                )
                elapsed = time.perf_counter() - t0
                if m == "B5":
                    gated = gate.apply(eng, tta_res)
                    pred_m = gated["final_mask"]
                    acc = gated["decision"].accepted
                    rb = gated["decision"].rolled_back
                    ind = gated["decision"].indicators
                    risk = float(ind["relative_fg_change"] + (1.0 - ind["pre_post_dice"]))
                else:
                    pred_m = tta_res["post_mask"]
                    acc = True
                    rb = False
                    risk = float(tta_res["post_entropy"]) if np.isfinite(tta_res["post_entropy"]) else 1.0
                eng.reset_to_source()

                pred_vols[(m, pid)][z] = pred_m
                slice_meta_events[m].append(
                    {
                        "patient_id": pid,
                        "slice_idx": z,
                        "box": raw_box,
                        "inf_sec": elapsed,
                        "adapt_sec": elapsed,
                        "accepted": acc,
                        "rolled_back": rb,
                        "risk_score": risk,
                    }
                )

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    # Final evaluation ONLY: load target ground-truth 3D volumes
    patient_records: List[Dict[str, Any]] = []
    vol_dice_map: Dict[str, Dict[str, float]] = defaultdict(dict)
    overlay_dir = out_dir / "overlays"

    for pid, pinfo in sorted(patient_volumes_info.items()):
        gt_3d = (
            nib.as_closest_canonical(nib.load(pinfo["label_path"])).get_fdata(dtype=np.float32) > 0
        ).astype(np.uint8)
        img_3d = nib.as_closest_canonical(nib.load(pinfo["image_path"])).get_fdata(dtype=np.float32)
        spacing = pinfo["spacing"]
        num_z = gt_3d.shape[2]

        mid_z = int(np.round(np.argwhere(gt_3d > 0)[:, 2].mean()))
        mid_masks: Dict[str, np.ndarray] = {}

        for m in methods:
            slices = [
                pred_vols[(m, pid)].get(z, np.zeros(gt_3d.shape[:2], dtype=np.uint8))
                for z in range(num_z)
            ]
            pred_3d = np.stack(slices, axis=-1)
            mid_masks[m] = slices[mid_z]

            d3 = compute_dice(pred_3d, gt_3d)["dice"]
            i3 = compute_iou(pred_3d, gt_3d)
            h3 = compute_hd95(pred_3d, gt_3d, voxel_spacing=spacing)["hd95"]
            vol_dice_map[m][pid] = d3

            p_events = [e for e in slice_meta_events[m] if e["patient_id"] == pid]
            patient_records.append(
                {
                    "method": m,
                    "prompt_mode": prompt_mode,
                    "patient_id": pid,
                    "dice": round(d3, 6),
                    "iou": round(i3, 6),
                    "hd95": round(h3, 4) if np.isfinite(h3) else float("nan"),
                    "mean_slice_inf_sec": round(float(np.mean([e["inf_sec"] for e in p_events])), 4) if p_events else 0.0,
                    "acceptance_rate": round(float(np.mean([e["accepted"] for e in p_events])), 4) if p_events else 1.0,
                    "rollback_rate": round(float(np.mean([e["rolled_back"] for e in p_events])), 4) if p_events else 0.0,
                    "mean_risk_score": round(float(np.mean([e["risk_score"] for e in p_events])), 4) if p_events else 0.0,
                }
            )

        # Save overlays for first 3 patients and any degraded case
        mid_box = next(
            (e["box"] for e in slice_meta_events["B1"] if e["patient_id"] == pid and e["slice_idx"] == mid_z),
            None,
        )
        b1_d = vol_dice_map["B1"][pid]
        b4_d = vol_dice_map["B4"][pid]
        if len(list(overlay_dir.glob("*.png"))) < 4 or (b4_d < b1_d - 0.01):
            _save_case_comparison_overlay(
                normalize_mri_slice(img_3d[:, :, mid_z], as_uint8=True),
                gt_3d[:, :, mid_z],
                {k: mid_masks[k] for k in ("B0", "B1", "B4", "B5")},
                mid_box,
                f"{pid} (Z={mid_z}) | {prompt_mode} | B1={b1_d:.3f} B4={b4_d:.3f} B5={vol_dice_map['B5'][pid]:.3f}",
                overlay_dir / f"{pid}_z{mid_z:02d}.png",
            )

    # Aggregate summary table
    pids_sorted = sorted(patient_volumes_info.keys())
    summary_rows: List[Dict[str, Any]] = []
    for m in methods:
        m_rows = [r for r in patient_records if r["method"] == m]
        agg = aggregate_patient_metrics(m_rows, metric_keys=("dice", "iou", "hd95"))
        harm = paired_adaptation_harm_summary(
            [vol_dice_map["B1"][p] for p in pids_sorted],
            [vol_dice_map[m][p] for p in pids_sorted],
            harm_threshold=0.0,
        )
        # Failure detection AUROC at patient level (degraded = Dice < B1 - 0.005)
        risks = [r["mean_risk_score"] for r in m_rows]
        degraded = [
            1 if vol_dice_map[m][r["patient_id"]] < vol_dice_map["B1"][r["patient_id"]] - 0.005 else 0
            for r in m_rows
        ]
        auroc = compute_failure_detection_auroc(risks, degraded)

        summary_rows.append(
            {
                "method": m,
                "prompt_mode": prompt_mode,
                "mean_3d_dice": round(agg["cohort_summary"]["dice"]["mean"], 4),
                "std_3d_dice": round(agg["cohort_summary"]["dice"]["std"], 4),
                "mean_3d_iou": round(agg["cohort_summary"]["iou"]["mean"], 4),
                "mean_3d_hd95_mm": round(agg["cohort_summary"]["hd95"]["mean"], 3),
                "mean_adaptation_gain_vs_ref": round(harm["mean_gain"], 4),
                "negative_transfer_rate": round(harm["negative_transfer_rate"], 4),
                "harmed_patients": harm["harmed_count"],
                "improved_patients": harm["improved_count"],
                "safety_acceptance_rate": round(float(np.mean([r["acceptance_rate"] for r in m_rows])), 4),
                "rollback_rate": round(float(np.mean([r["rollback_rate"] for r in m_rows])), 4),
                "failure_detection_auroc": round(auroc, 4) if auroc is not None else None,
                "mean_slice_inf_sec": round(float(np.mean([r["mean_slice_inf_sec"] for r in m_rows])), 4),
                "peak_gpu_vram_mb": peak_vram_mb,
            }
        )

    def _save_csv(rows: List[Dict[str, Any]], p: Path) -> None:
        if not rows:
            return
        with p.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    _save_csv(patient_records, out_dir / "per_patient_3d_results.csv")
    _save_csv(summary_rows, out_dir / "method_comparison_summary.csv")

    payload = {
        "target_site": target_site,
        "prompt_mode": prompt_mode,
        "safety_thresholds": asdict(thresholds),
        "summary": summary_rows,
    }
    with (out_dir / "method_comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    # Bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    ms = [r["method"] for r in summary_rows]
    axes[0].bar(ms, [r["mean_3d_dice"] for r in summary_rows])
    axes[0].set_title(f"{target_site} Held-Out Mean 3D Dice ({prompt_mode})")
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(ms, [r["mean_3d_hd95_mm"] for r in summary_rows])
    axes[1].set_title(f"{target_site} Held-Out Mean 3D HD95 mm ({prompt_mode})")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "b0_b5_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate B0-B5 on held-out prostate target site.")
    parser.add_argument("--target-site", type=str, default="HK")
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--tta-steps", type=int, default=3)
    parser.add_argument("--tta-lr", type=float, default=5e-4)
    parser.add_argument("--include-oracle-upper-bound", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    paths = get_paths()
    ckpt = (
        Path(args.adapter_ckpt)
        if args.adapter_ckpt
        else paths.checkpoints_dir / f"prostate_{args.target_site}" / "adapter_best.pth"
    )
    if not ckpt.is_file():
        raise FileNotFoundError(f"Adapter checkpoint not found: {ckpt}")

    # 1. Primary label-free protocol (source-predicted boxes, zero target GT leakage)
    lf_out = paths.metrics_dir / f"prostate_{args.target_site}_label_free"
    lf_res = evaluate_protocol(
        target_site=args.target_site,
        prompt_mode="source_predicted",
        adapter_ckpt=ckpt,
        out_dir=lf_out,
        tta_steps=args.tta_steps,
        tta_lr=args.tta_lr,
        seed=args.seed,
    )
    print("=== LABEL-FREE SOURCE-PREDICTED PROMPT RESULTS ===")
    print(json.dumps(lf_res["summary"], indent=2))

    # 2. Optional explicitly separated oracle upper bound
    if args.include_oracle_upper_bound:
        or_out = paths.metrics_dir / f"prostate_{args.target_site}_oracle_upper_bound"
        or_res = evaluate_protocol(
            target_site=args.target_site,
            prompt_mode="oracle",
            adapter_ckpt=ckpt,
            out_dir=or_out,
            tta_steps=args.tta_steps,
            tta_lr=args.tta_lr,
            seed=args.seed,
        )
        print("=== ORACLE-PROMPT UPPER BOUND (SEPARATE REFERENCE) ===")
        print(json.dumps(or_res["summary"], indent=2))


if __name__ == "__main__":
    main()
