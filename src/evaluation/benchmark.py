"""Unified B0-B5 benchmark runner, 3D volume reconstruction, and comparison plots."""

from __future__ import annotations

import csv
import json
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation.metrics import (
    aggregate_patient_metrics,
    compute_dice,
    compute_failure_detection_auroc,
    compute_hd95,
    paired_adaptation_harm_summary,
)
from src.models import SafeMedSAMModel, load_medsam_model
from src.models.dataset import CardiacSliceDataset
from src.safety import (
    SafetyGate,
    SafetyIndicators,
    SafetyThresholds,
    calibrate_thresholds_from_source_val,
    compute_safety_indicators,
)


def load_adapter_weights(safe_model: SafeMedSAMModel, ckpt_path: Path | str) -> None:
    """Load trained adapter weights from checkpoint into SafeMedSAMModel."""
    device = next(safe_model.adapter.parameters()).device
    ckpt = torch.load(Path(ckpt_path), map_location=device, weights_only=True)
    state = ckpt.get("adapter_state_dict", ckpt)
    safe_model.adapter.load_state_dict(state, strict=True)


def calibrate_safety_from_source_val(
    safe_model: SafeMedSAMModel,
    val_csv: Path | str,
    tta_config: TTAConfig,
    prompt_mode: str = "perturbed",
    max_cases: int = 50,
    quantile: float = 0.95,
) -> SafetyThresholds:
    """Calibrate SafetyThresholds strictly on permitted source-validation cases."""
    val_ds = CardiacSliceDataset(
        val_csv, use_cached_embeddings=True, prompt_mode=prompt_mode, seed=tta_config.seed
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


def _predict_single(
    safe_model: SafeMedSAMModel,
    emb: torch.Tensor,
    box_1024: torch.Tensor,
    output_size: Tuple[int, int],
) -> Tuple[np.ndarray, np.ndarray, float]:
    device = next(safe_model.adapter.parameters()).device
    t0 = time.perf_counter()
    safe_model.eval()
    with torch.no_grad():
        out = safe_model.forward_from_embeddings(
            emb.to(device),
            box_1024.unsqueeze(0).to(device),
            output_size=output_size,
        )
        probs = torch.sigmoid(out["logits"]).squeeze().detach().cpu().numpy()
    elapsed = time.perf_counter() - t0
    mask = (probs > 0.5).astype(np.uint8)
    return mask, probs, elapsed


def _read_gt_mask(path: Path | str, target_hw: Tuple[int, int]) -> np.ndarray:
    img = Image.open(path)
    if img.size != (target_hw[1], target_hw[0]):
        img = img.resize((target_hw[1], target_hw[0]), resample=Image.NEAREST)
    return (np.asarray(img) > 0).astype(np.uint8)


def _plot_method_comparison(summary_rows: List[Dict[str, Any]], out_png: Path) -> None:
    if not summary_rows:
        return
    methods = [r["method"] for r in summary_rows]
    dices = [r["mean_3d_dice"] for r in summary_rows]
    hd95s = [0.0 if np.isnan(r["mean_3d_hd95_mm"]) else r["mean_3d_hd95_mm"] for r in summary_rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(methods, dices)
    axes[0].set_title("3D Volume Mean Dice Across Baselines (B0–B5)")
    axes[0].set_ylabel("Dice Score")
    axes[0].set_ylim(0.0, 1.05)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(methods, hd95s)
    axes[1].set_title("3D Volume Mean HD95 (mm) Across Baselines")
    axes[1].set_ylabel("HD95 (mm)")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_benchmark_suite(
    test_csv: Path | str,
    out_dir: Path | str,
    adapter_ckpt: Optional[Path | str] = None,
    val_csv: Optional[Path | str] = None,
    methods: Sequence[str] = ("B0", "B1", "B2", "B3", "B4", "B5"),
    prompt_mode: str = "perturbed",
    bottleneck_dim: int = 64,
    tta_steps: int = 3,
    tta_lr: float = 5e-4,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluate B0–B5 consistently on identical data and prompt protocol."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    test_ds = CardiacSliceDataset(
        test_csv, use_cached_embeddings=True, prompt_mode=prompt_mode, seed=seed
    )
    if len(test_ds) == 0:
        raise ValueError(f"Empty test slice manifest: {test_csv}")

    medsam = load_medsam_model(freeze_all=True)

    # Zero-shot B0 uses an unadapted identity adapter (or raw medsam)
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=bottleneck_dim)
    # Source-trained model for B1..B5
    src_model = SafeMedSAMModel(medsam, bottleneck_dim=bottleneck_dim)
    if adapter_ckpt is not None:
        load_adapter_weights(src_model, adapter_ckpt)

    # Calibrate safety thresholds strictly on source_val if provided
    base_tta_cfg = TTAConfig(num_steps=tta_steps, lr=tta_lr, seed=seed)
    if "B5" in methods and val_csv is not None:
        thresholds = calibrate_safety_from_source_val(
            src_model, val_csv, base_tta_cfg, prompt_mode=prompt_mode
        )
    else:
        thresholds = SafetyThresholds()

    slice_records: List[Dict[str, Any]] = []
    # For 3D volume reconstruction: key = (method, patient_id, phase, structure_name)
    vol_slices: Dict[Tuple[str, str, str, str], List[Tuple[int, np.ndarray, np.ndarray, Tuple[float, float, float]]]] = defaultdict(list)
    safety_events: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    method_configs = {
        "B0": None,
        "B1": None,
        "B2": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=1.0, lambda_consistency=0.0, seed=seed),
        "B3": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=0.0, lambda_consistency=1.0, seed=seed),
        "B4": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=1.0, lambda_consistency=1.0, seed=seed),
        "B5": TTAConfig(num_steps=tta_steps, lr=tta_lr, lambda_entropy=1.0, lambda_consistency=1.0, seed=seed),
    }

    tta_engines: Dict[str, EpisodicTTAAdapter] = {}
    for m in methods:
        if method_configs[m] is not None:
            tta_engines[m] = EpisodicTTAAdapter(src_model, method_configs[m])

    gate = SafetyGate(thresholds)

    for idx in range(len(test_ds)):
        item = test_ds[idx]
        raw_row = test_ds.rows[idx]
        orig_hw = (item["orig_h"], item["orig_w"])
        gt_mask = _read_gt_mask(raw_row["mask_path"], orig_hw)
        spacing = (
            float(raw_row.get("voxel_spacing_x", 1.0)),
            float(raw_row.get("voxel_spacing_y", 1.0)),
            float(raw_row.get("voxel_spacing_z", 1.0)),
        )

        if "image_embedding" in item:
            emb = item["image_embedding"].unsqueeze(0)
        else:
            with torch.no_grad():
                emb = src_model.encode_image(
                    item["image_1024"].unsqueeze(0).to(next(src_model.adapter.parameters()).device)
                )

        for method in methods:
            if method == "B0":
                pred_mask, _, inf_sec = _predict_single(b0_model, emb, item["box_1024"], orig_hw)
                adapt_sec = 0.0
                accepted = True
                rolled_back = False
                risk_score = 0.0
            elif method == "B1":
                pred_mask, _, inf_sec = _predict_single(src_model, emb, item["box_1024"], orig_hw)
                adapt_sec = 0.0
                accepted = True
                rolled_back = False
                risk_score = 0.0
            else:
                engine = tta_engines[method]
                t_a0 = time.perf_counter()
                tta_res = engine.adapt_case(
                    emb, item["box_1024"], output_size=orig_hw, case_seed=seed + idx
                )
                adapt_sec = time.perf_counter() - t_a0
                inf_sec = adapt_sec

                if method == "B5":
                    gated = gate.apply(engine, tta_res)
                    pred_mask = gated["final_mask"]
                    accepted = gated["decision"].accepted
                    rolled_back = gated["decision"].rolled_back
                    ind = gated["decision"].indicators
                    risk_score = float(ind["relative_fg_change"] + (1.0 - ind["pre_post_dice"]))
                else:
                    pred_mask = tta_res["post_mask"]
                    accepted = True
                    rolled_back = False
                    risk_score = float(tta_res["post_entropy"]) if np.isfinite(tta_res["post_entropy"]) else 1.0

                engine.reset_to_source()

            dice_res = compute_dice(pred_mask, gt_mask)
            slice_records.append(
                {
                    "method": method,
                    "prompt_mode": prompt_mode,
                    "patient_id": item["patient_id"],
                    "vendor": item["vendor"],
                    "phase": item["phase"],
                    "slice_idx": item["slice_idx"],
                    "structure_name": item["structure_name"],
                    "slice_dice": dice_res["dice"],
                    "inference_sec": inf_sec,
                    "adaptation_sec": adapt_sec,
                    "accepted": accepted,
                    "rolled_back": rolled_back,
                    "risk_score": risk_score,
                }
            )
            vol_slices[(method, item["patient_id"], item["phase"], item["structure_name"])].append(
                (item["slice_idx"], pred_mask, gt_mask, spacing)
            )
            safety_events[method].append(
                {
                    "accepted": accepted,
                    "rolled_back": rolled_back,
                    "risk_score": risk_score,
                    "slice_dice": dice_res["dice"],
                    "patient_id": item["patient_id"],
                    "structure_name": item["structure_name"],
                }
            )

    # Reconstruct 3D patient-phase-structure volumes for volumetric Dice & HD95 (mm)
    vol_records: List[Dict[str, Any]] = []
    vol_dice_by_method_key: Dict[str, Dict[Tuple[str, str, str], float]] = defaultdict(dict)

    for (method, pid, phase, sname), slices in sorted(vol_slices.items()):
        slices_sorted = sorted(slices, key=lambda x: x[0])
        pred_3d = np.stack([s[1] for s in slices_sorted], axis=-1)
        gt_3d = np.stack([s[2] for s in slices_sorted], axis=-1)
        spacing = slices_sorted[0][3]

        d3 = compute_dice(pred_3d, gt_3d)["dice"]
        h3 = compute_hd95(pred_3d, gt_3d, voxel_spacing=spacing)["hd95"]

        vol_records.append(
            {
                "method": method,
                "prompt_mode": prompt_mode,
                "patient_id": pid,
                "phase": phase,
                "structure_name": sname,
                "num_slices": len(slices_sorted),
                "dice": d3,
                "hd95": h3,
            }
        )
        vol_dice_by_method_key[method][(pid, phase, sname)] = d3

    # Build comparison summary across methods (adaptation gain computed relative to B1 if present)
    ref_method = "B1" if "B1" in methods else methods[0]
    summary_rows: List[Dict[str, Any]] = []

    for method in methods:
        m_vols = [v for v in vol_records if v["method"] == method]
        m_slices = [s for s in slice_records if s["method"] == method]
        agg = aggregate_patient_metrics(m_vols, metric_keys=("dice", "hd95"))

        # Paired adaptation gain & harm vs B1 on matching 3D volumes
        common_keys = sorted(
            set(vol_dice_by_method_key[method].keys())
            & set(vol_dice_by_method_key[ref_method].keys())
        )
        base_scores = [vol_dice_by_method_key[ref_method][k] for k in common_keys]
        curr_scores = [vol_dice_by_method_key[method][k] for k in common_keys]
        harm = paired_adaptation_harm_summary(base_scores, curr_scores, harm_threshold=0.0)

        # Failure detection AUROC (is_failure = Dice drop > 0.01 vs B1)
        b1_slice_dices = [s["slice_dice"] for s in slice_records if s["method"] == ref_method]
        m_slice_dices = [s["slice_dice"] for s in m_slices]
        m_risks = [s["risk_score"] for s in m_slices]
        is_degraded = [1 if (md < bd - 0.01) else 0 for md, bd in zip(m_slice_dices, b1_slice_dices)]
        auroc = compute_failure_detection_auroc(m_risks, is_degraded)

        # Structure-level mean 3D Dice
        struct_means = {}
        for sname in sorted({v["structure_name"] for v in m_vols}):
            vals = [v["dice"] for v in m_vols if v["structure_name"] == sname]
            struct_means[sname] = float(np.mean(vals)) if vals else float("nan")

        summary_rows.append(
            {
                "method": method,
                "prompt_mode": prompt_mode,
                "mean_3d_dice": agg["cohort_summary"]["dice"]["mean"],
                "std_3d_dice": agg["cohort_summary"]["dice"]["std"],
                "mean_3d_hd95_mm": agg["cohort_summary"]["hd95"]["mean"],
                "mean_adaptation_gain_vs_ref": harm.get("mean_gain", 0.0),
                "negative_transfer_rate": harm.get("negative_transfer_rate", 0.0),
                "harmed_volumes": harm.get("harmed_count", 0),
                "improved_volumes": harm.get("improved_count", 0),
                "safety_acceptance_rate": float(np.mean([s["accepted"] for s in m_slices])),
                "rollback_rate": float(np.mean([s["rolled_back"] for s in m_slices])),
                "failure_detection_auroc": auroc,
                "mean_inference_sec": float(np.mean([s["inference_sec"] for s in m_slices])),
                "mean_adaptation_sec": float(np.mean([s["adaptation_sec"] for s in m_slices])),
                "structure_mean_3d_dice": struct_means,
            }
        )

    # Save artifacts
    def _write_csv(rows: List[Dict[str, Any]], dest: Path) -> None:
        if not rows:
            return
        keys = list(rows[0].keys())
        with dest.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    _write_csv(slice_records, out_path / "per_slice_results.csv")
    _write_csv(vol_records, out_path / "per_volume_3d_results.csv")
    _write_csv(summary_rows, out_path / "method_comparison_summary.csv")

    payload = {
        "prompt_mode": prompt_mode,
        "safety_thresholds": asdict(thresholds),
        "summary": summary_rows,
    }
    with (out_path / "method_comparison_summary.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    _plot_method_comparison(summary_rows, out_path / "b0_b5_comparison.png")
    return payload
