"""Phase 7: Controlled exploratory evaluation of FROZEN SAFE-MedSAM V2 (B6, B7, B8)
on held-out target site (default HK).

- Does NOT retrain any model.
- Does NOT modify or overwrite original V1 results (writes strictly to results/metrics/prostate_HK_v2_exploratory/).
- Reads ONLY frozen source-calibrated config configs/calibration_v2_<SITE>.json.
- Computes all 10 required metrics separating candidate harm detection from final post-gate outcome.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from scripts.calibrate_safety_v2 import _compute_locator_confidence_map, _pre_prompt_consistency
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import compute_dice, compute_hd95, load_adapter_weights
from src.evaluation.metrics_v2 import (
    compute_gate_evaluation_summary,
    patient_clustered_bootstrap_correlation,
    patient_paired_bootstrap_ci,
)
from src.models import SafeMedSAMModel, load_medsam_model
from src.models.box_locator import CoarseProstateUNet
from src.models.prostate_dataset import ProstateSliceDataset
from src.safety import SafetyGate, SafetyThresholds
from src.safety.gate_v2 import (
    CatastropheGuardGate,
    CatastropheThresholds,
    RiskAwareSafetyGateV2,
    RiskModelV2Config,
    check_adapter_params_finite,
    compute_safety_indicators_v2,
    load_calibration_json,
    save_calibration_json,
)


def compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = np.asarray(pred_mask) > 0
    g = np.asarray(gt_mask) > 0
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    return float(inter) / float(union) if union > 0 else 1.0


def _build_b8_config(raw: Dict[str, Any]) -> RiskModelV2Config:
    cat = CatastropheThresholds(**raw["catastrophe"])
    return RiskModelV2Config(
        feature_names=list(raw["feature_names"]),
        means=[float(x) for x in raw["means"]],
        stds=[float(x) for x in raw["stds"]],
        weights=[float(x) for x in raw["weights"]],
        intercept=float(raw["intercept"]),
        risk_threshold=float(raw["risk_threshold"]),
        model_type=str(raw["model_type"]),
        catastrophe=cat,
        calibration_version=str(raw["calibration_version"]),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Single frozen exploratory evaluation of B6-B8 on held-out site.")
    parser.add_argument("--target-site", type=str, default="HK")
    parser.add_argument("--calibration-json", type=str, default=None)
    parser.add_argument("--prompt-mode", type=str, default="source_predicted", choices=["source_predicted"])
    args = parser.parse_args()

    paths = get_paths()
    cal_path = (
        Path(args.calibration_json)
        if args.calibration_json
        else paths.project_root / "configs" / f"calibration_v2_{args.target_site}.json"
    )
    cal = load_calibration_json(cal_path)
    if not cal.get("target_excluded_verified"):
        raise AssertionError("Frozen calibration JSON lacks verified target exclusion flag.")
    if cal.get("held_out_target_site") != args.target_site:
        raise AssertionError("Calibration JSON held_out_target_site does not match target_site.")

    sp_cal = cal["source_predicted"]
    b6_th = SafetyThresholds(**sp_cal["B6_thresholds"])
    b7_th = CatastropheThresholds(**sp_cal["B7_thresholds"])
    b8_cfg = _build_b8_config(sp_cal["B8_config"])
    harm_thr = float(cal.get("harm_threshold", 0.005))
    tta_cfg = TTAConfig(**cal["tta_config"])

    g6 = SafetyGate(b6_th)
    g7 = CatastropheGuardGate(b7_th)
    g8 = RiskAwareSafetyGateV2(b8_cfg)

    fold_dir = paths.splits_dir / "prostate" / f"lovo_{args.target_site}"
    test_csv = fold_dir / "target_test_slices.csv"
    adapter_ckpt = paths.checkpoints_dir / f"prostate_{args.target_site}" / "adapter_best.pth"
    locator_ckpt = paths.checkpoints_dir / f"box_locator_{args.target_site}.pth"

    # Strictly exclude GT masks during inference/TTA
    test_ds = ProstateSliceDataset(
        test_csv,
        use_cached_embeddings=True,
        prompt_mode="source_predicted",
        seed=tta_cfg.seed,
        include_mask=False,
    )

    medsam = load_medsam_model(freeze_all=True)
    device = next(medsam.parameters()).device
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    src_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    load_adapter_weights(src_model, adapter_ckpt)

    locator = CoarseProstateUNet(base_ch=16).to(device)
    locator.load_state_dict(torch.load(locator_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    locator.eval()

    eval_rows = [(i, r) for i, r in enumerate(test_ds.rows) if int(r["has_pred_fg"]) == 1]
    conf_map = _compute_locator_confidence_map(locator, [r for _, r in eval_rows], device)

    tta_eng = EpisodicTTAAdapter(src_model, tta_cfg)
    orig_b1_snap = src_model.snapshot_adapter_state()

    methods = ("B0", "B1", "B4", "B6", "B7", "B8")
    pred_vols: Dict[Tuple[str, str], Dict[int, np.ndarray]] = defaultdict(dict)
    pat_info: Dict[str, Dict[str, Any]] = {}
    slice_eval_cache: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    reason_counts: Dict[str, Counter] = {m: Counter() for m in ("B6", "B7", "B8")}

    rollback_max_diff = 0.0
    rollback_checks = 0
    episodic_max_diff = 0.0
    episodic_checks = 0

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    # First run strictly label-free inference & TTA across ALL slices
    raw_preds: List[Dict[str, Any]] = []
    for idx, row in enumerate(test_ds.rows):
        pid = row["patient_id"]
        z = int(row["slice_idx"])
        h, w = int(row["orig_h"]), int(row["orig_w"])
        if pid not in pat_info:
            pat_info[pid] = {
                "label_path": row["label_path"],
                "spacing": (
                    float(row["voxel_spacing_x"]),
                    float(row["voxel_spacing_y"]),
                    float(row["voxel_spacing_z"]),
                ),
                "h": h,
                "w": w,
            }
        if int(row["has_pred_fg"]) == 0:
            for m in methods:
                pred_vols[(m, pid)][z] = np.zeros((h, w), dtype=np.uint8)
            continue

        item = test_ds[idx]
        emb = item["image_embedding"].unsqueeze(0)
        box_list = item["box_1024"].detach().cpu().numpy().reshape(-1).tolist()
        box_t = item["box_1024"].unsqueeze(0).to(device)

        with torch.no_grad():
            b0_logits = b0_model.forward_from_embeddings(emb.to(device), box_t, output_size=(h, w))["logits"]
            b0_mask = (torch.sigmoid(b0_logits).squeeze().cpu().numpy() > 0.5).astype(np.uint8)

        pre_cons = _pre_prompt_consistency(src_model, emb, box_list, (h, w), tta_cfg, tta_cfg.seed + idx, device)
        t0 = time.perf_counter()
        tta_res = tta_eng.adapt_case(emb, box_list, output_size=(h, w), case_seed=tta_cfg.seed + idx)
        adapt_sec = time.perf_counter() - t0
        losses_fin = all(np.isfinite(x["total_loss"]) for x in tta_res["loss_history"]) if tta_res["loss_history"] else False
        params_fin = check_adapter_params_finite(src_model)
        box_area_ratio = (
            max(0.0, box_list[2] - box_list[0]) * max(0.0, box_list[3] - box_list[1])
        ) / float(1024.0 * 1024.0)
        lm, lx = conf_map.get((pid, z), (float("nan"), float("nan")))

        ind = compute_safety_indicators_v2(
            pre_probs=tta_res["pre_probs"],
            post_probs=tta_res["post_probs"],
            pre_entropy=tta_res["pre_entropy"],
            post_entropy=tta_res["post_entropy"],
            pre_prompt_consistency_l2=pre_cons,
            post_prompt_consistency_l2=tta_res["post_prompt_consistency_l2"],
            adapter_l2_drift=tta_res["adapter_l2_drift"],
            is_finite=tta_res["is_finite"],
            losses_finite=losses_fin,
            has_invalid_adapter_params=not params_fin,
            box_area_ratio=box_area_ratio,
            locator_mean_prob=lm,
            locator_max_prob=lx,
        )

        # Evaluate B6, B7, B8 on the EXACT same candidate update (zero confounding!)
        res_b6 = g6.apply(tta_eng, tta_res)
        if res_b6["decision"].rolled_back:
            rollback_checks += 1
            snap = src_model.snapshot_adapter_state()
            for k, v0 in tta_res["pre_snapshot"]["adapter"].items():
                rollback_max_diff = max(rollback_max_diff, float(torch.max(torch.abs(snap[k] - v0)).item()))

        res_b7 = g7.apply(tta_eng, tta_res, ind)
        res_b8 = g8.apply(tta_eng, tta_res, ind)
        if res_b8["decision"].rolled_back:
            rollback_checks += 1
            snap = src_model.snapshot_adapter_state()
            for k, v0 in tta_res["pre_snapshot"]["adapter"].items():
                rollback_max_diff = max(rollback_max_diff, float(torch.max(torch.abs(snap[k] - v0)).item()))

        tta_eng.reset_to_source()
        cur_snap = src_model.snapshot_adapter_state()
        for k, v0 in orig_b1_snap.items():
            episodic_max_diff = max(episodic_max_diff, float(torch.max(torch.abs(cur_snap[k] - v0)).item()))
        episodic_checks += 1

        pred_vols[("B0", pid)][z] = b0_mask
        pred_vols[("B1", pid)][z] = tta_res["pre_mask"]
        pred_vols[("B4", pid)][z] = tta_res["post_mask"]
        pred_vols[("B6", pid)][z] = res_b6["final_mask"]
        pred_vols[("B7", pid)][z] = res_b7["final_mask"]
        pred_vols[("B8", pid)][z] = res_b8["final_mask"]

        for m, rr in (("B6", res_b6), ("B7", res_b7), ("B8", res_b8)):
            if rr["decision"].rolled_back:
                for rs in rr["decision"].reasons:
                    reason_counts[m][rs] += 1

        raw_preds.append({
            "patient_id": pid,
            "slice_idx": z,
            "adapt_sec": adapt_sec,
            "pre_mask": tta_res["pre_mask"],
            "cand_mask": tta_res["post_mask"],
            "b6_mask": res_b6["final_mask"],
            "b6_acc": res_b6["decision"].accepted,
            "b6_rb": res_b6["decision"].rolled_back,
            "b6_risk": float(ind.relative_fg_change + (1.0 - ind.pre_post_dice)),
            "b7_mask": res_b7["final_mask"],
            "b7_acc": res_b7["decision"].accepted,
            "b7_rb": res_b7["decision"].rolled_back,
            "b7_risk": float(ind.adapter_l2_drift),
            "b8_mask": res_b8["final_mask"],
            "b8_acc": res_b8["decision"].accepted,
            "b8_rb": res_b8["decision"].rolled_back,
            "b8_risk": float(res_b8["risk_score"]),
            "entropy_delta": float(ind.entropy_delta),
            "adapter_l2_drift": float(ind.adapter_l2_drift),
            "b4_risk_same_as_b8": float(res_b8["risk_score"]),
        })

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    # Final evaluation ONLY: load target GT volumes after all inference finished
    gt_vols = {
        pid: (nib.as_closest_canonical(nib.load(info["label_path"])).get_fdata(dtype=np.float32) > 0).astype(np.uint8)
        for pid, info in pat_info.items()
    }

    for rp in raw_preds:
        gt_sl = gt_vols[rp["patient_id"]][:, :, rp["slice_idx"]]
        has_gt = int(gt_sl.sum()) > 0
        pre_d = compute_dice(rp["pre_mask"], gt_sl)["dice"]
        cand_d = compute_dice(rp["cand_mask"], gt_sl)["dice"]
        for m, mkey, akey, rkey, skey in [
            ("B4", "cand_mask", None, None, "b4_risk_same_as_b8"),
            ("B6", "b6_mask", "b6_acc", "b6_rb", "b6_risk"),
            ("B7", "b7_mask", "b7_acc", "b7_rb", "b7_risk"),
            ("B8", "b8_mask", "b8_acc", "b8_rb", "b8_risk"),
        ]:
            fin_d = compute_dice(rp[mkey], gt_sl)["dice"]
            slice_eval_cache[m].append({
                "patient_id": rp["patient_id"],
                "slice_idx": rp["slice_idx"],
                "has_gt": has_gt,
                "pre_dice": pre_d,
                "cand_dice": cand_d,
                "final_dice": fin_d,
                "cand_risk_score": rp[skey],
                "accepted": True if akey is None else rp[akey],
                "rolled_back": False if rkey is None else rp[rkey],
            })

    pids = sorted(pat_info.keys())
    vol_metrics: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in methods}
    patient_rows: List[Dict[str, Any]] = []
    for pid in pids:
        gt = gt_vols[pid]
        sp = pat_info[pid]["spacing"]
        num_z = gt.shape[2]
        for m in methods:
            slices = [pred_vols[(m, pid)].get(z, np.zeros(gt.shape[:2], dtype=np.uint8)) for z in range(num_z)]
            pred_3d = np.stack(slices, axis=-1)
            d3 = compute_dice(pred_3d, gt)["dice"]
            i3 = compute_iou(pred_3d, gt)
            h3 = compute_hd95(pred_3d, gt, voxel_spacing=sp)["hd95"]
            vol_metrics[m][pid] = {"dice": d3, "iou": i3, "hd95": h3}
            patient_rows.append({
                "method": m,
                "patient_id": pid,
                "dice": round(d3, 6),
                "iou": round(i3, 6),
                "hd95": round(h3, 4) if np.isfinite(h3) else None,
            })

    # Method summary combining 3D volume metrics + separated candidate/final gate metrics
    summary_by_method: Dict[str, Any] = {}
    for m in methods:
        dices = [vol_metrics[m][p]["dice"] for p in pids]
        ious = [vol_metrics[m][p]["iou"] for p in pids]
        hd95s = [vol_metrics[m][p]["hd95"] for p in pids if np.isfinite(vol_metrics[m][p]["hd95"])]
        diffs_b1 = [vol_metrics[m][p]["dice"] - vol_metrics["B1"][p]["dice"] for p in pids]
        entry: Dict[str, Any] = {
            "method": m,
            "mean_3d_dice": round(float(np.mean(dices)), 4),
            "std_3d_dice": round(float(np.std(dices, ddof=1)), 4),
            "mean_3d_iou": round(float(np.mean(ious)), 4),
            "mean_3d_hd95_mm": round(float(np.mean(hd95s)), 3) if hd95s else None,
            "patient_neg_transfer_lt_0": round(float(np.mean([d < 0.0 for d in diffs_b1])), 4),
            "patient_neg_transfer_lt_thr": round(float(np.mean([d < -harm_thr for d in diffs_b1])), 4),
            "paired_vs_B1": patient_paired_bootstrap_ci(diffs_b1) if m != "B1" else None,
        }
        if m in slice_eval_cache:
            entry["gate_eval"] = compute_gate_evaluation_summary(slice_eval_cache[m], harm_threshold=harm_thr)
            entry["rejection_reason_counts"] = dict(reason_counts.get(m, {}))
        summary_by_method[m] = entry

    paired_comparisons = {}
    for a_m, b_m in [("B6", "B1"), ("B7", "B1"), ("B8", "B1"), ("B8", "B0"), ("B8", "B4"), ("B8", "B6"), ("B8", "B7")]:
        paired_comparisons[f"{a_m}_minus_{b_m}"] = patient_paired_bootstrap_ci(
            [vol_metrics[a_m][p]["dice"] - vol_metrics[b_m][p]["dice"] for p in pids]
        )

    out_dir = paths.metrics_dir / f"prostate_{args.target_site}_v2_exploratory"
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": "EXPLORATORY ONLY — HK was previously examined; NOT an untouched confirmatory test set.",
        "calibration_version": cal["calibration_version"],
        "calibration_config_path": str(cal_path.relative_to(paths.project_root)),
        "selected_b8_candidate": cal["selected_b8_candidate"],
        "target_site": args.target_site,
        "prompt_mode": "source_predicted",
        "harm_threshold": harm_thr,
        "peak_gpu_vram_mb": peak_vram_mb,
        "state_integrity": {
            "rollback_checks": rollback_checks,
            "rollback_max_abs_diff": rollback_max_diff,
            "episodic_checks": episodic_checks,
            "episodic_max_abs_diff": episodic_max_diff,
        },
        "methods": summary_by_method,
        "paired_comparisons": paired_comparisons,
    }
    save_calibration_json(payload, out_dir / "v2_exploratory_summary.json")

    with (out_dir / "per_patient_3d_v2.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        w.writeheader()
        w.writerows(patient_rows)

    print("V2_EXPLORATORY_DONE:", out_dir / "v2_exploratory_summary.json")
    for m in methods:
        s = summary_by_method[m]
        ge = s.get("gate_eval", {})
        print(
            f"  {m}: Dice={s['mean_3d_dice']:.4f} | IoU={s['mean_3d_iou']:.4f} | HD95={s['mean_3d_hd95_mm']} | "
            f"RB_micro={ge.get('rollback_rate_micro', 0.0):.3f} | "
            f"AUROC_005={ge.get('candidate_harm_detection_lt_thr', {}).get('auroc')} | "
            f"PatNT<0={s['patient_neg_transfer_lt_0']:.3f}"
        )


if __name__ == "__main__":
    main()
