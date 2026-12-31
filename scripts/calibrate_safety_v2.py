"""Phase 2 & 4: Full patient/site-balanced source-only calibration & LOSO internal CV
for SAFE-MedSAM V2 (B6, B7, and B8 candidate risk models).

Strictly EXCLUDES the held-out target site (default HK) via hard assertion.
Does NOT retrain MedSAM or the adapter checkpoint.
Writes:
  - results/metrics/v2_source_calibration/source_val_calibration_results.json
  - configs/calibration_v2_HK.json (frozen source-selected configuration)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.adaptation import EpisodicTTAAdapter, TTAConfig, generate_label_free_perturbed_boxes, prompt_consistency_loss
from src.evaluation import compute_dice, load_adapter_weights
from src.evaluation.metrics_v2 import (
    compute_binary_auroc_auprc,
    compute_gate_evaluation_summary,
    patient_clustered_bootstrap_correlation,
)
from src.models import SafeMedSAMModel, load_medsam_model
from src.models.box_locator import CoarseProstateUNet, _prepare_128_slice
from src.models.prostate_dataset import ProstateSliceDataset
from src.safety import SafetyGate
from src.safety.gate_v2 import (
    CALIBRATION_V2_VERSION,
    CatastropheGuardGate,
    RiskAwareSafetyGateV2,
    RiskModelV2Config,
    SafetyIndicatorsV2,
    assert_target_excluded,
    build_calibration_coverage_metadata,
    calibrate_catastrophe_thresholds_balanced,
    calibrate_v1_thresholds_balanced,
    check_adapter_params_finite,
    compute_balanced_sample_weights,
    compute_safety_indicators_v2,
    extract_feature_value,
    save_calibration_json,
    weighted_quantile,
)


def _compute_locator_confidence_map(
    locator: CoarseProstateUNet,
    records: List[Dict[str, Any]],
    device: torch.device,
) -> Dict[Tuple[str, int], Tuple[float, float]]:
    """Compute label-free (mean_prob_in_box, max_prob_in_box) per slice from CoarseProstateUNet."""
    by_img: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_img[r["image_path"]].append(r)

    conf_map: Dict[Tuple[str, int], Tuple[float, float]] = {}
    locator.eval()
    with torch.no_grad():
        for img_p, rows in by_img.items():
            img_3d = nib.as_closest_canonical(nib.load(img_p)).get_fdata(dtype=np.float32)
            h, w, _ = img_3d.shape
            for r in rows:
                z = int(r["slice_idx"])
                sl128 = _prepare_128_slice(img_3d[:, :, z])
                xt = torch.from_numpy(sl128).unsqueeze(0).unsqueeze(0).to(device)
                prob128 = torch.sigmoid(locator(xt)).squeeze().cpu().numpy()
                bx1 = int(np.clip(np.floor(float(r["pred_box_x1"]) * 128.0 / w), 0, 127))
                by1 = int(np.clip(np.floor(float(r["pred_box_y1"]) * 128.0 / h), 0, 127))
                bx2 = int(np.clip(np.ceil(float(r["pred_box_x2"]) * 128.0 / w), bx1 + 1, 128))
                by2 = int(np.clip(np.ceil(float(r["pred_box_y2"]) * 128.0 / h), by1 + 1, 128))
                patch = prob128[by1:by2, bx1:bx2]
                conf_map[(r["patient_id"], z)] = (float(np.mean(patch)), float(np.max(patch)))
    return conf_map


def _pre_prompt_consistency(
    model: SafeMedSAMModel,
    emb: torch.Tensor,
    box_1024: List[float],
    output_size: Tuple[int, int],
    tta_cfg: TTAConfig,
    case_seed: int,
    device: torch.device,
) -> float:
    base_t = torch.tensor([box_1024], dtype=torch.float32, device=device)
    pert_boxes = generate_label_free_perturbed_boxes(
        box_1024,
        num_perturbations=tta_cfg.num_box_perturbations,
        max_shift_frac=tta_cfg.max_shift_frac,
        max_scale_frac=tta_cfg.max_scale_frac,
        seed=case_seed,
    )
    model.eval()
    with torch.no_grad():
        base_p = torch.sigmoid(
            model.forward_from_embeddings(emb.to(device), base_t, output_size=output_size)["logits"]
        )
        pert_ps = [
            torch.sigmoid(
                model.forward_from_embeddings(
                    emb.to(device),
                    torch.tensor([list(pb)], dtype=torch.float32, device=device),
                    output_size=output_size,
                )["logits"]
            )
            for pb in pert_boxes
        ]
        return float(prompt_consistency_loss(base_p, pert_ps).item())


def collect_source_val_dataset(
    val_csv: Path,
    src_model: SafeMedSAMModel,
    locator: CoarseProstateUNet,
    target_site: str,
    prompt_mode: str,
    tta_cfg: TTAConfig,
) -> Tuple[List[Dict[str, Any]], List[SafetyIndicatorsV2]]:
    """Run episodic TTA on ALL valid slices of source_val and collect indicators + GT gains."""
    ds = ProstateSliceDataset(val_csv, use_cached_embeddings=True, prompt_mode=prompt_mode, seed=tta_cfg.seed)
    assert_target_excluded(ds.rows, target_site)
    device = next(src_model.adapter.parameters()).device
    tta = EpisodicTTAAdapter(src_model, tta_cfg)

    valid_rows = [
        (idx, row)
        for idx, row in enumerate(ds.rows)
        if (prompt_mode != "source_predicted" or int(row["has_pred_fg"]) == 1)
    ]
    conf_map = (
        _compute_locator_confidence_map(locator, [r for _, r in valid_rows], device)
        if prompt_mode == "source_predicted"
        else {}
    )

    records: List[Dict[str, Any]] = []
    indicators: List[SafetyIndicatorsV2] = []
    gt_vol_cache: Dict[str, np.ndarray] = {}

    for idx, row in valid_rows:
        item = ds[idx]
        emb = item["image_embedding"].unsqueeze(0)
        box_list = item["box_1024"].detach().cpu().numpy().reshape(-1).tolist()
        out_hw = (int(item["orig_h"]), int(item["orig_w"]))
        lp = row["label_path"]
        if lp not in gt_vol_cache:
            gt_vol_cache[lp] = (
                nib.as_closest_canonical(nib.load(lp)).get_fdata(dtype=np.float32) > 0
            ).astype(np.uint8)
        gt_mask = gt_vol_cache[lp][:, :, int(row["slice_idx"])]

        pre_cons = _pre_prompt_consistency(src_model, emb, box_list, out_hw, tta_cfg, tta_cfg.seed + idx, device)
        tta_res = tta.adapt_case(emb, box_list, output_size=out_hw, case_seed=tta_cfg.seed + idx)
        losses_fin = all(np.isfinite(x["total_loss"]) for x in tta_res["loss_history"]) if tta_res["loss_history"] else False
        params_fin = check_adapter_params_finite(src_model)

        box_area_ratio = (
            max(0.0, box_list[2] - box_list[0]) * max(0.0, box_list[3] - box_list[1])
        ) / float(1024.0 * 1024.0)
        lm, lx = conf_map.get((row["patient_id"], int(row["slice_idx"])), (float("nan"), float("nan")))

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
        tta.reset_to_source()

        pre_dice = compute_dice(tta_res["pre_mask"], gt_mask)["dice"]
        cand_dice = compute_dice(tta_res["post_mask"], gt_mask)["dice"]

        rec = {
            "site": row["site"],
            "patient_id": row["patient_id"],
            "slice_idx": int(row["slice_idx"]),
            "has_gt": int(gt_mask.sum()) > 0,
            "pre_dice": float(pre_dice),
            "cand_dice": float(cand_dice),
            "cand_gain": float(cand_dice - pre_dice),
            "is_harm_0": int(cand_dice < pre_dice),
            "is_harm_005": int(cand_dice < pre_dice - 0.005),
            "ind": asdict(ind),
        }
        records.append(rec)
        indicators.append(ind)

    return records, indicators


def _fit_simple_risk_model(
    train_recs: List[Dict[str, Any]],
    train_inds: List[SafetyIndicatorsV2],
    feature_names: List[str],
    model_type: str,
    harm_key: str,
    target_accept_rate: float,
    cat_th: Any,
) -> RiskModelV2Config:
    """Fit a simple, balanced, interpretable risk score strictly on training source sites."""
    weights_samp = compute_balanced_sample_weights(train_recs)
    X = np.array([[extract_feature_value(ind, fn) for fn in feature_names] for ind in train_inds], dtype=np.float64)
    y = np.array([int(r[harm_key]) for r in train_recs], dtype=np.int32)

    # Balanced weighted mean & std for standardization
    w_norm = weights_samp / np.sum(weights_samp)
    means = np.sum(X * w_norm[:, None], axis=0)
    stds = np.sqrt(np.sum(((X - means[None, :]) ** 2) * w_norm[:, None], axis=0))
    stds = np.where(stds > 1e-12, stds, 1.0)
    Xs = (X - means[None, :]) / stds[None, :]

    if model_type == "single_feature":
        coef = [1.0]
        intercept = 0.0
    elif model_type == "equal_zscore":
        coef = [1.0 / len(feature_names)] * len(feature_names)
        intercept = 0.0
    elif model_type == "logreg_l2":
        if len(np.unique(y)) < 2:
            coef = [0.0] * len(feature_names)
            intercept = 0.0
        else:
            clf = LogisticRegression(C=0.05, max_iter=1000, random_state=42)
            clf.fit(Xs, y, sample_weight=weights_samp * len(train_recs))
            coef = clf.coef_[0].tolist()
            intercept = float(clf.intercept_[0])
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    scores = Xs @ np.asarray(coef) + intercept
    thr = weighted_quantile(scores, weights_samp, target_accept_rate)
    return RiskModelV2Config(
        feature_names=list(feature_names),
        means=[float(m) for m in means],
        stds=[float(s) for s in stds],
        weights=[float(c) for c in coef],
        intercept=float(intercept),
        risk_threshold=float(thr),
        model_type=model_type,
        catastrophe=cat_th,
        calibration_version=CALIBRATION_V2_VERSION,
    )


def evaluate_loso_source_cv(
    records: List[Dict[str, Any]],
    indicators: List[SafetyIndicatorsV2],
    target_site: str,
    harm_threshold: float = 0.005,
    include_locator_features: bool = True,
) -> Dict[str, Any]:
    """Run Leave-One-Source-Site-Out internal CV across the 5 source sites."""
    assert_target_excluded(records, target_site)
    sites = sorted({r["site"] for r in records})

    # 1. Feature-level direction & stability across all 5 source sites
    candidate_features = [
        "entropy_delta",
        "relative_entropy_delta",
        "post_entropy",
        "pre_entropy",
        "adapter_l2_drift",
        "consistency_delta",
        "post_prompt_consistency_l2",
        "pre_prompt_consistency_l2",
        "relative_fg_change",
        "prediction_disagreement",
        "box_area_ratio",
    ]
    if include_locator_features:
        candidate_features.append("locator_mean_prob")
    feature_audit: Dict[str, Any] = {}
    gains = [r["cand_gain"] for r in records]
    pids = [r["patient_id"] for r in records]
    y_mat = [r["is_harm_005"] for r in records]
    y_any = [r["is_harm_0"] for r in records]

    for fn in candidate_features:
        vals = [extract_feature_value(ind, fn) for ind in indicators]
        corr = patient_clustered_bootstrap_correlation(pids, vals, gains, n_boot=2000, seed=42)
        det_any = compute_binary_auroc_auprc(vals, y_any)
        det_mat = compute_binary_auroc_auprc(vals, y_mat)
        per_site_auroc = {}
        for s in sites:
            s_vals = [v for r, v in zip(records, vals) if r["site"] == s]
            s_y = [y for r, y in zip(records, y_mat) if r["site"] == s]
            per_site_auroc[s] = compute_binary_auroc_auprc(s_vals, s_y)["auroc"]
        feature_audit[fn] = {
            "clustered_corr_vs_cand_gain": corr,
            "auroc_harm_lt_0": round(det_any["auroc"], 4) if det_any["auroc"] is not None else None,
            "auroc_harm_lt_005": round(det_mat["auroc"], 4) if det_mat["auroc"] is not None else None,
            "auprc_harm_lt_005": round(det_mat["auprc"], 4) if det_mat["auprc"] is not None else None,
            "per_site_auroc_lt_005": {
                k: round(v, 4) if v is not None else None for k, v in per_site_auroc.items()
            },
        }

    # 2. Out-of-fold LOSO comparison of B6, B7, and B8 candidates
    lr_feats = ["entropy_delta", "adapter_l2_drift", "consistency_delta", "prediction_disagreement"]
    if include_locator_features:
        lr_feats.append("locator_mean_prob")

    candidates = [
        ("B6_balanced_q90", "b6", [], 0.90),
        ("B6_balanced_q95", "b6", [], 0.95),
        ("B7_catastrophe_only", "b7", [], 1.00),
        ("B8_ent_delta_cov90", "single_feature", ["entropy_delta"], 0.90),
        ("B8_ent_delta_cov85", "single_feature", ["entropy_delta"], 0.85),
        ("B8_ent_delta_cov80", "single_feature", ["entropy_delta"], 0.80),
        ("B8_drift_cov90", "single_feature", ["adapter_l2_drift"], 0.90),
        ("B8_cons_delta_cov90", "single_feature", ["consistency_delta"], 0.90),
        ("B8_disagree_cov90", "single_feature", ["prediction_disagreement"], 0.90),
        ("B8_eq_ent_drift_cov90", "equal_zscore", ["entropy_delta", "adapter_l2_drift"], 0.90),
        ("B8_eq_ent_drift_cov85", "equal_zscore", ["entropy_delta", "adapter_l2_drift"], 0.85),
        ("B8_logreg_l2_cov90", "logreg_l2", lr_feats, 0.90),
        ("B8_logreg_l2_cov85", "logreg_l2", lr_feats, 0.85),
    ]

    oof_results: Dict[str, Any] = {}
    for label, kind, feats, param in candidates:
        oof_slice_records: List[Dict[str, Any]] = []
        for val_site in sites:
            tr_idx = [i for i, r in enumerate(records) if r["site"] != val_site]
            va_idx = [i for i, r in enumerate(records) if r["site"] == val_site]
            tr_recs = [records[i] for i in tr_idx]
            tr_inds = [indicators[i] for i in tr_idx]

            # Assert zero patient overlap between train sites and held-out source site
            assert not ({r["patient_id"] for r in tr_recs} & {records[i]["patient_id"] for i in va_idx})

            cat_th, _ = calibrate_catastrophe_thresholds_balanced(
                tr_recs, tr_inds, held_out_target_site=target_site, prompt_mode="source_predicted"
            )

            if kind == "b6":
                th6, _ = calibrate_v1_thresholds_balanced(
                    tr_recs, tr_inds, held_out_target_site=target_site, prompt_mode="source_predicted", quantile=param
                )
                g6 = SafetyGate(th6)
                for i in va_idx:
                    r, ind = records[i], indicators[i]
                    rs = g6.check_indicators(ind.to_base_v1())
                    acc = len(rs) == 0
                    risk = ind.relative_fg_change + (1.0 - ind.pre_post_dice)
                    oof_slice_records.append({
                        "site": r["site"], "patient_id": r["patient_id"], "has_gt": r["has_gt"],
                        "pre_dice": r["pre_dice"], "cand_dice": r["cand_dice"],
                        "final_dice": r["cand_dice"] if acc else r["pre_dice"],
                        "cand_risk_score": risk, "accepted": acc, "rolled_back": not acc,
                    })
            elif kind == "b7":
                g7 = CatastropheGuardGate(cat_th)
                for i in va_idx:
                    r, ind = records[i], indicators[i]
                    rs = g7.check_indicators(ind)
                    acc = len(rs) == 0
                    risk = ind.adapter_l2_drift
                    oof_slice_records.append({
                        "site": r["site"], "patient_id": r["patient_id"], "has_gt": r["has_gt"],
                        "pre_dice": r["pre_dice"], "cand_dice": r["cand_dice"],
                        "final_dice": r["cand_dice"] if acc else r["pre_dice"],
                        "cand_risk_score": risk, "accepted": acc, "rolled_back": not acc,
                    })
            else:
                cfg = _fit_simple_risk_model(
                    tr_recs, tr_inds, feats, kind, "is_harm_005", param, cat_th
                )
                g8 = RiskAwareSafetyGateV2(cfg)
                for i in va_idx:
                    r, ind = records[i], indicators[i]
                    acc, risk, _ = g8.evaluate(ind)
                    oof_slice_records.append({
                        "site": r["site"], "patient_id": r["patient_id"], "has_gt": r["has_gt"],
                        "pre_dice": r["pre_dice"], "cand_dice": r["cand_dice"],
                        "final_dice": r["cand_dice"] if acc else r["pre_dice"],
                        "cand_risk_score": risk, "accepted": acc, "rolled_back": not acc,
                    })

        oof_results[label] = compute_gate_evaluation_summary(oof_slice_records, harm_threshold=harm_threshold)

    return {
        "feature_audit": feature_audit,
        "oof_loso_comparison": oof_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Source-only V2 safety calibration & LOSO CV.")
    parser.add_argument("--target-site", type=str, default="HK")
    parser.add_argument("--tta-steps", type=int, default=3)
    parser.add_argument("--tta-lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--harm-threshold", type=float, default=0.005)
    args = parser.parse_args()

    paths = get_paths()
    fold_dir = paths.splits_dir / "prostate" / f"lovo_{args.target_site}"
    val_csv = fold_dir / "source_val_slices.csv"
    adapter_ckpt = paths.checkpoints_dir / f"prostate_{args.target_site}" / "adapter_best.pth"
    locator_ckpt = paths.checkpoints_dir / f"box_locator_{args.target_site}.pth"

    medsam = load_medsam_model(freeze_all=True)
    device = next(medsam.parameters()).device
    src_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    load_adapter_weights(src_model, adapter_ckpt)

    locator = CoarseProstateUNet(base_ch=16).to(device)
    locator.load_state_dict(torch.load(locator_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    locator.eval()

    tta_cfg = TTAConfig(num_steps=args.tta_steps, lr=args.tta_lr, seed=args.seed)

    # 1. Primary protocol: ALL source_predicted slices on source_val (NO HK data!)
    pred_recs, pred_inds = collect_source_val_dataset(
        val_csv, src_model, locator, args.target_site, "source_predicted", tta_cfg
    )
    # 2. Separate protocol: ALL perturbed oracle-box slices on source_val (NO HK data!)
    pert_recs, pert_inds = collect_source_val_dataset(
        val_csv, src_model, locator, args.target_site, "perturbed", tta_cfg
    )

    # Save raw extracted source_val feature tables immediately for fast reproducible analysis
    cache_dir = paths.metrics_dir / "v2_source_calibration"
    save_calibration_json(
        {"source_predicted_records": pred_recs, "perturbed_oracle_records": pert_recs},
        cache_dir / "cached_source_val_features.json",
    )

    pred_loso = evaluate_loso_source_cv(
        pred_recs, pred_inds, args.target_site, harm_threshold=args.harm_threshold, include_locator_features=True
    )
    pert_loso = evaluate_loso_source_cv(
        pert_recs, pert_inds, args.target_site, harm_threshold=args.harm_threshold, include_locator_features=False
    )

    # Select best B8 candidate strictly from SOURCE-ONLY OOF LOSO evidence
    # Criterion: highest OOF final_mean_slice_gain among non-trivial risk models (B8_*)
    b8_cands = {k: v for k, v in pred_loso["oof_loso_comparison"].items() if k.startswith("B8_")}
    best_b8_name = max(
        b8_cands.keys(),
        key=lambda k: (
            b8_cands[k]["final_mean_slice_gain"],
            b8_cands[k]["candidate_harm_detection_lt_thr"]["auroc"] or 0.0,
        ),
    )

    # Fit final frozen B6, B7, and selected B8 on ALL 15 source_val patients (balanced weights)
    b6_th_pred, b6_meta_pred = calibrate_v1_thresholds_balanced(
        pred_recs, pred_inds, args.target_site, "source_predicted", quantile=0.90
    )
    b6_th_pert, b6_meta_pert = calibrate_v1_thresholds_balanced(
        pert_recs, pert_inds, args.target_site, "perturbed", quantile=0.90
    )
    b7_th_pred, b7_meta_pred = calibrate_catastrophe_thresholds_balanced(
        pred_recs, pred_inds, args.target_site, "source_predicted"
    )
    b7_th_pert, b7_meta_pert = calibrate_catastrophe_thresholds_balanced(
        pert_recs, pert_inds, args.target_site, "perturbed"
    )

    # Map best_b8_name back to its spec
    spec_map = {
        "B8_ent_delta_cov90": ("single_feature", ["entropy_delta"], 0.90),
        "B8_ent_delta_cov85": ("single_feature", ["entropy_delta"], 0.85),
        "B8_ent_delta_cov80": ("single_feature", ["entropy_delta"], 0.80),
        "B8_drift_cov90": ("single_feature", ["adapter_l2_drift"], 0.90),
        "B8_cons_delta_cov90": ("single_feature", ["consistency_delta"], 0.90),
        "B8_disagree_cov90": ("single_feature", ["prediction_disagreement"], 0.90),
        "B8_eq_ent_drift_cov90": ("equal_zscore", ["entropy_delta", "adapter_l2_drift"], 0.90),
        "B8_eq_ent_drift_cov85": ("equal_zscore", ["entropy_delta", "adapter_l2_drift"], 0.85),
        "B8_logreg_l2_cov90": (
            "logreg_l2",
            ["entropy_delta", "adapter_l2_drift", "consistency_delta", "prediction_disagreement", "locator_mean_prob"],
            0.90,
        ),
        "B8_logreg_l2_cov85": (
            "logreg_l2",
            ["entropy_delta", "adapter_l2_drift", "consistency_delta", "prediction_disagreement", "locator_mean_prob"],
            0.85,
        ),
    }
    sel_kind, sel_feats, sel_cov = spec_map[best_b8_name]
    sel_feats_pert = [f for f in sel_feats if f != "locator_mean_prob"]
    b8_cfg_pred = _fit_simple_risk_model(pred_recs, pred_inds, sel_feats, sel_kind, "is_harm_005", sel_cov, b7_th_pred)
    b8_cfg_pert = _fit_simple_risk_model(pert_recs, pert_inds, sel_feats_pert, sel_kind, "is_harm_005", sel_cov, b7_th_pert)

    # Full coverage metadata
    cov_pred = build_calibration_coverage_metadata(pred_recs, args.target_site, "source_predicted", "B8_V2")
    cov_pert = build_calibration_coverage_metadata(pert_recs, args.target_site, "perturbed", "B8_V2")

    frozen_cfg = {
        "calibration_version": CALIBRATION_V2_VERSION,
        "held_out_target_site": args.target_site,
        "target_excluded_verified": True,
        "selection_protocol": "Source-only 5-site Leave-One-Source-Site-Out (LOSO) internal CV",
        "harm_threshold": args.harm_threshold,
        "tta_config": asdict(tta_cfg),
        "selected_b8_candidate": best_b8_name,
        "source_predicted": {
            "coverage": cov_pred,
            "B6_thresholds": asdict(b6_th_pred),
            "B6_meta": b6_meta_pred,
            "B7_thresholds": asdict(b7_th_pred),
            "B7_meta": b7_meta_pred,
            "B8_config": asdict(b8_cfg_pred),
        },
        "perturbed_oracle": {
            "coverage": cov_pert,
            "B6_thresholds": asdict(b6_th_pert),
            "B6_meta": b6_meta_pert,
            "B7_thresholds": asdict(b7_th_pert),
            "B7_meta": b7_meta_pert,
            "B8_config": asdict(b8_cfg_pert),
        },
    }
    cfg_path = paths.project_root / "configs" / f"calibration_v2_{args.target_site}.json"
    save_calibration_json(frozen_cfg, cfg_path)

    full_report = {
        "calibration_version": CALIBRATION_V2_VERSION,
        "held_out_target_site": args.target_site,
        "selected_b8_candidate": best_b8_name,
        "source_predicted_coverage": cov_pred,
        "perturbed_oracle_coverage": cov_pert,
        "source_predicted_loso": pred_loso,
        "perturbed_oracle_loso": pert_loso,
        "frozen_config_path": str(cfg_path.relative_to(paths.project_root)),
    }
    out_dir = paths.metrics_dir / "v2_source_calibration"
    save_calibration_json(full_report, out_dir / "source_val_calibration_results.json")

    print("FROZEN_V2_CONFIG:", cfg_path)
    print("SELECTED_B8_CANDIDATE:", best_b8_name)
    print("PRED_COVERAGE:", json.dumps({k: cov_pred[k] for k in ("n_slices", "n_patients", "n_sites", "site_slice_counts")}))
    print("OOF_LOSO_SUMMARY (source_predicted):")
    for k, v in pred_loso["oof_loso_comparison"].items():
        print(
            f"  {k:24s} | acc={v['acceptance_rate_micro']:.3f} | rb={v['rollback_rate_micro']:.3f} | "
            f"cand_gain={v['cand_mean_slice_gain']:+.5f} | fin_gain={v['final_mean_slice_gain']:+.5f} | "
            f"AUROC_005={v['candidate_harm_detection_lt_thr']['auroc']} | "
            f"AUPRC_005={v['candidate_harm_detection_lt_thr']['auprc']}"
        )


if __name__ == "__main__":
    main()
