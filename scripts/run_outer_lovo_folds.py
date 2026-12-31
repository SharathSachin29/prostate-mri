"""Resumable outer Leave-One-Site-Out (LOVO) experiment runner for SAFE-MedSAM V2.

Strictly adheres to FROZEN_OUTER_FOLD_PROTOCOL.md:
- Never modifies or overwrites the preserved HK prototype (top-level checkpoints/ or HK results).
- Never retrains the frozen MedSAM ViT-B backbone.
- For each held-out site S in {BIDMC, BMC, I2CVB, RUNMC, UCL}:
  1. Verifies strict patient-level and site-level exclusion of S.
  2. Trains an independent source-only CoarseProstateUNet (checkpoints/box_locator_{S}.pth).
  3. Builds fold-specific slice manifests & encodes any uncached predicted-positive slices (amp float16).
  4. Trains an independent ResidualBottleneckAdapter (checkpoints/prostate_{S}/adapter_best.pth).
  5. Independently calibrates B5 (legacy V1), B6 (balanced V1), B7 (catastrophe guards),
     and B8 (frozen B8_drift_cov90 design) strictly on S's own source_val.
  6. Evaluates B0-B8 on S using identical source_predicted boxes (include_mask=False during TTA).
  7. Persists per-patient 3D CSV, per-slice decisions CSV, summary JSON, runtime/VRAM telemetry,
     and resumable fold_status.json under results/outer_folds/fold_{S}/.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from scripts.calibrate_safety_v2 import _compute_locator_confidence_map, _pre_prompt_consistency
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import compute_dice, compute_hd95, load_adapter_weights
from src.evaluation.metrics_v2 import (
    compute_gate_evaluation_summary,
    patient_paired_bootstrap_ci,
)
from src.models import (
    SafeMedSAMModel,
    SourceAdapterTrainer,
    TrainConfig,
    load_medsam_model,
)
from src.models.box_locator import (
    CoarseProstateUNet,
    predict_volume_boxes,
    train_coarse_locator,
)
from src.models.prostate_dataset import ProstateSliceDataset
from src.preprocessing import (
    PatientRecord,
    assert_no_patient_or_vendor_leakage,
    compute_oracle_box_from_mask,
    normalize_mri_slice,
)
from src.safety import (
    SafetyGate,
    SafetyIndicators,
    SafetyThresholds,
    calibrate_thresholds_from_source_val,
    compute_safety_indicators,
)
from src.safety.gate_v2 import (
    CALIBRATION_V2_VERSION,
    CatastropheGuardGate,
    CatastropheThresholds,
    RiskAwareSafetyGateV2,
    RiskModelV2Config,
    assert_target_excluded,
    build_calibration_coverage_metadata,
    calibrate_catastrophe_thresholds_balanced,
    calibrate_v1_thresholds_balanced,
    check_adapter_params_finite,
    compute_balanced_sample_weights,
    compute_safety_indicators_v2,
    save_calibration_json,
    weighted_quantile,
)

HARM_THRESHOLD = 0.005
MIN_FREE_DISK_GB = 10.0
SLICE_FIELDS = [
    "patient_id", "site", "image_path", "label_path", "slice_idx",
    "orig_h", "orig_w", "voxel_spacing_x", "voxel_spacing_y", "voxel_spacing_z",
    "box_x1", "box_y1", "box_x2", "box_y2",
    "pred_box_x1", "pred_box_y1", "pred_box_x2", "pred_box_y2",
    "has_gt_fg", "has_pred_fg", "embedding_path",
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _check_disk_headroom(min_gb: float = MIN_FREE_DISK_GB) -> float:
    import shutil
    # Check workspace mount free bytes (reflects Windows physical C: space)
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024 ** 3)
    if free_gb < min_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB free (< {min_gb:.1f} GB required).")
    return round(free_gb, 2)


def _compute_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    p = np.asarray(pred_mask) > 0
    g = np.asarray(gt_mask) > 0
    inter = int(np.logical_and(p, g).sum())
    union = int(np.logical_or(p, g).sum())
    return float(inter) / float(union) if union > 0 else 1.0


def _load_volume_records(csv_path: Path) -> List[PatientRecord]:
    recs: List[PatientRecord] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            recs.append(
                PatientRecord(
                    patient_id=r["patient_id"],
                    vendor=r["vendor"],
                    center=r["center"],
                    phase=r.get("phase", "3D"),
                    image_path=r["image_path"],
                    label_path=r["label_path"],
                    phase_index=int(r.get("phase_index", 0)),
                    has_label=str(r.get("has_label", "True")).lower() in ("true", "1"),
                )
            )
    return recs


def _fast_cache_missing_embeddings(
    medsam: torch.nn.Module,
    missing_map: Dict[str, Tuple[str, int]],
    device: torch.device,
) -> int:
    """Encode missing slices using frozen MedSAM ViT-B (amp float16, batch_size=2)."""
    if not missing_map:
        return 0
    by_img: Dict[str, List[Tuple[int, str]]] = defaultdict(list)
    for emb_str, (img_p, z_idx) in missing_map.items():
        by_img[img_p].append((z_idx, emb_str))

    medsam.eval()
    cached = 0
    batch_imgs: List[torch.Tensor] = []
    batch_outs: List[Path] = []

    def _flush() -> None:
        nonlocal cached
        if not batch_imgs:
            return
        x = torch.stack(batch_imgs, dim=0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            emb = medsam.image_encoder(x)
        emb_cpu = emb.to(dtype=torch.float16, device="cpu")
        for i, out_p in enumerate(batch_outs):
            out_p.parent.mkdir(parents=True, exist_ok=True)
            tmp_p = out_p.with_suffix(".pt.tmp")
            torch.save(emb_cpu[i].contiguous(), tmp_p)
            tmp_p.replace(out_p)
            cached += 1
        batch_imgs.clear()
        batch_outs.clear()

    for img_p, items in sorted(by_img.items()):
        img_3d = nib.as_closest_canonical(nib.load(img_p)).get_fdata(dtype=np.float32)
        for z_idx, emb_str in items:
            sl = normalize_mri_slice(img_3d[:, :, z_idx], as_uint8=True)
            rgb = np.repeat(sl[:, :, None], 3, axis=-1)
            rgb_1024 = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
            t = torch.from_numpy(rgb_1024).permute(2, 0, 1).float()
            mn, mx = t.min(), t.max()
            if mx > mn:
                t = (t - mn) / (mx - mn)
            batch_imgs.append(t)
            batch_outs.append(Path(emb_str))
            if len(batch_imgs) >= 2:
                _flush()
    _flush()
    return cached


def _build_fold_slice_manifests(
    splits: Dict[str, List[PatientRecord]],
    fold_dir: Path,
    emb_dir: Path,
    locator: CoarseProstateUNet,
    medsam: torch.nn.Module,
    device: torch.device,
    min_fg_pixels: int = 20,
) -> Dict[str, Any]:
    """Build fold-specific slice CSVs using the fold's OWN source-only box locator."""
    rows_by_split: Dict[str, List[Dict[str, Any]]] = {k: [] for k in splits}
    missing_cache: Dict[str, Tuple[str, int]] = {}

    for split_name, recs in splits.items():
        for rec in recs:
            img_nii = nib.as_closest_canonical(nib.load(rec.image_path))
            img_3d = img_nii.get_fdata(dtype=np.float32)
            zooms = img_nii.header.get_zooms()[:3]
            h, w, num_z = img_3d.shape

            # Source-only predicted boxes (zero target GT used!)
            pred_boxes = predict_volume_boxes(locator, img_3d, device=device)
            seg_3d = None
            if split_name != "target_test":
                seg_3d = (nib.as_closest_canonical(nib.load(rec.label_path)).get_fdata(dtype=np.float32) > 0).astype(np.uint8)

            for z in range(num_z):
                gt_slice = seg_3d[:, :, z] if seg_3d is not None else None
                has_gt = gt_slice is not None and int(gt_slice.sum()) >= min_fg_pixels
                gt_box = compute_oracle_box_from_mask(gt_slice, padding_px=4) if has_gt else None
                pbox = pred_boxes[z]

                if split_name in ("source_train", "source_val") and not has_gt:
                    continue

                emb_file = emb_dir / rec.vendor / f"{rec.patient_id}_z{z:03d}.pt"
                if (split_name in ("source_train", "source_val") or pbox is not None or has_gt) and not emb_file.is_file():
                    missing_cache[str(emb_file)] = (rec.image_path, z)

                gx1, gy1, gx2, gy2 = gt_box if gt_box else (0, 0, 1, 1)
                px1, py1, px2, py2 = pbox if pbox else (0, 0, 1, 1)
                rows_by_split[split_name].append(
                    {
                        "patient_id": rec.patient_id,
                        "site": rec.vendor,
                        "image_path": rec.image_path,
                        "label_path": rec.label_path,
                        "slice_idx": z,
                        "orig_h": h,
                        "orig_w": w,
                        "voxel_spacing_x": round(float(zooms[0]), 6),
                        "voxel_spacing_y": round(float(zooms[1]), 6),
                        "voxel_spacing_z": round(float(zooms[2]), 6),
                        "box_x1": gx1, "box_y1": gy1, "box_x2": gx2, "box_y2": gy2,
                        "pred_box_x1": px1, "pred_box_y1": py1, "pred_box_x2": px2, "pred_box_y2": py2,
                        "has_gt_fg": int(has_gt),
                        "has_pred_fg": int(pbox is not None),
                        "embedding_path": str(emb_file),
                    }
                )

    newly_cached = _fast_cache_missing_embeddings(medsam, missing_cache, device)

    for split_name, rows in rows_by_split.items():
        out_csv = fold_dir / f"{split_name}_slices.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=SLICE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)

    return {
        "slice_counts": {k: len(v) for k, v in rows_by_split.items()},
        "newly_cached_embeddings": newly_cached,
    }


def _calibrate_fold(
    target_site: str,
    val_csv: Path,
    src_model: SafeMedSAMModel,
    locator: CoarseProstateUNet,
    tta_cfg: TTAConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Independently calibrate B5 (legacy), B6, B7, and frozen B8_drift_cov90 on fold's source_val."""
    tta_eng = EpisodicTTAAdapter(src_model, tta_cfg)

    # 1. B5 legacy reference: first 60 sequential rows, prompt_mode="perturbed", q=0.90
    val_ds_pert = ProstateSliceDataset(val_csv, use_cached_embeddings=True, prompt_mode="perturbed", seed=tta_cfg.seed)
    assert_target_excluded(val_ds_pert.rows, target_site)
    b5_inds: List[SafetyIndicators] = []
    for idx in range(min(len(val_ds_pert), 60)):
        item = val_ds_pert[idx]
        emb = item["image_embedding"].unsqueeze(0)
        out = tta_eng.adapt_case(emb, item["box_1024"], output_size=(int(item["orig_h"]), int(item["orig_w"])), case_seed=tta_cfg.seed + idx)
        b5_inds.append(
            compute_safety_indicators(
                out["pre_probs"], out["post_probs"], out["pre_entropy"], out["post_entropy"],
                out["post_prompt_consistency_l2"], out["adapter_l2_drift"], out["is_finite"],
            )
        )
        tta_eng.reset_to_source()
    b5_th = calibrate_thresholds_from_source_val(b5_inds, quantile=0.90)

    # 2. V2 calibration: ALL source_predicted slices on source_val (patient/site-balanced)
    val_ds_pred = ProstateSliceDataset(val_csv, use_cached_embeddings=True, prompt_mode="source_predicted", seed=tta_cfg.seed)
    assert_target_excluded(val_ds_pred.rows, target_site)
    valid_rows = [(i, r) for i, r in enumerate(val_ds_pred.rows) if int(r["has_pred_fg"]) == 1]
    conf_map = _compute_locator_confidence_map(locator, [r for _, r in valid_rows], device)

    pred_recs: List[Dict[str, Any]] = []
    pred_inds: List[Any] = []
    for idx, row in valid_rows:
        item = val_ds_pred[idx]
        emb = item["image_embedding"].unsqueeze(0)
        box_list = item["box_1024"].detach().cpu().numpy().reshape(-1).tolist()
        out_hw = (int(item["orig_h"]), int(item["orig_w"]))
        pre_cons = _pre_prompt_consistency(src_model, emb, box_list, out_hw, tta_cfg, tta_cfg.seed + idx, device)
        out = tta_eng.adapt_case(emb, box_list, output_size=out_hw, case_seed=tta_cfg.seed + idx)
        losses_fin = all(np.isfinite(x["total_loss"]) for x in out["loss_history"]) if out["loss_history"] else False
        params_fin = check_adapter_params_finite(src_model)
        bar = (max(0.0, box_list[2] - box_list[0]) * max(0.0, box_list[3] - box_list[1])) / float(1024.0 * 1024.0)
        lm, lx = conf_map.get((row["patient_id"], int(row["slice_idx"])), (float("nan"), float("nan")))
        ind = compute_safety_indicators_v2(
            pre_probs=out["pre_probs"],
            post_probs=out["post_probs"],
            pre_entropy=out["pre_entropy"],
            post_entropy=out["post_entropy"],
            pre_prompt_consistency_l2=pre_cons,
            post_prompt_consistency_l2=out["post_prompt_consistency_l2"],
            adapter_l2_drift=out["adapter_l2_drift"],
            is_finite=out["is_finite"],
            losses_finite=losses_fin,
            has_invalid_adapter_params=not params_fin,
            box_area_ratio=bar,
            locator_mean_prob=lm,
            locator_max_prob=lx,
        )
        tta_eng.reset_to_source()
        pred_recs.append({"site": row["site"], "patient_id": row["patient_id"], "slice_idx": int(row["slice_idx"])})
        pred_inds.append(ind)

    b6_th, b6_meta = calibrate_v1_thresholds_balanced(pred_recs, pred_inds, target_site, "source_predicted", quantile=0.90)
    b7_th, b7_meta = calibrate_catastrophe_thresholds_balanced(pred_recs, pred_inds, target_site, "source_predicted")

    # Frozen B8 design: B8_drift_cov90 (single-feature balanced standardized adapter_l2_drift, q=0.90)
    w = compute_balanced_sample_weights(pred_recs)
    w_norm = w / np.sum(w)
    drifts = np.array([ind.adapter_l2_drift for ind in pred_inds], dtype=np.float64)
    mu = float(np.sum(drifts * w_norm))
    sd = float(np.sqrt(np.sum(((drifts - mu) ** 2) * w_norm)))
    sd = sd if sd > 1e-12 else 1.0
    z_scores = (drifts - mu) / sd
    thr_z = weighted_quantile(z_scores, w, 0.90)

    b8_cfg = RiskModelV2Config(
        feature_names=["adapter_l2_drift"],
        means=[mu],
        stds=[sd],
        weights=[1.0],
        intercept=0.0,
        risk_threshold=float(thr_z),
        model_type="single_feature",
        catastrophe=b7_th,
        calibration_version=CALIBRATION_V2_VERSION,
    )
    cov = build_calibration_coverage_metadata(pred_recs, target_site, "source_predicted", "B8_drift_cov90")

    return {
        "calibration_version": CALIBRATION_V2_VERSION,
        "held_out_target_site": target_site,
        "target_excluded_verified": True,
        "selected_b8_candidate": "B8_drift_cov90",
        "harm_threshold": HARM_THRESHOLD,
        "tta_config": asdict(tta_cfg),
        "B5_legacy_thresholds": asdict(b5_th),
        "B5_legacy_meta": {"n_slices": len(b5_inds), "prompt_mode": "perturbed", "quantile": 0.90},
        "source_predicted": {
            "coverage": cov,
            "B6_thresholds": asdict(b6_th),
            "B6_meta": b6_meta,
            "B7_thresholds": asdict(b7_th),
            "B7_meta": b7_meta,
            "B8_config": asdict(b8_cfg),
        },
    }


def _evaluate_fold_b0_b8(
    target_site: str,
    test_csv: Path,
    b0_model: SafeMedSAMModel,
    src_model: SafeMedSAMModel,
    locator: CoarseProstateUNet,
    cal: Dict[str, Any],
    device: torch.device,
    out_dir: Path,
) -> Dict[str, Any]:
    """Evaluate B0-B8 strictly label-free on held-out site (identical source_predicted boxes)."""
    tta_cfg = TTAConfig(**cal["tta_config"])
    sp = cal["source_predicted"]

    g5 = SafetyGate(SafetyThresholds(**cal["B5_legacy_thresholds"]))
    g6 = SafetyGate(SafetyThresholds(**sp["B6_thresholds"]))
    g7 = CatastropheGuardGate(CatastropheThresholds(**sp["B7_thresholds"]))
    raw_b8 = sp["B8_config"]
    b8_cfg = RiskModelV2Config(
        feature_names=list(raw_b8["feature_names"]),
        means=[float(x) for x in raw_b8["means"]],
        stds=[float(x) for x in raw_b8["stds"]],
        weights=[float(x) for x in raw_b8["weights"]],
        intercept=float(raw_b8["intercept"]),
        risk_threshold=float(raw_b8["risk_threshold"]),
        model_type=str(raw_b8["model_type"]),
        catastrophe=CatastropheThresholds(**raw_b8["catastrophe"]),
        calibration_version=str(raw_b8["calibration_version"]),
    )
    g8 = RiskAwareSafetyGateV2(b8_cfg)

    test_ds = ProstateSliceDataset(
        test_csv, use_cached_embeddings=True, prompt_mode="source_predicted",
        seed=tta_cfg.seed, include_mask=False,
    )
    eval_rows = [(i, r) for i, r in enumerate(test_ds.rows) if int(r["has_pred_fg"]) == 1]
    conf_map = _compute_locator_confidence_map(locator, [r for _, r in eval_rows], device)

    eng_b2 = EpisodicTTAAdapter(src_model, TTAConfig(**{**asdict(tta_cfg), "lambda_entropy": 1.0, "lambda_consistency": 0.0}))
    eng_b3 = EpisodicTTAAdapter(src_model, TTAConfig(**{**asdict(tta_cfg), "lambda_entropy": 0.0, "lambda_consistency": 1.0}))
    eng_comb = EpisodicTTAAdapter(src_model, TTAConfig(**{**asdict(tta_cfg), "lambda_entropy": 1.0, "lambda_consistency": 1.0}))
    orig_b1 = src_model.snapshot_adapter_state()

    methods = ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8")
    pred_vols: Dict[Tuple[str, str], Dict[int, np.ndarray]] = defaultdict(dict)
    pat_info: Dict[str, Dict[str, Any]] = {}
    reason_counts: Dict[str, Counter] = {m: Counter() for m in ("B5", "B6", "B7", "B8")}

    rollback_checks = 0
    rollback_max_diff = 0.0
    episodic_checks = 0
    episodic_max_diff = 0.0
    inf_secs_b01: List[float] = []
    adapt_secs_comb: List[float] = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    raw_preds: List[Dict[str, Any]] = []
    for idx, row in enumerate(test_ds.rows):
        pid = row["patient_id"]
        z = int(row["slice_idx"])
        h, w = int(row["orig_h"]), int(row["orig_w"])
        if pid not in pat_info:
            pat_info[pid] = {
                "label_path": row["label_path"],
                "spacing": (float(row["voxel_spacing_x"]), float(row["voxel_spacing_y"]), float(row["voxel_spacing_z"])),
                "h": h, "w": w,
            }
        if int(row["has_pred_fg"]) == 0:
            for m in methods:
                pred_vols[(m, pid)][z] = np.zeros((h, w), dtype=np.uint8)
            continue

        item = test_ds[idx]
        emb = item["image_embedding"].unsqueeze(0)
        box_list = item["box_1024"].detach().cpu().numpy().reshape(-1).tolist()
        box_t = item["box_1024"].unsqueeze(0).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            b0_logits = b0_model.forward_from_embeddings(emb.to(device), box_t, output_size=(h, w))["logits"]
            b0_mask = (torch.sigmoid(b0_logits).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
        inf_secs_b01.append(time.perf_counter() - t0)

        # B2 (entropy-only)
        r2 = eng_b2.adapt_case(emb, box_list, output_size=(h, w), case_seed=tta_cfg.seed + idx)
        eng_b2.reset_to_source()

        # B3 (consistency-only)
        r3 = eng_b3.adapt_case(emb, box_list, output_size=(h, w), case_seed=tta_cfg.seed + idx)
        eng_b3.reset_to_source()

        # Combined TTA ONCE per slice (shared across B4, B5, B6, B7, B8 — zero confounding!)
        pre_cons = _pre_prompt_consistency(src_model, emb, box_list, (h, w), tta_cfg, tta_cfg.seed + idx, device)
        ta0 = time.perf_counter()
        rc = eng_comb.adapt_case(emb, box_list, output_size=(h, w), case_seed=tta_cfg.seed + idx)
        adapt_secs_comb.append(time.perf_counter() - ta0)

        losses_fin = all(np.isfinite(x["total_loss"]) for x in rc["loss_history"]) if rc["loss_history"] else False
        params_fin = check_adapter_params_finite(src_model)
        bar = (max(0.0, box_list[2] - box_list[0]) * max(0.0, box_list[3] - box_list[1])) / float(1024.0 * 1024.0)
        lm, lx = conf_map.get((pid, z), (float("nan"), float("nan")))

        ind = compute_safety_indicators_v2(
            pre_probs=rc["pre_probs"], post_probs=rc["post_probs"],
            pre_entropy=rc["pre_entropy"], post_entropy=rc["post_entropy"],
            pre_prompt_consistency_l2=pre_cons, post_prompt_consistency_l2=rc["post_prompt_consistency_l2"],
            adapter_l2_drift=rc["adapter_l2_drift"], is_finite=rc["is_finite"],
            losses_finite=losses_fin, has_invalid_adapter_params=not params_fin,
            box_area_ratio=bar, locator_mean_prob=lm, locator_max_prob=lx,
        )

        res5 = g5.apply(eng_comb, rc)
        res6 = g6.apply(eng_comb, rc)
        res7 = g7.apply(eng_comb, rc, ind)
        res8 = g8.apply(eng_comb, rc, ind)

        for m, rr in (("B5", res5), ("B6", res6), ("B7", res7), ("B8", res8)):
            if rr["decision"].rolled_back:
                rollback_checks += 1
                snap = src_model.snapshot_adapter_state()
                for k, v0 in rc["pre_snapshot"]["adapter"].items():
                    rollback_max_diff = max(rollback_max_diff, float(torch.max(torch.abs(snap[k] - v0)).item()))
                for rs in rr["decision"].reasons:
                    reason_counts[m][rs] += 1

        eng_comb.reset_to_source()
        cur_snap = src_model.snapshot_adapter_state()
        for k, v0 in orig_b1.items():
            episodic_max_diff = max(episodic_max_diff, float(torch.max(torch.abs(cur_snap[k] - v0)).item()))
        episodic_checks += 1

        pred_vols[("B0", pid)][z] = b0_mask
        pred_vols[("B1", pid)][z] = rc["pre_mask"]
        pred_vols[("B2", pid)][z] = r2["post_mask"]
        pred_vols[("B3", pid)][z] = r3["post_mask"]
        pred_vols[("B4", pid)][z] = rc["post_mask"]
        pred_vols[("B5", pid)][z] = res5["final_mask"]
        pred_vols[("B6", pid)][z] = res6["final_mask"]
        pred_vols[("B7", pid)][z] = res7["final_mask"]
        pred_vols[("B8", pid)][z] = res8["final_mask"]

        raw_preds.append({
            "patient_id": pid, "slice_idx": z,
            "b0_mask": b0_mask, "pre_mask": rc["pre_mask"],
            "b2_mask": r2["post_mask"], "b3_mask": r3["post_mask"],
            "cand_mask": rc["post_mask"],
            "b5_mask": res5["final_mask"], "b5_acc": res5["decision"].accepted, "b5_rb": res5["decision"].rolled_back,
            "b6_mask": res6["final_mask"], "b6_acc": res6["decision"].accepted, "b6_rb": res6["decision"].rolled_back,
            "b7_mask": res7["final_mask"], "b7_acc": res7["decision"].accepted, "b7_rb": res7["decision"].rolled_back,
            "b8_mask": res8["final_mask"], "b8_acc": res8["decision"].accepted, "b8_rb": res8["decision"].rolled_back,
            "v1_risk": float(ind.relative_fg_change + (1.0 - ind.pre_post_dice)),
            "b2_risk": float(r2["post_entropy"]),
            "b3_risk": float(r3["post_entropy"]),
            "b7_risk": float(ind.adapter_l2_drift),
            "b8_risk": float(res8["risk_score"]),
            "entropy_delta": float(ind.entropy_delta),
            "adapter_l2_drift": float(ind.adapter_l2_drift),
            "relative_fg_change": float(ind.relative_fg_change),
            "pre_post_dice": float(ind.pre_post_dice),
            "post_cons_l2": float(ind.post_prompt_consistency_l2),
            "locator_mean_prob": float(ind.locator_mean_prob),
        })

    peak_vram_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0

    # Final evaluation ONLY: load target GT volumes after all inference finished
    gt_vols = {
        pid: (nib.as_closest_canonical(nib.load(info["label_path"])).get_fdata(dtype=np.float32) > 0).astype(np.uint8)
        for pid, info in pat_info.items()
    }

    slice_cache: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    per_slice_rows: List[Dict[str, Any]] = []
    for rp in raw_preds:
        gt_sl = gt_vols[rp["patient_id"]][:, :, rp["slice_idx"]]
        has_gt = int(gt_sl.sum()) > 0
        pre_d = compute_dice(rp["pre_mask"], gt_sl)["dice"]
        cand_d = compute_dice(rp["cand_mask"], gt_sl)["dice"]
        b2_d = compute_dice(rp["b2_mask"], gt_sl)["dice"]
        b3_d = compute_dice(rp["b3_mask"], gt_sl)["dice"]

        per_slice_rows.append({
            "site": target_site, "patient_id": rp["patient_id"], "slice_idx": rp["slice_idx"], "has_gt": int(has_gt),
            "pre_dice": round(pre_d, 6), "b2_dice": round(b2_d, 6), "b3_dice": round(b3_d, 6),
            "cand_dice": round(cand_d, 6), "cand_gain": round(cand_d - pre_d, 6),
            "b5_accepted": int(rp["b5_acc"]), "b6_accepted": int(rp["b6_acc"]),
            "b7_accepted": int(rp["b7_acc"]), "b8_accepted": int(rp["b8_acc"]),
            "b8_risk": round(rp["b8_risk"], 6), "v1_risk": round(rp["v1_risk"], 6),
            "entropy_delta": round(rp["entropy_delta"], 6), "adapter_l2_drift": round(rp["adapter_l2_drift"], 6),
            "relative_fg_change": round(rp["relative_fg_change"], 6), "pre_post_dice": round(rp["pre_post_dice"], 6),
            "post_cons_l2": round(rp["post_cons_l2"], 6), "locator_mean_prob": round(rp["locator_mean_prob"], 6),
        })

        for m, mkey, akey, rkey, skey, cd_ref in [
            ("B2", "b2_mask", None, None, "b2_risk", b2_d),
            ("B3", "b3_mask", None, None, "b3_risk", b3_d),
            ("B4", "cand_mask", None, None, "b8_risk", cand_d),
            ("B5", "b5_mask", "b5_acc", "b5_rb", "v1_risk", cand_d),
            ("B6", "b6_mask", "b6_acc", "b6_rb", "v1_risk", cand_d),
            ("B7", "b7_mask", "b7_acc", "b7_rb", "b7_risk", cand_d),
            ("B8", "b8_mask", "b8_acc", "b8_rb", "b8_risk", cand_d),
        ]:
            fin_d = compute_dice(rp[mkey], gt_sl)["dice"]
            slice_cache[m].append({
                "patient_id": rp["patient_id"], "slice_idx": rp["slice_idx"], "has_gt": has_gt,
                "pre_dice": pre_d, "cand_dice": cd_ref, "final_dice": fin_d,
                "cand_risk_score": rp[skey],
                "accepted": True if akey is None else rp[akey],
                "rolled_back": False if rkey is None else rp[rkey],
            })

    pids = sorted(pat_info.keys())
    vol_metrics: Dict[str, Dict[str, Dict[str, float]]] = {m: {} for m in methods}
    patient_rows: List[Dict[str, Any]] = []
    for pid in pids:
        gt = gt_vols[pid]
        sp_vox = pat_info[pid]["spacing"]
        num_z = gt.shape[2]
        for m in methods:
            slices = [pred_vols[(m, pid)].get(z, np.zeros(gt.shape[:2], dtype=np.uint8)) for z in range(num_z)]
            pred_3d = np.stack(slices, axis=-1)
            d3 = compute_dice(pred_3d, gt)["dice"]
            i3 = _compute_iou(pred_3d, gt)
            h3 = compute_hd95(pred_3d, gt, voxel_spacing=sp_vox)["hd95"]
            vol_metrics[m][pid] = {"dice": d3, "iou": i3, "hd95": h3}
            patient_rows.append({
                "site": target_site, "method": m, "patient_id": pid,
                "dice": round(d3, 6), "iou": round(i3, 6),
                "hd95": round(h3, 4) if np.isfinite(h3) else None,
            })

    summary_by_method: Dict[str, Any] = {}
    for m in methods:
        dices = [vol_metrics[m][p]["dice"] for p in pids]
        ious = [vol_metrics[m][p]["iou"] for p in pids]
        hd95s = [vol_metrics[m][p]["hd95"] for p in pids if np.isfinite(vol_metrics[m][p]["hd95"])]
        diffs_b1 = [vol_metrics[m][p]["dice"] - vol_metrics["B1"][p]["dice"] for p in pids]
        entry: Dict[str, Any] = {
            "method": m,
            "mean_3d_dice": round(float(np.mean(dices)), 4),
            "std_3d_dice": round(float(np.std(dices, ddof=1)), 4) if len(dices) > 1 else 0.0,
            "mean_3d_iou": round(float(np.mean(ious)), 4),
            "mean_3d_hd95_mm": round(float(np.mean(hd95s)), 3) if hd95s else None,
            "patient_neg_transfer_lt_0": round(float(np.mean([d < 0.0 for d in diffs_b1])), 4),
            "patient_neg_transfer_lt_thr": round(float(np.mean([d < -HARM_THRESHOLD for d in diffs_b1])), 4),
            "paired_vs_B1": patient_paired_bootstrap_ci(diffs_b1) if m != "B1" else None,
        }
        if m in slice_cache:
            entry["gate_eval"] = compute_gate_evaluation_summary(slice_cache[m], harm_threshold=HARM_THRESHOLD)
            entry["rejection_reason_counts"] = dict(reason_counts.get(m, {}))
        summary_by_method[m] = entry

    paired = {}
    for a_m, b_m in [("B8", "B4"), ("B8", "B0"), ("B8", "B1"), ("B8", "B2"), ("B8", "B5"), ("B8", "B6"), ("B8", "B7"), ("B1", "B0")]:
        paired[f"{a_m}_minus_{b_m}"] = patient_paired_bootstrap_ci(
            [vol_metrics[a_m][p]["dice"] - vol_metrics[b_m][p]["dice"] for p in pids]
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "per_patient_3d_b0_b8.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        w.writeheader()
        w.writerows(patient_rows)
    if per_slice_rows:
        with (out_dir / "per_slice_decisions.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(per_slice_rows[0].keys()))
            w.writeheader()
            w.writerows(per_slice_rows)

    return {
        "site": target_site,
        "n_test_patients": len(pids),
        "n_eval_slices": len(raw_preds),
        "n_total_test_slices": len(test_ds.rows),
        "peak_gpu_vram_mb": peak_vram_mb,
        "mean_b0_inf_sec": round(float(np.mean(inf_secs_b01)), 4) if inf_secs_b01 else 0.0,
        "mean_comb_tta_adapt_sec": round(float(np.mean(adapt_secs_comb)), 4) if adapt_secs_comb else 0.0,
        "state_integrity": {
            "rollback_checks": rollback_checks,
            "rollback_max_abs_diff": rollback_max_diff,
            "episodic_checks": episodic_checks,
            "episodic_max_abs_diff": episodic_max_diff,
        },
        "methods": summary_by_method,
        "paired_comparisons": paired,
    }


def run_single_fold(site: str, seed: int = 42, epochs: int = 12) -> None:
    import os
    paths = get_paths()
    if os.environ.get("SAFE_MEDSAM_ISOLATED_FROZEN") != "1":
        raise RuntimeError("Use scripts/v3_pipeline.py frozen for isolated, versioned B0-B8 runs.")
    for d in (paths.checkpoints_dir, paths.results_dir, paths.splits_dir, paths.embeddings_dir):
        if "runs" not in d.parts or "frozen" not in d.parts:
            raise ValueError("Legacy fold outputs must be isolated")
    fold_split_dir = paths.splits_dir / "prostate" / f"lovo_{site}"
    out_dir = paths.results_dir / "outer_folds" / f"fold_{site}"
    out_dir.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "fold_status.json"
    summary_path = out_dir / "fold_summary.json"

    if summary_path.is_file() and status_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "completed":
            print(f"[SKIP] Fold {site} already completed.")
            return

    disk_free = _check_disk_headroom()
    t_fold_start = time.perf_counter()
    print(f"\n========== OUTER FOLD: {site} (disk_free={disk_free:.2f} GB) ==========", flush=True)

    # 1. Verify split isolation strictly
    splits = {
        "source_train": _load_volume_records(fold_split_dir / "source_train_volumes.csv"),
        "source_val": _load_volume_records(fold_split_dir / "source_val_volumes.csv"),
        "target_test": _load_volume_records(fold_split_dir / "target_test_volumes.csv"),
    }
    assert_no_patient_or_vendor_leakage(splits, held_out_vendor=site)

    medsam = load_medsam_model(freeze_all=True)
    device = next(medsam.parameters()).device

    # 2. Train fold-specific source-only CoarseProstateUNet
    loc_ckpt = paths.checkpoints_dir / f"box_locator_{site}.pth"
    t_loc = time.perf_counter()
    if not loc_ckpt.is_file():
        loc_res = train_coarse_locator(
            [{"image_path": r.image_path, "label_path": r.label_path} for r in splits["source_train"]],
            [{"image_path": r.image_path, "label_path": r.label_path} for r in splits["source_val"]],
            out_ckpt=loc_ckpt, epochs=12, seed=seed, device=device,
        )
    else:
        loc_res = {"checkpoint": str(loc_ckpt), "reused": True}
    loc_sec = round(time.perf_counter() - t_loc, 2)
    locator = CoarseProstateUNet(base_ch=16).to(device)
    locator.load_state_dict(torch.load(loc_ckpt, map_location=device, weights_only=True)["model_state_dict"])
    locator.eval()
    print(f"[{site}] Box locator ready ({loc_sec}s): {loc_res}", flush=True)

    # 3. Build fold-specific slice manifests & encode any missing slices
    t_man = time.perf_counter()
    emb_dir = paths.embeddings_dir / "prostate"
    man_res = _build_fold_slice_manifests(splits, fold_split_dir, emb_dir, locator, medsam, device)
    man_sec = round(time.perf_counter() - t_man, 2)
    print(f"[{site}] Manifests/cache ready ({man_sec}s): {man_res}", flush=True)

    # 4. Train fold-specific source adapter (does NOT overwrite top-level checkpoints/!)
    adapter_dir = paths.checkpoints_dir / f"prostate_{site}"
    adapter_best = adapter_dir / "adapter_best.pth"
    train_done = adapter_dir / "training_done.json"
    t_tr = time.perf_counter()
    if not (adapter_best.is_file() and train_done.is_file()):
        train_ds = ProstateSliceDataset(
            fold_split_dir / "source_train_slices.csv",
            use_cached_embeddings=True, prompt_mode="perturbed", perturb_frac=0.08, seed=seed,
        )
        val_ds = ProstateSliceDataset(
            fold_split_dir / "source_val_slices.csv",
            use_cached_embeddings=True, prompt_mode="perturbed", perturb_frac=0.05, seed=seed + 1000,
        )
        train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)
        train_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
        tcfg = TrainConfig(
            epochs=epochs, lr=1e-4, grad_accum_steps=4, patience=5, seed=seed, use_cached_embeddings=True
        )
        trainer = SourceAdapterTrainer(train_model, tcfg, output_dir=adapter_dir)
        resume_p = str(adapter_dir / "adapter_last.pth") if (adapter_dir / "adapter_last.pth").is_file() else None
        tr_res = trainer.fit(train_loader, val_loader, resume_from=resume_p)
        tr_meta = {k: v for k, v in tr_res.items() if k != "history"}
        save_calibration_json(tr_meta, train_done)
        del train_model, trainer, train_loader, val_loader, train_ds, val_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        tr_meta = json.loads(train_done.read_text(encoding="utf-8"))
    train_sec = round(time.perf_counter() - t_tr, 2)
    print(f"[{site}] Adapter ready ({train_sec}s): best_val_dice={tr_meta.get('best_val_dice')}", flush=True)

    # 5. Fold-independent calibration on S's own source_val
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    src_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    load_adapter_weights(src_model, adapter_best)
    tta_cfg = TTAConfig(num_steps=3, lr=5e-4, seed=seed)

    cal_path = paths.results_dir / "outer_folds" / f"calibration_v2_{site}.json"
    t_cal = time.perf_counter()
    if not cal_path.is_file():
        cal = _calibrate_fold(site, fold_split_dir / "source_val_slices.csv", src_model, locator, tta_cfg, device)
        save_calibration_json(cal, cal_path)
    else:
        cal = json.loads(cal_path.read_text(encoding="utf-8"))
    cal_sec = round(time.perf_counter() - t_cal, 2)
    print(f"[{site}] Calibration ready ({cal_sec}s): {cal_path.name}", flush=True)

    # 6. Label-free evaluation B0-B8 on held-out target site S
    t_ev = time.perf_counter()
    eval_res = _evaluate_fold_b0_b8(
        site, fold_split_dir / "target_test_slices.csv", b0_model, src_model, locator, cal, device, out_dir
    )
    eval_sec = round(time.perf_counter() - t_ev, 2)
    total_sec = round(time.perf_counter() - t_fold_start, 2)

    full_summary = {
        "site": site,
        "completed_at_utc": _utc_now(),
        "protocol": "FROZEN_OUTER_FOLD_PROTOCOL.md",
        "is_exploratory": False,
        "source_data_during_hk_dev_disclosure": True,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "locator_info": loc_res,
        "manifest_info": man_res,
        "training_info": tr_meta,
        "calibration_config": str(cal_path),
        "runtime_sec": {
            "locator": loc_sec, "manifest_cache": man_sec, "adapter_training": train_sec,
            "calibration": cal_sec, "evaluation": eval_sec, "total": total_sec,
        },
        "disk_free_gb_at_start": disk_free,
        "evaluation": eval_res,
    }
    save_calibration_json(full_summary, summary_path)
    save_calibration_json({"site": site, "status": "completed", "completed_at_utc": _utc_now(), "total_sec": total_sec}, status_path)

    print(f"=== FOLD {site} COMPLETE in {total_sec/60:.2f} min ===", flush=True)
    for m in ("B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"):
        md = eval_res["methods"][m]
        ge = md.get("gate_eval") or {}
        print(
            f"  {m}: Dice={md['mean_3d_dice']:.4f} | IoU={md['mean_3d_iou']:.4f} | HD95={md['mean_3d_hd95_mm']} | "
            f"RB_micro={ge.get('rollback_rate_micro', 0.0):.3f} | "
            f"PatNT<0={md['patient_neg_transfer_lt_0']:.3f}",
            flush=True,
        )

    del medsam, b0_model, src_model, locator
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run remaining 5 outer LOVO folds sequentially.")
    parser.add_argument(
        "--sites",
        nargs="+",
        default=["BIDMC", "BMC", "I2CVB", "RUNMC", "UCL"],
        help="Outer held-out sites to execute (HK is excluded by default to preserve prototype).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    for s in args.sites:
        if s == "HK":
            raise ValueError("HK is the preserved exploratory prototype; do not rerun here.")
        run_single_fold(s, seed=args.seed, epochs=args.epochs)


if __name__ == "__main__":
    main()
