#!/usr/bin/env python3
"""External blind test on a single genuinely unseen public prostate T2w MRI case.

STRICT PROTOCOL:
- Phase 1 (Label-Free Inference): NEVER opens, reads, or inspects the ground-truth mask.
  Runs automatic localization + all 5 existing models using sealed HK fold-0 checkpoints:
    1. B0: MedSAM zero-shot (ViT-B, frozen)
    2. B1: Trained ResidualBottleneckAdapter (70,208 params) without TTA
    3. B4: Trained adapter with episodic label-free TTA (TENT + prompt consistency)
    4. B8: SAFE-MedSAM with source-calibrated RiskAwareSafetyGateV2 + exact rollback
    5. nnU-Net v2 2D baseline (nnUNetTrainer_100epochs, nnUNetPlans_6GB, fold_0)
- Phase 2 (Post-Inference Evaluation & Visualization): Opens ground-truth mask ONLY after
  all 5 predicted NIfTI volumes are saved and timed. Computes 3D Dice, IoU, HD95 (mm),
  precision, recall, adaptation gain, locator metrics, and multi-panel comparison PNGs.

Zero training, zero threshold tuning, zero modifications to existing checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import load_adapter_weights
from src.models.adapters import SafeMedSAMModel
from src.models.box_locator import CoarseProstateUNet, predict_volume_boxes
from src.models.medsam_loader import (
    load_medsam_model,
    preprocess_image_for_medsam,
    scale_box_to_1024,
)
from src.preprocessing.nifti_utils import normalize_mri_slice
from src.safety.gate_v2 import (
    CatastropheThresholds,
    RiskAwareSafetyGateV2,
    RiskModelV2Config,
    check_adapter_params_finite,
    compute_safety_indicators_v2,
    load_calibration_json,
)
from src.v3.data import metrics as compute_3d_metrics
from src.v3.data import save_mask


DEFAULT_OUT_DIR = PROJECT_ROOT / "runs" / "external_blind_test"
DESKTOP_ROOT = Path("/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM")
LOCATOR_CKPT = DESKTOP_ROOT / "checkpoints" / "box_locator_HK.pth"
ADAPTER_CKPT = DESKTOP_ROOT / "checkpoints" / "prostate_HK" / "adapter_best.pth"
CAL_V2_JSON = PROJECT_ROOT / "configs" / "calibration_v2_HK.json"
NNUNET_PREDICT = Path("/home/sharath_sachin_s/projects/nnunet_env/bin/nnUNetv2_predict")
NNUNET_BASE = Path("/home/sharath_sachin_s/projects/nnunet_data")


def _build_b8_gate(cal_path: Path) -> Tuple[RiskAwareSafetyGateV2, Dict[str, Any]]:
    cal = load_calibration_json(cal_path)
    sp = cal["source_predicted"]
    raw_b8 = sp["B8_config"]
    cfg = RiskModelV2Config(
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
    return RiskAwareSafetyGateV2(cfg), cal


def _run_nnunet_fold0(
    can_img_path: Path,
    out_mask_path: Path,
    work_dir: Path,
    case_id: str,
    device: str,
) -> float:
    in_dir = work_dir / "nnunet_in"
    out_dir = work_dir / "nnunet_out"
    if in_dir.exists():
        shutil.rmtree(in_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(can_img_path, in_dir / f"{case_id}_0000.nii.gz")

    env = os.environ.copy()
    env["nnUNet_raw"] = str(NNUNET_BASE / "nnUNet_raw")
    env["nnUNet_preprocessed"] = str(NNUNET_BASE / "nnUNet_preprocessed")
    env["nnUNet_results"] = str(NNUNET_BASE / "nnUNet_results")

    cmd = [
        str(NNUNET_PREDICT),
        "-d", "501",
        "-c", "2d",
        "-f", "0",
        "-tr", "nnUNetTrainer_100epochs",
        "-p", "nnUNetPlans_6GB",
        "-i", str(in_dir),
        "-o", str(out_dir),
        "-device", device,
        "--disable_tta",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"nnUNetv2_predict failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    pred_file = out_dir / f"{case_id}.nii.gz"
    if not pred_file.is_file():
        raise FileNotFoundError(f"Expected nnU-Net output missing: {pred_file}")
    shutil.copy2(pred_file, out_mask_path)
    return elapsed


def _phase1_label_free_inference(
    img_path: Path,
    out_dir: Path,
    case_id: str,
    device_str: str,
) -> Dict[str, Any]:
    """Strictly label-free inference. Does NOT accept or touch any ground-truth path."""
    pred_dir = out_dir / "predictions"
    tmp_dir = out_dir / "nnunet_tmp"
    pred_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device_str)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)

    orig_img = nib.load(str(img_path))
    can_img = nib.as_closest_canonical(orig_img)
    vol = can_img.get_fdata(dtype=np.float32)
    if vol.ndim != 3 or not np.isfinite(vol).all():
        raise ValueError(f"Invalid 3D MRI volume: shape={vol.shape}")
    h, w, num_z = vol.shape
    spacing = tuple(float(x) for x in can_img.header.get_zooms()[:3])

    # Save canonical input once for nnU-Net (still zero labels)
    can_tmp_path = tmp_dir / f"{case_id}_canonical.nii.gz"
    nib.save(can_img, str(can_tmp_path))

    # --- 1. Automatic prostate localization (label-free) ---
    print(f"[Phase 1] Running automatic CoarseProstateUNet locator on {vol.shape} ({device})...")
    locator = CoarseProstateUNet(base_ch=16).to(device)
    loc_ckpt = torch.load(str(LOCATOR_CKPT), map_location=device, weights_only=True)
    locator.load_state_dict(loc_ckpt["model_state_dict"])
    t0 = time.perf_counter()
    boxes = predict_volume_boxes(
        locator, vol, prob_thresh=0.35, min_area_128=20, pad_px=12, device=device
    )
    t_loc = time.perf_counter() - t0
    del locator
    if device.type == "cuda":
        torch.cuda.empty_cache()

    detected_slices = [z for z, b in enumerate(boxes) if b is not None]
    print(f"  Locator finished in {t_loc:.3f}s | detected {len(detected_slices)}/{num_z} slices: {detected_slices}")

    # --- 2. Load frozen MedSAM + sealed HK adapter (70,208 params) + V2 B8 gate ---
    print("[Phase 1] Loading frozen MedSAM ViT-B, sealed HK adapter, and B8 V2 gate...")
    medsam = load_medsam_model(freeze_all=True, device=device)
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    work_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
    load_adapter_weights(work_model, ADAPTER_CKPT)
    n_trainable = sum(p.numel() for p in work_model.parameters() if p.requires_grad)

    b8_gate, cal_json = _build_b8_gate(CAL_V2_JSON)
    tta_cfg_raw = cal_json["tta_config"]
    tta_cfg = TTAConfig(
        num_steps=int(tta_cfg_raw["num_steps"]),
        lr=float(tta_cfg_raw["lr"]),
        weight_decay=float(tta_cfg_raw.get("weight_decay", 0.0)),
        lambda_entropy=float(tta_cfg_raw["lambda_entropy"]),
        lambda_consistency=float(tta_cfg_raw["lambda_consistency"]),
        num_box_perturbations=int(tta_cfg_raw.get("num_box_perturbations", 2)),
        max_shift_frac=float(tta_cfg_raw.get("max_shift_frac", 0.05)),
        max_scale_frac=float(tta_cfg_raw.get("max_scale_frac", 0.05)),
        max_grad_norm=float(tta_cfg_raw.get("max_grad_norm", 1.0)),
        episodic=bool(tta_cfg_raw.get("episodic", True)),
        seed=int(tta_cfg_raw.get("seed", 42)),
    )
    tta = EpisodicTTAAdapter(work_model, tta_cfg)

    masks = {
        "B0_medsam_zeroshot": np.zeros((h, w, num_z), dtype=np.uint8),
        "B1_adapter_no_tta": np.zeros((h, w, num_z), dtype=np.uint8),
        "B4_adapter_tta": np.zeros((h, w, num_z), dtype=np.uint8),
        "B8_safe_medsam": np.zeros((h, w, num_z), dtype=np.uint8),
    }
    timings = {
        "locator_sec": t_loc,
        "embed_sec": 0.0,
        "B0_decode_sec": 0.0,
        "B1_decode_sec": 0.0,
        "B4_tta_sec": 0.0,
        "B8_gate_sec": 0.0,
    }
    safety_decisions: List[Dict[str, Any]] = []

    for z in detected_slices:
        box = boxes[z]
        assert box is not None
        sl_u8 = normalize_mri_slice(vol[:, :, z], as_uint8=True)
        img_1024, (orig_h, orig_w) = preprocess_image_for_medsam(sl_u8, cast_uint8=True)
        box_1024 = scale_box_to_1024(list(box), orig_h, orig_w)
        box_t = torch.from_numpy(box_1024).to(device)

        # Shared image encoding (strictly label-free)
        t0 = time.perf_counter()
        with torch.no_grad():
            emb = work_model.encode_image(img_1024.to(device))
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["embed_sec"] += time.perf_counter() - t0

        # B0: MedSAM zero-shot
        t0 = time.perf_counter()
        with torch.no_grad():
            b0_logits = b0_model.forward_from_embeddings(
                emb, box_t, output_size=(orig_h, orig_w)
            )["logits"]
            masks["B0_medsam_zeroshot"][:, :, z] = (
                torch.sigmoid(b0_logits).squeeze().cpu().numpy() > 0.5
            ).astype(np.uint8)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["B0_decode_sec"] += time.perf_counter() - t0

        # B1: Trained adapter without TTA
        t0 = time.perf_counter()
        with torch.no_grad():
            b1_logits = work_model.forward_from_embeddings(
                emb, box_t, output_size=(orig_h, orig_w)
            )["logits"]
            masks["B1_adapter_no_tta"][:, :, z] = (
                torch.sigmoid(b1_logits).squeeze().cpu().numpy() > 0.5
            ).astype(np.uint8)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["B1_decode_sec"] += time.perf_counter() - t0

        # B4: Episodic label-free TTA (TENT + prompt consistency)
        t0 = time.perf_counter()
        tta_res = tta.adapt_case(
            emb,
            box_1024.squeeze(0).tolist(),
            output_size=(orig_h, orig_w),
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["B4_tta_sec"] += time.perf_counter() - t0
        masks["B4_adapter_tta"][:, :, z] = np.asarray(tta_res["post_mask"], dtype=np.uint8)

        # B8: SAFE-MedSAM source-calibrated V2 risk gate + exact rollback
        t0 = time.perf_counter()
        losses_fin = (
            all(np.isfinite(x["total_loss"]) for x in tta_res["loss_history"])
            if tta_res["loss_history"]
            else False
        )
        params_fin = check_adapter_params_finite(work_model)
        ind_v2 = compute_safety_indicators_v2(
            pre_probs=tta_res["pre_probs"],
            post_probs=tta_res["post_probs"],
            pre_entropy=tta_res["pre_entropy"],
            post_entropy=tta_res["post_entropy"],
            pre_prompt_consistency_l2=float("nan"),
            post_prompt_consistency_l2=tta_res["post_prompt_consistency_l2"],
            adapter_l2_drift=tta_res["adapter_l2_drift"],
            is_finite=tta_res["is_finite"],
            losses_finite=losses_fin,
            has_invalid_adapter_params=not params_fin,
        )
        gated = b8_gate.apply(tta, tta_res, ind_v2)
        dec = gated["decision"]
        masks["B8_safe_medsam"][:, :, z] = np.asarray(gated["final_mask"], dtype=np.uint8)
        timings["B8_gate_sec"] += time.perf_counter() - t0

        status = (
            "rolled_back"
            if dec.rolled_back
            else ("accepted" if dec.accepted else "rejected")
        )
        safety_decisions.append(
            {
                "slice": int(z),
                "box_xyxy": [int(v) for v in box],
                "status": status,
                "accepted": bool(dec.accepted),
                "rolled_back": bool(dec.rolled_back),
                "reasons": list(dec.reasons),
                "risk_score": float(gated["risk_score"]) if np.isfinite(gated["risk_score"]) else None,
                "adapter_l2_drift": float(tta_res["adapter_l2_drift"]),
                "pre_entropy": float(tta_res["pre_entropy"]),
                "post_entropy": float(tta_res["post_entropy"]),
                "post_prompt_consistency_l2": float(tta_res["post_prompt_consistency_l2"]),
                "pre_fg_px": int((masks["B1_adapter_no_tta"][:, :, z] > 0).sum()),
                "post_fg_px": int((masks["B4_adapter_tta"][:, :, z] > 0).sum()),
                "b8_fg_px": int((masks["B8_safe_medsam"][:, :, z] > 0).sum()),
            }
        )
        # Always reset adapter parameters to exact source weights (episodic isolation)
        tta.reset_to_source()

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024**2))
        if device.type == "cuda"
        else 0.0
    )

    # Release MedSAM GPU memory before calling nnU-Net subprocess
    del tta, b0_model, work_model, medsam
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Save MedSAM-family predicted masks in original NIfTI geometry/orientation
    for name, arr in masks.items():
        save_mask(pred_dir / f"{name}.nii.gz", arr, orig_img, can_img)

    # --- 3. Official nnU-Net v2 2D baseline (fold_0, matching HK) ---
    print(f"[Phase 1] Running official nnU-Net v2 2D fold_0 ({device_str})...")
    nnunet_pred_can = tmp_dir / "nnunet_pred_can.nii.gz"
    nn_dev = "cuda" if device.type == "cuda" else "cpu"
    timings["nnunet_2d_fold0_sec"] = _run_nnunet_fold0(
        can_tmp_path, nnunet_pred_can, tmp_dir, case_id, device=nn_dev
    )
    nn_can_data = (nib.load(str(nnunet_pred_can)).get_fdata(dtype=np.float32) > 0).astype(np.uint8)
    if nn_can_data.shape != can_img.shape:
        raise ValueError(f"nnU-Net shape mismatch: {nn_can_data.shape} vs {can_img.shape}")
    save_mask(pred_dir / "nnUNet_2d_fold0.nii.gz", nn_can_data, orig_img, can_img)
    print(f"  nnU-Net 2D fold_0 finished in {timings['nnunet_2d_fold0_sec']:.3f}s")

    # Save boxes & inference metadata
    infer_meta = {
        "case_id": case_id,
        "device": device_str,
        "checkpoints": {
            "locator": str(LOCATOR_CKPT),
            "adapter": str(ADAPTER_CKPT),
            "calibration_v2": str(CAL_V2_JSON),
            "nnunet_model": "Dataset501_ProstateLOSO/nnUNetTrainer_100epochs__nnUNetPlans_6GB__2d/fold_0",
        },
        "adapter_trainable_params": int(n_trainable),
        "tta_config": tta_cfg_raw,
        "b8_risk_threshold": float(cal_json["source_predicted"]["B8_config"]["risk_threshold"]),
        "b8_selected_candidate": str(cal_json.get("selected_b8_candidate", "")),
        "canonical_shape": [int(h), int(w), int(num_z)],
        "canonical_zooms_mm": [float(s) for s in spacing],
        "orig_axcodes": list(nib.aff2axcodes(orig_img.affine)),
        "detected_slice_count": len(detected_slices),
        "detected_slices": detected_slices,
        "boxes_xyxy": [list(b) if b is not None else None for b in boxes],
        "timings_sec": {
            **{k: round(float(v), 4) for k, v in timings.items()},
            "B0_total_end_to_end_sec": round(timings["locator_sec"] + timings["embed_sec"] + timings["B0_decode_sec"], 4),
            "B1_total_end_to_end_sec": round(timings["locator_sec"] + timings["embed_sec"] + timings["B1_decode_sec"], 4),
            "B4_total_end_to_end_sec": round(timings["locator_sec"] + timings["embed_sec"] + timings["B4_tta_sec"], 4),
            "B8_total_end_to_end_sec": round(timings["locator_sec"] + timings["embed_sec"] + timings["B4_tta_sec"] + timings["B8_gate_sec"], 4),
            "nnUNet_2d_fold0_total_sec": round(timings["nnunet_2d_fold0_sec"], 4),
        },
        "peak_medsam_vram_mb": round(peak_vram_mb, 2),
        "safety_summary": {
            "total_adapted_slices": len(safety_decisions),
            "accepted": sum(1 for d in safety_decisions if d["accepted"]),
            "rolled_back": sum(1 for d in safety_decisions if d["rolled_back"]),
            "rejected": sum(1 for d in safety_decisions if d["status"] == "rejected"),
        },
        "safety_decisions": safety_decisions,
    }
    (out_dir / "inference_metadata.json").write_text(json.dumps(infer_meta, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return infer_meta


def _box_iou_xyxy(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
    area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _phase2_evaluate_and_visualize(
    img_path: Path,
    mask_path: Path,
    out_dir: Path,
    infer_meta: Dict[str, Any],
) -> Dict[str, Any]:
    """Post-inference evaluation using GT ONLY AFTER all predictions are finalized."""
    print("[Phase 2] Loading ground-truth mask for post-inference evaluation...")
    orig_img = nib.load(str(img_path))
    can_img = nib.as_closest_canonical(orig_img)
    vol = can_img.get_fdata(dtype=np.float32)
    gt_can = nib.as_closest_canonical(nib.load(str(mask_path)))
    if gt_can.shape != can_img.shape or not np.allclose(gt_can.affine, can_img.affine, rtol=0, atol=1e-2):
        raise ValueError(f"GT geometry mismatch: {gt_can.shape} vs {can_img.shape}")
    gt_raw = gt_can.get_fdata(dtype=np.float32)
    unique_labels = sorted(int(round(v)) for v in np.unique(gt_raw))
    # Whole prostate gland = union of all positive anatomical zones (PZ + TZ in Prostate158)
    gt_bool = gt_raw > 0
    spacing = tuple(float(x) for x in can_img.header.get_zooms()[:3])
    h, w, num_z = gt_bool.shape

    # Evaluate automatic locator against GT (retrospective only)
    boxes = infer_meta["boxes_xyxy"]
    gt_fg_slices = [z for z in range(num_z) if gt_bool[:, :, z].any()]
    tp_sl = fp_sl = fn_sl = 0
    box_ious: List[float] = []
    fg_coverages: List[float] = []
    total_gt_vox = int(gt_bool.sum())
    covered_gt_vox = 0
    for z in range(num_z):
        has_gt = bool(gt_bool[:, :, z].any())
        pred_b = tuple(boxes[z]) if boxes[z] is not None else None
        if has_gt and pred_b is not None:
            tp_sl += 1
            ys, xs = np.where(gt_bool[:, :, z])
            gt_b = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            box_ious.append(_box_iou_xyxy(pred_b, gt_b))
            x1, y1, x2, y2 = pred_b
            in_box = np.zeros_like(gt_bool[:, :, z], dtype=bool)
            in_box[y1 : y2 + 1, x1 : x2 + 1] = True
            c = int((gt_bool[:, :, z] & in_box).sum())
            covered_gt_vox += c
            fg_coverages.append(c / max(1, int(gt_bool[:, :, z].sum())))
        elif has_gt and pred_b is None:
            fn_sl += 1
        elif (not has_gt) and pred_b is not None:
            fp_sl += 1

    loc_metrics = {
        "gt_prostate_slices": len(gt_fg_slices),
        "pred_detected_slices": int(infer_meta["detected_slice_count"]),
        "tp_slices": tp_sl,
        "fp_slices": fp_sl,
        "fn_slices": fn_sl,
        "slice_recall": round(tp_sl / max(1, tp_sl + fn_sl), 4),
        "slice_precision": round(tp_sl / max(1, tp_sl + fp_sl), 4),
        "mean_box_iou_on_tp": round(float(np.mean(box_ious)) if box_ious else 0.0, 4),
        "mean_slice_fg_coverage_on_tp": round(float(np.mean(fg_coverages)) if fg_coverages else 0.0, 4),
        "volume_fg_coverage_in_boxes": round(covered_gt_vox / max(1, total_gt_vox), 4),
    }

    # Evaluate all 5 models
    pred_dir = out_dir / "predictions"
    model_names = [
        "B0_medsam_zeroshot",
        "B1_adapter_no_tta",
        "B4_adapter_tta",
        "B8_safe_medsam",
        "nnUNet_2d_fold0",
    ]
    pred_vols: Dict[str, np.ndarray] = {}
    results: Dict[str, Any] = {}
    for m in model_names:
        p_can = nib.as_closest_canonical(nib.load(str(pred_dir / f"{m}.nii.gz")))
        p_bool = p_can.get_fdata(dtype=np.float32) > 0
        pred_vols[m] = p_bool
        met = compute_3d_metrics(p_bool, gt_bool, spacing)
        results[m] = {
            "dice": round(float(met["dice"]), 4),
            "iou": round(float(met["iou"]), 4),
            "hd95_mm": round(float(met["hd95"]), 3) if met["hd95"] is not None else None,
            "precision": round(float(met["precision"]), 4),
            "recall": round(float(met["recall"]), 4),
            "tp_vox": int(met["tp"]),
            "fp_vox": int(met["fp"]),
            "fn_vox": int(met["fn"]),
            "pred_vox": int(p_bool.sum()),
            "gt_vox": total_gt_vox,
        }

    # Per-slice safety decision retrospective outcome (harmful vs beneficial TTA)
    slice_eval = []
    for dec in infer_meta["safety_decisions"]:
        z = dec["slice"]
        b1_s = compute_3d_metrics(pred_vols["B1_adapter_no_tta"][:, :, z], gt_bool[:, :, z], spacing[:2])
        b4_s = compute_3d_metrics(pred_vols["B4_adapter_tta"][:, :, z], gt_bool[:, :, z], spacing[:2])
        b8_s = compute_3d_metrics(pred_vols["B8_safe_medsam"][:, :, z], gt_bool[:, :, z], spacing[:2])
        slice_eval.append(
            {
                "slice": z,
                "status": dec["status"],
                "risk_score": dec["risk_score"],
                "b1_dice": round(float(b1_s["dice"]), 4),
                "b4_dice": round(float(b4_s["dice"]), 4),
                "b8_dice": round(float(b8_s["dice"]), 4),
                "tta_delta_dice": round(float(b4_s["dice"] - b1_s["dice"]), 4),
                "safe_delta_dice": round(float(b8_s["dice"] - b1_s["dice"]), 4),
            }
        )

    gains = {
        "B1_minus_B0_dice": round(results["B1_adapter_no_tta"]["dice"] - results["B0_medsam_zeroshot"]["dice"], 4),
        "B4_minus_B1_dice": round(results["B4_adapter_tta"]["dice"] - results["B1_adapter_no_tta"]["dice"], 4),
        "B8_minus_B1_dice": round(results["B8_safe_medsam"]["dice"] - results["B1_adapter_no_tta"]["dice"], 4),
        "B8_minus_B4_dice": round(results["B8_safe_medsam"]["dice"] - results["B4_adapter_tta"]["dice"], 4),
        "B8_minus_nnUNet_dice": round(results["B8_safe_medsam"]["dice"] - results["nnUNet_2d_fold0"]["dice"], 4),
    }

    full_metrics = {
        "case_id": infer_meta["case_id"],
        "gt_unique_labels": unique_labels,
        "gt_whole_gland_definition": "gt_raw > 0 (union of prostate anatomical zone labels)",
        "gt_voxels": total_gt_vox,
        "gt_volume_ml": round(total_gt_vox * float(np.prod(spacing)) / 1000.0, 2),
        "canonical_shape": [int(h), int(w), int(num_z)],
        "canonical_zooms_mm": [round(s, 4) for s in spacing],
        "locator_metrics": loc_metrics,
        "model_metrics": results,
        "adaptation_gains": gains,
        "timings_sec": infer_meta["timings_sec"],
        "peak_medsam_vram_mb": infer_meta["peak_medsam_vram_mb"],
        "safety_summary": infer_meta["safety_summary"],
        "per_slice_tta_eval": slice_eval,
    }
    (out_dir / "metrics.json").write_text(json.dumps(full_metrics, indent=2))

    # --- Visual comparison figure (Apex / Mid-Gland / Base + Best/Worst delta if different) ---
    if gt_fg_slices:
        n = len(gt_fg_slices)
        chosen = sorted({
            gt_fg_slices[max(0, int(round(0.15 * (n - 1))))],
            gt_fg_slices[n // 2],
            gt_fg_slices[min(n - 1, int(round(0.85 * (n - 1))))],
        })
    else:
        chosen = [num_z // 2]

    # Build figure: rows = representative slices, cols = MRI+Box, GT, B0, B1, B4, B8, nnU-Net
    col_defs = [
        ("MRI + Auto Box", None, None),
        ("Ground Truth", gt_bool, (0.0, 1.0, 0.25)),
        ("B0 Zero-Shot", pred_vols["B0_medsam_zeroshot"], (1.0, 0.65, 0.0)),
        ("B1 Adapter", pred_vols["B1_adapter_no_tta"], (0.0, 0.8, 1.0)),
        ("B4 Adapter+TTA", pred_vols["B4_adapter_tta"], (0.85, 0.2, 1.0)),
        ("B8 SAFE-MedSAM", pred_vols["B8_safe_medsam"], (1.0, 0.2, 0.35)),
        ("nnU-Net 2D (f0)", pred_vols["nnUNet_2d_fold0"], (1.0, 0.95, 0.1)),
    ]

    fig, axes = plt.subplots(
        len(chosen), len(col_defs),
        figsize=(2.8 * len(col_defs), 3.0 * len(chosen)),
        squeeze=False,
        facecolor="#111318",
    )
    slice_lookup = {s["slice"]: s for s in slice_eval}

    # Crop display window around GT/detected union for readability
    union_any = gt_bool.copy()
    for m in pred_vols.values():
        union_any |= m
    if union_any.any():
        ys_u, xs_u, _ = np.where(union_any)
        pad = 36
        y0, y1 = max(0, int(ys_u.min()) - pad), min(h, int(ys_u.max()) + pad)
        x0, x1 = max(0, int(xs_u.min()) - pad), min(w, int(xs_u.max()) + pad)
    else:
        y0, y1, x0, x1 = 0, h, 0, w

    for r_idx, z in enumerate(chosen):
        sl = normalize_mri_slice(vol[:, :, z], as_uint8=False)
        box = boxes[z]
        role = "Apex" if r_idx == 0 else ("Mid" if r_idx == 1 else "Base")
        if len(chosen) == 1:
            role = "Mid"
        for c_idx, (title, mask_vol, color) in enumerate(col_defs):
            ax = axes[r_idx, c_idx]
            ax.imshow(sl[y0:y1, x0:x1], cmap="gray", vmin=0.0, vmax=1.0)
            if c_idx == 0:
                if box is not None:
                    bx1, by1, bx2, by2 = box
                    rect = patches.Rectangle(
                        (bx1 - x0, by1 - y0),
                        bx2 - bx1,
                        by2 - by1,
                        linewidth=1.8,
                        edgecolor="#00e5ff",
                        facecolor="none",
                    )
                    ax.add_patch(rect)
                tag = f"{role} z={z}"
                if box is None:
                    tag += "\n(no box)"
                ax.set_ylabel(tag, color="white", fontsize=9, fontweight="bold")
            else:
                assert mask_vol is not None and color is not None
                sl_m = mask_vol[y0:y1, x0:x1, z]
                sl_g = gt_bool[y0:y1, x0:x1, z]
                if c_idx >= 2 and sl_g.any():
                    ax.contour(sl_g.astype(float), levels=[0.5], colors=["#00ff55"], linewidths=0.9, linestyles="--")
                if sl_m.any():
                    rgba = np.zeros((*sl_m.shape, 4), dtype=np.float32)
                    rgba[sl_m, :3] = color
                    rgba[sl_m, 3] = 0.35
                    ax.imshow(rgba)
                    ax.contour(sl_m.astype(float), levels=[0.5], colors=[color], linewidths=1.3)
                if c_idx >= 2:
                    d_s = compute_3d_metrics(mask_vol[:, :, z], gt_bool[:, :, z], spacing[:2])["dice"]
                    sub = f"Dice={d_s:.3f}"
                    if c_idx == 5 and z in slice_lookup:
                        sub += f" ({slice_lookup[z]['status']})"
                    ax.set_xlabel(sub, color="#d8dee9", fontsize=8)
            if r_idx == 0:
                ax.set_title(title, color="white", fontsize=9.5, fontweight="bold", pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp_border in ax.spines.values():
                sp_border.set_edgecolor("#2e3440")

    fig.suptitle(
        f"External Blind Test — {infer_meta['case_id']} (Charite Berlin, Prostate158) | Dashed green = GT contour",
        color="white",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = out_dir / "visual_comparison.png"
    fig.savefig(str(fig_path), dpi=160, facecolor="#111318")
    plt.close(fig)
    print(f"[Phase 2] Saved visual comparison: {fig_path}")
    return full_metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", type=Path, required=True)
    ap.add_argument("--mask", type=Path, required=True)
    ap.add_argument("--case-id", type=str, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--device", type=str, default="cuda:0")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # Phase 1: strictly label-free (args.mask is NOT passed to this function)
    infer_meta = _phase1_label_free_inference(
        img_path=args.image,
        out_dir=args.out_dir,
        case_id=args.case_id,
        device_str=args.device,
    )
    # Phase 2: retrospective evaluation + visual comparison
    full_metrics = _phase2_evaluate_and_visualize(
        img_path=args.image,
        mask_path=args.mask,
        out_dir=args.out_dir,
        infer_meta=infer_meta,
    )
    print("\n=== FINAL BLIND TEST METRICS ===")
    print(json.dumps(full_metrics, indent=2))


if __name__ == "__main__":
    main()
