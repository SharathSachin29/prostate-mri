#!/usr/bin/env python
"""Mandatory-only MedSAM Mask-Decoder Fine-Tuning Baseline across all 6 LOSO sites.

Disclosed scope:
  - ViT-B image encoder (~89.67M params): FROZEN (reuses verified cached embeddings).
  - Prompt encoder (~6.2K params): FROZEN.
  - Mask decoder (~4.06M params): FINE-TUNED end-to-end (no adapter).

Uses exact patient-level LOSO splits (data/splits/prostate/lovo_{SITE}/) and the
existing sealed Desktop CoarseProstateUNet locators (read-only) for matched
apples-to-apples comparisons against Desktop B0-B8 baselines.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
import torch
from torch.nn import functional as F

from configs.paths import get_paths
from src.models.box_locator import CoarseProstateUNet, predict_volume_boxes
from src.models.medsam_loader import load_medsam_model
from src.preprocessing.nifti_utils import compute_oracle_box_from_mask, perturb_bounding_box
from src.v3.data import dice, image_volume, label_volume, metrics
from src.v3.integrity import SITES, read_json, sha256, write_json
from src.v3.run import read_splits
from src.v3.tta import as_box
from src.v4.run import make_union_cache
from src.v4.train import loss_fn


def _load_desktop_locator(site: str, dev: torch.device) -> CoarseProstateUNet:
    desk = Path("/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM")
    ckpt_p = desk / "checkpoints" / f"box_locator_{site}.pth"
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Missing Desktop locator checkpoint: {ckpt_p}")
    obj = torch.load(ckpt_p, map_location=dev, weights_only=False)
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    loc = CoarseProstateUNet(base_ch=16).to(dev)
    loc.load_state_dict(state)
    loc.eval()
    return loc


def _decode(medsam, emb, box_t, hw):
    with torch.no_grad():
        sp, dn = medsam.prompt_encoder(points=None, boxes=box_t[:, None, :].float(), masks=None)
        pe = medsam.prompt_encoder.get_dense_pe()
    lr_logits, _ = medsam.mask_decoder(
        image_embeddings=emb, image_pe=pe,
        sparse_prompt_embeddings=sp, dense_prompt_embeddings=dn,
        multimask_output=False,
    )
    return F.interpolate(lr_logits, size=hw, mode="bilinear", align_corners=False)


def run_site(site: str, epochs: int = 10, lr: float = 5e-5, seed: int = 42, save_masks: bool = True) -> dict:
    out_dir = get_paths().project_root / "runs" / "v4_baselines" / "medsam_decoder_ft" / "desktop_boxes" / site
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "summary.json"
    if res_p.is_file():
        print(f"[DecoderFT {site}] SKIP (already complete): {res_p}", flush=True)
        return read_json(res_p)

    tr, va, te = read_splits(site)
    fsha = sha256(get_paths().medsam_checkpoint)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    medsam = load_medsam_model(freeze_all=True, device=dev)
    for p in medsam.mask_decoder.parameters():
        p.requires_grad_(True)
    total_p = sum(p.numel() for p in medsam.parameters())
    train_p = sum(p.numel() for p in medsam.parameters() if p.requires_grad)
    cache = make_union_cache(medsam, dev, fsha)
    loc = _load_desktop_locator(site, dev)

    def _preload(recs):
        items = []
        for r in recs:
            _, can, v = image_volume(r)
            g = label_volume(r, can)
            ih = sha256(r["image_path"])
            boxes = predict_volume_boxes(loc, v, prob_thresh=0.35, min_area_128=20, pad_px=12, device=dev)
            items.append({"r": r, "can": can, "v": v, "g": g, "hw": v.shape[:2], "ih": ih, "boxes": boxes})
        return items

    tr_it = _preload(tr)
    va_it = _preload(va)
    tr_idx = [(vi, z) for vi, it in enumerate(tr_it) for z in range(it["v"].shape[2])]
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(medsam.mask_decoder.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    best_val = -1.0
    best_state = None
    stale = 0
    start_ep = 0
    t_start = time.perf_counter()
    history = []
    resume_p = out_dir / "resume_latest.pth"
    if resume_p.is_file():
        ck = torch.load(resume_p, map_location="cpu", weights_only=False)
        medsam.mask_decoder.load_state_dict(ck["model_state"])
        opt.load_state_dict(ck["optimizer_state"])
        scaler.load_state_dict(ck["scaler_state"])
        best_val = float(ck["best_val"])
        best_state = ck["best_state"]
        stale = int(ck["stale"])
        start_ep = int(ck["epoch"]) + 1
        history = list(ck.get("history", []))
        if "rng_state" in ck:
            rng.bit_generator.state = ck["rng_state"]
        print(f"[DecoderFT {site}] RESUMED from ep={start_ep}/{epochs} best_val={best_val:.4f} stale={stale}", flush=True)

    for ep in range(start_ep, epochs):
        if stale >= 4:
            break
        t0 = time.perf_counter()
        medsam.mask_decoder.train()
        opt.zero_grad(set_to_none=True)
        n = 0
        for pi in rng.permutation(len(tr_idx)):
            vi, z = tr_idx[int(pi)]
            it = tr_it[vi]
            gt = it["g"][:, :, z]
            hw = it["hw"]
            h, w = hw
            oracle = compute_oracle_box_from_mask(gt, padding_px=4)
            if oracle is None:
                oracle = (w // 4, h // 4, 3 * w // 4, 3 * h // 4)
            b = perturb_bounding_box(oracle, hw, 0.20, 0.20, rng)
            emb = cache.get(it["r"], it["v"], z, it["ih"])
            y = torch.from_numpy(gt[None, None]).float().to(dev)
            with torch.autocast(device_type="cuda"):
                loss = loss_fn(_decode(medsam, emb, as_box(b, hw, dev), hw), y) / 4.0
            scaler.scale(loss).backward()
            n += 1
            if n % 4 == 0:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        if n % 4:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        medsam.mask_decoder.eval()
        vds = []
        with torch.no_grad():
            for it in va_it:
                pred = np.zeros_like(it["g"])
                for z, b in enumerate(it["boxes"]):
                    if b:
                        emb = cache.get(it["r"], it["v"], z, it["ih"])
                        pred[:, :, z] = (_decode(medsam, emb, as_box(b, it["hw"], dev), it["hw"]).sigmoid()[0, 0] > 0.5).cpu().numpy()
                vds.append(dice(pred, it["g"]))
        vd = float(np.mean(vds))
        ep_s = time.perf_counter() - t0
        history.append({"epoch": ep + 1, "val_dice": vd, "sec": ep_s})
        print(f"[DecoderFT {site}] ep={ep+1}/{epochs} val_dice={vd:.4f} ({ep_s:.1f}s)", flush=True)
        if vd > best_val:
            best_val = vd
            stale = 0
            best_state = {k: v.detach().cpu().clone() for k, v in medsam.mask_decoder.state_dict().items()}
        else:
            stale += 1

        # Atomic per-epoch resumable checkpoint (optimizer, scaler, epoch, best_val, rng)
        tmp_r = out_dir / ".tmp-resume_latest.pth"
        torch.save({
            "epoch": ep,
            "model_state": {k: v.detach().cpu().clone() for k, v in medsam.mask_decoder.state_dict().items()},
            "optimizer_state": opt.state_dict(),
            "scaler_state": scaler.state_dict(),
            "best_val": best_val,
            "best_state": best_state,
            "stale": stale,
            "history": history,
            "rng_state": rng.bit_generator.state,
        }, tmp_r)
        os.replace(tmp_r, resume_p)

        if stale >= 4:
            break

    torch.save(best_state, out_dir / "mask_decoder_best.pth")
    medsam.mask_decoder.load_state_dict(best_state)
    medsam.mask_decoder.eval()

    pred_dir = out_dir / "predictions"
    if save_masks:
        pred_dir.mkdir(exist_ok=True)
    te_rows = []
    with torch.no_grad():
        for r in te:
            _, can, v = image_volume(r)
            ih = sha256(r["image_path"])
            boxes = predict_volume_boxes(loc, v, prob_thresh=0.35, min_area_128=20, pad_px=12, device=dev)
            pred = np.zeros(v.shape, dtype=bool)
            for z, b in enumerate(boxes):
                if b:
                    emb = cache.get(r, v, z, ih)
                    pred[:, :, z] = (_decode(medsam, emb, as_box(b, v.shape[:2], dev), v.shape[:2]).sigmoid()[0, 0] > 0.5).cpu().numpy()
            if save_masks:
                nii = nib.Nifti1Image(pred.astype(np.uint8), can.affine, can.header)
                nib.save(nii, str(pred_dir / f"{r['patient_id']}.nii.gz"))
            g = label_volume(r, can)
            mt = metrics(pred, g, can.header.get_zooms()[:3])
            te_rows.append({"patient_id": r["patient_id"], **mt})

    hds = [r["hd95"] for r in te_rows if r["hd95"] is not None]
    summary = {
        "site": site,
        "method": "MedSAM_mask_decoder_FT",
        "box_source": "Desktop box_locator_{site}.pth (prob_thresh=0.35, min_area_128=20, pad_px=12)",
        "disclosed_scope": "Mask decoder fine-tuned (~4.06M params); ViT-B image encoder & prompt encoder frozen (reused cached embeddings).",
        "seed": seed,
        "epochs_cap": epochs,
        "lr": lr,
        "total_params": total_p,
        "trainable_params": train_p,
        "trainable_pct": 100.0 * train_p / total_p,
        "best_source_val_dice": best_val,
        "mean_3d_dice": float(np.mean([r["dice"] for r in te_rows])),
        "mean_3d_iou": float(np.mean([r["iou"] for r in te_rows])),
        "mean_3d_precision": float(np.mean([r["precision"] for r in te_rows])),
        "mean_3d_recall": float(np.mean([r["recall"] for r in te_rows])),
        "mean_3d_hd95_mm": float(np.mean(hds)) if hds else None,
        "undefined_hd95": len(te_rows) - len(hds),
        "runtime_sec": time.perf_counter() - t_start,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(dev)),
        "cache_stats": cache.stats,
        "history": history,
        "patients": te_rows,
    }
    write_json(res_p, summary)
    print(f"[DecoderFT {site}] DONE Dice={summary['mean_3d_dice']:.4f} HD95={summary['mean_3d_hd95_mm']} t={summary['runtime_sec']:.1f}s peak={summary['peak_gpu_bytes']/1024**2:.1f}MiB", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    for s in a.sites:
        run_site(s, a.epochs, a.lr, a.seed)


if __name__ == "__main__":
    main()
