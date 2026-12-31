#!/usr/bin/env python
"""Conventional MedSAM Mask-Decoder Fine-Tuning Baseline (frozen ViT-B image encoder).

Clearly discloses which parameters are fine-tuned:
  - Image encoder (ViT-B, ~89.67M params): FROZEN (reuses verified cached embeddings).
  - Prompt encoder (~6.2K params): FROZEN.
  - Mask decoder (~4.06M params): FINE-TUNED end-to-end (no adapter).

Provides a hardware-feasible (6 GB VRAM) conventional supervised MedSAM fine-tuning
baseline using the exact same LOSO splits and automatic V4 locator prompts.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from configs.paths import get_paths
from src.models.medsam_loader import load_medsam_model
from src.preprocessing.nifti_utils import compute_oracle_box_from_mask, perturb_bounding_box
from src.v3.data import dice, image_volume, label_volume, metrics
from src.v3.integrity import SITES, read_json, sha256, sidecar, write_json
from src.v3.locator import make_locator
from src.v3.tta import as_box
from src.v4.run import make_union_cache, v4_root_for
from src.v4.train import loss_fn, predict_locator_v4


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


def run_site(run_id: str, site: str, epochs: int = 10, lr: float = 5e-5, seed: int = 42, use_v4_boxes: bool = True) -> dict:
    root = v4_root_for(run_id, site)
    out_dir = get_paths().project_root / "runs" / "v4_baselines" / "medsam_decoder_ft" / run_id / site
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "summary.json"
    if res_p.is_file():
        return read_json(res_p)

    tr = read_json(root / "source_train.json")
    va = read_json(root / "source_val.json")
    te = read_json(root / "evaluation_labels.json")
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

    # Load fold's source-only locator (strictly no target labels)
    ls = read_json(root / "locator_selection.json")
    spec = ls["selected"]
    loc = make_locator(spec["variant"]).to(dev)
    loc.load_state_dict(torch.load(root / f"locator_{spec['variant']}.pth", map_location=dev, weights_only=True))
    loc.eval()

    def _preload(recs):
        items = []
        for r in recs:
            _, can, v = image_volume(r)
            g = label_volume(r, can)
            ih = sha256(r["image_path"])
            boxes = predict_locator_v4(loc, v, spec["variant"], spec["threshold"], dev, recover=spec["recover"])[0]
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
    t_start = time.perf_counter()
    history = []
    for ep in range(epochs):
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
        if stale >= 4:
            break

    torch.save(best_state, out_dir / "mask_decoder_best.pth")
    medsam.mask_decoder.load_state_dict(best_state)
    medsam.mask_decoder.eval()

    # Label-free target inference then offline evaluation
    te_rows = []
    with torch.no_grad():
        for r in te:
            _, can, v = image_volume(r)
            ih = sha256(r["image_path"])
            boxes = predict_locator_v4(loc, v, spec["variant"], spec["threshold"], dev, recover=spec["recover"])[0]
            pred = np.zeros(v.shape, dtype=bool)
            for z, b in enumerate(boxes):
                if b:
                    emb = cache.get(r, v, z, ih)
                    pred[:, :, z] = (_decode(medsam, emb, as_box(b, v.shape[:2], dev), v.shape[:2]).sigmoid()[0, 0] > 0.5).cpu().numpy()
            g = label_volume(r, can)
            mt = metrics(pred, g, can.header.get_zooms()[:3])
            te_rows.append({"patient_id": r["patient_id"], **mt})

    hds = [r["hd95"] for r in te_rows if r["hd95"] is not None]
    summary = {
        "site": site,
        "method": "MedSAM_mask_decoder_FT",
        "disclosed_scope": "Mask decoder fine-tuned (~4.06M params); ViT-B image encoder & prompt encoder frozen (reused cached embeddings).",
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
        "history": history,
        "patients": te_rows,
    }
    write_json(res_p, summary)
    print(f"[DecoderFT {site}] DONE Dice={summary['mean_3d_dice']:.4f} HD95={summary['mean_3d_hd95_mm']} t={summary['runtime_sec']:.1f}s peak={summary['peak_gpu_bytes']/1024**2:.1f}MiB", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v4-001")
    p.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    for s in a.sites:
        run_site(a.run_id, s, a.epochs, a.lr, a.seed)


if __name__ == "__main__":
    main()
