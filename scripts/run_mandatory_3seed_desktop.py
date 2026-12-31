#!/usr/bin/env python
"""Mandatory-only 3-seed experiments (seed=43, 44; seed=42 reused from Desktop B1/B4).

Trains ONLY the 70,208-parameter ResidualBottleneckAdapter (no locator retraining,
no V4 robust-variant sweeps) across all 6 LOSO sites using the exact sealed Desktop
box_locator_{SITE}.pth prompts and verified cached ViT-B embeddings.

Evaluates matched-box B1 (no TTA) and B4 (combined entropy + prompt consistency TTA)
with exact episodic rollback on every held-out site.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.paths import get_paths
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.models.adapters import ResidualBottleneckAdapter, SafeMedSAMModel
from src.models.box_locator import CoarseProstateUNet, predict_volume_boxes
from src.models.medsam_loader import load_medsam_model, scale_box_to_1024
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
    obj = torch.load(ckpt_p, map_location=dev, weights_only=False)
    state = obj["model_state_dict"] if isinstance(obj, dict) and "model_state_dict" in obj else obj
    loc = CoarseProstateUNet(base_ch=16).to(dev)
    loc.load_state_dict(state)
    loc.eval()
    return loc


def run_site_seed(site: str, seed: int, epochs: int = 10, lr: float = 1e-4, patience: int = 4) -> dict:
    out_dir = get_paths().project_root / "runs" / "mandatory" / "seeds" / site / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    res_p = out_dir / "summary.json"
    if res_p.is_file():
        print(f"[3Seed {site} s={seed}] SKIP (already complete)", flush=True)
        return read_json(res_p)

    tr, va, te = read_splits(site)
    fsha = sha256(get_paths().medsam_checkpoint)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.reset_peak_memory_stats()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    medsam = load_medsam_model(freeze_all=True, device=dev)
    model = SafeMedSAMModel(medsam, adapter=ResidualBottleneckAdapter(in_channels=256, bottleneck_dim=64)).to(dev)
    cache = make_union_cache(model, dev, fsha)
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
    opt = torch.optim.AdamW(model.adapter.parameters(), lr=lr)
    scaler = torch.amp.GradScaler("cuda")

    best_val = -1.0
    best_state = None
    stale = 0
    t_start = time.perf_counter()
    history = []
    for ep in range(epochs):
        t0 = time.perf_counter()
        model.train()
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
                loss = loss_fn(model.forward_from_embeddings(emb, as_box(b, hw, dev), hw)["logits"], y) / 4.0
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

        model.eval()
        vds = []
        with torch.no_grad():
            for it in va_it:
                pred = np.zeros_like(it["g"])
                for z, b in enumerate(it["boxes"]):
                    if b:
                        emb = cache.get(it["r"], it["v"], z, it["ih"])
                        pred[:, :, z] = (model.forward_from_embeddings(emb, as_box(b, it["hw"], dev), it["hw"])["logits"].sigmoid()[0, 0] > 0.5).cpu().numpy()
                vds.append(dice(pred, it["g"]))
        vd = float(np.mean(vds))
        ep_s = time.perf_counter() - t0
        history.append({"epoch": ep + 1, "val_dice": vd, "sec": ep_s})
        print(f"[3Seed {site} s={seed}] ep={ep+1}/{epochs} val_dice={vd:.4f} ({ep_s:.1f}s)", flush=True)
        if vd > best_val:
            best_val = vd
            stale = 0
            best_state = model.snapshot_adapter_state()
        else:
            stale += 1
        if stale >= patience:
            break

    torch.save(best_state, out_dir / "adapter_best.pth")
    model.restore_adapter_state(best_state)
    model.eval()

    tta = EpisodicTTAAdapter(model, TTAConfig(num_steps=3, lr=5e-4, lambda_entropy=1.0, lambda_consistency=1.0, episodic=True))
    te_rows = []
    for r in te:
        _, can, v = image_volume(r)
        ih = sha256(r["image_path"])
        hw = v.shape[:2]
        boxes = predict_volume_boxes(loc, v, prob_thresh=0.35, min_area_128=20, pad_px=12, device=dev)
        p_b1 = np.zeros(v.shape, dtype=bool)
        p_b4 = np.zeros(v.shape, dtype=bool)
        for z, b in enumerate(boxes):
            if not b:
                continue
            emb = cache.get(r, v, z, ih)
            with torch.no_grad():
                p_b1[:, :, z] = (model.forward_from_embeddings(emb, as_box(b, hw, dev), hw)["logits"].sigmoid()[0, 0] > 0.5).cpu().numpy()
            b1024 = scale_box_to_1024(b, hw[0], hw[1]).squeeze(0).tolist()
            res = tta.adapt_case(emb, b1024, output_size=hw)
            p_b4[:, :, z] = res["post_mask"] > 0
            tta.reset_to_source()
        g = label_volume(r, can)
        zooms = can.header.get_zooms()[:3]
        m1 = metrics(p_b1, g, zooms)
        m4 = metrics(p_b4, g, zooms)
        te_rows.append({"patient_id": r["patient_id"], "B1": m1, "B4": m4})

    b1_d = [x["B1"]["dice"] for x in te_rows]
    b4_d = [x["B4"]["dice"] for x in te_rows]
    b1_h = [x["B1"]["hd95"] for x in te_rows if x["B1"]["hd95"] is not None]
    b4_h = [x["B4"]["hd95"] for x in te_rows if x["B4"]["hd95"] is not None]
    summary = {
        "site": site,
        "seed": seed,
        "adapter_params": model.parameter_summary()["adapter_params"],
        "best_source_val_dice": best_val,
        "B1_dice": float(np.mean(b1_d)),
        "B4_dice": float(np.mean(b4_d)),
        "B4_minus_B1_dice": float(np.mean(np.array(b4_d) - np.array(b1_d))),
        "B1_hd95_mm": float(np.mean(b1_h)) if b1_h else None,
        "B4_hd95_mm": float(np.mean(b4_h)) if b4_h else None,
        "runtime_sec": time.perf_counter() - t_start,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated(dev)),
        "history": history,
        "patients": te_rows,
    }
    write_json(res_p, summary)
    print(f"[3Seed {site} s={seed}] DONE B1={summary['B1_dice']:.4f} B4={summary['B4_dice']:.4f} gain={summary['B4_minus_B1_dice']:+.4f} t={summary['runtime_sec']:.1f}s", flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", choices=SITES, default=list(SITES))
    p.add_argument("--seeds", nargs="+", type=int, default=[43, 44])
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    for s in a.sites:
        for sd in a.seeds:
            run_site_seed(s, sd, epochs=a.epochs)


if __name__ == "__main__":
    main()
