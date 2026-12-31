#!/usr/bin/env python
"""Diagnostic oracle-box MedSAM zero-shot evaluation across all 6 prostate LOSO sites.

DIAGNOSTIC / UPPER-BOUND ONLY: uses ground-truth tight bounding boxes (padding_px=4)
to compare against published oracle-box MedSAM zero-shot numbers (e.g. Ma et al. 2024).
MUST NEVER be reported as automatic label-free performance. Reuses cached ViT-B embeddings.
"""
from __future__ import annotations

import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from configs.paths import get_paths
from src.models.adapters import SafeMedSAMModel
from src.models.medsam_loader import load_medsam_model
from src.preprocessing.nifti_utils import compute_oracle_box_from_mask
from src.v3.data import image_volume, label_volume, metrics
from src.v3.integrity import SITES, sha256, write_json
from src.v3.run import read_splits
from src.v3.tta import as_box
from src.v4.run import make_union_cache


def main() -> None:
    out_p = get_paths().project_root / "runs" / "mandatory" / "medsam_oracle_zeroshot.json"
    if out_p.is_file():
        print("Already complete:", out_p)
        return
    t0 = time.perf_counter()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    fsha = sha256(get_paths().medsam_checkpoint)
    medsam = load_medsam_model(freeze_all=True, device=dev)
    b0 = SafeMedSAMModel(medsam, bottleneck_dim=64).to(dev)
    b0.eval()
    cache = make_union_cache(b0, dev, fsha)

    per_site = {}
    all_pts = []
    with torch.no_grad():
        for site in SITES:
            _, _, te = read_splits(site)
            rows = []
            for r in te:
                _, can, v = image_volume(r)
                g = label_volume(r, can)
                ih = sha256(r["image_path"])
                hw = v.shape[:2]
                pred = np.zeros(v.shape, dtype=bool)
                for z in range(v.shape[2]):
                    box = compute_oracle_box_from_mask(g[:, :, z], padding_px=4)
                    if box is None:
                        continue
                    emb = cache.get(r, v, z, ih)
                    pred[:, :, z] = (b0.forward_from_embeddings(emb, as_box(box, hw, dev), hw)["logits"].sigmoid()[0, 0] > 0.5).cpu().numpy()
                mt = metrics(pred, g, can.header.get_zooms()[:3])
                row = {"site": site, "patient_id": r["patient_id"], **mt}
                rows.append(row)
                all_pts.append(row)
            hds = [x["hd95"] for x in rows if x["hd95"] is not None]
            per_site[site] = {
                "n_patients": len(rows),
                "mean_3d_dice": float(np.mean([x["dice"] for x in rows])),
                "std_3d_dice": float(np.std([x["dice"] for x in rows], ddof=1)) if len(rows) > 1 else 0.0,
                "mean_3d_iou": float(np.mean([x["iou"] for x in rows])),
                "mean_3d_precision": float(np.mean([x["precision"] for x in rows])),
                "mean_3d_recall": float(np.mean([x["recall"] for x in rows])),
                "mean_3d_hd95_mm": float(np.mean(hds)) if hds else None,
                "undefined_hd95": len(rows) - len(hds),
                "patients": rows,
            }
            print(f"[Oracle-B0 {site:5s}] n={len(rows)} Dice={per_site[site]['mean_3d_dice']:.4f} HD95={per_site[site]['mean_3d_hd95_mm']:.2f}", flush=True)

    hds_all = [x["hd95"] for x in all_pts if x["hd95"] is not None]
    out = {
        "label": "DIAGNOSTIC_ONLY_ORACLE_BOX_UPPER_BOUND",
        "method": "MedSAM_ViT_B_zero_shot_oracle_box_pad4",
        "note": "Ground-truth-derived tight bounding boxes (padding_px=4). Zero training. Not label-free deployment performance.",
        "site_macro_dice": float(np.mean([v["mean_3d_dice"] for v in per_site.values()])),
        "patient_weighted_dice": float(np.mean([x["dice"] for x in all_pts])),
        "patient_weighted_hd95_mm": float(np.mean(hds_all)) if hds_all else None,
        "runtime_sec": time.perf_counter() - t0,
        "cache_stats": cache.stats,
        "per_site": per_site,
    }
    write_json(out_p, out)
    print(f"[Oracle-B0 ALL] site_macro={out['site_macro_dice']:.4f} pt_weighted={out['patient_weighted_dice']:.4f} t={out['runtime_sec']:.1f}s")


if __name__ == "__main__":
    main()
