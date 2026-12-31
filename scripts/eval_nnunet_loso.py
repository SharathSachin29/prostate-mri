#!/usr/bin/env python
"""Evaluate official nnU-Net v2 2D LOSO fold validation predictions using exact SAFE-MedSAM 3D metrics."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import get_paths
from src.v3.data import label_volume, metrics
from src.v3.integrity import SITES, write_json
from src.v3.run import read_splits


def main():
    trainer = os.environ.get("NNUNET_TRAINER", "nnUNetTrainer_100epochs")
    plans = os.environ.get("NNUNET_PLANS", "nnUNetPlans_6GB")
    res_base = Path(os.environ.get("nnUNet_results", Path.home() / "projects/nnunet_data/nnUNet_results"))
    fold_root = res_base / "Dataset501_ProstateLOSO" / f"{trainer}__{plans}__2d"
    out_dir = get_paths().project_root / "runs" / "v4_baselines" / "nnunet_2d"
    out_dir.mkdir(parents=True, exist_ok=True)

    per_site = {}
    all_patients = []
    for i, site in enumerate(SITES):
        val_dir = fold_root / f"fold_{i}" / "validation"
        if not val_dir.is_dir():
            print(f"[nnU-Net Eval] Missing {val_dir}, skipping {site}")
            continue
        _, _, te = read_splits(site)
        rows = []
        for r in te:
            pid = r["patient_id"]
            pred_p = val_dir / f"{pid}.nii.gz"
            if not pred_p.is_file():
                raise FileNotFoundError(f"Missing nnU-Net prediction: {pred_p}")
            pred_can = nib.as_closest_canonical(nib.load(str(pred_p)))
            pred = pred_can.get_fdata(dtype=np.float32) > 0
            gt_can = nib.as_closest_canonical(nib.load(str(r["label_path"])))
            gt = gt_can.get_fdata(dtype=np.float32) > 0
            if pred.shape != gt.shape:
                raise ValueError(f"Shape mismatch {pid}: {pred.shape} vs {gt.shape}")
            mt = metrics(pred, gt, gt_can.header.get_zooms()[:3])
            row = {"site": site, "patient_id": pid, **mt}
            rows.append(row)
            all_patients.append(row)
        hds = [x["hd95"] for x in rows if x["hd95"] is not None]
        per_site[site] = {
            "n_patients": len(rows),
            "mean_3d_dice": float(np.mean([x["dice"] for x in rows])),
            "mean_3d_iou": float(np.mean([x["iou"] for x in rows])),
            "mean_3d_precision": float(np.mean([x["precision"] for x in rows])),
            "mean_3d_recall": float(np.mean([x["recall"] for x in rows])),
            "mean_3d_hd95_mm": float(np.mean(hds)) if hds else None,
            "undefined_hd95": len(rows) - len(hds),
            "patients": rows,
        }
        print(f"[nnU-Net Eval] {site:6s} n={len(rows)} Dice={per_site[site]['mean_3d_dice']:.4f} HD95={per_site[site]['mean_3d_hd95_mm']}")

    if per_site:
        hds_all = [x["hd95"] for x in all_patients if x["hd95"] is not None]
        summary = {
            "method": "nnUNetv2_2d",
            "trainer": trainer,
            "plans": plans,
            "disclosed_protocol": f"Official nnU-Net v2 2D ({trainer}, {plans}, batch_size=8) on exact 6-fold LOSO splits_final.json (reduced from default 1000 epochs for laptop GPU budget).",
            "sites_evaluated": list(per_site.keys()),
            "site_macro_dice": float(np.mean([v["mean_3d_dice"] for v in per_site.values()])),
            "patient_weighted_dice": float(np.mean([x["dice"] for x in all_patients])),
            "patient_weighted_hd95_mm": float(np.mean(hds_all)) if hds_all else None,
            "per_site": per_site,
        }
        write_json(out_dir / "summary.json", summary)
        print(f"[nnU-Net Eval] SITE-MACRO Dice={summary['site_macro_dice']:.4f} | PT-WEIGHTED Dice={summary['patient_weighted_dice']:.4f}")


if __name__ == "__main__":
    main()
