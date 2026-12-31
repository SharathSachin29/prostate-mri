#!/usr/bin/env python
"""Inference-only 3D NIfTI predicted mask export from existing sealed Desktop checkpoints.

Exports B0 (zero-shot), B1 (source-adapted adapter), and B4 (combined TTA) 3D NIfTI
masks preserving exact canonical affine and header for BMC, I2CVB, RUNMC, UCL
(HK & BIDMC already have full NIfTI exports in v3-003 and v4-001). Never modifies
Desktop/SAFE-MedSAM.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
import torch

from configs.paths import get_paths
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import load_adapter_weights
from src.models.adapters import SafeMedSAMModel
from src.models.box_locator import CoarseProstateUNet, predict_volume_boxes
from src.models.medsam_loader import load_medsam_model, scale_box_to_1024
from src.v3.data import image_volume
from src.v3.integrity import sha256, write_json
from src.v3.run import read_splits
from src.v3.tta import as_box
from src.v4.run import make_union_cache


def export_site(site: str) -> None:
    desk = Path("/mnt/c/Users/SHARATH SACHIN S/Desktop/SAFE-MedSAM")
    out_dir = get_paths().project_root / "runs" / "mandatory" / "desktop_predictions" / site
    done_p = out_dir / "export_complete.json"
    if done_p.is_file():
        print(f"[Export {site}] SKIP (already complete)", flush=True)
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    for m in ("B0", "B1", "B4"):
        (out_dir / m).mkdir(exist_ok=True)

    _, _, te = read_splits(site)
    fsha = sha256(get_paths().medsam_checkpoint)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    medsam = load_medsam_model(freeze_all=True, device=dev)
    b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64).to(dev)
    b1_model = SafeMedSAMModel(medsam, bottleneck_dim=64).to(dev)
    load_adapter_weights(b1_model, desk / "checkpoints" / f"prostate_{site}" / "adapter_best.pth")
    cache = make_union_cache(b1_model, dev, fsha)

    loc_obj = torch.load(desk / "checkpoints" / f"box_locator_{site}.pth", map_location=dev, weights_only=False)
    loc_state = loc_obj["model_state_dict"] if isinstance(loc_obj, dict) and "model_state_dict" in loc_obj else loc_obj
    loc = CoarseProstateUNet(base_ch=16).to(dev)
    loc.load_state_dict(loc_state)
    loc.eval()

    tta = EpisodicTTAAdapter(b1_model, TTAConfig(num_steps=3, lr=5e-4, lambda_entropy=1.0, lambda_consistency=1.0, episodic=True))
    t0 = time.perf_counter()
    count = 0
    for r in te:
        _, can, v = image_volume(r)
        ih = sha256(r["image_path"])
        hw = v.shape[:2]
        boxes = predict_volume_boxes(loc, v, prob_thresh=0.35, min_area_128=20, pad_px=12, device=dev)
        p0 = np.zeros(v.shape, dtype=np.uint8)
        p1 = np.zeros(v.shape, dtype=np.uint8)
        p4 = np.zeros(v.shape, dtype=np.uint8)
        for z, b in enumerate(boxes):
            if not b:
                continue
            emb = cache.get(r, v, z, ih)
            bt = as_box(b, hw, dev)
            with torch.no_grad():
                p0[:, :, z] = (b0_model.forward_from_embeddings(emb, bt, hw)["logits"].sigmoid()[0, 0] > 0.5).cpu().numpy()
                p1[:, :, z] = (b1_model.forward_from_embeddings(emb, bt, hw)["logits"].sigmoid()[0, 0] > 0.5).cpu().numpy()
            b1024 = scale_box_to_1024(b, hw[0], hw[1]).squeeze(0).tolist()
            res = tta.adapt_case(emb, b1024, output_size=hw)
            p4[:, :, z] = (res["post_mask"] > 0).astype(np.uint8)
            tta.reset_to_source()
        for m, arr in (("B0", p0), ("B1", p1), ("B4", p4)):
            nib.save(nib.Nifti1Image(arr, can.affine, can.header), str(out_dir / m / f"{r['patient_id']}.nii.gz"))
            count += 1
    write_json(done_p, {"site": site, "patients": len(te), "nifti_files": count, "seconds": time.perf_counter() - t0})
    print(f"[Export {site}] DONE {count} NIfTI files in {time.perf_counter()-t0:.1f}s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sites", nargs="+", default=["BMC", "I2CVB", "RUNMC", "UCL"])
    a = p.parse_args()
    for s in a.sites:
        export_site(s)


if __name__ == "__main__":
    main()
