"""Fast, resumable batched AMP float16 embedding cacher for prostate LOVO folds."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.models import load_medsam_model
from src.preprocessing import (
    check_storage_budget,
    estimate_embedding_cache_bytes,
    normalize_mri_slice,
)


def _preprocess_slice_fast(sl_uint8: np.ndarray) -> torch.Tensor:
    rgb = np.repeat(sl_uint8[:, :, None], 3, axis=-1)
    resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_CUBIC)
    denom = max(float(resized.max() - resized.min()), 1e-8)
    norm = (resized - resized.min()) / denom
    return torch.from_numpy(norm).float().permute(2, 0, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Cache frozen MedSAM embeddings for prostate fold.")
    parser.add_argument("--target-site", type=str, default="HK")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    paths = get_paths()
    fold_dir = paths.splits_dir / "prostate" / f"lovo_{args.target_site}"

    # Gather unique (embedding_path -> (image_path, slice_idx))
    needed: Dict[str, Tuple[str, int]] = {}
    for csv_name in ("source_train_slices.csv", "source_val_slices.csv", "target_test_slices.csv"):
        csv_p = fold_dir / csv_name
        if not csv_p.is_file():
            continue
        with csv_p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                has_fg = int(row.get("has_gt_fg", 1)) == 1 or int(row.get("has_pred_fg", 0)) == 1
                if csv_name == "target_test_slices.csv" and not has_fg:
                    continue
                needed[row["embedding_path"]] = (row["image_path"], int(row["slice_idx"]))

    missing = {k: v for k, v in needed.items() if not Path(k).is_file()}
    print(f"Total unique slices needed: {len(needed)}, missing: {len(missing)}", flush=True)
    if not missing:
        print("All embeddings already cached!")
        return

    est = estimate_embedding_cache_bytes(len(missing), dtype="float16")
    budget = check_storage_budget(paths.embeddings_dir / "prostate", est["estimated_total_bytes"])
    print("Storage check:", budget, flush=True)
    if not budget["fits_within_budget"]:
        raise RuntimeError(f"Insufficient disk space: {budget}")

    by_img: Dict[str, List[Tuple[int, str]]] = {}
    for emb_str, (img_p, z) in missing.items():
        by_img.setdefault(img_p, []).append((z, emb_str))

    medsam = load_medsam_model(freeze_all=True)
    device = next(medsam.parameters()).device

    t0 = time.perf_counter()
    done = 0
    pending_tensors: List[torch.Tensor] = []
    pending_paths: List[Path] = []

    def _flush() -> None:
        nonlocal done
        if not pending_tensors:
            return
        batch = torch.stack(pending_tensors, dim=0).to(device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            embs = medsam.image_encoder(batch).half().cpu()
        for idx, dest in enumerate(pending_paths):
            dest.parent.mkdir(parents=True, exist_ok=True)
            torch.save(embs[idx].clone(), dest)
        done += len(pending_paths)
        pending_tensors.clear()
        pending_paths.clear()

    for img_p, items in sorted(by_img.items()):
        img_3d = nib.as_closest_canonical(nib.load(img_p)).get_fdata(dtype=np.float32)
        for z, emb_str in sorted(items):
            sl = normalize_mri_slice(img_3d[:, :, z], as_uint8=True)
            pending_tensors.append(_preprocess_slice_fast(sl))
            pending_paths.append(Path(emb_str))
            if len(pending_tensors) >= args.batch_size:
                _flush()
                if done % 100 == 0:
                    dt = time.perf_counter() - t0
                    rate = done / max(dt, 1e-6)
                    rem = (len(missing) - done) / max(rate, 1e-6)
                    print(
                        f"Cached {done}/{len(missing)} ({rate:.2f} slices/s, ETA {rem/60:.1f} min)",
                        flush=True,
                    )

    _flush()
    print(f"Finished caching {done} embeddings in {(time.perf_counter() - t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
