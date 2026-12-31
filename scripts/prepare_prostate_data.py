"""Phase 2: Reproducible 6-site LOVO splits, embedding cache, and source box locator."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence

import nibabel as nib
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.models import load_medsam_model
from src.models.box_locator import (
    CoarseProstateUNet,
    predict_volume_boxes,
    train_coarse_locator,
)
from src.preprocessing import (
    PatientRecord,
    assert_no_patient_or_vendor_leakage,
    check_storage_budget,
    compute_oracle_box_from_mask,
    estimate_embedding_cache_bytes,
    extract_and_save_embedding,
    normalize_mri_slice,
    write_manifest_csv,
)


def discover_corrected_prostate_records(corr_root: Path) -> List[PatientRecord]:
    records: List[PatientRecord] = []
    for site_dir in sorted(corr_root.iterdir()):
        if not site_dir.is_dir():
            continue
        files_ci = {p.name.lower(): p for p in site_dir.glob("*.nii.gz")}
        images = sorted(
            p for p in files_ci.values() if "segmentation" not in p.name.lower()
        )
        for img_path in images:
            cid = img_path.name[:-7]
            mask_path = files_ci.get((cid + "_segmentation.nii.gz").lower())
            if mask_path is None:
                continue
            pid = f"{site_dir.name}_{cid}"
            records.append(
                PatientRecord(
                    patient_id=pid,
                    vendor=site_dir.name,
                    center=site_dir.name,
                    phase="3D",
                    image_path=str(img_path),
                    label_path=str(mask_path),
                    phase_index=0,
                    has_label=True,
                )
            )
    return records


def build_stratified_lovo_splits(
    records: Sequence[PatientRecord],
    target_site: str,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Dict[str, List[PatientRecord]]:
    """Stratified patient-level split across the 5 source sites + held-out target site."""
    import random

    rng = random.Random(seed)
    target_recs = [r for r in records if r.vendor == target_site]
    source_recs = [r for r in records if r.vendor != target_site]

    by_site: Dict[str, List[PatientRecord]] = {}
    for r in source_recs:
        by_site.setdefault(r.vendor, []).append(r)

    train_recs: List[PatientRecord] = []
    val_recs: List[PatientRecord] = []
    for site in sorted(by_site.keys()):
        site_list = list(by_site[site])
        rng.shuffle(site_list)
        n_val = max(1, int(round(len(site_list) * val_fraction)))
        val_recs.extend(site_list[:n_val])
        train_recs.extend(site_list[n_val:])

    splits = {
        "source_train": sorted(train_recs, key=lambda r: r.patient_id),
        "source_val": sorted(val_recs, key=lambda r: r.patient_id),
        "target_test": sorted(target_recs, key=lambda r: r.patient_id),
    }
    assert_no_patient_or_vendor_leakage(splits, held_out_vendor=target_site)
    return splits


def build_slice_manifests(
    splits: Dict[str, List[PatientRecord]],
    splits_out_dir: Path,
    embeddings_dir: Path,
    locator: CoarseProstateUNet,
    cache_embeddings: bool = True,
    min_fg_pixels: int = 20,
) -> Dict[str, Any]:
    """Build leakage-free slice manifests and cache frozen MedSAM embeddings once per slice."""
    splits_out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "patient_id",
        "site",
        "image_path",
        "label_path",
        "slice_idx",
        "orig_h",
        "orig_w",
        "voxel_spacing_x",
        "voxel_spacing_y",
        "voxel_spacing_z",
        "box_x1",
        "box_y1",
        "box_x2",
        "box_y2",
        "pred_box_x1",
        "pred_box_y1",
        "pred_box_x2",
        "pred_box_y2",
        "has_gt_fg",
        "has_pred_fg",
        "embedding_path",
    ]

    slice_rows_by_split: Dict[str, List[Dict[str, Any]]] = {k: [] for k in splits}
    to_cache: Dict[str, tuple[str, int]] = {}

    for split_name, recs in splits.items():
        for rec in recs:
            img_nii = nib.as_closest_canonical(nib.load(rec.image_path))
            img_3d = img_nii.get_fdata(dtype=np.float32)
            zooms = img_nii.header.get_zooms()[:3]
            h, w, num_z = img_3d.shape

            # Source-only box predictor (zero target ground truth used!)
            pred_boxes = predict_volume_boxes(locator, img_3d)

            seg_3d = None
            if split_name != "target_test":
                seg_3d = (
                    nib.as_closest_canonical(nib.load(rec.label_path)).get_fdata(dtype=np.float32)
                    > 0
                ).astype(np.uint8)
            else:
                # Target GT loaded strictly to store reference metadata for final eval,
                # NEVER used for slice selection or predicted boxes.
                seg_3d = (
                    nib.as_closest_canonical(nib.load(rec.label_path)).get_fdata(dtype=np.float32)
                    > 0
                ).astype(np.uint8)

            for z in range(num_z):
                gt_slice = seg_3d[:, :, z]
                has_gt = int(gt_slice.sum()) >= min_fg_pixels
                gt_box = compute_oracle_box_from_mask(gt_slice, padding_px=4) if has_gt else None
                pbox = pred_boxes[z]

                # For source_train/source_val: train/validate on prostate-positive slices
                # For target_test: include ALL slices predicted positive OR GT positive
                # (so 3D evaluation covers every slice without leaking GT into selection).
                if split_name in ("source_train", "source_val") and not has_gt:
                    continue

                emb_file = embeddings_dir / rec.vendor / f"{rec.patient_id}_z{z:03d}.pt"
                if split_name in ("source_train", "source_val") or (pbox is not None or has_gt):
                    to_cache[str(emb_file)] = (rec.image_path, z)

                # Safe dummy coords when gt_box/pbox is None (filtered by has_gt_fg/has_pred_fg)
                gx1, gy1, gx2, gy2 = gt_box if gt_box else (0, 0, 1, 1)
                px1, py1, px2, py2 = pbox if pbox else (0, 0, 1, 1)

                slice_rows_by_split[split_name].append(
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
                        "box_x1": gx1,
                        "box_y1": gy1,
                        "box_x2": gx2,
                        "box_y2": gy2,
                        "pred_box_x1": px1,
                        "pred_box_y1": py1,
                        "pred_box_x2": px2,
                        "pred_box_y2": py2,
                        "has_gt_fg": int(has_gt),
                        "has_pred_fg": int(pbox is not None),
                        "embedding_path": str(emb_file),
                    }
                )

    for split_name, rows in slice_rows_by_split.items():
        # For source_train/val write positive slice CSVs; for target_test write all-slice CSV
        out_csv = splits_out_dir / f"{split_name}_slices.csv"
        with out_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    missing_cache = {k: v for k, v in to_cache.items() if not Path(k).is_file()}
    budget = None
    if cache_embeddings and missing_cache:
        est = estimate_embedding_cache_bytes(len(missing_cache), dtype="float16")
        budget = check_storage_budget(embeddings_dir, est["estimated_total_bytes"])
        if not budget["fits_within_budget"]:
            raise RuntimeError(f"Insufficient physical storage for embeddings: {budget}")

        medsam = load_medsam_model(freeze_all=True)
        # Group by image_path so each NIfTI volume is opened once
        by_img: Dict[str, List[tuple[int, str]]] = {}
        for emb_str, (img_p, z_idx) in missing_cache.items():
            by_img.setdefault(img_p, []).append((z_idx, emb_str))

        for img_p, items in by_img.items():
            img_3d = nib.as_closest_canonical(nib.load(img_p)).get_fdata(dtype=np.float32)
            for z_idx, emb_str in items:
                sl = normalize_mri_slice(img_3d[:, :, z_idx], as_uint8=True)
                extract_and_save_embedding(medsam, sl, emb_str, dtype="float16")

    return {
        "split_slice_counts": {k: len(v) for k, v in slice_rows_by_split.items()},
        "newly_cached_embeddings": len(missing_cache) if cache_embeddings else 0,
        "total_cached_embeddings_referenced": len(to_cache),
        "storage_budget": budget,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 6-site prostate LOVO splits and HK prototype fold.")
    parser.add_argument("--target-site", type=str, default="HK")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache-embeddings", action="store_true")
    args = parser.parse_args()

    paths = get_paths()
    corr_root = paths.prostate_corrected_dir
    records = discover_corrected_prostate_records(corr_root)
    sites = sorted({r.vendor for r in records})
    print(f"Discovered {len(records)} validated prostate patients across sites: {sites}")

    splits_base = paths.splits_dir / "prostate"
    splits_base.mkdir(parents=True, exist_ok=True)
    write_manifest_csv(records, splits_base / "all_116_volumes.csv")

    # 1. Generate leave-one-site-out volume manifests for ALL 6 sites
    lovo_summary: Dict[str, Any] = {}
    for site in sites:
        sp = build_stratified_lovo_splits(records, target_site=site, val_fraction=0.15, seed=args.seed)
        sdir = splits_base / f"lovo_{site}"
        for sname, recs in sp.items():
            write_manifest_csv(recs, sdir / f"{sname}_volumes.csv")
        lovo_summary[site] = {k: len(v) for k, v in sp.items()}
    print("All 6 LOVO volume splits created:", json.dumps(lovo_summary, indent=2))

    # 2. Prepare active target fold (default HK): train source-only box locator & build slice manifests
    active_dir = splits_base / f"lovo_{args.target_site}"
    active_splits = build_stratified_lovo_splits(
        records, target_site=args.target_site, val_fraction=0.15, seed=args.seed
    )
    locator_ckpt = paths.checkpoints_dir / f"box_locator_{args.target_site}.pth"
    loc_res = train_coarse_locator(
        [{"image_path": r.image_path, "label_path": r.label_path} for r in active_splits["source_train"]],
        [{"image_path": r.image_path, "label_path": r.label_path} for r in active_splits["source_val"]],
        out_ckpt=locator_ckpt,
        epochs=12,
        seed=args.seed,
    )
    print(f"Source-only CoarseProstateUNet trained (no {args.target_site} labels):", json.dumps(loc_res, indent=2))

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    locator = CoarseProstateUNet(base_ch=16).to(dev)
    locator.load_state_dict(torch.load(locator_ckpt, map_location=dev, weights_only=True)["model_state_dict"])

    emb_dir = paths.embeddings_dir / "prostate"
    slice_summary = build_slice_manifests(
        active_splits,
        splits_out_dir=active_dir,
        embeddings_dir=emb_dir,
        locator=locator,
        cache_embeddings=not args.no_cache_embeddings,
    )
    print(f"Active fold ({args.target_site}) slice/cache summary:", json.dumps(slice_summary, indent=2))


if __name__ == "__main__":
    main()
