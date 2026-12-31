"""Dataset inspection, NIfTI preprocessing, embedding caching, and split generation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.paths import get_paths
from src.models import load_medsam_model
from src.preprocessing import (
    PatientRecord,
    check_storage_budget,
    compute_oracle_box_from_mask,
    create_leave_one_vendor_out_splits,
    create_random_patient_splits,
    estimate_embedding_cache_bytes,
    extract_and_save_embedding,
    extract_cardiac_phase,
    load_nifti_volume,
    normalize_mri_slice,
    verify_image_label_alignment,
    write_manifest_csv,
)


def inspect_dataset_directory(raw_dir: Path) -> Dict[str, Any]:
    """Inspect raw dataset directory for CSV metadata and NIfTI volumes without assuming schema."""
    if not raw_dir.exists():
        return {"exists": False, "raw_dir": str(raw_dir), "csv_files": [], "nifti_files": []}

    csv_files = sorted(str(p) for p in raw_dir.rglob("*.csv"))
    nifti_files = sorted(
        str(p)
        for p in raw_dir.rglob("*")
        if p.name.endswith(".nii") or p.name.endswith(".nii.gz")
    )

    csv_previews: Dict[str, Any] = {}
    for cpath in csv_files[:10]:
        with open(cpath, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = []
            for idx, r in enumerate(reader):
                if idx < 3:
                    rows.append(r)
                else:
                    break
            csv_previews[cpath] = {"columns": reader.fieldnames, "sample_rows": rows}

    sample_volumes: List[Dict[str, Any]] = []
    for npath in nifti_files[:6]:
        try:
            nii = nib.load(npath)
            arr = nii.get_fdata()
            sample_volumes.append(
                {
                    "path": npath,
                    "shape": list(arr.shape),
                    "zooms": [float(z) for z in nii.header.get_zooms()],
                    "is_label_candidate": "_gt" in Path(npath).name.lower(),
                    "unique_sample_values": (
                        np.unique(arr).astype(int).tolist()[:20]
                        if "_gt" in Path(npath).name.lower()
                        else None
                    ),
                }
            )
        except Exception as exc:
            sample_volumes.append({"path": npath, "error": str(exc)})

    return {
        "exists": True,
        "raw_dir": str(raw_dir),
        "num_csv_files": len(csv_files),
        "num_nifti_files": len(nifti_files),
        "csv_previews": csv_previews,
        "sample_volumes": sample_volumes,
    }


def _find_csv_column(fieldnames: Sequence[str], candidates: Sequence[str]) -> Optional[str]:
    lowered = {c.lower().strip(): c for c in fieldnames}
    for cand in candidates:
        if cand.lower() in lowered:
            return lowered[cand.lower()]
    return None


def discover_records_from_directory(
    raw_dir: Path,
    metadata_csv: Optional[Path] = None,
) -> List[PatientRecord]:
    """Discover labeled NIfTI volume pairs and metadata from a dataset directory.

    Supports either a user-supplied metadata CSV (mapping patient/external IDs to
    vendor, center, and ED/ES frame indices) or standard paired NIfTI files with
    sidecar metadata. Raises a clear diagnostic error if raw files are absent.
    """
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {raw_dir}")

    niftis = sorted(
        p for p in raw_dir.rglob("*") if p.name.endswith(".nii") or p.name.endswith(".nii.gz")
    )
    if not niftis:
        raise FileNotFoundError(
            f"No NIfTI (.nii / .nii.gz) volumes found in {raw_dir}. "
            "Please download and extract the M&Ms dataset first."
        )

    meta_by_id: Dict[str, Dict[str, Any]] = {}
    csv_candidates = (
        [metadata_csv]
        if metadata_csv is not None
        else sorted(raw_dir.rglob("*.csv"))
    )
    for cpath in csv_candidates:
        if cpath is None or not cpath.is_file():
            continue
        with cpath.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                continue
            id_col = _find_csv_column(
                reader.fieldnames, ["External code", "patient_id", "Subject", "ID", "case_id"]
            )
            vendor_col = _find_csv_column(reader.fieldnames, ["Vendor", "vendor", "Scanner"])
            center_col = _find_csv_column(reader.fieldnames, ["Centre", "Center", "center"])
            ed_col = _find_csv_column(reader.fieldnames, ["ED", "ed", "ed_frame"])
            es_col = _find_csv_column(reader.fieldnames, ["ES", "es", "es_frame"])
            if id_col and vendor_col:
                for row in reader:
                    pid = str(row[id_col]).strip()
                    meta_by_id[pid] = {
                        "vendor": str(row[vendor_col]).strip(),
                        "center": str(row[center_col]).strip() if center_col else "Unknown",
                        "ed": int(row[ed_col]) if (ed_col and str(row[ed_col]).strip().isdigit()) else None,
                        "es": int(row[es_col]) if (es_col and str(row[es_col]).strip().isdigit()) else None,
                    }

    # Index label files and pair with corresponding image files
    label_map: Dict[str, Path] = {}
    image_files: List[Path] = []
    for p in niftis:
        name = p.name
        if "_gt." in name or "_seg." in name or "_label." in name:
            stem = name.replace("_sa_gt", "").replace("_gt", "").replace("_seg", "").replace("_label", "")
            stem = stem.replace(".nii.gz", "").replace(".nii", "")
            label_map[stem] = p
        else:
            image_files.append(p)

    records: List[PatientRecord] = []
    for img_path in image_files:
        stem = img_path.name.replace("_sa", "").replace(".nii.gz", "").replace(".nii", "")
        lbl_path = label_map.get(stem)
        if lbl_path is None:
            continue

        # Attempt to match metadata by exact stem or prefix
        meta = meta_by_id.get(stem)
        if meta is None:
            for k, v in meta_by_id.items():
                if stem.startswith(k):
                    meta = v
                    stem = k
                    break
        if meta is None:
            meta = {"vendor": "UnknownVendor", "center": "UnknownCenter", "ed": None, "es": None}

        if meta["ed"] is not None or meta["es"] is not None:
            for phase_name, p_idx in (("ED", meta["ed"]), ("ES", meta["es"])):
                if p_idx is not None:
                    records.append(
                        PatientRecord(
                            patient_id=stem,
                            vendor=meta["vendor"],
                            center=meta["center"],
                            phase=phase_name,
                            image_path=str(img_path),
                            label_path=str(lbl_path),
                            phase_index=int(p_idx),
                            has_label=True,
                        )
                    )
        else:
            records.append(
                PatientRecord(
                    patient_id=stem,
                    vendor=meta["vendor"],
                    center=meta["center"],
                    phase="3D",
                    image_path=str(img_path),
                    label_path=str(lbl_path),
                    phase_index=0,
                    has_label=True,
                )
            )
    return records


def build_slice_manifest_and_cache(
    split_records: Dict[str, Sequence[PatientRecord]],
    processed_dir: Path,
    embeddings_dir: Path,
    splits_out_dir: Path,
    structure_map: Dict[int, str],
    cache_embeddings: bool = True,
    min_fg_pixels: int = 20,
    min_free_reserve_gb: float = 10.0,
) -> Dict[str, Any]:
    """Extract 2D slices, binary masks, boxes, and optional cached frozen embeddings."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_out_dir.mkdir(parents=True, exist_ok=True)

    # First pass over volumes to count foreground slices before writing embeddings
    prepared_items: List[Dict[str, Any]] = []
    for split_name, recs in split_records.items():
        for rec in recs:
            img_vol = load_nifti_volume(rec.image_path, canonical=True)
            lbl_vol = load_nifti_volume(rec.label_path, canonical=True)
            verify_image_label_alignment(img_vol, lbl_vol)

            img_3d = extract_cardiac_phase(img_vol.data, rec.phase_index if img_vol.data.ndim == 4 else None)
            lbl_3d = extract_cardiac_phase(lbl_vol.data, rec.phase_index if lbl_vol.data.ndim == 4 else None)

            num_z = img_3d.shape[2]
            for z in range(num_z):
                sl_img = normalize_mri_slice(img_3d[:, :, z], as_uint8=True)
                sl_lbl = np.rint(lbl_3d[:, :, z]).astype(np.int64)
                orig_h, orig_w = sl_img.shape[:2]

                # Save slice image once
                case_tag = f"{rec.patient_id}_{rec.phase}_z{z:03d}"
                img_out = processed_dir / "images" / f"{case_tag}.png"
                img_out.parent.mkdir(parents=True, exist_ok=True)
                if not img_out.exists():
                    Image.fromarray(sl_img).save(img_out)

                emb_out = embeddings_dir / f"{case_tag}.pt"
                for struct_id, struct_name in structure_map.items():
                    bin_mask = (sl_lbl == struct_id).astype(np.uint8)
                    if int(bin_mask.sum()) < min_fg_pixels:
                        continue
                    box = compute_oracle_box_from_mask(bin_mask, padding_px=2)
                    if box is None:
                        continue
                    mask_out = processed_dir / "masks" / f"{case_tag}_{struct_name}.png"
                    mask_out.parent.mkdir(parents=True, exist_ok=True)
                    if not mask_out.exists():
                        Image.fromarray((bin_mask * 255).astype(np.uint8)).save(mask_out)

                    prepared_items.append(
                        {
                            "split": split_name,
                            "patient_id": rec.patient_id,
                            "vendor": rec.vendor,
                            "center": rec.center,
                            "phase": rec.phase,
                            "slice_idx": z,
                            "structure_id": struct_id,
                            "structure_name": struct_name,
                            "image_path": str(img_out),
                            "mask_path": str(mask_out),
                            "embedding_path": str(emb_out),
                            "box_x1": box[0],
                            "box_y1": box[1],
                            "box_x2": box[2],
                            "box_y2": box[3],
                            "prompt_mode": "oracle_base_box",
                            "orig_h": orig_h,
                            "orig_w": orig_w,
                            "voxel_spacing_x": img_vol.voxel_spacing[0],
                            "voxel_spacing_y": img_vol.voxel_spacing[1],
                            "voxel_spacing_z": img_vol.voxel_spacing[2],
                        }
                    )

    unique_images = {it["image_path"]: it["embedding_path"] for it in prepared_items}
    budget_info = None
    if cache_embeddings and unique_images:
        est = estimate_embedding_cache_bytes(len(unique_images), dtype="float16")
        budget_info = check_storage_budget(
            embeddings_dir,
            est["estimated_total_bytes"],
            min_free_reserve_gb=min_free_reserve_gb,
        )
        if not budget_info["fits_within_budget"]:
            raise RuntimeError(
                f"Insufficient physical storage for embedding cache: {budget_info}"
            )
        medsam = load_medsam_model(freeze_all=True)
        for img_path_str, emb_path_str in unique_images.items():
            emb_p = Path(emb_path_str)
            if not emb_p.exists():
                arr = np.asarray(Image.open(img_path_str))
                extract_and_save_embedding(medsam, arr, emb_p, dtype="float16")

    fieldnames = [
        "patient_id",
        "vendor",
        "center",
        "phase",
        "slice_idx",
        "structure_id",
        "structure_name",
        "image_path",
        "mask_path",
        "embedding_path",
        "box_x1",
        "box_y1",
        "box_x2",
        "box_y2",
        "prompt_mode",
        "orig_h",
        "orig_w",
        "voxel_spacing_x",
        "voxel_spacing_y",
        "voxel_spacing_z",
    ]
    split_counts: Dict[str, int] = {}
    for split_name in split_records.keys():
        rows = [
            {k: it[k] for k in fieldnames}
            for it in prepared_items
            if it["split"] == split_name
        ]
        csv_path = splits_out_dir / f"{split_name}_slices.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        split_counts[split_name] = len(rows)

    return {
        "split_slice_counts": split_counts,
        "unique_slice_embeddings": len(unique_images),
        "storage_budget": budget_info,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect, preprocess, and split M&Ms MRI data.")
    parser.add_argument("--raw-dir", type=str, default=None, help="Raw dataset directory.")
    parser.add_argument("--metadata-csv", type=str, default=None, help="Optional metadata CSV path.")
    parser.add_argument("--inspect-only", action="store_true", help="Inspect directory and exit.")
    parser.add_argument("--target-vendor", type=str, default=None, help="Held-out vendor for LOVO split.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache-embeddings", action="store_true")
    args = parser.parse_args()

    paths = get_paths()
    raw_dir = Path(args.raw_dir) if args.raw_dir else paths.raw_data_dir / "mnms"

    if args.inspect_only:
        info = inspect_dataset_directory(raw_dir)
        print(json.dumps(info, indent=2))
        return

    records = discover_records_from_directory(
        raw_dir, metadata_csv=Path(args.metadata_csv) if args.metadata_csv else None
    )
    structure_map = {1: "LV", 2: "MYO", 3: "RV"}

    # 1. Random patient-level 72 / 8 / 20 split (seed=42)
    rand_splits = create_random_patient_splits(records, seed=args.seed)
    rand_dir = paths.splits_dir / "mnms" / "random_72_8_20"
    for name, recs in rand_splits.items():
        write_manifest_csv(recs, rand_dir / f"{name}_volumes.csv")
    rand_summary = build_slice_manifest_and_cache(
        rand_splits,
        processed_dir=paths.processed_data_dir / "mnms",
        embeddings_dir=paths.embeddings_dir / "mnms",
        splits_out_dir=rand_dir,
        structure_map=structure_map,
        cache_embeddings=not args.no_cache_embeddings,
    )
    print("Random 72/8/20 summary:", json.dumps(rand_summary, indent=2))

    # 2. Leave-one-vendor-out split if target vendor is specified (or pick last sorted vendor if >= 2)
    vendors = sorted({r.vendor for r in records})
    if args.target_vendor or len(vendors) >= 2:
        tv = args.target_vendor or vendors[-1]
        lovo_splits = create_leave_one_vendor_out_splits(
            records, target_vendor=tv, val_fraction=0.10, seed=args.seed
        )
        lovo_dir = paths.splits_dir / "mnms" / f"lovo_{tv}"
        for name, recs in lovo_splits.items():
            write_manifest_csv(recs, lovo_dir / f"{name}_volumes.csv")
        lovo_summary = build_slice_manifest_and_cache(
            lovo_splits,
            processed_dir=paths.processed_data_dir / "mnms",
            embeddings_dir=paths.embeddings_dir / "mnms",
            splits_out_dir=lovo_dir,
            structure_map=structure_map,
            cache_embeddings=not args.no_cache_embeddings,
        )
        print(f"LOVO ({tv}) summary:", json.dumps(lovo_summary, indent=2))


if __name__ == "__main__":
    main()
