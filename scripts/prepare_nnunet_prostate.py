#!/usr/bin/env python
"""Prepare official nnU-Net v2 Dataset501_ProstateLOSO with exact 6-fold LOSO splits.

Converts corrected prostate NIfTI volumes (read-only source) into nnUNet_raw with
exact binary whole-prostate masks (mask > 0 -> 1) and writes splits_final.json
matching data/splits/prostate/lovo_{SITE}/ verbatim (no patient or site leakage).
"""
from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configs.paths import get_paths
from src.v3.integrity import SITES


def main():
    paths = get_paths()
    raw_base = Path(os.environ.get("nnUNet_raw", Path.home() / "projects/nnunet_data/nnUNet_raw"))
    pre_base = Path(os.environ.get("nnUNet_preprocessed", Path.home() / "projects/nnunet_data/nnUNet_preprocessed"))
    res_base = Path(os.environ.get("nnUNet_results", Path.home() / "projects/nnunet_data/nnUNet_results"))
    ds_dir = raw_base / "Dataset501_ProstateLOSO"
    img_tr = ds_dir / "imagesTr"
    lbl_tr = ds_dir / "labelsTr"
    img_tr.mkdir(parents=True, exist_ok=True)
    lbl_tr.mkdir(parents=True, exist_ok=True)
    pre_base.mkdir(parents=True, exist_ok=True)
    res_base.mkdir(parents=True, exist_ok=True)

    rows = list(csv.DictReader((paths.splits_dir / "prostate/all_116_volumes.csv").open(encoding="utf-8-sig")))
    for r in rows:
        pid = r["patient_id"]
        site = r["vendor"]
        src_img = paths.prostate_corrected_dir / site / Path(r["image_path"]).name
        src_lbl = paths.prostate_corrected_dir / site / Path(r["label_path"]).name
        dst_img = img_tr / f"{pid}_0000.nii.gz"
        dst_lbl = lbl_tr / f"{pid}.nii.gz"
        if not dst_img.is_file():
            nii = nib.load(str(src_img))
            nib.save(nii, str(dst_img))
        if not dst_lbl.is_file():
            lni = nib.load(str(src_lbl))
            arr = (lni.get_fdata(dtype=np.float32) > 0).astype(np.uint8)
            hdr = lni.header.copy()
            hdr.set_data_dtype(np.uint8)
            out = nib.Nifti1Image(arr, lni.affine, header=hdr)
            nib.save(out, str(dst_lbl))

    dataset_json = {
        "channel_names": {"0": "T2MRI"},
        "labels": {"background": 0, "prostate": 1},
        "numTraining": len(rows),
        "file_ending": ".nii.gz",
    }
    (ds_dir / "dataset.json").write_text(json.dumps(dataset_json, indent=2) + "\n")

    # Exact LOSO splits matching data/splits/prostate/lovo_{SITE}/
    # Fold index i holds out SITES[i] completely as 'val' (zero target leakage!).
    splits_final = []
    for site in SITES:
        sd = paths.splits_dir / "prostate" / f"lovo_{site}"
        tr_pids = [x["patient_id"] for x in csv.DictReader((sd / "source_train_volumes.csv").open(encoding="utf-8-sig"))]
        va_pids = [x["patient_id"] for x in csv.DictReader((sd / "source_val_volumes.csv").open(encoding="utf-8-sig"))]
        te_pids = [x["patient_id"] for x in csv.DictReader((sd / "target_test_volumes.csv").open(encoding="utf-8-sig"))]
        assert not (set(tr_pids + va_pids) & set(te_pids))
        splits_final.append({"train": sorted(tr_pids + va_pids), "val": sorted(te_pids)})

    pre_ds = pre_base / "Dataset501_ProstateLOSO"
    pre_ds.mkdir(parents=True, exist_ok=True)
    (pre_ds / "splits_final.json").write_text(json.dumps(splits_final, indent=2) + "\n")
    (ds_dir / "splits_loso_map.json").write_text(json.dumps({str(i): s for i, s in enumerate(SITES)}, indent=2) + "\n")
    print(f"Prepared Dataset501_ProstateLOSO: {len(rows)} volumes, {len(splits_final)} LOSO folds -> {ds_dir}")


if __name__ == "__main__":
    main()
