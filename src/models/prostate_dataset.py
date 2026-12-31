"""Memory-efficient PyTorch Dataset for prostate MRI NIfTI volumes & cached embeddings."""

from __future__ import annotations

import csv
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

from src.models.medsam_loader import preprocess_image_for_medsam, scale_box_to_1024
from src.preprocessing.nifti_utils import normalize_mri_slice, perturb_bounding_box


class ProstateSliceDataset(Dataset):
    """Reads slices on-demand from canonical NIfTI volumes + optional cached embeddings.

    Avoids duplicating thousands of large PNG/NumPy arrays on disk.
    """

    def __init__(
        self,
        slice_manifest_csv: Path | str,
        use_cached_embeddings: bool = True,
        prompt_mode: str = "perturbed",
        target_mask_size: int = 256,
        perturb_frac: float = 0.08,
        seed: int = 42,
        include_mask: bool = True,
    ) -> None:
        if prompt_mode not in ("oracle", "perturbed", "source_predicted"):
            raise ValueError(f"Unsupported prompt_mode: {prompt_mode}")

        self.manifest_path = Path(slice_manifest_csv)
        self.use_cached_embeddings = bool(use_cached_embeddings)
        self.prompt_mode = prompt_mode
        self.target_mask_size = int(target_mask_size)
        self.perturb_frac = float(perturb_frac)
        self.seed = int(seed)
        self.include_mask = bool(include_mask)

        self.rows: List[Dict[str, str]] = []
        with self.manifest_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                self.rows.append(row)

        self._vol_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    def _load_canonical_array(self, path_str: str, is_mask: bool) -> np.ndarray:
        if path_str in self._vol_cache:
            self._vol_cache.move_to_end(path_str)
            return self._vol_cache[path_str]
        arr = nib.as_closest_canonical(nib.load(path_str)).get_fdata(dtype=np.float32)
        if is_mask:
            arr = (arr > 0).astype(np.uint8)
        self._vol_cache[path_str] = arr
        while len(self._vol_cache) > 128:
            self._vol_cache.popitem(last=False)
        return arr

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.rows[idx]
        orig_h = int(row["orig_h"])
        orig_w = int(row["orig_w"])
        z = int(row["slice_idx"])

        if self.prompt_mode == "source_predicted":
            base_box = [
                float(row["pred_box_x1"]),
                float(row["pred_box_y1"]),
                float(row["pred_box_x2"]),
                float(row["pred_box_y2"]),
            ]
        else:
            base_box = [
                float(row["box_x1"]),
                float(row["box_y1"]),
                float(row["box_x2"]),
                float(row["box_y2"]),
            ]

        if self.prompt_mode == "perturbed":
            rng = np.random.default_rng(self.seed + idx)
            box = list(
                perturb_bounding_box(
                    base_box,
                    (orig_h, orig_w),
                    max_shift_frac=self.perturb_frac,
                    max_scale_frac=self.perturb_frac,
                    rng=rng,
                )
            )
        else:
            box = base_box

        box_1024 = torch.from_numpy(scale_box_to_1024(box, orig_h, orig_w)).squeeze(0).float()

        item: Dict[str, Any] = {
            "box_1024": box_1024,
            "patient_id": row["patient_id"],
            "site": row["site"],
            "slice_idx": z,
            "prompt_mode": self.prompt_mode,
            "orig_h": orig_h,
            "orig_w": orig_w,
        }

        if self.include_mask:
            seg_3d = self._load_canonical_array(row["label_path"], is_mask=True)
            mask_2d = seg_3d[:, :, z]
            if mask_2d.shape != (self.target_mask_size, self.target_mask_size):
                mask_2d = cv2.resize(
                    mask_2d,
                    (self.target_mask_size, self.target_mask_size),
                    interpolation=cv2.INTER_NEAREST,
                )
            item["mask"] = torch.from_numpy((mask_2d > 0).astype(np.float32)).unsqueeze(0)

        emb_path = row.get("embedding_path", "")
        if self.use_cached_embeddings and emb_path and Path(emb_path).is_file():
            item["image_embedding"] = torch.load(
                emb_path, map_location="cpu", weights_only=True
            ).float()
        else:
            img_3d = self._load_canonical_array(row["image_path"], is_mask=False)
            sl = normalize_mri_slice(img_3d[:, :, z], as_uint8=True)
            img_1024, _ = preprocess_image_for_medsam(sl, cast_uint8=True)
            item["image_1024"] = img_1024.squeeze(0)

        return item
