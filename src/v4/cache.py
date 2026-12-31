"""V4 provenance-verified read-only union embedding cache (reuses v3-003 frozen ViT-B).

Reuses the 3,820/3,887 frozen ViT-B float16 embeddings already cached across
v3-003/HK and v3-003/BIDMC (read-only; NEVER mutates v3-003). Encodes only missing
slices (67/3,887) into a separate runs/v4_embeddings/ directory using the exact
same skimage preprocessing and MedSAM foundation weights.

Scientific integrity:
  The ViT-B image encoder is strictly frozen and receives ONLY unlabeled MRI images.
  No target labels, adapters, or locator outputs enter the embedding cache.
  Every reused embedding is verified against image_sha256, foundation_sha256, slice,
  shape, dtype, preprocess, and sidecar artifact_sha256 (verified once per process).
"""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from src.models.medsam_loader import preprocess_image_for_medsam
from src.preprocessing.nifti_utils import normalize_mri_slice
from src.v3.integrity import read_json, seal, sha256, sidecar

EXPECTED_PREPROCESS = "p0.5-99.5 uint8; canonical; 1024 bicubic"


class UnionEmbeddingCache:
    """Read-only verified reuse of frozen v3-003 embeddings + isolated V4 miss store."""

    def __init__(
        self,
        readonly_roots: Sequence[Path],
        miss_root: Path,
        foundation_sha256: str,
        model=None,
        device: Optional[torch.device] = None,
    ) -> None:
        self.readonly_roots = [Path(r) for r in readonly_roots]
        self.miss_root = Path(miss_root)
        self.foundation_sha256 = foundation_sha256
        self.model = model
        self.device = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self._verified: Dict[str, Path] = {}  # key: f"{pid}:{z}" -> verified path
        self.stats = {"reused_hits": 0, "miss_hits": 0, "encoded_new": 0}

    def _check_file(self, path: Path, image_hash: str, pid: str, site: str, z: int, shape) -> bool:
        sc = sidecar(path)
        if not (path.is_file() and sc.is_file()):
            return False
        meta = read_json(sc)
        ident = meta.get("identity", {})
        if ident.get("foundation_sha256") != self.foundation_sha256:
            raise ValueError(f"Foundation SHA mismatch in cached embedding: {path}")
        if ident.get("image_sha256") != image_hash:
            raise ValueError(f"Image SHA mismatch in cached embedding: {path}")
        if ident.get("patient_id") != pid or ident.get("site") != site or int(ident.get("slice", -1)) != int(z):
            raise ValueError(f"Patient/site/slice mismatch in cached embedding: {path}")
        if list(ident.get("shape", [])) != list(shape) or ident.get("dtype") != "float16":
            raise ValueError(f"Shape/dtype mismatch in cached embedding: {path}")
        if ident.get("preprocess") != EXPECTED_PREPROCESS:
            raise ValueError(f"Preprocess mismatch in cached embedding: {path}")
        if meta.get("artifact_sha256") != sha256(path):
            raise ValueError(f"Corrupted embedding artifact: {path}")
        return True

    def _find_verified(self, record: dict, vol, z: int, image_hash: str) -> Optional[Path]:
        key = f"{record['patient_id']}:{int(z)}"
        if key in self._verified:
            return self._verified[key]
        pid = record["patient_id"]
        site = record["site"]
        shp = list(vol.shape)
        # Check isolated V4 miss store first, then read-only v3-003 roots
        candidates: List[Tuple[str, Path]] = [("miss", self.miss_root / pid / f"{z:04d}.pt")]
        for rr in self.readonly_roots:
            candidates.append(("ro", rr / "source" / pid / f"{z:04d}.pt"))
            candidates.append(("ro", rr / "target" / pid / f"{z:04d}.pt"))
        for kind, p in candidates:
            if p.is_file() and sidecar(p).is_file():
                if self._check_file(p, image_hash, pid, site, z, shp):
                    self._verified[key] = p
                    if kind == "ro":
                        self.stats["reused_hits"] += 1
                    else:
                        self.stats["miss_hits"] += 1
                    return p
        return None

    def get(self, record: dict, vol, z: int, image_hash: str, *, allow_encode: bool = True) -> torch.Tensor:
        p = self._find_verified(record, vol, z, image_hash)
        if p is None:
            if not allow_encode or self.model is None:
                raise FileNotFoundError(f"Missing verified embedding for {record['patient_id']} z={z}")
            p = self.miss_root / record["patient_id"] / f"{z:04d}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            if shutil.disk_usage(p.parent).free < 2 * 1024 ** 3:
                raise RuntimeError("Stop: less than 2 GiB free")
            image, _ = preprocess_image_for_medsam(normalize_mri_slice(vol[:, :, z]))
            with torch.no_grad(), torch.autocast(device_type=self.device.type, enabled=self.device.type == "cuda"):
                x = self.model.encode_image(image.to(self.device)).detach().cpu().half()
            if not torch.isfinite(x).all():
                raise ValueError("Nonfinite encoded embedding")
            tmp = p.with_name(".tmp-" + p.name)
            torch.save(x, tmp)
            os.replace(tmp, p)
            ident = {
                "schema": 4,
                "foundation_sha256": self.foundation_sha256,
                "image_sha256": image_hash,
                "patient_id": record["patient_id"],
                "site": record["site"],
                "slice": int(z),
                "shape": list(vol.shape),
                "dtype": "float16",
                "preprocess": EXPECTED_PREPROCESS,
                "origin": "v4_missing_fill",
            }
            seal(p, ident)
            self._verified[f"{record['patient_id']}:{int(z)}"] = p
            self.stats["encoded_new"] += 1
        x = torch.load(p, map_location="cpu", weights_only=True)
        if not isinstance(x, torch.Tensor) or tuple(x.shape) != (1, 256, 64, 64) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid cached embedding tensor: {p}")
        return x.float().to(self.device)
