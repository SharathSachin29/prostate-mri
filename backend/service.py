"""Backend service orchestrating MedSAM inference, TTA, safety, uploads, and logs."""

from __future__ import annotations

import base64
import csv
import io
import json
import re
import shutil
import sys
import threading
import time
import uuid
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import nibabel as nib
import numpy as np
import torch
from PIL import Image

from configs.paths import get_paths
from src.adaptation import EpisodicTTAAdapter, TTAConfig
from src.evaluation import load_adapter_weights
from src.models import (
    EXPECTED_MEDSAM_VIT_B_SIZE,
    SafeMedSAMModel,
    load_medsam_model,
    preprocess_image_for_medsam,
    scale_box_to_1024,
)
from src.preprocessing import extract_cardiac_phase, load_nifti_volume, normalize_mri_slice
from src.safety import SafetyGate, SafetyThresholds
from src.safety.gate_v2 import (
    CALIBRATION_V2_VERSION,
    CatastropheGuardGate,
    CatastropheThresholds,
    RiskAwareSafetyGateV2,
    RiskModelV2Config,
    check_adapter_params_finite,
    compute_safety_indicators_v2,
    load_calibration_json,
)

from .schemas import (
    DatasetEntry,
    DatasetsResponse,
    ExperimentRecordSchema,
    HealthResponse,
    ImageMetadataResponse,
    MetricsOverviewResponse,
    ModelEntry,
    ModelsResponse,
    SafetyDecisionSchema,
    SafetyEventRecord,
    SafetyThresholdsSchema,
    SegmentationRequest,
    SegmentationResponse,
    SliceResponse,
    SystemInfoResponse,
    TTAStepMetric,
)

SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
ALLOWED_EXTS = (".png", ".jpg", ".jpeg", ".nii", ".nii.gz")
MAX_UPLOAD_BYTES = 128 * 1024 * 1024  # 128 MiB cap for safe local uploads


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _array_to_base64_png(arr: np.ndarray) -> str:
    img = Image.fromarray(arr.astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _mask_to_base64_png(mask: np.ndarray) -> str:
    return _array_to_base64_png(((mask > 0).astype(np.uint8) * 255))


class SafeMedSAMBackendService:
    """Thread-safe local service for SAFE-MedSAM API endpoints."""

    def __init__(self) -> None:
        self.paths = get_paths()
        self.uploads_dir = self.paths.project_root / "data" / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.paths.logs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._medsam_model: Optional[torch.nn.Module] = None
        self._image_registry: Dict[str, Dict[str, Any]] = {}
        self._safety_thresholds = SafetyThresholdsSchema()

        self._safety_log_path = self.paths.logs_dir / "api_safety_events.json"
        self._exp_log_path = self.paths.logs_dir / "api_experiments.json"
        self._register_demo_image()

    def _register_demo_image(self) -> None:
        demo_path = self.paths.project_root / "data" / "demo" / "img_demo.png"
        if demo_path.is_file():
            with Image.open(demo_path) as im:
                w, h = im.size
            self._image_registry["demo"] = {
                "image_id": "demo",
                "filename": "img_demo.png",
                "path": demo_path,
                "width": w,
                "height": h,
                "num_slices": 1,
                "num_phases": 1,
                "is_nifti": False,
                "is_demo": True,
                "voxel_spacing": None,
                "orientation": None,
                "default_box": [95, 255, 190, 350],
                "note": "MedSAM CT liver demo image — not a cardiac MRI scan.",
            }

    def _read_json_list(self, path: Path) -> List[Dict[str, Any]]:
        if not path.is_file():
            return []
        try:
            with path.open("r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _append_json_list(self, path: Path, entry: Dict[str, Any], limit: int = 200) -> None:
        items = self._read_json_list(path)
        items.insert(0, entry)
        items = items[:limit]
        with path.open("w", encoding="utf-8") as f:
            json.dump(items, f, indent=2)

    def _checkpoint_status(self) -> Tuple[bool, Optional[int]]:
        ckpt = self.paths.medsam_checkpoint
        if ckpt.is_file():
            return True, ckpt.stat().st_size
        return False, None

    def _trained_adapter_path(self) -> Optional[Path]:
        cand = self.paths.checkpoints_dir / "adapter_best.pth"
        return cand if cand.is_file() else None

    def _ensure_medsam_loaded(self) -> torch.nn.Module:
        with self._lock:
            if self._medsam_model is None:
                self._medsam_model = load_medsam_model(freeze_all=True)
            return self._medsam_model

    def get_health(self) -> HealthResponse:
        ckpt_ok, ckpt_size = self._checkpoint_status()
        return HealthResponse(
            status="ok",
            service="SAFE-MedSAM API",
            timestamp_utc=_utc_now(),
            checkpoint_available=bool(ckpt_ok and ckpt_size == EXPECTED_MEDSAM_VIT_B_SIZE),
            trained_adapter_available=self._trained_adapter_path() is not None,
            cuda_available=torch.cuda.is_available(),
        )

    def get_system_info(self) -> SystemInfoResponse:
        cuda_ok = torch.cuda.is_available()
        gpu_name = None
        gpu_total = None
        gpu_alloc = None
        gpu_free = None
        if cuda_ok:
            gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            gpu_total = round(total_b / (1024**2), 1)
            gpu_free = round(free_b / (1024**2), 1)
            gpu_alloc = round(torch.cuda.memory_allocated(0) / (1024**2), 1)

        disk = shutil.disk_usage(self.paths.project_root)
        adapter_ok = self._trained_adapter_path() is not None
        prostate_dir = (
            self.paths.prostate_corrected_dir
            if self.paths.prostate_corrected_dir.is_dir()
            else self.paths.prostate_raw_dir
        )
        prostate_count = len(list(prostate_dir.rglob("*.nii*"))) if prostate_dir.is_dir() else 0
        mnms_count = len(list((self.paths.raw_data_dir / "mnms").rglob("*.nii*"))) if (self.paths.raw_data_dir / "mnms").exists() else 0
        dataset_count = prostate_count + mnms_count
        if adapter_ok and dataset_count > 0:
            stage = f"Source adapter trained ({prostate_count} prostate NIfTI files validated) — ready for cross-site evaluation"
        elif prostate_count > 0:
            stage = f"SAML multi-site prostate MRI validated ({prostate_count} NIfTI files) — preparing/training source adapter"
        elif mnms_count > 0:
            stage = "Dataset available — ready for preprocessing & adapter training"
        else:
            stage = "Engineering infrastructure verified — awaiting dataset download"

        return SystemInfoResponse(
            python_version=sys.version.split()[0],
            pytorch_version=torch.__version__,
            cuda_available=cuda_ok,
            cuda_version=torch.version.cuda,
            gpu_name=gpu_name,
            gpu_total_mb=gpu_total,
            gpu_allocated_mb=gpu_alloc,
            gpu_free_mb=gpu_free,
            disk_free_gb=round(disk.free / (1024**3), 2),
            active_workspace=str(self.paths.project_root),
            research_stage=stage,
        )

    def get_models(self) -> ModelsResponse:
        ckpt_ok, ckpt_size = self._checkpoint_status()
        ckpt_valid = bool(ckpt_ok and ckpt_size == EXPECTED_MEDSAM_VIT_B_SIZE)
        adapter_path = self._trained_adapter_path()
        adapter_ok = adapter_path is not None

        models = [
            ModelEntry(
                id="B0",
                name="MedSAM Zero-Shot (ViT-B)",
                status="available" if ckpt_valid else "unavailable",
                description="Frozen pretrained MedSAM ViT-B foundation model without adaptation.",
                trainable_params=0,
                total_params=93735472,
                checkpoint_path=str(self.paths.medsam_checkpoint) if ckpt_valid else None,
                reason=None if ckpt_valid else "Pretrained medsam_vit_b.pth missing or incomplete.",
            ),
            ModelEntry(
                id="B1",
                name="Source-Trained Adapter (Fine-tuned Adapter)",
                status="available" if (ckpt_valid and adapter_ok) else "unavailable",
                description="Frozen MedSAM + ResidualBottleneckAdapter (dim=64) trained on source-site MRI.",
                trainable_params=70208,
                total_params=93805680,
                checkpoint_path=str(adapter_path) if adapter_path else None,
                reason=None if adapter_ok else "No trained checkpoints/adapter_best.pth yet. Demo mode uses identity-init adapter.",
            ),
            ModelEntry(
                id="B2",
                name="MedSAM + Entropy Minimization TTA",
                status="available" if ckpt_valid else "unavailable",
                description="Episodic TENT-style binary entropy minimization on adapter parameters.",
                trainable_params=70208,
                total_params=93805680,
                reason=None if ckpt_valid else "Requires base MedSAM checkpoint.",
            ),
            ModelEntry(
                id="B3",
                name="MedSAM + Prompt Consistency TTA",
                status="available" if ckpt_valid else "unavailable",
                description="Label-free prediction consistency across perturbed bounding-box prompts.",
                trainable_params=70208,
                total_params=93805680,
                reason=None if ckpt_valid else "Requires base MedSAM checkpoint.",
            ),
            ModelEntry(
                id="B4",
                name="MedSAM + Combined TTA (Ungated)",
                status="available" if ckpt_valid else "unavailable",
                description="Combined entropy minimization and prompt consistency without safety gate.",
                trainable_params=70208,
                total_params=93805680,
                reason=None if ckpt_valid else "Requires base MedSAM checkpoint.",
            ),
            ModelEntry(
                id="B5",
                name="SAFE-MedSAM V1 (Safety Gate + Rollback)",
                status="available" if ckpt_valid else "unavailable",
                description="Combined label-free TTA with V1 conjunctive safety gate and exact state rollback.",
                trainable_params=70208,
                total_params=93805680,
                checkpoint_path=str(adapter_path) if adapter_path else None,
                reason=None if ckpt_valid else "Requires base MedSAM checkpoint.",
            ),
            ModelEntry(
                id="B6",
                name="SAFE-MedSAM V1 Gate + Full Balanced Calibration (B6)",
                status="available" if (ckpt_valid and (self.paths.project_root / "configs" / "calibration_v2_HK.json").is_file()) else "unavailable",
                description="V1 conjunctive gate recalibrated on all 259 balanced source_val slices (5 sites, 15 patients).",
                trainable_params=70208,
                total_params=93805680,
                checkpoint_path=str(adapter_path) if adapter_path else None,
            ),
            ModelEntry(
                id="B7",
                name="Hard Catastrophe Guards Only (B7)",
                status="available" if (ckpt_valid and (self.paths.project_root / "configs" / "calibration_v2_HK.json").is_file()) else "unavailable",
                description="Rejects only numerical non-finiteness, collapse, explosion, or catastrophic drift (preserves empty-to-empty).",
                trainable_params=70208,
                total_params=93805680,
                checkpoint_path=str(adapter_path) if adapter_path else None,
            ),
            ModelEntry(
                id="B8",
                name="SAFE-MedSAM V2 (Frozen Source-Calibrated Risk Gate)",
                status="available" if (ckpt_valid and (self.paths.project_root / "configs" / "calibration_v2_HK.json").is_file()) else "unavailable",
                description="Hard catastrophe guards + source-only LOSO-selected interpretable risk gate (calibration_v2_HK.json).",
                trainable_params=70208,
                total_params=93805680,
                checkpoint_path=str(adapter_path) if adapter_path else None,
            ),
            ModelEntry(
                id="full_finetune",
                name="Full Fine-Tuned MedSAM",
                status="not_implemented",
                description="Full-backbone MedSAM fine-tuning baseline (deferred beyond 6 GB VRAM scope).",
                reason="Deferred research baseline — not implemented.",
            ),
            ModelEntry(
                id="nnunet",
                name="nnU-Net",
                status="not_implemented",
                description="Fully supervised nnU-Net reference baseline.",
                reason="Deferred research baseline — not implemented.",
            ),
        ]

        return ModelsResponse(
            base_checkpoint_exists=ckpt_ok,
            base_checkpoint_size_bytes=ckpt_size,
            base_checkpoint_expected_bytes=EXPECTED_MEDSAM_VIT_B_SIZE,
            trained_adapter_exists=adapter_ok,
            models=models,
        )

    def _inspect_dataset_entry(
        self, ds_id: str, name: str, raw_subdir: Path, instructions: str
    ) -> DatasetEntry:
        niftis = (
            sorted(
                p
                for p in raw_subdir.rglob("*")
                if p.name.endswith(".nii") or p.name.endswith(".nii.gz")
            )
            if raw_subdir.is_dir()
            else []
        )
        patients: List[Dict[str, Any]] = []
        vendors = set()
        centers = set()

        # Read real manifest CSV if prepared (prefer active lovo_HK for prostate to avoid 6x duplicate rows)
        splits: Dict[str, int] = {}
        split_base = self.paths.splits_dir / ds_id
        if split_base.is_dir():
            seen_patients = set()
            vol_csvs = sorted(split_base.rglob("*_volumes.csv"))
            for csv_p in vol_csvs:
                with csv_p.open("r", encoding="utf-8", newline="") as f:
                    rows = list(csv.DictReader(f))
                splits[f"{csv_p.parent.name}/{csv_p.stem}"] = len(rows)
            # Populate patient table from primary fold (lovo_HK if present, else first fold)
            primary_fold = split_base / "lovo_HK"
            table_csvs = (
                sorted(primary_fold.glob("*_volumes.csv"))
                if primary_fold.is_dir()
                else vol_csvs[:3]
            )
            for csv_p in table_csvs:
                with csv_p.open("r", encoding="utf-8", newline="") as f:
                    for r in csv.DictReader(f):
                        if r.get("vendor"):
                            vendors.add(r["vendor"])
                        if r.get("center"):
                            centers.add(r["center"])
                        key = (r.get("patient_id", ""), r.get("phase", ""))
                        if key not in seen_patients:
                            seen_patients.add(key)
                            patients.append(
                                {
                                    "patient_id": r.get("patient_id", ""),
                                    "vendor": r.get("vendor", ""),
                                    "center": r.get("center", ""),
                                    "phase": r.get("phase", ""),
                                    "split": csv_p.stem.replace("_volumes", ""),
                                }
                            )

        # Also inspect any metadata CSV inside raw_subdir
        if raw_subdir.is_dir() and not patients:
            for csv_p in sorted(raw_subdir.rglob("*.csv"))[:3]:
                try:
                    with csv_p.open("r", encoding="utf-8", newline="") as f:
                        for idx, row in enumerate(csv.DictReader(f)):
                            if idx >= 200:
                                break
                            v = row.get("Vendor") or row.get("vendor") or ""
                            c = row.get("Centre") or row.get("Center") or row.get("center") or ""
                            pid = row.get("External code") or row.get("patient_id") or row.get("ID") or f"Row_{idx}"
                            if v:
                                vendors.add(v)
                            if c:
                                centers.add(c)
                            patients.append({"patient_id": pid, "vendor": v, "center": c, "phase": "raw", "split": "unsplit"})
                except Exception:
                    pass

        status = "available" if niftis else "unavailable"
        unique_pids = {p["patient_id"] for p in patients if p.get("patient_id")}
        return DatasetEntry(
            id=ds_id,
            name=name,
            status=status,
            local_dir=str(raw_subdir),
            nifti_count=len(niftis),
            patient_count=len(unique_pids),
            vendors=sorted(vendors),
            centers=sorted(centers),
            splits=splits,
            instructions=None if niftis else instructions,
            patients=patients,
        )

    def get_datasets(self) -> DatasetsResponse:
        prostate_dir = (
            self.paths.prostate_corrected_dir
            if self.paths.prostate_corrected_dir.is_dir()
            else self.paths.prostate_raw_dir
        )
        prostate = self._inspect_dataset_entry(
            "prostate",
            "SAML Multi-Site Prostate MRI (BIDMC, BMC, HK, I2CVB, RUNMC, UCL)",
            prostate_dir,
            "Place public multi-site prostate NIfTI volumes under data/raw/prostate/.",
        )
        mnms = self._inspect_dataset_entry(
            "mnms",
            "M&Ms — Multi-Centre, Multi-Vendor & Multi-Disease Cardiac MRI",
            self.paths.raw_data_dir / "mnms",
            "Register at https://www.ub.edu/mnms/ and extract NIfTI scans into /home/sharath_sachin_s/projects/MedSAM-TTA/research_data/raw/mnms/.",
        )
        mnms2 = self._inspect_dataset_entry(
            "mnms2",
            "M&Ms-2 — Multi-Disease, Multi-View & Multi-Center Cardiac MRI",
            self.paths.raw_data_dir / "mnms2",
            "Future extension dataset. Register at https://www.ub.edu/mnms-2/ and place under raw/mnms2/ when ready.",
        )
        return DatasetsResponse(datasets=[prostate, mnms, mnms2])

    def _validate_image_id(self, image_id: str) -> Dict[str, Any]:
        if not SAFE_ID_RE.match(image_id):
            raise ValueError("Invalid image_id format.")
        if image_id == "demo" and "demo" not in self._image_registry:
            self._register_demo_image()
        if image_id not in self._image_registry:
            raise FileNotFoundError(f"Unknown image_id: {image_id}")
        return self._image_registry[image_id]

    def get_image_metadata(self, image_id: str) -> ImageMetadataResponse:
        meta = self._validate_image_id(image_id)
        return ImageMetadataResponse(
            image_id=meta["image_id"],
            filename=meta["filename"],
            width=meta["width"],
            height=meta["height"],
            num_slices=meta["num_slices"],
            num_phases=meta["num_phases"],
            is_nifti=meta["is_nifti"],
            is_demo=meta["is_demo"],
            voxel_spacing=meta["voxel_spacing"],
            orientation=meta["orientation"],
            default_box=meta.get("default_box"),
            note=meta.get("note"),
        )

    def _extract_2d_slice(
        self, meta: Dict[str, Any], phase_idx: int, slice_idx: int
    ) -> np.ndarray:
        path = Path(meta["path"])
        if meta["is_nifti"]:
            vol = load_nifti_volume(path, canonical=True)
            p_idx = min(max(0, phase_idx), max(0, meta["num_phases"] - 1))
            vol_3d = extract_cardiac_phase(vol.data, p_idx if vol.data.ndim == 4 else None)
            z = min(max(0, slice_idx), vol_3d.shape[2] - 1)
            return normalize_mri_slice(vol_3d[:, :, z], as_uint8=True)
        with Image.open(path) as im:
            return np.asarray(im.convert("L"))

    def get_image_slice(
        self, image_id: str, phase_idx: int = 0, slice_idx: int = 0
    ) -> SliceResponse:
        meta = self._validate_image_id(image_id)
        arr = self._extract_2d_slice(meta, phase_idx=phase_idx, slice_idx=slice_idx)
        h, w = arr.shape[:2]
        return SliceResponse(
            image_id=image_id,
            phase_idx=min(max(0, phase_idx), max(0, meta["num_phases"] - 1)),
            slice_idx=min(max(0, slice_idx), max(0, meta["num_slices"] - 1)),
            width=w,
            height=h,
            image_base64_png=_array_to_base64_png(arr),
        )

    def save_upload(self, filename: str, content: bytes) -> ImageMetadataResponse:
        if len(content) == 0 or len(content) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Upload size must be between 1 byte and {MAX_UPLOAD_BYTES} bytes.")
        clean_name = Path(filename).name
        lower = clean_name.lower()
        ext = next((e for e in ALLOWED_EXTS if lower.endswith(e)), None)
        if ext is None:
            raise ValueError(f"Unsupported file type. Allowed: {ALLOWED_EXTS}")

        img_id = uuid.uuid4().hex[:16]
        dest = (self.uploads_dir / f"{img_id}{ext}").resolve()
        if not str(dest).startswith(str(self.uploads_dir.resolve())):
            raise ValueError("Invalid upload destination path.")
        dest.write_bytes(content)

        if ext in (".nii", ".nii.gz"):
            vol = load_nifti_volume(dest, canonical=True)
            num_phases = int(vol.data.shape[3]) if vol.data.ndim == 4 else 1
            num_slices = int(vol.data.shape[2]) if vol.data.ndim >= 3 else 1
            h, w = int(vol.data.shape[0]), int(vol.data.shape[1])
            spacing = [round(float(x), 4) for x in vol.voxel_spacing]
            orient = list(vol.canonical_axcodes)
            is_nifti = True
        else:
            with Image.open(dest) as im:
                im.verify()
            with Image.open(dest) as im:
                w, h = im.size
            num_phases, num_slices = 1, 1
            spacing, orient, is_nifti = None, None, False

        meta = {
            "image_id": img_id,
            "filename": clean_name,
            "path": dest,
            "width": w,
            "height": h,
            "num_slices": num_slices,
            "num_phases": num_phases,
            "is_nifti": is_nifti,
            "is_demo": False,
            "voxel_spacing": spacing,
            "orientation": orient,
            "default_box": [w // 4, h // 4, (3 * w) // 4, (3 * h) // 4],
            "note": None,
        }
        self._image_registry[img_id] = meta
        return self.get_image_metadata(img_id)

    def run_segmentation(self, req: SegmentationRequest) -> SegmentationResponse:
        meta = self._validate_image_id(req.image_id)
        ckpt_ok, ckpt_size = self._checkpoint_status()
        if not (ckpt_ok and ckpt_size == EXPECTED_MEDSAM_VIT_B_SIZE):
            raise RuntimeError("MedSAM checkpoint is missing or incomplete; cannot run real inference.")

        trained_adapter = self._trained_adapter_path()
        if req.method == "B1" and trained_adapter is None and not req.allow_demo_adapter:
            raise RuntimeError("Trained source adapter checkpoint (adapter_best.pth) is not available yet.")

        img_2d = self._extract_2d_slice(meta, req.phase_idx, req.slice_idx)
        h, w = img_2d.shape[:2]

        medsam = self._ensure_medsam_loaded()
        device = next(medsam.parameters()).device

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(device)

        b0_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
        work_model = SafeMedSAMModel(medsam, bottleneck_dim=64)
        if trained_adapter is not None:
            load_adapter_weights(work_model, trained_adapter)

        is_demo_run = bool(meta["is_demo"] or trained_adapter is None)
        demo_label = (
            "DEMONSTRATION ONLY — NOT A REAL MODEL RESULT"
            if is_demo_run
            else None
        )

        img_1024, (orig_h, orig_w) = preprocess_image_for_medsam(img_2d, cast_uint8=True)
        box_1024 = scale_box_to_1024(req.box, orig_h, orig_w)
        box_t = torch.from_numpy(box_1024).to(device)

        t0 = time.perf_counter()
        with torch.no_grad():
            emb = work_model.encode_image(img_1024.to(device))
            b0_logits = b0_model.forward_from_embeddings(
                emb, box_t, output_size=(orig_h, orig_w)
            )["logits"]
            b0_mask = (torch.sigmoid(b0_logits).squeeze().cpu().numpy() > 0.5).astype(np.uint8)

            if trained_adapter is not None:
                b1_logits = work_model.forward_from_embeddings(
                    emb, box_t, output_size=(orig_h, orig_w)
                )["logits"]
                b1_mask = (torch.sigmoid(b1_logits).squeeze().cpu().numpy() > 0.5).astype(np.uint8)
            else:
                b1_mask = b0_mask.copy()
        inf_sec = time.perf_counter() - t0

        loss_history: List[TTAStepMetric] = []
        adapt_sec = 0.0
        adapted_mask: Optional[np.ndarray] = None
        final_mask: np.ndarray = b0_mask if req.method == "B0" else b1_mask

        if req.method in ("B2", "B3", "B4", "B5", "B6", "B7", "B8"):
            lam_e = req.lambda_entropy if req.method in ("B2", "B4", "B5", "B6", "B7", "B8") else 0.0
            lam_c = req.lambda_consistency if req.method in ("B3", "B4", "B5", "B6", "B7", "B8") else 0.0
            tta = EpisodicTTAAdapter(
                work_model,
                TTAConfig(
                    num_steps=req.tta_steps,
                    lr=req.tta_lr,
                    lambda_entropy=lam_e,
                    lambda_consistency=lam_c,
                    episodic=req.episodic,
                ),
            )
            t_a0 = time.perf_counter()
            tta_res = tta.adapt_case(
                emb,
                box_1024.squeeze(0).tolist(),
                output_size=(orig_h, orig_w),
            )
            adapt_sec = time.perf_counter() - t_a0
            adapted_mask = tta_res["post_mask"]
            loss_history = [TTAStepMetric(**row) for row in tta_res["loss_history"]]

            if req.method == "B5":
                th = SafetyThresholds(**self._safety_thresholds.model_dump())
                gate = SafetyGate(th)
                gated = gate.apply(tta, tta_res)
                final_mask = gated["final_mask"]
                dec = gated["decision"]
                dec_status = (
                    "rolled_back"
                    if dec.rolled_back
                    else ("accepted" if dec.accepted else "rejected")
                )
                v1_risk = float(dec.indicators.get("relative_fg_change", 0.0)) + (
                    1.0 - float(dec.indicators.get("pre_post_dice", 1.0))
                )
                safety_schema = SafetyDecisionSchema(
                    status=dec_status,
                    accepted=dec.accepted,
                    rolled_back=dec.rolled_back,
                    reasons=dec.reasons,
                    indicators=dec.indicators,
                    risk_score=round(v1_risk, 6),
                    calibration_version="v1_default",
                )
            elif req.method in ("B6", "B7", "B8"):
                cal_file = self.paths.project_root / "configs" / "calibration_v2_HK.json"
                if not cal_file.is_file():
                    raise RuntimeError("Missing configs/calibration_v2_HK.json for V2 safety gate.")
                cal = load_calibration_json(cal_file)
                sp = cal["source_predicted"]
                losses_fin = (
                    all(np.isfinite(x["total_loss"]) for x in tta_res["loss_history"])
                    if tta_res["loss_history"]
                    else False
                )
                params_fin = check_adapter_params_finite(work_model)
                ind_v2 = compute_safety_indicators_v2(
                    pre_probs=tta_res["pre_probs"],
                    post_probs=tta_res["post_probs"],
                    pre_entropy=tta_res["pre_entropy"],
                    post_entropy=tta_res["post_entropy"],
                    pre_prompt_consistency_l2=float("nan"),
                    post_prompt_consistency_l2=tta_res["post_prompt_consistency_l2"],
                    adapter_l2_drift=tta_res["adapter_l2_drift"],
                    is_finite=tta_res["is_finite"],
                    losses_finite=losses_fin,
                    has_invalid_adapter_params=not params_fin,
                )
                if req.method == "B6":
                    gated = SafetyGate(SafetyThresholds(**sp["B6_thresholds"])).apply(tta, tta_res)
                    risk_val = float(ind_v2.relative_fg_change + (1.0 - ind_v2.pre_post_dice))
                elif req.method == "B7":
                    gated = CatastropheGuardGate(CatastropheThresholds(**sp["B7_thresholds"])).apply(
                        tta, tta_res, ind_v2
                    )
                    risk_val = float(ind_v2.adapter_l2_drift)
                else:
                    raw_b8 = sp["B8_config"]
                    b8_cfg = RiskModelV2Config(
                        feature_names=list(raw_b8["feature_names"]),
                        means=[float(x) for x in raw_b8["means"]],
                        stds=[float(x) for x in raw_b8["stds"]],
                        weights=[float(x) for x in raw_b8["weights"]],
                        intercept=float(raw_b8["intercept"]),
                        risk_threshold=float(raw_b8["risk_threshold"]),
                        model_type=str(raw_b8["model_type"]),
                        catastrophe=CatastropheThresholds(**raw_b8["catastrophe"]),
                        calibration_version=str(raw_b8["calibration_version"]),
                    )
                    gated = RiskAwareSafetyGateV2(b8_cfg).apply(tta, tta_res, ind_v2)
                    risk_val = float(gated["risk_score"])
                final_mask = gated["final_mask"]
                dec = gated["decision"]
                dec_status = (
                    "rolled_back"
                    if dec.rolled_back
                    else ("accepted" if dec.accepted else "rejected")
                )
                safety_schema = SafetyDecisionSchema(
                    status=dec_status,
                    accepted=dec.accepted,
                    rolled_back=dec.rolled_back,
                    reasons=dec.reasons,
                    indicators=dec.indicators,
                    risk_score=round(risk_val, 6) if np.isfinite(risk_val) else None,
                    calibration_version=str(cal.get("calibration_version", CALIBRATION_V2_VERSION)),
                )
            else:
                final_mask = adapted_mask
                safety_schema = SafetyDecisionSchema(
                    status="not_evaluated",
                    accepted=True,
                    rolled_back=False,
                    reasons=["safety_gate_disabled_for_method"],
                    indicators={
                        "pre_entropy": tta_res["pre_entropy"],
                        "post_entropy": tta_res["post_entropy"],
                        "post_prompt_consistency_l2": tta_res["post_prompt_consistency_l2"],
                        "adapter_l2_drift": tta_res["adapter_l2_drift"],
                        "is_finite": tta_res["is_finite"],
                    },
                )
            tta.reset_to_source()
        else:
            safety_schema = SafetyDecisionSchema(
                status="demonstration_only" if is_demo_run else "not_evaluated",
                accepted=True,
                rolled_back=False,
                reasons=["baseline_without_tta"],
                indicators={},
            )

        gpu_mb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**2), 1)
            if torch.cuda.is_available()
            else None
        )

        exp_id = f"run_{uuid.uuid4().hex[:10]}"
        event = SafetyEventRecord(
            event_id=f"evt_{uuid.uuid4().hex[:8]}",
            timestamp_utc=_utc_now(),
            image_id=req.image_id,
            method=req.method,
            is_demonstration=is_demo_run,
            decision=safety_schema,
        )
        self._append_json_list(self._safety_log_path, event.model_dump())

        exp_rec = ExperimentRecordSchema(
            experiment_id=exp_id,
            timestamp_utc=_utc_now(),
            dataset="Demo Image" if meta["is_demo"] else "Uploaded Scan",
            model=req.method,
            vendor="Unknown / Interactive",
            status="completed",
            is_demonstration=is_demo_run,
            config=req.model_dump(),
            metrics={
                "inference_sec": round(inf_sec, 4),
                "adaptation_sec": round(adapt_sec, 4),
                "gpu_memory_mb": gpu_mb,
            },
            safety_decision=safety_schema,
            output_files=[],
        )
        self._append_json_list(self._exp_log_path, exp_rec.model_dump())

        return SegmentationResponse(
            experiment_id=exp_id,
            status="completed",
            is_demonstration=is_demo_run,
            demonstration_label=demo_label,
            method=req.method,
            image_id=req.image_id,
            width=w,
            height=h,
            box=req.box,
            b0_mask_base64_png=_mask_to_base64_png(b0_mask),
            b1_mask_base64_png=_mask_to_base64_png(b1_mask),
            adapted_mask_base64_png=(
                _mask_to_base64_png(adapted_mask) if adapted_mask is not None else None
            ),
            final_mask_base64_png=_mask_to_base64_png(final_mask),
            loss_history=loss_history,
            safety_decision=safety_schema,
            inference_sec=round(inf_sec, 4),
            adaptation_sec=round(adapt_sec, 4),
            gpu_memory_mb=gpu_mb,
            trainable_params=0 if req.method == "B0" else 70208,
            message="Completed MedSAM inference"
            + (" (demonstration mode)" if is_demo_run else ""),
        )

    def get_safety_events(self) -> List[SafetyEventRecord]:
        return [SafetyEventRecord(**r) for r in self._read_json_list(self._safety_log_path)]

    def get_safety_thresholds(self) -> SafetyThresholdsSchema:
        return self._safety_thresholds

    def update_safety_thresholds(self, th: SafetyThresholdsSchema) -> SafetyThresholdsSchema:
        self._safety_thresholds = th
        return self._safety_thresholds

    def get_experiments(self) -> List[ExperimentRecordSchema]:
        return [ExperimentRecordSchema(**r) for r in self._read_json_list(self._exp_log_path)]

    def get_metrics_overview(self) -> MetricsOverviewResponse:
        training_rows: List[Dict[str, Any]] = []
        hist_csv = self.paths.checkpoints_dir / "training_history.csv"
        if hist_csv.is_file():
            with hist_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    training_rows.append(
                        {
                            k: (float(v) if v.replace(".", "", 1).isdigit() else v)
                            for k, v in row.items()
                        }
                    )

        benchmarks: List[Dict[str, Any]] = []
        for summary_json in sorted(self.paths.metrics_dir.rglob("method_comparison_summary.json")):
            try:
                with summary_json.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                benchmarks.append(
                    {
                        "source": str(summary_json.relative_to(self.paths.project_root)),
                        "prompt_mode": payload.get("prompt_mode"),
                        "summary": payload.get("summary", []),
                    }
                )
            except Exception:
                pass
        for v2_json in sorted(self.paths.metrics_dir.rglob("v2_exploratory_summary.json")):
            try:
                with v2_json.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                v2_rows = [
                    {
                        "method": m_id,
                        "mean_3d_dice": m_data.get("mean_3d_dice"),
                        "mean_3d_iou": m_data.get("mean_3d_iou"),
                        "mean_3d_hd95_mm": m_data.get("mean_3d_hd95_mm"),
                        "rollback_rate": (m_data.get("gate_eval") or {}).get("rollback_rate_micro"),
                        "negative_transfer_rate": m_data.get("patient_neg_transfer_lt_0"),
                        "failure_detection_auroc": ((m_data.get("gate_eval") or {}).get("candidate_harm_detection_lt_thr") or {}).get("auroc"),
                    }
                    for m_id, m_data in payload.get("methods", {}).items()
                ]
                benchmarks.append(
                    {
                        "source": str(v2_json.relative_to(self.paths.project_root)),
                        "prompt_mode": f"{payload.get('prompt_mode')} (V2 exploratory)",
                        "calibration_version": payload.get("calibration_version"),
                        "summary": v2_rows,
                    }
                )
            except Exception:
                pass

        return MetricsOverviewResponse(
            training_history=training_rows,
            benchmark_summaries=benchmarks,
            has_real_training_results=len(training_rows) > 0,
            has_real_benchmark_results=len(benchmarks) > 0,
            note=(
                "Real experimental metrics loaded."
                if (training_rows or benchmarks)
                else "No real M&Ms training or benchmark results found yet. Empty states displayed without fabricated metrics."
            ),
        )
