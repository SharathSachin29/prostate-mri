"""Typed Pydantic schemas for the SAFE-MedSAM FastAPI backend."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

AvailabilityStatus = Literal[
    "available",
    "unavailable",
    "not_implemented",
    "running",
    "completed",
    "failed",
]


class HealthResponse(BaseModel):
    status: str
    service: str
    timestamp_utc: str
    checkpoint_available: bool
    trained_adapter_available: bool
    cuda_available: bool


class SystemInfoResponse(BaseModel):
    python_version: str
    pytorch_version: str
    cuda_available: bool
    cuda_version: Optional[str] = None
    gpu_name: Optional[str] = None
    gpu_total_mb: Optional[float] = None
    gpu_allocated_mb: Optional[float] = None
    gpu_free_mb: Optional[float] = None
    disk_free_gb: Optional[float] = None
    active_workspace: str
    research_stage: str
    disclaimer: str = "Research prototype — not intended for clinical diagnosis or treatment."


class ModelEntry(BaseModel):
    id: str
    name: str
    status: AvailabilityStatus
    description: str
    trainable_params: Optional[int] = None
    total_params: Optional[int] = None
    checkpoint_path: Optional[str] = None
    reason: Optional[str] = None


class ModelsResponse(BaseModel):
    base_checkpoint_exists: bool
    base_checkpoint_size_bytes: Optional[int] = None
    base_checkpoint_expected_bytes: int
    trained_adapter_exists: bool
    models: List[ModelEntry]


class DatasetEntry(BaseModel):
    id: str
    name: str
    status: AvailabilityStatus
    local_dir: str
    nifti_count: int
    patient_count: int
    vendors: List[str]
    centers: List[str]
    splits: Dict[str, int]
    instructions: Optional[str] = None
    patients: List[Dict[str, Any]] = Field(default_factory=list)


class DatasetsResponse(BaseModel):
    datasets: List[DatasetEntry]


class ImageMetadataResponse(BaseModel):
    image_id: str
    filename: str
    width: int
    height: int
    num_slices: int
    num_phases: int
    is_nifti: bool
    is_demo: bool
    voxel_spacing: Optional[List[float]] = None
    orientation: Optional[List[str]] = None
    default_box: Optional[List[int]] = None
    note: Optional[str] = None


class SliceResponse(BaseModel):
    image_id: str
    phase_idx: int
    slice_idx: int
    width: int
    height: int
    image_base64_png: str


class SegmentationRequest(BaseModel):
    image_id: str = Field(..., pattern=r"^[A-Za-z0-9_-]{1,64}$")
    box: List[float] = Field(..., min_length=4, max_length=4)
    phase_idx: int = Field(0, ge=0)
    slice_idx: int = Field(0, ge=0)
    method: Literal["B0", "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8"] = "B5"
    structure: str = "Custom Target"
    tta_steps: int = Field(3, ge=1, le=15)
    tta_lr: float = Field(5e-4, gt=0.0, le=0.1)
    lambda_entropy: float = Field(1.0, ge=0.0, le=10.0)
    lambda_consistency: float = Field(1.0, ge=0.0, le=10.0)
    episodic: bool = True
    allow_demo_adapter: bool = True


class SafetyDecisionSchema(BaseModel):
    status: Literal["accepted", "rejected", "rolled_back", "not_evaluated", "demonstration_only"]
    accepted: bool
    rolled_back: bool
    reasons: List[str]
    indicators: Dict[str, Any]
    risk_score: Optional[float] = None
    calibration_version: Optional[str] = None


class TTAStepMetric(BaseModel):
    step: int
    total_loss: float
    entropy_loss: float
    consistency_loss: float


class SegmentationResponse(BaseModel):
    experiment_id: str
    status: AvailabilityStatus
    is_demonstration: bool
    demonstration_label: Optional[str] = None
    method: str
    image_id: str
    width: int
    height: int
    box: List[float]
    b0_mask_base64_png: Optional[str] = None
    b1_mask_base64_png: Optional[str] = None
    adapted_mask_base64_png: Optional[str] = None
    final_mask_base64_png: Optional[str] = None
    loss_history: List[TTAStepMetric] = Field(default_factory=list)
    safety_decision: SafetyDecisionSchema
    inference_sec: float
    adaptation_sec: float
    gpu_memory_mb: Optional[float] = None
    trainable_params: int
    message: Optional[str] = None


class SafetyThresholdsSchema(BaseModel):
    min_fg_ratio: float = 1e-4
    max_fg_ratio: float = 0.85
    max_relative_fg_change: float = 0.60
    min_pre_post_dice: float = 0.50
    max_prompt_consistency_l2: float = 0.15
    max_adapter_drift: float = 5.0
    min_post_entropy: float = 0.0
    max_post_entropy: float = 0.65


class SafetyEventRecord(BaseModel):
    event_id: str
    timestamp_utc: str
    image_id: str
    method: str
    is_demonstration: bool
    decision: SafetyDecisionSchema


class ExperimentRecordSchema(BaseModel):
    experiment_id: str
    timestamp_utc: str
    dataset: str
    model: str
    vendor: str
    status: AvailabilityStatus
    is_demonstration: bool
    config: Dict[str, Any]
    metrics: Optional[Dict[str, Any]] = None
    safety_decision: Optional[SafetyDecisionSchema] = None
    output_files: List[str] = Field(default_factory=list)
    error_log: Optional[str] = None


class MetricsOverviewResponse(BaseModel):
    training_history: List[Dict[str, Any]]
    benchmark_summaries: List[Dict[str, Any]]
    has_real_training_results: bool
    has_real_benchmark_results: bool
    note: str
