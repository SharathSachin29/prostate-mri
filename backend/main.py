"""FastAPI application entrypoint for SAFE-MedSAM."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from .schemas import (
    DatasetsResponse,
    ExperimentRecordSchema,
    HealthResponse,
    ImageMetadataResponse,
    MetricsOverviewResponse,
    ModelsResponse,
    SafetyEventRecord,
    SafetyThresholdsSchema,
    SegmentationRequest,
    SegmentationResponse,
    SliceResponse,
    SystemInfoResponse,
)
from .service import SafeMedSAMBackendService

app = FastAPI(
    title="SAFE-MedSAM Research API",
    description=(
        "Local FastAPI integration layer for SAFE-MedSAM "
        "(Research prototype — not intended for clinical diagnosis or treatment)."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

service = SafeMedSAMBackendService()


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return service.get_health()


@app.get("/api/system", response_model=SystemInfoResponse)
def system_info() -> SystemInfoResponse:
    return service.get_system_info()


@app.get("/api/models", response_model=ModelsResponse)
def models() -> ModelsResponse:
    return service.get_models()


@app.get("/api/datasets", response_model=DatasetsResponse)
def datasets() -> DatasetsResponse:
    return service.get_datasets()


@app.post("/api/images/upload", response_model=ImageMetadataResponse)
async def upload_image(file: UploadFile = File(...)) -> ImageMetadataResponse:
    try:
        content = await file.read()
        return service.save_upload(file.filename or "upload.png", content)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process upload: {exc}") from exc


@app.get("/api/images/{image_id}/metadata", response_model=ImageMetadataResponse)
def image_metadata(image_id: str) -> ImageMetadataResponse:
    try:
        return service.get_image_metadata(image_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/images/{image_id}/slice", response_model=SliceResponse)
def image_slice(
    image_id: str,
    phase_idx: int = Query(0, ge=0),
    slice_idx: int = Query(0, ge=0),
) -> SliceResponse:
    try:
        return service.get_image_slice(image_id, phase_idx=phase_idx, slice_idx=slice_idx)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/segment", response_model=SegmentationResponse)
def run_segmentation(req: SegmentationRequest) -> SegmentationResponse:
    try:
        return service.run_segmentation(req)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {exc}") from exc


@app.post("/api/adapt", response_model=SegmentationResponse)
def run_adaptation(req: SegmentationRequest) -> SegmentationResponse:
    return run_segmentation(req)


@app.get("/api/safety/events", response_model=List[SafetyEventRecord])
def safety_events() -> List[SafetyEventRecord]:
    return service.get_safety_events()


@app.get("/api/safety/thresholds", response_model=SafetyThresholdsSchema)
def get_safety_thresholds() -> SafetyThresholdsSchema:
    return service.get_safety_thresholds()


@app.put("/api/safety/thresholds", response_model=SafetyThresholdsSchema)
def update_safety_thresholds(th: SafetyThresholdsSchema) -> SafetyThresholdsSchema:
    return service.update_safety_thresholds(th)


@app.get("/api/experiments", response_model=List[ExperimentRecordSchema])
def experiments() -> List[ExperimentRecordSchema]:
    return service.get_experiments()


@app.get("/api/metrics", response_model=MetricsOverviewResponse)
def metrics_overview() -> MetricsOverviewResponse:
    return service.get_metrics_overview()


@app.get("/api/export/experiments")
def export_experiments() -> JSONResponse:
    data = [e.model_dump() for e in service.get_experiments()]
    return JSONResponse(
        content={"exported_at": service.get_health().timestamp_utc, "experiments": data},
        headers={"Content-Disposition": "attachment; filename=safe_medsam_experiments.json"},
    )
