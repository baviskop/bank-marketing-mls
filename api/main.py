"""FastAPI application serving calibrated ML inference, ROI simulation, and the web dashboard."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, Optional

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    ROISimulateRequest,
    SinglePredictRequest,
    SinglePredictResponse,
)
from src.config import (
    DEFAULT_CALL_COST,
    DEFAULT_REVENUE_PER_CONVERSION,
    FIGURES_DIR,
    ROOT_DIR,
    SAMPLE_BATCH_PATH,
)
from src.inference import get_predictor, parse_uploaded_csv

logger = logging.getLogger(__name__)
FRONTEND_DIR = ROOT_DIR / "frontend"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Warm up the serialized calibrated pipeline and SHAP explainers on startup."""
    predictor = get_predictor()
    logger.info(
        "Loaded model '%s' (calibration=%s, version=%s)",
        predictor.metadata.get("champion_model_name"),
        predictor.metadata.get("calibration_method"),
        predictor.metadata.get("model_version"),
    )
    yield


app = FastAPI(
    title="Bank Marketing Subscription Prediction API",
    description=(
        "End-to-end applied ML decision-support API serving calibrated term-deposit "
        "subscription probabilities, prioritized call queues, local SHAP drivers, "
        "and real-time campaign ROI simulation (strictly excluding `duration` leakage)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount evaluation PNGs and static frontend assets
if FIGURES_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

FRONTEND_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_dashboard() -> FileResponse:
    """Serve the zero-build Fintech Decision Support Web Dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(str(index_path))


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check() -> HealthResponse:
    predictor = get_predictor()
    return HealthResponse(
        status="ok",
        model_loaded=predictor.pipeline is not None,
        champion_model_name=predictor.metadata.get("champion_model_name"),
        calibration_method=predictor.metadata.get("calibration_method"),
        model_version=str(predictor.metadata.get("model_version", "1.0.0")),
    )


@app.get("/api/v1/model-info", tags=["Model & Evaluation"])
def model_info() -> dict[str, Any]:
    """Return CV benchmarks, holdout metrics, lift deciles, SHAP top features, and UI presets."""
    predictor = get_predictor()
    return predictor.get_model_info()


@app.post("/api/v1/predict", response_model=SinglePredictResponse, tags=["Inference"])
def predict_single(payload: SinglePredictRequest) -> SinglePredictResponse:
    """Predict calibrated subscription probability, expected profit, and local SHAP drivers."""
    predictor = get_predictor()
    try:
        result = predictor.predict_single(
            features=payload.customer.to_raw_dict(),
            threshold=payload.threshold,
            call_cost=payload.call_cost,
            revenue_per_conversion=payload.revenue_per_conversion,
        )
        return SinglePredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/predict/batch", response_model=BatchPredictResponse, tags=["Inference"])
def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
    """Score and rank a JSON batch of customer leads by calibrated subscription probability."""
    predictor = get_predictor()
    try:
        rows = [item.features.to_raw_dict() for item in payload.customers]
        cids = [
            item.customer_id if item.customer_id else f"LEAD-{i + 1:04d}"
            for i, item in enumerate(payload.customers)
        ]
        result = predictor.predict_batch(
            records_df=pd.DataFrame(rows),
            threshold=payload.threshold,
            call_cost=payload.call_cost,
            revenue_per_conversion=payload.revenue_per_conversion,
            customer_ids=cids,
        )
        return BatchPredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/predict/csv", response_model=BatchPredictResponse, tags=["Inference"])
async def predict_csv(
    file: UploadFile = File(...),
    threshold: Optional[float] = Form(default=None),
    call_cost: float = Form(default=DEFAULT_CALL_COST),
    revenue_per_conversion: float = Form(default=DEFAULT_REVENUE_PER_CONVERSION),
) -> BatchPredictResponse:
    """
    Upload a semicolon- or comma-delimited CSV to prioritize an outbound call list.
    Automatically strips post-call leakage column `duration` (or target `y`) with a warning.
    """
    if threshold is not None and not (0.01 <= threshold <= 0.99):
        raise HTTPException(status_code=422, detail="threshold must be between 0.01 and 0.99.")
    if call_cost < 0 or revenue_per_conversion <= 0:
        raise HTTPException(
            status_code=422,
            detail="call_cost must be >= 0 and revenue_per_conversion must be > 0.",
        )

    raw_bytes = await file.read()
    try:
        df, customer_ids, warnings = parse_uploaded_csv(raw_bytes)
        predictor = get_predictor()
        result = predictor.predict_batch(
            records_df=df,
            threshold=threshold,
            call_cost=call_cost,
            revenue_per_conversion=revenue_per_conversion,
            customer_ids=customer_ids,
            warnings=warnings,
        )
        return BatchPredictResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/v1/roi/simulate", tags=["Business ROI"])
def simulate_roi(payload: ROISimulateRequest) -> dict[str, Any]:
    """Simulate real-time holdout campaign profit, calls saved, and lift across thresholds."""
    predictor = get_predictor()
    return predictor.simulate_roi(
        call_cost=payload.call_cost,
        revenue_per_conversion=payload.revenue_per_conversion,
        threshold=payload.threshold,
        capacity_pct=payload.capacity_pct,
    )


@app.get("/api/v1/sample-csv", tags=["Utilities"])
def download_sample_csv() -> FileResponse:
    """Download a realistic 60-lead sample CSV batch for immediate dashboard testing."""
    if not SAMPLE_BATCH_PATH.exists():
        raise HTTPException(status_code=404, detail="Sample batch CSV not found.")
    return FileResponse(
        path=str(SAMPLE_BATCH_PATH),
        media_type="text/csv",
        filename="sample_batch.csv",
    )
