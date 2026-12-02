from __future__ import annotations
from contextlib import asynccontextmanager
from typing import Any
from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from app.api.routes_analytics import router as analytics_router
from app.api.routes_calendar import router as calendar_router
from app.api.routes_ingestion import ingest_router, router as ingestion_router
from app.api.routes_swath import router as swath_router
from app.core.config import settings
from app.core.database import get_db, init_db
from app.models.domain import (
    CandidateAssociation,
    FireObservation,
    GridCalendarCell,
    MeasurementResult,
    ObservationOpportunity,
    ProcessingRun,
    QCResult,
    RawAsset,
)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema on application startup."""
    init_db()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version="1.0.0",
    description=(
        "Two-Track MODIS-VIIRS Active Fire Harmonization Backend: "
        "Provenance Registry, Track A (Swath PSF Graph & Sofiev 2026 FRP Operator), "
        "Track B (Empirical Bayes Cell-Day Calendar), and Forensic Analytics."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_origin_regex=settings.CORS_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(ingestion_router)
app.include_router(ingest_router)
app.include_router(calendar_router)
app.include_router(swath_router)
app.include_router(analytics_router)


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Liveness check endpoint."""
    return {"status": "ok", "app": settings.APP_NAME}


@app.get("/api/v1/health", tags=["Health"])
def detailed_health_check(db: Session = Depends(get_db)) -> dict[str, Any]:
    """Detailed health endpoint reporting DB dialect, row counts, and scientific modules."""
    dialect_name = db.bind.dialect.name if db.bind is not None else "unknown"
    counts = {
        "raw_assets": db.scalar(select(func.count()).select_from(RawAsset)) or 0,
        "fire_observations": db.scalar(select(func.count()).select_from(FireObservation)) or 0,
        "qc_results": db.scalar(select(func.count()).select_from(QCResult)) or 0,
        "processing_runs": db.scalar(select(func.count()).select_from(ProcessingRun)) or 0,
        "grid_calendar_cells": db.scalar(select(func.count()).select_from(GridCalendarCell)) or 0,
        "observation_opportunities": db.scalar(
            select(func.count()).select_from(ObservationOpportunity)
        )
        or 0,
        "candidate_associations": db.scalar(
            select(func.count()).select_from(CandidateAssociation)
        )
        or 0,
        "measurement_results": db.scalar(select(func.count()).select_from(MeasurementResult)) or 0,
    }
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": "1.0.0",
        "database_dialect": dialect_name,
        "table_counts": counts,
        "scientific_modules": [
            "layer1_provenance_ingestion",
            "layer2_track_b_empirical_bayes_calendar",
            "layer3_track_a_psf_footprints_and_opportunity",
            "layer4_track_a_bipartite_graph_and_sofiev2026_frp",
            "layer5_forensic_inspector_experiments_and_exports",
        ],
    }
