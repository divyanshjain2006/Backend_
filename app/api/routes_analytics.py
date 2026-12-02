from __future__ import annotations

import io
from datetime import date
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import JSONResponse, StreamingResponse
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.schemas.analytics import (
    AblationRequest,
    AblationResponse,
    SensitivitySweepRequest,
    SensitivitySweepResponse,
)
from app.services.analytics.experiments import run_ablation_suite, run_sensitivity_sweep
from app.services.analytics.exporter import (
    export_run_csv,
    export_run_geojson,
    export_run_manifest,
)
from app.services.analytics.inspector import (
    inspect_cell_day_evidence,
    inspect_observation_evidence,
)

router = APIRouter(prefix="/api/v1", tags=["Analytics, Experiments & Exports"])


@router.get("/analytics/evidence/observation/{obs_id}")
def get_observation_evidence(
    obs_id: str,
    resolution_deg: float = Query(default=0.05, gt=0.0, le=1.0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return complete forensic evidence card for a single FireObservation."""
    card = inspect_observation_evidence(db=db, obs_id=obs_id, resolution_deg=resolution_deg)
    if card is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Observation not found: {obs_id}",
        )
    return card


@router.get("/analytics/evidence/cell-day")
def get_cell_day_evidence(
    grid_cell_id: str = Query(...),
    date_utc: date = Query(...),
    resolution_deg: float = Query(default=0.05, gt=0.0, le=1.0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Return complete multi-sensor evidence breakdown for a (grid_cell_id, date_utc)."""
    return inspect_cell_day_evidence(
        db=db,
        grid_cell_id=grid_cell_id,
        date_utc=date_utc,
        resolution_deg=resolution_deg,
    )


@router.post("/analytics/experiments/sensitivity", response_model=SensitivitySweepResponse)
def execute_sensitivity_experiment(
    payload: SensitivitySweepRequest,
    db: Session = Depends(get_db),
) -> SensitivitySweepResponse:
    """Execute spatial-temporal sensitivity matrix and return heatmap data."""
    run, matrix = run_sensitivity_sweep(
        db=db,
        min_lat=payload.min_lat,
        max_lat=payload.max_lat,
        min_lon=payload.min_lon,
        max_lon=payload.max_lon,
        start_dt=payload.start_dt,
        end_dt=payload.end_dt,
        spatial_thresholds_km=payload.spatial_thresholds_km,
        temporal_windows_min=payload.temporal_windows_min,
        method=payload.method,
    )
    return SensitivitySweepResponse(
        run_id=run.id,
        status=run.status,
        grid_points=len(matrix),
        matrix=matrix,
    )


@router.post("/analytics/experiments/ablation", response_model=AblationResponse)
def execute_ablation_experiment(
    payload: AblationRequest,
    db: Session = Depends(get_db),
) -> AblationResponse:
    """Execute A0-A5 controlled ablation benchmark suite."""
    run, ablations = run_ablation_suite(
        db=db,
        min_lat=payload.min_lat,
        max_lat=payload.max_lat,
        min_lon=payload.min_lon,
        max_lon=payload.max_lon,
        start_dt=payload.start_dt,
        end_dt=payload.end_dt,
        calendar_start=payload.calendar_start,
        calendar_end=payload.calendar_end,
        n_boot=payload.n_boot,
    )
    return AblationResponse(
        run_id=run.id,
        status=run.status,
        ablations=ablations,
    )


@router.get("/export/{run_id}")
def export_run_package(
    run_id: str,
    format: Literal["geojson", "csv", "manifest"] = Query(default="geojson"),
    db: Session = Depends(get_db),
):
    """Export auditable GeoJSON, CSV, or reproducibility manifest.json for a run_id."""
    try:
        if format == "geojson":
            payload = export_run_geojson(db=db, run_id=run_id)
            return JSONResponse(
                content=payload,
                headers={
                    "Content-Disposition": f'attachment; filename="run_{run_id}.geojson"'
                },
            )
        if format == "csv":
            csv_text = export_run_csv(db=db, run_id=run_id)
            return StreamingResponse(
                io.StringIO(csv_text),
                media_type="text/csv",
                headers={
                    "Content-Disposition": f'attachment; filename="run_{run_id}.csv"'
                },
            )
        manifest = export_run_manifest(db=db, run_id=run_id)
        return JSONResponse(
            content=manifest,
            headers={
                "Content-Disposition": f'attachment; filename="run_{run_id}_manifest.json"'
            },
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc
