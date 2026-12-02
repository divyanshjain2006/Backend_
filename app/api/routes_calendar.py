from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, status
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.domain import GridCalendarCell, ProcessingRun
from app.schemas.calendar import (
    AnomaliesResponse,
    AnomalyRecord,
    CalendarResponse,
    CalendarTimeSeriesPoint,
    TrackBRunRequest,
    TrackBRunResponse,
)
from app.services.track_b.calendar_engine import run_track_b_calendar

router = APIRouter(prefix="/api/v1/track-b", tags=["Track B: Calendar & Harmonization"])


def _period_bucket(d: date, aggregation: Literal["daily", "weekly", "monthly"]) -> date:
    if aggregation == "daily":
        return d
    if aggregation == "weekly":
        return d - timedelta(days=d.weekday())
    return date(d.year, d.month, 1)


@router.post("/run", response_model=TrackBRunResponse, status_code=status.HTTP_200_OK)
def trigger_track_b_run(
    payload: TrackBRunRequest,
    db: Session = Depends(get_db),
) -> TrackBRunResponse:
    """Execute Empirical Bayes calibration and coverage-aware calendar aggregation."""
    if payload.min_lat >= payload.max_lat or payload.min_lon >= payload.max_lon:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid bounding box: min_lat < max_lat and min_lon < max_lon required.",
        )
    if payload.start_date > payload.end_date:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid date range: start_date must be <= end_date.",
        )

    run, _cal_model, cells = run_track_b_calendar(
        db=db,
        min_lat=payload.min_lat,
        max_lat=payload.max_lat,
        min_lon=payload.min_lon,
        max_lon=payload.max_lon,
        start_date=payload.start_date,
        end_date=payload.end_date,
        resolution_deg=payload.resolution_deg,
        calibration_start=payload.calibration_start,
        calibration_end=payload.calibration_end,
        n_boot=payload.n_boot,
        doy_window_days=payload.doy_window_days,
    )
    return TrackBRunResponse(
        run_id=run.id,
        status=run.status,
        cells_generated=len(cells),
        diagnostics=run.diagnostics_json or {},
    )


@router.get("/calendar", response_model=CalendarResponse)
def get_track_b_calendar(
    run_id: str = Query(...),
    aggregation: Literal["daily", "weekly", "monthly"] = Query(default="daily"),
    min_lat: float | None = Query(default=None),
    max_lat: float | None = Query(default=None),
    min_lon: float | None = Query(default=None),
    max_lon: float | None = Query(default=None),
    day_night: Literal["DAY", "NIGHT"] | None = Query(default=None),
    db: Session = Depends(get_db),
) -> CalendarResponse:
    """Query aggregated Track B time-series and MapLibre-ready GeoJSON grid summaries."""
    run = db.get(ProcessingRun, run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ProcessingRun not found")

    stmt = (
        select(GridCalendarCell)
        .where(GridCalendarCell.run_id == run_id)
        .order_by(GridCalendarCell.date_utc.asc(), GridCalendarCell.grid_cell_id.asc())
    )
    if min_lat is not None:
        stmt = stmt.where(GridCalendarCell.cell_lat >= min_lat)
    if max_lat is not None:
        stmt = stmt.where(GridCalendarCell.cell_lat <= max_lat)
    if min_lon is not None:
        stmt = stmt.where(GridCalendarCell.cell_lon >= min_lon)
    if max_lon is not None:
        stmt = stmt.where(GridCalendarCell.cell_lon <= max_lon)
    if day_night is not None:
        stmt = stmt.where(GridCalendarCell.day_night == day_night)

    cells = list(db.scalars(stmt).all())

    # Time-series aggregation
    buckets: dict[date, dict[str, float | int]] = defaultdict(
        lambda: {
            "raw_modis_cell_days": 0.0,
            "raw_viirs_cell_days": 0.0,
            "raw_modis_pixels": 0,
            "raw_viirs_pixels": 0,
            "harmonized_cell_days": 0.0,
            "ci_lower_95": 0.0,
            "ci_upper_95": 0.0,
        }
    )
    # Spatial summary per grid_cell_id for GeoJSON rendering
    cell_summaries: dict[str, dict[str, Any]] = {}

    for c in cells:
        b_date = _period_bucket(c.date_utc, aggregation)
        b = buckets[b_date]
        b["raw_modis_cell_days"] += c.raw_modis_cell_days
        b["raw_viirs_cell_days"] += c.raw_viirs_cell_days
        b["raw_modis_pixels"] += c.raw_modis_pixels
        b["raw_viirs_pixels"] += c.raw_viirs_pixels
        b["harmonized_cell_days"] += c.harmonized_cell_days
        b["ci_lower_95"] += c.ci_lower_95 if c.ci_lower_95 is not None else c.harmonized_cell_days
        b["ci_upper_95"] += c.ci_upper_95 if c.ci_upper_95 is not None else c.harmonized_cell_days

        summary = cell_summaries.get(c.grid_cell_id)
        if summary is None:
            cell_summaries[c.grid_cell_id] = {
                "geometry": mapping(c.footprint_wkt) if c.footprint_wkt is not None else None,
                "grid_cell_id": c.grid_cell_id,
                "cell_lat": c.cell_lat,
                "cell_lon": c.cell_lon,
                "raw_modis_cell_days": c.raw_modis_cell_days,
                "raw_viirs_cell_days": c.raw_viirs_cell_days,
                "harmonized_cell_days": c.harmonized_cell_days,
                "max_z_score_anomaly": c.z_score_anomaly or 0.0,
                "active_records": 1,
            }
        else:
            summary["raw_modis_cell_days"] += c.raw_modis_cell_days
            summary["raw_viirs_cell_days"] += c.raw_viirs_cell_days
            summary["harmonized_cell_days"] += c.harmonized_cell_days
            if (c.z_score_anomaly or 0.0) > summary["max_z_score_anomaly"]:
                summary["max_z_score_anomaly"] = c.z_score_anomaly or 0.0
            summary["active_records"] += 1

    time_series = [
        CalendarTimeSeriesPoint(
            period_start=p_date,
            raw_modis_cell_days=round(float(vals["raw_modis_cell_days"]), 6),
            raw_viirs_cell_days=round(float(vals["raw_viirs_cell_days"]), 6),
            raw_modis_pixels=int(vals["raw_modis_pixels"]),
            raw_viirs_pixels=int(vals["raw_viirs_pixels"]),
            harmonized_cell_days=round(float(vals["harmonized_cell_days"]), 6),
            ci_lower_95=round(float(vals["ci_lower_95"]), 6),
            ci_upper_95=round(float(vals["ci_upper_95"]), 6),
        )
        for p_date, vals in sorted(buckets.items())
    ]

    features = [
        {
            "type": "Feature",
            "geometry": s["geometry"],
            "properties": {
                "grid_cell_id": s["grid_cell_id"],
                "cell_lat": s["cell_lat"],
                "cell_lon": s["cell_lon"],
                "raw_modis_cell_days": round(s["raw_modis_cell_days"], 4),
                "raw_viirs_cell_days": round(s["raw_viirs_cell_days"], 4),
                "harmonized_cell_days": round(s["harmonized_cell_days"], 4),
                "max_z_score_anomaly": round(s["max_z_score_anomaly"], 4),
                "active_records": s["active_records"],
            },
        }
        for s in cell_summaries.values()
        if s["geometry"] is not None
    ]

    return CalendarResponse(
        run_id=run_id,
        aggregation=aggregation,
        total_records=len(cells),
        time_series=time_series,
        geojson={"type": "FeatureCollection", "features": features},
    )


@router.get("/anomalies", response_model=AnomaliesResponse)
def get_track_b_anomalies(
    run_id: str = Query(...),
    threshold: float = Query(default=2.0),
    limit: int = Query(default=50, ge=1, le=500),
    db: Session = Depends(get_db),
) -> AnomaliesResponse:
    """Return top anomalous burning episodes (z_score_anomaly >= threshold)."""
    run = db.get(ProcessingRun, run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ProcessingRun not found")

    stmt = (
        select(GridCalendarCell)
        .where(
            GridCalendarCell.run_id == run_id,
            GridCalendarCell.z_score_anomaly >= threshold,
        )
        .order_by(GridCalendarCell.z_score_anomaly.desc())
        .limit(limit)
    )
    rows = list(db.scalars(stmt).all())
    return AnomaliesResponse(
        run_id=run_id,
        threshold=threshold,
        count=len(rows),
        anomalies=[AnomalyRecord.model_validate(r) for r in rows],
    )
