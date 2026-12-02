from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class TrackBRunRequest(BaseModel):
    """Request payload to trigger a Track B calibration & calendar run."""

    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)
    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    start_date: date
    end_date: date
    resolution_deg: float = Field(default=0.05, gt=0.0, le=1.0)
    calibration_start: date = date(2012, 1, 20)
    calibration_end: date = date(2021, 12, 31)
    n_boot: int = Field(default=500, ge=10, le=5000)
    doy_window_days: int = Field(default=7, ge=1, le=30)


class TrackBRunResponse(BaseModel):
    """Summary & calibration diagnostics returned after a Track B run."""

    run_id: str
    status: str
    cells_generated: int
    diagnostics: dict[str, Any]


class CalendarTimeSeriesPoint(BaseModel):
    """Aggregated burning-activity point for daily/weekly/monthly time series."""

    period_start: date
    raw_modis_cell_days: float
    raw_viirs_cell_days: float
    raw_modis_pixels: int
    raw_viirs_pixels: int
    harmonized_cell_days: float
    ci_lower_95: float
    ci_upper_95: float


class CalendarResponse(BaseModel):
    """Track B calendar time-series and MapLibre-ready GeoJSON FeatureCollection."""

    run_id: str
    aggregation: Literal["daily", "weekly", "monthly"]
    total_records: int
    time_series: list[CalendarTimeSeriesPoint]
    geojson: dict[str, Any]


class AnomalyRecord(BaseModel):
    """Anomalous burning cell-day with raw vs. harmonized counts and 95% CIs."""

    model_config = ConfigDict(from_attributes=True)

    grid_cell_id: str
    date_utc: date
    day_night: str
    season: str
    cell_lat: float
    cell_lon: float
    raw_modis_cell_days: float
    raw_viirs_cell_days: float
    harmonized_cell_days: float
    ci_lower_95: float | None = None
    ci_upper_95: float | None = None
    clear_sky_fraction: float | None = None
    z_score_anomaly: float | None = None


class AnomaliesResponse(BaseModel):
    """Top anomalous burning periods for a Track B run."""

    run_id: str
    threshold: float
    count: int
    anomalies: list[AnomalyRecord]
