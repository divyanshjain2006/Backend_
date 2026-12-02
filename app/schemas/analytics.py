from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class SensitivitySweepRequest(BaseModel):
    """Request payload for spatial-temporal sensitivity sweep."""

    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)
    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    start_dt: datetime
    end_dt: datetime
    spatial_thresholds_km: list[float] = Field(default_factory=lambda: [0.5, 1.0, 2.0, 5.0])
    temporal_windows_min: list[float] = Field(
        default_factory=lambda: [5.0, 15.0, 30.0, 60.0, 120.0]
    )
    method: Literal["BASELINE_HAVERSINE", "FOOTPRINT_PSF_GRAPH"] = "FOOTPRINT_PSF_GRAPH"


class SensitivitySweepResponse(BaseModel):
    """Structured sensitivity matrix returned for heatmap visualization."""

    run_id: str
    status: str
    grid_points: int
    matrix: list[dict[str, Any]]


class AblationRequest(BaseModel):
    """Request payload for A0-A5 ablation benchmark suite."""

    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)
    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    start_dt: datetime
    end_dt: datetime
    calendar_start: date | None = None
    calendar_end: date | None = None
    n_boot: int = Field(default=100, ge=10, le=2000)


class AblationResponse(BaseModel):
    """Side-by-side A0-A5 scientific ablation comparison."""

    run_id: str
    status: str
    ablations: dict[str, Any]
