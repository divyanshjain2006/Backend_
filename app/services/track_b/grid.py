from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, datetime, timezone
from typing import Iterable

from shapely.geometry import Polygon

from app.models.domain import FireObservation

SUPPORTED_RESOLUTIONS_DEG = (0.05, 0.1, 0.25)


@dataclass(frozen=True)
class GridCellSpec:
    """Deterministic spatial grid cell metadata and boundary polygon."""

    grid_cell_id: str
    resolution_deg: float
    min_lat: float
    min_lon: float
    max_lat: float
    max_lon: float
    cell_lat: float
    cell_lon: float
    polygon: Polygon


@dataclass
class CellDayAggregate:
    """Aggregated fire-active cell-day record for a single (cell, date, day_night)."""

    spec: GridCellSpec
    date_utc: date
    day_night: str
    season: str
    raw_modis_cell_days: float = 0.0
    raw_aqua_cell_days: float = 0.0
    raw_viirs_cell_days: float = 0.0
    raw_modis_pixels: int = 0
    raw_viirs_pixels: int = 0
    clear_sky_fraction: float | None = None


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def classify_day_night_lst(acq_datetime: datetime, longitude: float) -> str:
    """Classify DAY vs NIGHT using Local Solar Time (06:00 <= LST < 18:00)."""
    utc_dt = _ensure_utc(acq_datetime)
    utc_hours = utc_dt.hour + (utc_dt.minute / 60.0) + (utc_dt.second / 3600.0)
    lst_hours = (utc_hours + (longitude / 15.0)) % 24.0
    return "DAY" if 6.0 <= lst_hours < 18.0 else "NIGHT"


def get_season(d: date) -> str:
    """Return meteorological season (DJF, MAM, JJA, SON) for a date."""
    if d.month in (12, 1, 2):
        return "DJF"
    if d.month in (3, 4, 5):
        return "MAM"
    if d.month in (6, 7, 8):
        return "JJA"
    return "SON"


def build_grid_cell_spec(lat: float, lon: float, resolution_deg: float = 0.05) -> GridCellSpec:
    """Map (lat, lon) deterministically to a regular grid cell and WKT Polygon."""
    if resolution_deg <= 0.0:
        raise ValueError(f"resolution_deg must be positive, got {resolution_deg}")

    lat_idx = math.floor(round(lat / resolution_deg, 9))
    lon_idx = math.floor(round(lon / resolution_deg, 9))

    min_lat = round(lat_idx * resolution_deg, 6)
    min_lon = round(lon_idx * resolution_deg, 6)
    max_lat = round(min_lat + resolution_deg, 6)
    max_lon = round(min_lon + resolution_deg, 6)
    cell_lat = round(min_lat + (resolution_deg / 2.0), 6)
    cell_lon = round(min_lon + (resolution_deg / 2.0), 6)

    res_tag = f"{int(round(resolution_deg * 100)):03d}"
    lat_hemi = "N" if min_lat >= 0 else "S"
    lon_hemi = "E" if min_lon >= 0 else "W"
    lat_code = f"{int(round(abs(min_lat) * 100)):04d}"
    lon_code = f"{int(round(abs(min_lon) * 100)):05d}"
    grid_cell_id = f"CELL_{res_tag}_{lat_hemi}{lat_code}_{lon_hemi}{lon_code}"

    polygon = Polygon(
        [
            (min_lon, min_lat),
            (max_lon, min_lat),
            (max_lon, max_lat),
            (min_lon, max_lat),
            (min_lon, min_lat),
        ]
    )

    return GridCellSpec(
        grid_cell_id=grid_cell_id,
        resolution_deg=resolution_deg,
        min_lat=min_lat,
        min_lon=min_lon,
        max_lat=max_lat,
        max_lon=max_lon,
        cell_lat=cell_lat,
        cell_lon=cell_lon,
        polygon=polygon,
    )


def aggregate_active_cell_days(
    observations: Iterable[FireObservation],
    resolution_deg: float = 0.05,
) -> dict[tuple[str, date, str], CellDayAggregate]:
    """Collapse raw hotspot detections into binary Fire-Active Cell-Days per sensor/date/day_night.

    Multiple VIIRS (or MODIS) pixels inside the same cell on the same date and day/night
    stratum collapse to 1.0 active cell-day, neutralizing 4x-8x spatial resolution inflation.
    """
    aggregates: dict[tuple[str, date, str], CellDayAggregate] = {}

    for obs in observations:
        utc_dt = _ensure_utc(obs.acq_datetime)
        obs_date = utc_dt.date()
        day_night = classify_day_night_lst(utc_dt, obs.longitude)
        spec = build_grid_cell_spec(obs.latitude, obs.longitude, resolution_deg)
        key = (spec.grid_cell_id, obs_date, day_night)

        agg = aggregates.get(key)
        if agg is None:
            agg = CellDayAggregate(
                spec=spec,
                date_utc=obs_date,
                day_night=day_night,
                season=get_season(obs_date),
            )
            aggregates[key] = agg

        sensor_upper = obs.sensor.strip().upper()
        platform_lower = obs.platform.strip().lower()

        if sensor_upper == "MODIS":
            agg.raw_modis_cell_days = 1.0
            agg.raw_modis_pixels += 1
            if platform_lower == "aqua":
                agg.raw_aqua_cell_days = 1.0
        elif sensor_upper == "VIIRS":
            agg.raw_viirs_cell_days = 1.0
            agg.raw_viirs_pixels += 1

    return aggregates
