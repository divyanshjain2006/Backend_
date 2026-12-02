from __future__ import annotations

from collections import Counter
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.domain import (
    FireObservation,
    GridCalendarCell,
    ObservationOpportunity,
    ProcessingRun,
    RawAsset,
)
from app.services.track_a.footprints import SwathSpatialIndex
from app.services.track_b.grid import GridCellSpec, build_grid_cell_spec

OPPORTUNITY_STATES = (
    "DETECTED",
    "VALID_NO_DETECTION",
    "CLOUD_OBSCURED",
    "INVALID_QUALITY",
    "NOT_COVERED",
    "UNKNOWN",
)

# Standard NASA MOD14 / VNP14IMG fire-mask classes
_FIRE_CLASSES = {7, 8, 9}
_CLEAR_LAND_CLASSES = {5}
_CLOUD_CLASSES = {4}
_INVALID_CLASSES = {0, 1, 2, 3, 6}


def enumerate_bbox_grid_cells(
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    resolution_deg: float = 0.05,
) -> list[GridCellSpec]:
    """Enumerate all deterministic grid cells intersecting the requested bounding box."""
    cells: dict[str, GridCellSpec] = {}
    lat = min_lat + (resolution_deg * 0.1)
    while lat < max_lat:
        lon = min_lon + (resolution_deg * 0.1)
        while lon < max_lon:
            spec = build_grid_cell_spec(lat, lon, resolution_deg)
            cells[spec.grid_cell_id] = spec
            lon += resolution_deg
        lat += resolution_deg
    return list(cells.values())


def _extract_nc_swath_arrays(
    nc_path: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, date] | None:
    """Read swath lat, lon, and fire-mask arrays from a Level-2 NetCDF4 granule."""
    if not nc_path.is_file():
        return None

    with nc.Dataset(nc_path, mode="r") as ds:
        # Prefer dedicated swath group if present, else root, else fire_pixels
        container = ds
        if "swath" in ds.groups:
            container = ds.groups["swath"]
        elif "latitude" not in ds.variables and "FP_latitude" not in ds.variables:
            if "fire_pixels" in ds.groups:
                container = ds.groups["fire_pixels"]

        lats = None
        for name in ("latitude", "lat", "Latitude", "FP_latitude"):
            if name in container.variables:
                lats = np.asarray(container.variables[name][:], dtype=np.float64)
                break
        lons = None
        for name in ("longitude", "lon", "Longitude", "FP_longitude"):
            if name in container.variables:
                lons = np.asarray(container.variables[name][:], dtype=np.float64)
                break
        mask = None
        for name in ("fire mask", "fire_mask", "FP_mask"):
            if name in container.variables:
                mask = np.asarray(container.variables[name][:], dtype=np.int32)
                break

        if lats is None or lons is None or mask is None:
            return None

        start_date = getattr(ds, "RangeBeginningDate", None)
        if start_date:
            granule_date = date.fromisoformat(str(start_date))
        else:
            granule_date = datetime.now(timezone.utc).date()

        return lats.ravel(), lons.ravel(), mask.ravel(), granule_date


def _classify_cell_from_swath(
    *,
    cell: GridCellSpec,
    swath_hull: Polygon,
    swath_lats: np.ndarray,
    swath_lons: np.ndarray,
    swath_mask: np.ndarray,
    min_valid_fraction: float,
) -> tuple[str, float, float, int]:
    """Classify a single grid cell against L2 swath pixels."""
    if not swath_hull.intersects(cell.polygon):
        return "NOT_COVERED", 0.0, 0.0, 0

    in_cell = (
        (swath_lats >= cell.min_lat)
        & (swath_lats < cell.max_lat)
        & (swath_lons >= cell.min_lon)
        & (swath_lons < cell.max_lon)
    )
    cell_masks = swath_mask[in_cell]
    total = int(cell_masks.size)

    if total == 0:
        return "NOT_COVERED", 0.0, 0.0, 0

    fire_count = int(np.isin(cell_masks, list(_FIRE_CLASSES)).sum())
    clear_count = int(np.isin(cell_masks, list(_CLEAR_LAND_CLASSES)).sum())
    cloud_count = int(np.isin(cell_masks, list(_CLOUD_CLASSES)).sum())

    valid_area_fraction = round((fire_count + clear_count) / total, 4)
    clear_sky_fraction = round(1.0 - (cloud_count / total), 4)

    if fire_count > 0:
        return "DETECTED", valid_area_fraction, clear_sky_fraction, fire_count
    if (cloud_count / total) > 0.5:
        return "CLOUD_OBSCURED", valid_area_fraction, clear_sky_fraction, 0
    if valid_area_fraction >= min_valid_fraction:
        return "VALID_NO_DETECTION", valid_area_fraction, clear_sky_fraction, 0
    return "INVALID_QUALITY", valid_area_fraction, clear_sky_fraction, 0


def evaluate_observation_opportunities(
    db: Session,
    *,
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_date: date,
    end_date: date,
    resolution_deg: float = 0.05,
    min_valid_fraction: float = 0.5,
    raw_asset_id: str | None = None,
    backfill_calendar_clear_sky: bool = True,
) -> tuple[ProcessingRun, list[ObservationOpportunity], dict[str, int]]:
    """Evaluate Level-2 swath observation opportunities across a bbox and date range."""
    run = ProcessingRun(
        track_type="TRACK_A_OPPORTUNITY",
        status="RUNNING",
        config_json={
            "bbox": {
                "min_lat": min_lat,
                "max_lat": max_lat,
                "min_lon": min_lon,
                "max_lon": max_lon,
            },
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "resolution_deg": resolution_deg,
            "min_valid_fraction": min_valid_fraction,
            "raw_asset_id": raw_asset_id,
        },
    )
    db.add(run)
    db.flush()

    try:
        grid_cells = enumerate_bbox_grid_cells(
            min_lat=min_lat,
            max_lat=max_lat,
            min_lon=min_lon,
            max_lon=max_lon,
            resolution_deg=resolution_deg,
        )

        asset_stmt = select(RawAsset)
        if raw_asset_id:
            asset_stmt = asset_stmt.where(RawAsset.id == raw_asset_id)
        assets = list(db.scalars(asset_stmt).all())

        opportunities: list[ObservationOpportunity] = []
        state_counts: Counter[str] = Counter({s: 0 for s in OPPORTUNITY_STATES})

        dt_start = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        dt_end = datetime.combine(end_date, time.max, tzinfo=timezone.utc)

        for asset in assets:
            obs_in_asset = list(
                db.scalars(
                    select(FireObservation).where(
                        FireObservation.raw_asset_id == asset.id,
                        FireObservation.acq_datetime >= dt_start,
                        FireObservation.acq_datetime <= dt_end,
                    )
                ).all()
            )

            # CSV-only records lack L2 swath masks: strictly assign UNKNOWN
            if asset.file_format.upper() == "CSV":
                if not obs_in_asset:
                    continue
                obs_dates = sorted({o.acq_datetime.date() for o in obs_in_asset})
                obs_index = SwathSpatialIndex(
                    [(o.id, Point(o.longitude, o.latitude)) for o in obs_in_asset]
                )
                for obs_date in obs_dates:
                    for cell in grid_cells:
                        hits = len(obs_index.query_intersects(cell.polygon))
                        opp = ObservationOpportunity(
                            run_id=run.id,
                            raw_asset_id=asset.id,
                            grid_cell_id=cell.grid_cell_id,
                            date_utc=obs_date,
                            sensor=asset.sensor,
                            platform=asset.platform,
                            product=asset.product_name,
                            opportunity_state="UNKNOWN",
                            valid_area_fraction=None,
                            clear_sky_fraction=None,
                            fire_pixel_count=hits,
                            cell_lat=cell.cell_lat,
                            cell_lon=cell.cell_lon,
                            footprint_wkt=cell.polygon,
                        )
                        opportunities.append(opp)
                        state_counts["UNKNOWN"] += 1
                continue

            # Level-2 NetCDF4 swath evaluation
            if asset.file_format.upper() == "NETCDF4":
                extracted = _extract_nc_swath_arrays(Path(asset.stored_path))
                if extracted is None:
                    continue
                s_lats, s_lons, s_mask, granule_date = extracted
                if granule_date < start_date or granule_date > end_date:
                    continue

                valid_coord = np.isfinite(s_lats) & np.isfinite(s_lons)
                s_lats = s_lats[valid_coord]
                s_lons = s_lons[valid_coord]
                s_mask = s_mask[valid_coord]
                if s_lats.size == 0:
                    continue

                swath_hull = MultiPoint(
                    list(zip(s_lons.tolist(), s_lats.tolist()))
                ).convex_hull.buffer(resolution_deg * 0.1)

                for cell in grid_cells:
                    state, valid_frac, clear_frac, fire_cnt = _classify_cell_from_swath(
                        cell=cell,
                        swath_hull=swath_hull,
                        swath_lats=s_lats,
                        swath_lons=s_lons,
                        swath_mask=s_mask,
                        min_valid_fraction=min_valid_fraction,
                    )
                    opp = ObservationOpportunity(
                        run_id=run.id,
                        raw_asset_id=asset.id,
                        grid_cell_id=cell.grid_cell_id,
                        date_utc=granule_date,
                        sensor=asset.sensor,
                        platform=asset.platform,
                        product=asset.product_name,
                        opportunity_state=state,
                        valid_area_fraction=valid_frac,
                        clear_sky_fraction=clear_frac,
                        fire_pixel_count=fire_cnt,
                        cell_lat=cell.cell_lat,
                        cell_lon=cell.cell_lon,
                        footprint_wkt=cell.polygon,
                    )
                    opportunities.append(opp)
                    state_counts[state] += 1

                    if backfill_calendar_clear_sky and state != "UNKNOWN":
                        cal_cells = db.scalars(
                            select(GridCalendarCell).where(
                                GridCalendarCell.grid_cell_id == cell.grid_cell_id,
                                GridCalendarCell.date_utc == granule_date,
                            )
                        ).all()
                        for cal_cell in cal_cells:
                            cal_cell.clear_sky_fraction = clear_frac

        db.add_all(opportunities)
        run.status = "COMPLETED"
        run.completed_at = datetime.now(timezone.utc)
        run.diagnostics_json = {
            "opportunities_evaluated": len(opportunities),
            "state_counts": dict(state_counts),
        }
        db.commit()
        db.refresh(run)
        return run, opportunities, dict(state_counts)

    except Exception:
        run.status = "FAILED"
        run.completed_at = datetime.now(timezone.utc)
        db.commit()
        raise
