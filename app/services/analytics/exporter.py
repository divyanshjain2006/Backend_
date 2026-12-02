from __future__ import annotations

import csv
import io
import platform
import sys
from datetime import datetime, timezone
from typing import Any

import fastapi
import shapely
import sqlalchemy
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.domain import (
    CandidateAssociation,
    FireObservation,
    GridCalendarCell,
    MeasurementResult,
    ObservationOpportunity,
    ProcessingRun,
    RawAsset,
)

ALGORITHM_VERSION = "SKH_HARMONIZATION_V1.0"


def _get_run_or_raise(db: Session, run_id: str) -> ProcessingRun:
    run = db.get(ProcessingRun, run_id)
    if run is None:
        raise ValueError(f"ProcessingRun not found: {run_id}")
    return run


def export_run_geojson(db: Session, run_id: str) -> dict[str, Any]:
    """Export a ProcessingRun's spatial outputs as an RFC-7946 GeoJSON FeatureCollection."""
    run = _get_run_or_raise(db, run_id)
    features: list[dict[str, Any]] = []

    if run.track_type == "TRACK_B_CALENDAR":
        cells = db.scalars(
            select(GridCalendarCell).where(GridCalendarCell.run_id == run_id)
        ).all()
        for c in cells:
            if c.footprint_wkt is None:
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(c.footprint_wkt),
                    "properties": {
                        "grid_cell_id": c.grid_cell_id,
                        "date_utc": c.date_utc.isoformat(),
                        "day_night": c.day_night,
                        "season": c.season,
                        "raw_modis_cell_days": c.raw_modis_cell_days,
                        "raw_viirs_cell_days": c.raw_viirs_cell_days,
                        "raw_modis_pixels": c.raw_modis_pixels,
                        "raw_viirs_pixels": c.raw_viirs_pixels,
                        "harmonized_cell_days": c.harmonized_cell_days,
                        "ci_lower_95": c.ci_lower_95,
                        "ci_upper_95": c.ci_upper_95,
                        "clear_sky_fraction": c.clear_sky_fraction,
                        "z_score_anomaly": c.z_score_anomaly,
                    },
                }
            )
    elif run.track_type == "TRACK_A_OPPORTUNITY":
        opps = db.scalars(
            select(ObservationOpportunity).where(ObservationOpportunity.run_id == run_id)
        ).all()
        for o in opps:
            if o.footprint_wkt is None:
                continue
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(o.footprint_wkt),
                    "properties": {
                        "grid_cell_id": o.grid_cell_id,
                        "date_utc": o.date_utc.isoformat(),
                        "sensor": o.sensor,
                        "platform": o.platform,
                        "opportunity_state": o.opportunity_state,
                        "valid_area_fraction": o.valid_area_fraction,
                        "clear_sky_fraction": o.clear_sky_fraction,
                        "fire_pixel_count": o.fire_pixel_count,
                    },
                }
            )
    elif run.track_type == "TRACK_A_MATCH":
        assocs = db.scalars(
            select(CandidateAssociation).where(CandidateAssociation.run_id == run_id)
        ).all()
        obs_ids = {a.modis_obs_id for a in assocs} | {a.viirs_obs_id for a in assocs}
        obs_map = (
            {
                o.id: o
                for o in db.scalars(
                    select(FireObservation).where(FireObservation.id.in_(obs_ids))
                ).all()
            }
            if obs_ids
            else {}
        )
        for a in assocs:
            m = obs_map.get(a.modis_obs_id)
            v = obs_map.get(a.viirs_obs_id)
            if m and v:
                features.append(
                    {
                        "type": "Feature",
                        "geometry": {
                            "type": "LineString",
                            "coordinates": [[m.longitude, m.latitude], [v.longitude, v.latitude]],
                        },
                        "properties": {
                            "association_id": a.id,
                            "component_id": a.component_id,
                            "relationship_status": a.relationship_status,
                            "delta_t_min": a.delta_t_min,
                            "centroid_dist_km": a.centroid_dist_km,
                            "iou": a.iou,
                            "o_small": a.o_small,
                            "psf_weighted_overlap": a.psf_weighted_overlap,
                            "edge_score": a.edge_score,
                        },
                    }
                )
    elif run.track_type == "TRACK_A_FRP_HARMONIZATION":
        results = db.scalars(
            select(MeasurementResult).where(MeasurementResult.run_id == run_id)
        ).all()
        obs_ids = {r.observation_id for r in results}
        obs_map = (
            {
                o.id: o
                for o in db.scalars(
                    select(FireObservation).where(FireObservation.id.in_(obs_ids))
                ).all()
            }
            if obs_ids
            else {}
        )
        for r in results:
            obs = obs_map.get(r.observation_id)
            if obs is None:
                continue
            geom = obs.psf_footprint_wkt or obs.footprint_wkt
            if geom is None:
                geom_dict = {"type": "Point", "coordinates": [obs.longitude, obs.latitude]}
            else:
                geom_dict = mapping(geom)
            features.append(
                {
                    "type": "Feature",
                    "geometry": geom_dict,
                    "properties": {
                        "observation_id": obs.id,
                        "sensor": obs.sensor,
                        "platform": obs.platform,
                        "target_sensor": r.target_sensor,
                        "frp_raw": r.frp_raw,
                        "frp_projected": r.frp_projected,
                        "detection_limit_mw": r.detection_limit_mw,
                        "detection_prob": r.detection_prob,
                        "is_i4_saturated": r.is_i4_saturated,
                    },
                }
            )

    return {
        "type": "FeatureCollection",
        "properties": {"run_id": run.id, "track_type": run.track_type},
        "features": features,
    }


def export_run_csv(db: Session, run_id: str) -> str:
    """Export tabular CSV preserving native (*_raw) and harmonized/projected columns."""
    run = _get_run_or_raise(db, run_id)
    buf = io.StringIO()
    writer = csv.writer(buf)

    if run.track_type == "TRACK_B_CALENDAR":
        writer.writerow(
            [
                "run_id",
                "grid_cell_id",
                "date_utc",
                "day_night",
                "season",
                "cell_lat",
                "cell_lon",
                "raw_modis_cell_days",
                "raw_viirs_cell_days",
                "raw_modis_pixels",
                "raw_viirs_pixels",
                "harmonized_cell_days",
                "ci_lower_95",
                "ci_upper_95",
                "clear_sky_fraction",
                "z_score_anomaly",
            ]
        )
        cells = db.scalars(
            select(GridCalendarCell).where(GridCalendarCell.run_id == run_id)
        ).all()
        for c in cells:
            writer.writerow(
                [
                    run.id,
                    c.grid_cell_id,
                    c.date_utc.isoformat(),
                    c.day_night,
                    c.season,
                    c.cell_lat,
                    c.cell_lon,
                    c.raw_modis_cell_days,
                    c.raw_viirs_cell_days,
                    c.raw_modis_pixels,
                    c.raw_viirs_pixels,
                    c.harmonized_cell_days,
                    c.ci_lower_95,
                    c.ci_upper_95,
                    c.clear_sky_fraction,
                    c.z_score_anomaly,
                ]
            )
    elif run.track_type == "TRACK_A_FRP_HARMONIZATION":
        writer.writerow(
            [
                "run_id",
                "observation_id",
                "operator_version",
                "target_sensor",
                "footprint_area_km2",
                "detection_limit_mw",
                "detection_prob",
                "frp_raw",
                "frp_projected",
                "is_i4_saturated",
                "grid_cell_id",
                "valid_area_fraction",
                "grid_dominance_ratio",
            ]
        )
        results = db.scalars(
            select(MeasurementResult).where(MeasurementResult.run_id == run_id)
        ).all()
        for r in results:
            writer.writerow(
                [
                    run.id,
                    r.observation_id,
                    r.operator_version,
                    r.target_sensor,
                    r.footprint_area_km2,
                    r.detection_limit_mw,
                    r.detection_prob,
                    r.frp_raw,
                    r.frp_projected,
                    r.is_i4_saturated,
                    r.grid_cell_id,
                    r.valid_area_fraction,
                    r.grid_dominance_ratio,
                ]
            )
    elif run.track_type == "TRACK_A_MATCH":
        writer.writerow(
            [
                "run_id",
                "association_id",
                "modis_obs_id",
                "viirs_obs_id",
                "component_id",
                "relationship_status",
                "modis_degree",
                "viirs_degree",
                "delta_t_min",
                "centroid_dist_km",
                "iou",
                "o_small",
                "psf_weighted_overlap",
                "edge_score",
            ]
        )
        assocs = db.scalars(
            select(CandidateAssociation).where(CandidateAssociation.run_id == run_id)
        ).all()
        for a in assocs:
            writer.writerow(
                [
                    run.id,
                    a.id,
                    a.modis_obs_id,
                    a.viirs_obs_id,
                    a.component_id,
                    a.relationship_status,
                    a.modis_degree,
                    a.viirs_degree,
                    a.delta_t_min,
                    a.centroid_dist_km,
                    a.iou,
                    a.o_small,
                    a.psf_weighted_overlap,
                    a.edge_score,
                ]
            )
    else:
        writer.writerow(["run_id", "grid_cell_id", "date_utc", "sensor", "opportunity_state"])
        opps = db.scalars(
            select(ObservationOpportunity).where(ObservationOpportunity.run_id == run_id)
        ).all()
        for o in opps:
            writer.writerow(
                [run.id, o.grid_cell_id, o.date_utc.isoformat(), o.sensor, o.opportunity_state]
            )

    return buf.getvalue()


def export_run_manifest(db: Session, run_id: str) -> dict[str, Any]:
    """Generate a reproducibility manifest.json with SHA-256 provenance and caveats."""
    run = _get_run_or_raise(db, run_id)
    assets = list(db.scalars(select(RawAsset).order_by(RawAsset.ingested_at.asc())).all())

    return {
        "manifest_version": "1.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": run.id,
        "track_type": run.track_type,
        "status": run.status,
        "algorithm_version": ALGORITHM_VERSION,
        "started_at": run.started_at.isoformat(),
        "completed_at": run.completed_at.isoformat() if run.completed_at else None,
        "config_json": run.config_json,
        "diagnostics_json": run.diagnostics_json,
        "product_collections": ["MODIS C6.1 (MOD14/MYD14)", "VIIRS C2 (VNP14IMG/VJ114IMG/VJ214IMG)"],
        "contributing_raw_assets": [
            {
                "id": a.id,
                "sha256": a.sha256,
                "original_filename": a.original_filename,
                "file_format": a.file_format,
                "sensor": a.sensor,
                "platform": a.platform,
                "product_name": a.product_name,
                "record_count": a.record_count,
                "ingested_at": a.ingested_at.isoformat(),
            }
            for a in assets
        ],
        "environment": {
            "python_version": sys.version.split()[0],
            "os": platform.platform(),
            "fastapi": fastapi.__version__,
            "sqlalchemy": sqlalchemy.__version__,
            "shapely": shapely.__version__,
        },
        "scientific_caveats": [
            "Terra (post-2022) and Aqua (post-2024) orbital drift acquisitions are flagged (is_drifted_orbit=True) and excluded from cross-sensor calibration fitting.",
            "VIIRS I4 brightness temperatures >= 367 K are flagged (is_i4_saturated=True) for potential saturation/folding.",
            "FIRMS CSV-only ingestions without Level-2 swath masks receive ObservationOpportunity=UNKNOWN and clear_sky_fraction=None.",
        ],
    }
