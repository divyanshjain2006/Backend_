from __future__ import annotations

from datetime import date, datetime, time, timezone
from typing import Any

from sqlalchemy import or_, select
from sqlalchemy.orm import Session, joinedload

from app.models.domain import (
    CandidateAssociation,
    FireObservation,
    GridCalendarCell,
    MeasurementResult,
    ObservationOpportunity,
    RawAsset,
)
from app.services.track_b.grid import build_grid_cell_spec


def _compute_evidence_tags(
    *,
    has_raw_obs: bool,
    has_source_qa: bool,
    has_l2_opportunity: bool,
    has_geometry: bool,
    has_associations: bool,
    has_measurement_result: bool,
    has_unknown_opportunity: bool,
) -> list[str]:
    tags: list[str] = []
    if has_raw_obs:
        tags.append("DIRECT_SOURCE_OBSERVATION")
    if has_source_qa or has_l2_opportunity:
        tags.append("SOURCE_QA_SUPPORTED")
    if has_geometry:
        tags.append("GEOMETRY_DERIVED")
    if has_associations:
        tags.append("CANDIDATE_ASSOCIATION")
    if has_measurement_result:
        tags.append("MODEL_ADJUSTED")
    if has_unknown_opportunity or not has_l2_opportunity:
        tags.append("UNKNOWN_OR_INSUFFICIENT")
    return tags


def _serialize_asset(asset: RawAsset | None) -> dict[str, Any] | None:
    if asset is None:
        return None
    meta = asset.metadata_json or {}
    collection = meta.get("collection") or (
        "C6.1" if asset.sensor.upper() == "MODIS" else "C2"
    )
    return {
        "id": asset.id,
        "sha256": asset.sha256,
        "original_filename": asset.original_filename,
        "file_format": asset.file_format,
        "sensor": asset.sensor,
        "platform": asset.platform,
        "product_id": asset.product_name,
        "collection": collection,
        "ingested_at": asset.ingested_at.isoformat(),
    }


def inspect_observation_evidence(
    db: Session,
    obs_id: str,
    *,
    resolution_deg: float = 0.05,
) -> dict[str, Any] | None:
    """Aggregate complete forensic lineage for a single FireObservation."""
    obs = db.scalar(
        select(FireObservation)
        .options(joinedload(FireObservation.raw_asset), joinedload(FireObservation.qc_result))
        .where(FireObservation.id == obs_id)
    )
    if obs is None:
        return None

    spec = build_grid_cell_spec(obs.latitude, obs.longitude, resolution_deg)
    obs_date = obs.acq_datetime.date()

    # QC context
    qc_res = obs.qc_result
    qc_card = {
        "qc_status": qc_res.qc_status if qc_res else "VALID",
        "is_drifted_orbit": obs.is_drifted_orbit,
        "is_high_vza": obs.is_high_vza,
        "is_i4_saturated": obs.is_i4_saturated,
        "warnings_json": qc_res.reasons_json if qc_res else None,
    }

    # ObservationOpportunity context for (grid_cell_id, date_utc)
    opp_rows = list(
        db.scalars(
            select(ObservationOpportunity).where(
                ObservationOpportunity.grid_cell_id == spec.grid_cell_id,
                ObservationOpportunity.date_utc == obs_date,
            )
        ).all()
    )
    opportunity_context = {
        opp.sensor.upper(): {
            "opportunity_state": opp.opportunity_state,
            "valid_area_fraction": opp.valid_area_fraction,
            "clear_sky_fraction": opp.clear_sky_fraction,
            "fire_pixel_count": opp.fire_pixel_count,
            "product": opp.product,
        }
        for opp in opp_rows
    }

    # Bipartite graph edges
    assocs = list(
        db.scalars(
            select(CandidateAssociation).where(
                or_(
                    CandidateAssociation.modis_obs_id == obs.id,
                    CandidateAssociation.viirs_obs_id == obs.id,
                )
            )
        ).all()
    )
    assoc_cards = [
        {
            "id": a.id,
            "run_id": a.run_id,
            "component_id": a.component_id,
            "relationship_status": a.relationship_status,
            "peer_obs_id": a.viirs_obs_id if a.modis_obs_id == obs.id else a.modis_obs_id,
            "method": a.method,
            "delta_t_min": a.delta_t_min,
            "centroid_dist_km": a.centroid_dist_km,
            "iou": a.iou,
            "o_small": a.o_small,
            "psf_weighted_overlap": a.psf_weighted_overlap,
            "edge_score": a.edge_score,
        }
        for a in assocs
    ]

    # MeasurementResult outputs
    meas_rows = list(
        db.scalars(
            select(MeasurementResult).where(MeasurementResult.observation_id == obs.id)
        ).all()
    )
    meas_cards = [
        {
            "id": m.id,
            "run_id": m.run_id,
            "operator_version": m.operator_version,
            "target_sensor": m.target_sensor,
            "footprint_area_km2": m.footprint_area_km2,
            "detection_limit_mw": m.detection_limit_mw,
            "detection_prob": m.detection_prob,
            "frp_raw": m.frp_raw,
            "frp_projected": m.frp_projected,
            "is_i4_saturated": m.is_i4_saturated,
            "valid_area_fraction": m.valid_area_fraction,
            "grid_dominance_ratio": m.grid_dominance_ratio,
        }
        for m in meas_rows
    ]

    has_l2_opp = any(o.opportunity_state != "UNKNOWN" for o in opp_rows)
    has_unknown_opp = any(o.opportunity_state == "UNKNOWN" for o in opp_rows)
    tags = _compute_evidence_tags(
        has_raw_obs=True,
        has_source_qa=obs.source_qa is not None,
        has_l2_opportunity=has_l2_opp,
        has_geometry=obs.footprint_wkt is not None or obs.psf_footprint_wkt is not None,
        has_associations=len(assocs) > 0,
        has_measurement_result=len(meas_rows) > 0,
        has_unknown_opportunity=has_unknown_opp,
    )

    return {
        "observation_id": obs.id,
        "grid_cell_id": spec.grid_cell_id,
        "date_utc": obs_date.isoformat(),
        "sensor": obs.sensor,
        "platform": obs.platform,
        "product": obs.product,
        "acq_datetime": obs.acq_datetime.isoformat(),
        "latitude": obs.latitude,
        "longitude": obs.longitude,
        "vza": obs.vza,
        "native_measurements": {
            "frp_raw": obs.frp_raw,
            "bt_mir": obs.bt_mir,
            "bt_tir": obs.bt_tir,
            "confidence_raw": obs.confidence_raw,
            "source_qa": obs.source_qa,
        },
        "raw_asset": _serialize_asset(obs.raw_asset),
        "qc": qc_card,
        "opportunity_context": opportunity_context,
        "candidate_associations": assoc_cards,
        "measurement_results": meas_cards,
        "evidence_tags": tags,
    }


def inspect_cell_day_evidence(
    db: Session,
    *,
    grid_cell_id: str,
    date_utc: date,
    resolution_deg: float = 0.05,
) -> dict[str, Any]:
    """Aggregate complete multi-sensor evidence breakdown for a (grid_cell_id, date_utc)."""
    dt_start = datetime.combine(date_utc, time.min, tzinfo=timezone.utc)
    dt_end = datetime.combine(date_utc, time.max, tzinfo=timezone.utc)

    # Calendar cells for this (grid_cell_id, date_utc)
    cal_cells = list(
        db.scalars(
            select(GridCalendarCell).where(
                GridCalendarCell.grid_cell_id == grid_cell_id,
                GridCalendarCell.date_utc == date_utc,
            )
        ).all()
    )

    # Opportunity records
    opp_rows = list(
        db.scalars(
            select(ObservationOpportunity).where(
                ObservationOpportunity.grid_cell_id == grid_cell_id,
                ObservationOpportunity.date_utc == date_utc,
            )
        ).all()
    )

    # Observations falling inside this grid cell on date_utc
    day_obs = list(
        db.scalars(
            select(FireObservation)
            .options(joinedload(FireObservation.raw_asset), joinedload(FireObservation.qc_result))
            .where(
                FireObservation.acq_datetime >= dt_start,
                FireObservation.acq_datetime <= dt_end,
            )
        )
        .unique()
        .all()
    )
    cell_obs = [
        o
        for o in day_obs
        if build_grid_cell_spec(o.latitude, o.longitude, resolution_deg).grid_cell_id
        == grid_cell_id
    ]
    cell_obs_ids = {o.id for o in cell_obs}

    assocs = (
        list(
            db.scalars(
                select(CandidateAssociation).where(
                    or_(
                        CandidateAssociation.modis_obs_id.in_(cell_obs_ids),
                        CandidateAssociation.viirs_obs_id.in_(cell_obs_ids),
                    )
                )
            ).all()
        )
        if cell_obs_ids
        else []
    )
    meas_rows = (
        list(
            db.scalars(
                select(MeasurementResult).where(
                    MeasurementResult.observation_id.in_(cell_obs_ids)
                )
            ).all()
        )
        if cell_obs_ids
        else []
    )

    contributing_assets: dict[str, dict[str, Any]] = {}
    for o in cell_obs:
        if o.raw_asset is not None and o.raw_asset.id not in contributing_assets:
            serialized = _serialize_asset(o.raw_asset)
            if serialized is not None:
                contributing_assets[o.raw_asset.id] = serialized

    has_l2_opp = any(o.opportunity_state != "UNKNOWN" for o in opp_rows)
    has_unknown_opp = any(o.opportunity_state == "UNKNOWN" for o in opp_rows)
    tags = _compute_evidence_tags(
        has_raw_obs=len(cell_obs) > 0,
        has_source_qa=any(o.source_qa is not None for o in cell_obs),
        has_l2_opportunity=has_l2_opp,
        has_geometry=any(o.footprint_wkt is not None for o in cell_obs),
        has_associations=len(assocs) > 0,
        has_measurement_result=len(meas_rows) > 0,
        has_unknown_opportunity=has_unknown_opp,
    )

    return {
        "grid_cell_id": grid_cell_id,
        "date_utc": date_utc.isoformat(),
        "observations_count": len(cell_obs),
        "observations": [
            {
                "id": o.id,
                "sensor": o.sensor,
                "platform": o.platform,
                "acq_datetime": o.acq_datetime.isoformat(),
                "frp_raw": o.frp_raw,
                "is_drifted_orbit": o.is_drifted_orbit,
                "is_high_vza": o.is_high_vza,
                "is_i4_saturated": o.is_i4_saturated,
            }
            for o in cell_obs
        ],
        "opportunities": [
            {
                "sensor": opp.sensor,
                "platform": opp.platform,
                "opportunity_state": opp.opportunity_state,
                "valid_area_fraction": opp.valid_area_fraction,
                "clear_sky_fraction": opp.clear_sky_fraction,
                "fire_pixel_count": opp.fire_pixel_count,
            }
            for opp in opp_rows
        ],
        "calendar_cells": [
            {
                "run_id": c.run_id,
                "day_night": c.day_night,
                "raw_modis_cell_days": c.raw_modis_cell_days,
                "raw_viirs_cell_days": c.raw_viirs_cell_days,
                "harmonized_cell_days": c.harmonized_cell_days,
                "ci_lower_95": c.ci_lower_95,
                "ci_upper_95": c.ci_upper_95,
                "z_score_anomaly": c.z_score_anomaly,
            }
            for c in cal_cells
        ],
        "candidate_associations_count": len(assocs),
        "measurement_results_count": len(meas_rows),
        "contributing_raw_assets": list(contributing_assets.values()),
        "evidence_tags": tags,
    }
