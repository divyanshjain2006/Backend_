from __future__ import annotations

from collections import Counter, defaultdict
from datetime import date, datetime, time, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from shapely.geometry import mapping
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.domain import (
    CandidateAssociation,
    FireObservation,
    ObservationOpportunity,
    ProcessingRun,
)
from app.schemas.swath import (
    BipartiteGraphResponse,
    BuildFootprintsRequest,
    BuildFootprintsResponse,
    DisagreementRecord,
    DisagreementsResponse,
    FrpHarmonizeRequest,
    FrpHarmonizeResponse,
    GraphEdgeSchema,
    GraphNodeSchema,
    MatchRunRequest,
    MatchRunResponse,
    OpportunityEvaluateRequest,
    OpportunityEvaluateResponse,
)
from app.services.track_a.footprints import apply_footprints_to_observations
from app.services.track_a.frp_operator import run_frp_harmonization
from app.services.track_a.matcher import run_bipartite_matching
from app.services.track_a.opportunity import evaluate_observation_opportunities

router = APIRouter(prefix="/api/v1/track-a", tags=["Track A: Swath & Footprints"])


@router.post("/footprints/build", response_model=BuildFootprintsResponse)
def build_track_a_footprints(
    payload: BuildFootprintsRequest,
    db: Session = Depends(get_db),
) -> BuildFootprintsResponse:
    """Reconstruct nominal & PSF-buffered polygons for matching FireObservations."""
    stmt = select(FireObservation)
    if payload.raw_asset_id:
        stmt = stmt.where(FireObservation.raw_asset_id == payload.raw_asset_id)
    if payload.min_lat is not None:
        stmt = stmt.where(FireObservation.latitude >= payload.min_lat)
    if payload.max_lat is not None:
        stmt = stmt.where(FireObservation.latitude <= payload.max_lat)
    if payload.min_lon is not None:
        stmt = stmt.where(FireObservation.longitude >= payload.min_lon)
    if payload.max_lon is not None:
        stmt = stmt.where(FireObservation.longitude <= payload.max_lon)
    if payload.start_date is not None:
        stmt = stmt.where(
            FireObservation.acq_datetime
            >= datetime.combine(payload.start_date, time.min, tzinfo=timezone.utc)
        )
    if payload.end_date is not None:
        stmt = stmt.where(
            FireObservation.acq_datetime
            <= datetime.combine(payload.end_date, time.max, tzinfo=timezone.utc)
        )

    observations = list(db.scalars(stmt).all())
    updated = apply_footprints_to_observations(observations)
    db.commit()

    features: list[dict[str, Any]] = []
    for obs in observations:
        base_props = {
            "observation_id": obs.id,
            "sensor": obs.sensor,
            "platform": obs.platform,
            "vza": obs.vza,
            "scan_size_km": obs.scan_size_km,
            "track_size_km": obs.track_size_km,
        }
        if obs.footprint_wkt is not None:
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(obs.footprint_wkt),
                    "properties": {**base_props, "footprint_type": "nominal"},
                }
            )
        if obs.psf_footprint_wkt is not None:
            features.append(
                {
                    "type": "Feature",
                    "geometry": mapping(obs.psf_footprint_wkt),
                    "properties": {**base_props, "footprint_type": "psf"},
                }
            )

    return BuildFootprintsResponse(
        observations_updated=updated,
        geojson={"type": "FeatureCollection", "features": features},
    )


@router.post("/opportunity/evaluate", response_model=OpportunityEvaluateResponse)
def evaluate_track_a_opportunity(
    payload: OpportunityEvaluateRequest,
    db: Session = Depends(get_db),
) -> OpportunityEvaluateResponse:
    """Evaluate Level-2 swath observation opportunities onto grid cells."""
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

    run, opportunities, state_counts = evaluate_observation_opportunities(
        db=db,
        min_lat=payload.min_lat,
        max_lat=payload.max_lat,
        min_lon=payload.min_lon,
        max_lon=payload.max_lon,
        start_date=payload.start_date,
        end_date=payload.end_date,
        resolution_deg=payload.resolution_deg,
        min_valid_fraction=payload.min_valid_fraction,
        raw_asset_id=payload.raw_asset_id,
    )
    return OpportunityEvaluateResponse(
        run_id=run.id,
        status=run.status,
        opportunities_evaluated=len(opportunities),
        state_counts=state_counts,
    )


@router.get("/opportunity/disagreements", response_model=DisagreementsResponse)
def get_track_a_disagreements(
    run_id: str | None = Query(default=None),
    grid_cell_id: str | None = Query(default=None),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    db: Session = Depends(get_db),
) -> DisagreementsResponse:
    """Compare MODIS vs. VIIRS ObservationOpportunity states for paired cell-days."""
    stmt = select(ObservationOpportunity)
    if run_id is not None:
        stmt = stmt.where(ObservationOpportunity.run_id == run_id)
    if grid_cell_id is not None:
        stmt = stmt.where(ObservationOpportunity.grid_cell_id == grid_cell_id)
    if start_date is not None:
        stmt = stmt.where(ObservationOpportunity.date_utc >= start_date)
    if end_date is not None:
        stmt = stmt.where(ObservationOpportunity.date_utc <= end_date)

    rows = list(db.scalars(stmt).all())

    paired: dict[tuple[str, date], dict[str, str]] = defaultdict(dict)
    for row in rows:
        sensor_key = row.sensor.strip().upper()
        if sensor_key in ("MODIS", "VIIRS"):
            paired[(row.grid_cell_id, row.date_utc)][sensor_key] = row.opportunity_state

    viirs_only: Counter[str] = Counter()
    modis_only: Counter[str] = Counter()
    records: list[DisagreementRecord] = []
    paired_count = 0

    for (cell_id, d_utc), states in sorted(paired.items()):
        if "MODIS" not in states or "VIIRS" not in states:
            continue
        paired_count += 1
        m_state = states["MODIS"]
        v_state = states["VIIRS"]
        if v_state == "DETECTED" and m_state != "DETECTED":
            viirs_only[m_state] += 1
            records.append(
                DisagreementRecord(
                    grid_cell_id=cell_id,
                    date_utc=d_utc,
                    modis_state=m_state,
                    viirs_state=v_state,
                    disagreement_category=f"VIIRS_ONLY_MODIS_{m_state}",
                )
            )
        elif m_state == "DETECTED" and v_state != "DETECTED":
            modis_only[v_state] += 1
            records.append(
                DisagreementRecord(
                    grid_cell_id=cell_id,
                    date_utc=d_utc,
                    modis_state=m_state,
                    viirs_state=v_state,
                    disagreement_category=f"MODIS_ONLY_VIIRS_{v_state}",
                )
            )

    return DisagreementsResponse(
        total_paired_cell_days=paired_count,
        viirs_only_breakdown=dict(viirs_only),
        modis_only_breakdown=dict(modis_only),
        records=records,
    )


@router.post("/match/run", response_model=MatchRunResponse)
def run_track_a_matching(
    payload: MatchRunRequest,
    db: Session = Depends(get_db),
) -> MatchRunResponse:
    """Execute BASELINE_HAVERSINE or FOOTPRINT_PSF_GRAPH bipartite matching."""
    if payload.min_lat >= payload.max_lat or payload.min_lon >= payload.max_lon:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid bounding box: min_lat < max_lat and min_lon < max_lon required.",
        )
    if payload.start_dt > payload.end_dt:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid time window: start_dt must be <= end_dt.",
        )

    run, associations, summary = run_bipartite_matching(
        db=db,
        min_lat=payload.min_lat,
        max_lat=payload.max_lat,
        min_lon=payload.min_lon,
        max_lon=payload.max_lon,
        start_dt=payload.start_dt,
        end_dt=payload.end_dt,
        method=payload.method,
        max_dist_km=payload.max_dist_km,
        max_delta_t_min=payload.max_delta_t_min,
        max_boundary_dist_km=payload.max_boundary_dist_km,
        tau_t_min=payload.tau_t_min,
        resolution_deg=payload.resolution_deg,
    )

    obs_ids = {a.modis_obs_id for a in associations} | {a.viirs_obs_id for a in associations}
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

    features: list[dict[str, Any]] = []
    for assoc in associations:
        m = obs_map.get(assoc.modis_obs_id)
        v = obs_map.get(assoc.viirs_obs_id)
        if m is None or v is None:
            continue
        features.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[m.longitude, m.latitude], [v.longitude, v.latitude]],
                },
                "properties": {
                    "association_id": assoc.id,
                    "component_id": assoc.component_id,
                    "relationship_status": assoc.relationship_status,
                    "edge_score": assoc.edge_score,
                    "psf_weighted_overlap": assoc.psf_weighted_overlap,
                    "iou": assoc.iou,
                },
            }
        )

    return MatchRunResponse(
        run_id=run.id,
        status=run.status,
        method=payload.method,
        summary=summary,
        geojson={"type": "FeatureCollection", "features": features},
    )


@router.get("/match/graph/{run_id}", response_model=BipartiteGraphResponse)
def get_track_a_match_graph(
    run_id: str,
    db: Session = Depends(get_db),
) -> BipartiteGraphResponse:
    """Return full bipartite graph nodes, edges, and connected components for a run."""
    run = db.get(ProcessingRun, run_id)
    if run is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ProcessingRun not found")

    edges = list(
        db.scalars(
            select(CandidateAssociation).where(CandidateAssociation.run_id == run_id)
        ).all()
    )
    obs_ids = {e.modis_obs_id for e in edges} | {e.viirs_obs_id for e in edges}
    obs_rows = (
        list(db.scalars(select(FireObservation).where(FireObservation.id.in_(obs_ids))).all())
        if obs_ids
        else []
    )

    nodes = [
        GraphNodeSchema(
            id=o.id,
            sensor=o.sensor,
            platform=o.platform,
            latitude=o.latitude,
            longitude=o.longitude,
            frp_raw=o.frp_raw,
            vza=o.vza,
            footprint_geojson=mapping(o.footprint_wkt) if o.footprint_wkt is not None else None,
        )
        for o in obs_rows
    ]

    components: dict[str, dict[str, Any]] = {}
    for e in edges:
        comp = components.get(e.component_id)
        if comp is None:
            components[e.component_id] = {
                "relationship_status": e.relationship_status,
                "modis_ids": [e.modis_obs_id],
                "viirs_ids": [e.viirs_obs_id],
                "edge_ids": [e.id],
            }
        else:
            if e.modis_obs_id not in comp["modis_ids"]:
                comp["modis_ids"].append(e.modis_obs_id)
            if e.viirs_obs_id not in comp["viirs_ids"]:
                comp["viirs_ids"].append(e.viirs_obs_id)
            comp["edge_ids"].append(e.id)

    return BipartiteGraphResponse(
        run_id=run_id,
        nodes=nodes,
        edges=[GraphEdgeSchema.model_validate(e) for e in edges],
        components=components,
    )


@router.post("/frp/harmonize", response_model=FrpHarmonizeResponse)
def harmonize_track_a_frp(
    payload: FrpHarmonizeRequest,
    db: Session = Depends(get_db),
) -> FrpHarmonizeResponse:
    """Run Sofiev & Kouznetsov (2026) FRP observation operators for a matched run."""
    try:
        run, _results, diagnostics = run_frp_harmonization(
            db=db,
            match_run_id=payload.match_run_id,
            resolution_deg=payload.resolution_deg,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc

    return FrpHarmonizeResponse(
        run_id=run.id,
        status=run.status,
        diagnostics=diagnostics,
    )
