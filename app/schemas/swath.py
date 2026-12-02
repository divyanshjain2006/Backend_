from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class BuildFootprintsRequest(BaseModel):
    """Request payload to reconstruct nominal and PSF-buffered footprints."""

    raw_asset_id: str | None = None
    min_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    max_lat: float | None = Field(default=None, ge=-90.0, le=90.0)
    min_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    max_lon: float | None = Field(default=None, ge=-180.0, le=180.0)
    start_date: date | None = None
    end_date: date | None = None


class BuildFootprintsResponse(BaseModel):
    """GeoJSON FeatureCollection of nominal vs. PSF-buffered footprints."""

    observations_updated: int
    geojson: dict[str, Any]


class OpportunityEvaluateRequest(BaseModel):
    """Request payload to evaluate Level-2 swath observation opportunities."""

    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)
    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    start_date: date
    end_date: date
    resolution_deg: float = Field(default=0.05, gt=0.0, le=1.0)
    min_valid_fraction: float = Field(default=0.5, ge=0.0, le=1.0)
    raw_asset_id: str | None = None


class OpportunityEvaluateResponse(BaseModel):
    """Summary counts across the 6 canonical opportunity states."""

    run_id: str
    status: str
    opportunities_evaluated: int
    state_counts: dict[str, int]


class DisagreementRecord(BaseModel):
    """Cell-day comparison between MODIS and VIIRS opportunity states."""

    grid_cell_id: str
    date_utc: date
    modis_state: str
    viirs_state: str
    disagreement_category: str


class DisagreementsResponse(BaseModel):
    """Summary of MODIS vs. VIIRS opportunity disagreements."""

    total_paired_cell_days: int
    viirs_only_breakdown: dict[str, int]
    modis_only_breakdown: dict[str, int]
    records: list[DisagreementRecord]


class MatchRunRequest(BaseModel):
    """Request payload to execute bipartite MODIS-VIIRS matching."""

    min_lat: float = Field(ge=-90.0, le=90.0)
    max_lat: float = Field(ge=-90.0, le=90.0)
    min_lon: float = Field(ge=-180.0, le=180.0)
    max_lon: float = Field(ge=-180.0, le=180.0)
    start_dt: datetime
    end_dt: datetime
    method: Literal["BASELINE_HAVERSINE", "FOOTPRINT_PSF_GRAPH"] = "FOOTPRINT_PSF_GRAPH"
    max_dist_km: float = Field(default=2.0, gt=0.0)
    max_delta_t_min: float = Field(default=30.0, ge=5.0, le=120.0)
    max_boundary_dist_km: float = Field(default=0.25, ge=0.0)
    tau_t_min: float = Field(default=15.0, gt=0.0)
    resolution_deg: float = Field(default=0.05, gt=0.0, le=1.0)


class MatchRunResponse(BaseModel):
    """Topology summary and GeoJSON lines connecting matched centroids."""

    run_id: str
    status: str
    method: str
    summary: dict[str, Any]
    geojson: dict[str, Any]


class GraphNodeSchema(BaseModel):
    id: str
    sensor: str
    platform: str
    latitude: float
    longitude: float
    frp_raw: float | None = None
    vza: float | None = None
    footprint_geojson: dict[str, Any] | None = None


class GraphEdgeSchema(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    modis_obs_id: str
    viirs_obs_id: str
    component_id: str
    relationship_status: str
    modis_degree: int
    viirs_degree: int
    delta_t_min: float
    centroid_dist_km: float
    iou: float
    o_small: float
    psf_weighted_overlap: float
    edge_score: float


class BipartiteGraphResponse(BaseModel):
    """Full bipartite graph nodes, edges, and connected components for a run."""

    run_id: str
    nodes: list[GraphNodeSchema]
    edges: list[GraphEdgeSchema]
    components: dict[str, dict[str, Any]]


class FrpHarmonizeRequest(BaseModel):
    """Request payload to run Sofiev (2026) FRP observation operators."""

    match_run_id: str
    resolution_deg: float = Field(default=0.05, gt=0.0, le=1.0)


class FrpHarmonizeResponse(BaseModel):
    """Comparative raw vs. operator-projected statistics and diagnostics."""

    run_id: str
    status: str
    diagnostics: dict[str, Any]
