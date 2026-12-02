from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any

from shapely import wkt as shapely_wkt
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    event,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.types import TypeDecorator

from app.core.database import Base


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid_str() -> str:
    return str(uuid.uuid4())


class WKTGeometry(TypeDecorator):
    """Stores Shapely geometries as WKT Text in SQLite/PostgreSQL.

    Can be swapped to geoalchemy2.Geometry('POLYGON', srid=4326) when enabling PostGIS
    without changing application-level Shapely Polygon usage.
    """

    impl = Text
    cache_ok = True

    def process_bind_param(self, value: BaseGeometry | str | None, dialect: Any) -> str | None:
        if value is None:
            return None
        if isinstance(value, str):
            # Validate WKT string round-trip
            return shapely_wkt.loads(value).wkt
        if isinstance(value, BaseGeometry):
            return value.wkt
        raise TypeError(f"Expected Shapely geometry or WKT string, got {type(value)!r}")

    def process_result_value(self, value: str | None, dialect: Any) -> BaseGeometry | None:
        if value is None:
            return None
        return shapely_wkt.loads(value)


class RawAsset(Base):
    """Immutable provenance record for every ingested raw satellite file."""

    __tablename__ = "raw_assets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    sha256: Mapped[str] = mapped_column(String(64), unique=True, index=True, nullable=False)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_path: Mapped[str] = mapped_column(String(512), nullable=False)
    file_format: Mapped[str] = mapped_column(String(32), nullable=False)  # CSV, NETCDF4, HDF4
    sensor: Mapped[str] = mapped_column(String(32), index=True, nullable=False)  # MODIS, VIIRS
    platform: Mapped[str] = mapped_column(String(32), index=True, nullable=False)  # Terra, Aqua, SNPP, NOAA-20, NOAA-21
    product_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    ingested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    record_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    metadata_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    observations: Mapped[list[FireObservation]] = relationship(
        back_populates="raw_asset",
        cascade="all, delete-orphan",
    )


class FireObservation(Base):
    """Standardized active-fire observation linked to its immutable RawAsset.

    Preserves native measurements untouched alongside standardized QC flags and
    WKT/bbox footprint geometry.
    """

    __tablename__ = "fire_observations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    raw_asset_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("raw_assets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )

    # Instrument & acquisition metadata
    sensor: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    platform: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    product: Mapped[str | None] = mapped_column(String(64), nullable=True)
    acq_datetime: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), index=True, nullable=False
    )
    daynight: Mapped[str | None] = mapped_column(String(4), nullable=True)  # "D", "N", or None

    # Geolocation & pixel geometry
    latitude: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    vza: Mapped[float | None] = mapped_column(Float, nullable=True)  # View Zenith Angle (deg)
    track_size_km: Mapped[float | None] = mapped_column(Float, nullable=True)
    scan_size_km: Mapped[float | None] = mapped_column(Float, nullable=True)

    footprint_wkt: Mapped[Polygon | None] = mapped_column(WKTGeometry, nullable=True)
    psf_footprint_wkt: Mapped[Polygon | None] = mapped_column(WKTGeometry, nullable=True)
    min_lat: Mapped[float | None] = mapped_column(Float, index=True, nullable=True)
    min_lon: Mapped[float | None] = mapped_column(Float, index=True, nullable=True)
    max_lat: Mapped[float | None] = mapped_column(Float, index=True, nullable=True)
    max_lon: Mapped[float | None] = mapped_column(Float, index=True, nullable=True)

    # Native measurements (preserved untouched; None when absent in source)
    frp_raw: Mapped[float | None] = mapped_column(Float, nullable=True)
    bt_mir: Mapped[float | None] = mapped_column(Float, nullable=True)
    bt_tir: Mapped[float | None] = mapped_column(Float, nullable=True)
    confidence_raw: Mapped[str | None] = mapped_column(String(32), nullable=True)
    source_qa: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Standardized confidence & 2026 physical caveat flags
    confidence_std: Mapped[str | None] = mapped_column(String(16), nullable=True)
    is_drifted_orbit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_high_vza: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_i4_saturated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    # Non-destructive overflow for extra native attributes
    extra_attributes: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    raw_asset: Mapped[RawAsset] = relationship(back_populates="observations")
    qc_result: Mapped[QCResult | None] = relationship(
        back_populates="observation",
        uselist=False,
        cascade="all, delete-orphan",
    )

    @property
    def footprint(self) -> Polygon | None:
        """Return the pixel footprint as a Shapely Polygon."""
        return self.footprint_wkt

    @footprint.setter
    def footprint(self, polygon: Polygon | None) -> None:
        """Set the pixel footprint and synchronize bounding-box columns."""
        self.footprint_wkt = polygon
        self._sync_bbox_from_footprint()

    def _sync_bbox_from_footprint(self) -> None:
        geom = self.psf_footprint_wkt or self.footprint_wkt
        if geom is None:
            return
        minx, miny, maxx, maxy = geom.bounds
        self.min_lon = float(minx)
        self.min_lat = float(miny)
        self.max_lon = float(maxx)
        self.max_lat = float(maxy)


@event.listens_for(FireObservation, "before_insert")
@event.listens_for(FireObservation, "before_update")
def _sync_observation_bbox(_mapper: Any, _connection: Any, target: FireObservation) -> None:
    """Ensure bbox columns are always populated whenever footprint_wkt is set."""
    if target.footprint_wkt is not None and (
        target.min_lat is None
        or target.min_lon is None
        or target.max_lat is None
        or target.max_lon is None
    ):
        target._sync_bbox_from_footprint()


class QCResult(Base):
    """Explicit quality-control verdict linked to a FireObservation."""

    __tablename__ = "qc_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    observation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("fire_observations.id", ondelete="CASCADE"),
        unique=True,
        index=True,
        nullable=False,
    )
    qc_status: Mapped[str] = mapped_column(
        String(16), default="VALID", index=True, nullable=False
    )  # VALID, FLAGGED, INVALID
    is_drifted_orbit: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_high_vza: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    is_i4_saturated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    reasons_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )

    observation: Mapped[FireObservation] = relationship(back_populates="qc_result")


class ProcessingRun(Base):
    """Provenance and configuration log for Track B harmonization & calendar runs."""

    __tablename__ = "processing_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    track_type: Mapped[str] = mapped_column(
        String(64), default="TRACK_B_CALENDAR", index=True, nullable=False
    )
    status: Mapped[str] = mapped_column(
        String(32), default="RUNNING", index=True, nullable=False
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utc_now, nullable=False
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    config_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    diagnostics_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    grid_cells: Mapped[list[GridCalendarCell]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
    )


class GridCalendarCell(Base):
    """Coverage-aware, harmonized burning-activity cell-day record for Track B."""

    __tablename__ = "grid_calendar_cells"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    grid_cell_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    date_utc: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    day_night: Mapped[str] = mapped_column(String(8), index=True, nullable=False)  # DAY / NIGHT
    season: Mapped[str] = mapped_column(String(16), index=True, nullable=False)  # DJF/MAM/JJA/SON

    cell_lat: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    cell_lon: Mapped[float] = mapped_column(Float, index=True, nullable=False)
    footprint_wkt: Mapped[Polygon | None] = mapped_column(WKTGeometry, nullable=True)
    min_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    min_lon: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_lat: Mapped[float | None] = mapped_column(Float, nullable=True)
    max_lon: Mapped[float | None] = mapped_column(Float, nullable=True)

    raw_modis_cell_days: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    raw_viirs_cell_days: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    raw_modis_pixels: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    raw_viirs_pixels: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    harmonized_cell_days: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    ci_lower_95: Mapped[float | None] = mapped_column(Float, nullable=True)
    ci_upper_95: Mapped[float | None] = mapped_column(Float, nullable=True)
    clear_sky_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)
    z_score_anomaly: Mapped[float | None] = mapped_column(Float, nullable=True)

    run: Mapped[ProcessingRun] = relationship(back_populates="grid_cells")


class ObservationOpportunity(Base):
    """Level-2 swath observation opportunity state per grid cell, date, and sensor."""

    __tablename__ = "observation_opportunities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    raw_asset_id: Mapped[str | None] = mapped_column(
        String(36),
        ForeignKey("raw_assets.id", ondelete="SET NULL"),
        index=True,
        nullable=True,
    )
    grid_cell_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    date_utc: Mapped[date] = mapped_column(Date, index=True, nullable=False)
    sensor: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    platform: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    product: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # DETECTED, VALID_NO_DETECTION, CLOUD_OBSCURED, INVALID_QUALITY, NOT_COVERED, UNKNOWN
    opportunity_state: Mapped[str] = mapped_column(String(32), index=True, nullable=False)
    valid_area_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)
    clear_sky_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)
    fire_pixel_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    cell_lat: Mapped[float] = mapped_column(Float, nullable=False)
    cell_lon: Mapped[float] = mapped_column(Float, nullable=False)
    footprint_wkt: Mapped[Polygon | None] = mapped_column(WKTGeometry, nullable=True)

    run: Mapped[ProcessingRun] = relationship()


class CandidateAssociation(Base):
    """Many-to-many bipartite graph edge linking a MODIS and VIIRS observation."""

    __tablename__ = "candidate_associations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    modis_obs_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("fire_observations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    viirs_obs_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("fire_observations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    method: Mapped[str] = mapped_column(String(32), nullable=False)
    component_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    relationship_status: Mapped[str] = mapped_column(
        String(32), index=True, nullable=False
    )  # SINGLE_CANDIDATE, MULTIPLE_CANDIDATES, AMBIGUOUS_GROUP

    modis_degree: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    viirs_degree: Mapped[int] = mapped_column(Integer, default=1, nullable=False)

    delta_t_min: Mapped[float] = mapped_column(Float, nullable=False)
    centroid_dist_km: Mapped[float] = mapped_column(Float, nullable=False)
    iou: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    o_small: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    psf_weighted_overlap: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
    edge_score: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)

    run: Mapped[ProcessingRun] = relationship()


class MeasurementResult(Base):
    """Derived FRP observation operator outputs (Sofiev & Kouznetsov, 2026)."""

    __tablename__ = "measurement_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid_str)
    run_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("processing_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    observation_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("fire_observations.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    operator_version: Mapped[str] = mapped_column(
        String(64), default="SOFIEV_2026_V1", nullable=False
    )
    target_sensor: Mapped[str] = mapped_column(String(32), nullable=False)

    footprint_area_km2: Mapped[float] = mapped_column(Float, nullable=False)
    detection_limit_mw: Mapped[float] = mapped_column(Float, nullable=False)
    detection_prob: Mapped[float] = mapped_column(Float, nullable=False)
    frp_raw: Mapped[float | None] = mapped_column(Float, nullable=True)
    frp_projected: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_i4_saturated: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    grid_cell_id: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)
    valid_area_fraction: Mapped[float | None] = mapped_column(Float, nullable=True)
    grid_dominance_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)
    notes_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)

    run: Mapped[ProcessingRun] = relationship()
    observation: Mapped[FireObservation] = relationship()
