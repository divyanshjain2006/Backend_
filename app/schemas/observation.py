from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class RawAssetRead(BaseModel):
    """Provenance metadata for an ingested raw satellite file."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    sha256: str
    original_filename: str
    stored_path: str
    file_format: str
    sensor: str
    platform: str
    product_name: str | None = None
    file_size_bytes: int
    ingested_at: datetime
    record_count: int
    metadata_json: dict[str, Any] | None = None


class FireObservationCreate(BaseModel):
    """Normalized internal payload produced by ingestion adapters."""

    sensor: str
    platform: str
    product: str | None = None
    acq_datetime: datetime
    daynight: str | None = None

    latitude: float = Field(ge=-90.0, le=90.0)
    longitude: float = Field(ge=-180.0, le=180.0)
    vza: float | None = Field(default=None, ge=0.0, le=90.0)
    track_size_km: float | None = Field(default=None, ge=0.0)
    scan_size_km: float | None = Field(default=None, ge=0.0)

    footprint_wkt: str | None = None
    min_lat: float | None = None
    min_lon: float | None = None
    max_lat: float | None = None
    max_lon: float | None = None

    # Native measurements (never invented; None when absent)
    frp_raw: float | None = None
    bt_mir: float | None = None
    bt_tir: float | None = None
    confidence_raw: str | None = None
    source_qa: int | None = None

    # Standardized & QC fields
    confidence_std: str | None = None
    is_drifted_orbit: bool = False
    is_high_vza: bool = False
    is_i4_saturated: bool = False

    extra_attributes: dict[str, Any] | None = None


class FireObservationRead(BaseModel):
    """API response schema for a persisted fire observation."""

    model_config = ConfigDict(from_attributes=True)

    id: str
    raw_asset_id: str
    sensor: str
    platform: str
    product: str | None = None
    acq_datetime: datetime
    daynight: str | None = None

    latitude: float
    longitude: float
    vza: float | None = None
    track_size_km: float | None = None
    scan_size_km: float | None = None

    footprint_wkt: str | None = None
    min_lat: float | None = None
    min_lon: float | None = None
    max_lat: float | None = None
    max_lon: float | None = None

    frp_raw: float | None = None
    bt_mir: float | None = None
    bt_tir: float | None = None
    confidence_raw: str | None = None
    source_qa: int | None = None

    confidence_std: str | None = None
    is_drifted_orbit: bool
    is_high_vza: bool
    is_i4_saturated: bool
    extra_attributes: dict[str, Any] | None = None

    @field_validator("footprint_wkt", mode="before")
    @classmethod
    def _serialize_shapely_wkt(cls, value: Any) -> str | None:
        if value is None:
            return None
        if hasattr(value, "wkt"):
            return str(value.wkt)
        return str(value)


class IngestionResponse(BaseModel):
    """Summary returned after ingesting a raw satellite file."""

    asset: RawAssetRead
    observations_ingested: int
    caveat_counts: dict[str, int]
