from __future__ import annotations

import math
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from shapely import wkt as shapely_wkt
from shapely.geometry import Polygon
from sqlalchemy.orm import Session

from app.models.domain import FireObservation, RawAsset
from app.schemas.observation import FireObservationCreate
from app.services.preservation import preserve_raw_file

KM_PER_DEG_LAT = 111.32


def build_pixel_footprint(
    latitude: float,
    longitude: float,
    scan_size_km: float | None,
    track_size_km: float | None,
) -> Polygon | None:
    """Construct a rectangular pixel footprint Polygon centered at (lon, lat).

    Returns None when either scan_size_km or track_size_km is missing or non-positive,
    preserving the rule that missing dimensions are never invented.
    """
    if scan_size_km is None or track_size_km is None:
        return None
    if scan_size_km <= 0.0 or track_size_km <= 0.0:
        return None

    half_lat_deg = (track_size_km / 2.0) / KM_PER_DEG_LAT
    cos_lat = max(abs(math.cos(math.radians(latitude))), 1e-6)
    half_lon_deg = (scan_size_km / 2.0) / (KM_PER_DEG_LAT * cos_lat)

    min_lon = max(-180.0, longitude - half_lon_deg)
    max_lon = min(180.0, longitude + half_lon_deg)
    min_lat = max(-90.0, latitude - half_lat_deg)
    max_lat = min(90.0, latitude + half_lat_deg)

    return Polygon(
        [
            (min_lon, min_lat),
            (max_lon, min_lat),
            (max_lon, max_lat),
            (min_lon, max_lat),
            (min_lon, min_lat),
        ]
    )


class BaseIngestionAdapter(ABC):
    """Base contract for all satellite active-fire ingestion adapters."""

    file_format: str

    @abstractmethod
    def parse_file(
        self,
        file_path: Path,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], list[FireObservationCreate]]:
        """Parse a raw file into asset metadata and normalized observations."""

    def ingest(
        self,
        db: Session,
        file_path: Path,
        *,
        raw_root: Path | None = None,
        original_filename: str | None = None,
        **kwargs: Any,
    ) -> tuple[RawAsset, list[FireObservation]]:
        """Preserve the raw file, deduplicate by SHA-256, and persist observations."""
        asset_meta, obs_creates = self.parse_file(file_path, **kwargs)

        sensor = str(asset_meta.get("sensor") or kwargs.get("sensor") or "UNKNOWN")
        platform = str(asset_meta.get("platform") or kwargs.get("platform") or "UNKNOWN")
        product_name = asset_meta.get("product_name") or kwargs.get("product_name")

        asset = preserve_raw_file(
            db=db,
            source_path=file_path,
            sensor=sensor,
            platform=platform,
            file_format=self.file_format,
            product_name=product_name,
            metadata_json=asset_meta,
            raw_root=raw_root,
            original_filename=original_filename,
        )

        orm_observations: list[FireObservation] = []
        for item in obs_creates:
            footprint_poly = (
                shapely_wkt.loads(item.footprint_wkt) if item.footprint_wkt else None
            )
            obs = FireObservation(
                raw_asset_id=asset.id,
                sensor=item.sensor,
                platform=item.platform,
                product=item.product,
                acq_datetime=item.acq_datetime,
                daynight=item.daynight,
                latitude=item.latitude,
                longitude=item.longitude,
                vza=item.vza,
                track_size_km=item.track_size_km,
                scan_size_km=item.scan_size_km,
                footprint_wkt=footprint_poly,
                min_lat=item.min_lat,
                min_lon=item.min_lon,
                max_lat=item.max_lat,
                max_lon=item.max_lon,
                frp_raw=item.frp_raw,
                bt_mir=item.bt_mir,
                bt_tir=item.bt_tir,
                confidence_raw=item.confidence_raw,
                source_qa=item.source_qa,
                confidence_std=item.confidence_std,
                is_drifted_orbit=item.is_drifted_orbit,
                is_high_vza=item.is_high_vza,
                is_i4_saturated=item.is_i4_saturated,
                extra_attributes=item.extra_attributes,
            )
            if footprint_poly is not None:
                obs._sync_bbox_from_footprint()
            orm_observations.append(obs)

        db.add_all(orm_observations)
        asset.record_count = len(orm_observations)
        db.commit()
        db.refresh(asset)
        return asset, orm_observations
