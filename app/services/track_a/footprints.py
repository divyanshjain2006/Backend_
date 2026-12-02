from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable

from pyproj import Transformer
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform
from shapely.strtree import STRtree

from app.models.domain import FireObservation

EARTH_RADIUS_KM = 6371.0
MODIS_ALTITUDE_KM = 705.0
MODIS_MAX_SCAN_ANGLE_DEG = 55.0


def utm_epsg_for_point(lat: float, lon: float) -> int:
    """Return the WGS84 UTM EPSG code for a given (lat, lon)."""
    clamped_lon = max(-180.0, min(179.999999, lon))
    zone = int((clamped_lon + 180.0) / 6.0) + 1
    return (32600 + zone) if lat >= 0.0 else (32700 + zone)


@lru_cache(maxsize=128)
def _get_utm_transformers(epsg: int) -> tuple[Transformer, Transformer]:
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs84 = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    return to_utm, to_wgs84


def compute_modis_pixel_dims_km(
    vza_deg: float | None = None,
    pixel_sample: int | None = None,
) -> tuple[float, float]:
    """Compute MODIS (scan_km, track_km) analytically using panoramic bow-tie geometry.

    At nadir (VZA=0): (1.0 km, 1.0 km).
    At swath edge (VZA~55-65 deg): expands to ~4.8 km along-scan and ~2.0 km along-track.
    """
    if vza_deg is None:
        if pixel_sample is not None:
            # 1354 1km samples across [-55, +55] deg scan angle
            theta_deg = ((pixel_sample - 676.5) / 676.5) * MODIS_MAX_SCAN_ANGLE_DEG
            theta_rad = math.radians(abs(theta_deg))
            sin_vza = min(0.99, ((EARTH_RADIUS_KM + MODIS_ALTITUDE_KM) / EARTH_RADIUS_KM) * math.sin(theta_rad))
            vza_rad = math.asin(sin_vza)
        else:
            return 1.0, 1.0
    else:
        vza_rad = math.radians(min(abs(vza_deg), 65.0))
        sin_theta = (EARTH_RADIUS_KM / (EARTH_RADIUS_KM + MODIS_ALTITUDE_KM)) * math.sin(vza_rad)
        theta_rad = math.asin(min(0.99, sin_theta))

    # Slant range s(theta) from satellite to ground pixel
    r_sat = EARTH_RADIUS_KM + MODIS_ALTITUDE_KM
    discriminant = max(1e-6, EARTH_RADIUS_KM**2 - (r_sat * math.sin(theta_rad)) ** 2)
    slant_km = r_sat * math.cos(theta_rad) - math.sqrt(discriminant)

    cos_vza = max(math.cos(vza_rad), 0.2)
    cos_theta = max(math.cos(theta_rad), 0.2)

    # Along-track scales with slant range / H (reaches ~2.0 km at edge)
    track_km = 1.0 * (slant_km / MODIS_ALTITUDE_KM)
    # Along-scan panoramic stretching: (s / H) / (cos(vza) * cos(theta)) (~4.8 km at edge)
    scan_km = track_km / (cos_vza * cos_theta)

    return round(min(scan_km, 4.85), 4), round(min(track_km, 2.05), 4)


def compute_viirs_pixel_dims_km(vza_deg: float | None = None) -> tuple[float, float]:
    """Compute VIIRS 375m I-band (scan_km, track_km) with onboard aggregation zones.

    Zone 1 (|VZA| < 31.7 deg): 3x1 aggregation (0.375 -> ~0.78 km along-scan)
    Zone 2 (31.7 <= |VZA| < 44.8 deg): 2x1 aggregation (resets ~0.50 -> ~0.75 km)
    Zone 3 (|VZA| >= 44.8 deg): 1x1 aggregation (resets ~0.40 -> ~0.80 km)
    """
    if vza_deg is None:
        return 0.375, 0.375

    vza_abs = min(abs(vza_deg), 70.0)
    vza_rad = math.radians(vza_abs)

    # Track grows modestly with slant range
    track_km = min(0.80, 0.375 / max(math.cos(vza_rad * 0.65), 0.45))

    if vza_abs < 31.7:
        # Zone 1: 3x1 onboard aggregation
        frac = vza_abs / 31.7
        scan_km = 0.375 + frac * (0.78 - 0.375)
    elif vza_abs < 44.8:
        # Zone 2: 2x1 onboard aggregation
        frac = (vza_abs - 31.7) / (44.8 - 31.7)
        scan_km = 0.50 + frac * (0.75 - 0.50)
    else:
        # Zone 3: 1x1 onboard aggregation (bounded <= 0.80 km)
        frac = min(1.0, (vza_abs - 44.8) / (70.0 - 44.8))
        scan_km = 0.40 + frac * (0.80 - 0.40)

    return round(scan_km, 4), round(track_km, 4)


def reconstruct_pixel_footprints(
    *,
    latitude: float,
    longitude: float,
    sensor: str,
    vza_deg: float | None = None,
    scan_km: float | None = None,
    track_km: float | None = None,
    pixel_sample: int | None = None,
    scan_azimuth_deg: float = 0.0,
) -> tuple[Polygon, Polygon, float, float]:
    """Reconstruct nominal and PSF-buffered ground polygons in local UTM, returned in WGS84.

    For MODIS: constructs nominal footprint plus a secondary psf_footprint_wkt expanded
    along the scan axis by 0.5 * scan_km on each side (triangular PSF support) with a
    smooth tapered buffer.
    For VIIRS: psf_footprint_wkt preserves the crisp nominal 375m-800m footprint.
    """
    sensor_upper = sensor.strip().upper()

    if scan_km is not None and scan_km > 0.0 and track_km is not None and track_km > 0.0:
        resolved_scan_km = float(scan_km)
        resolved_track_km = float(track_km)
    elif sensor_upper == "VIIRS":
        resolved_scan_km, resolved_track_km = compute_viirs_pixel_dims_km(vza_deg)
    else:
        resolved_scan_km, resolved_track_km = compute_modis_pixel_dims_km(
            vza_deg=vza_deg, pixel_sample=pixel_sample
        )

    epsg = utm_epsg_for_point(latitude, longitude)
    to_utm, to_wgs84 = _get_utm_transformers(epsg)
    cx, cy = to_utm.transform(longitude, latitude)

    half_w_m = (resolved_scan_km * 1000.0) / 2.0
    half_h_m = (resolved_track_km * 1000.0) / 2.0

    nominal_utm = box(cx - half_w_m, cy - half_h_m, cx + half_w_m, cy + half_h_m)

    if sensor_upper == "MODIS":
        # Expand along scan axis by 0.5 * scan_km on each side + smooth corner taper
        psf_half_w_m = half_w_m * 2.0  # nominal half_w + 0.5 * scan_km
        psf_raw_utm = box(
            cx - psf_half_w_m,
            cy - half_h_m,
            cx + psf_half_w_m,
            cy + half_h_m,
        )
        taper_m = max(10.0, 0.05 * resolved_scan_km * 1000.0)
        psf_utm = psf_raw_utm.buffer(taper_m, quad_segs=4)
    else:
        # VIIRS: crisp nominal footprint preserved
        psf_utm = nominal_utm

    if abs(scan_azimuth_deg) > 1e-6:
        nominal_utm = affinity.rotate(nominal_utm, scan_azimuth_deg, origin=(cx, cy))
        psf_utm = affinity.rotate(psf_utm, scan_azimuth_deg, origin=(cx, cy))

    nominal_wgs84 = shapely_transform(to_wgs84.transform, nominal_utm)
    psf_wgs84 = shapely_transform(to_wgs84.transform, psf_utm)
    return nominal_wgs84, psf_wgs84, resolved_scan_km, resolved_track_km


@dataclass
class IndexedGeometry:
    """Geometry entry stored in SwathSpatialIndex."""

    item_id: str
    geometry: BaseGeometry


class SwathSpatialIndex:
    """High-speed Shapely STRtree spatial index for O(log N) swath & footprint queries."""

    def __init__(self, items: Iterable[tuple[str, BaseGeometry]]) -> None:
        self._ids: list[str] = []
        self._geoms: list[BaseGeometry] = []
        for item_id, geom in items:
            if geom is not None and not geom.is_empty:
                self._ids.append(item_id)
                self._geoms.append(geom)
        self._tree = STRtree(self._geoms) if self._geoms else None

    def __len__(self) -> int:
        return len(self._geoms)

    def query_bbox(self, target: BaseGeometry) -> list[str]:
        """Return item IDs whose bounding boxes intersect `target`."""
        if self._tree is None:
            return []
        indices = self._tree.query(target)
        return [self._ids[int(idx)] for idx in indices]

    def query_intersects(self, target: BaseGeometry) -> list[str]:
        """Return item IDs whose exact polygons intersect `target`."""
        if self._tree is None:
            return []
        indices = self._tree.query(target, predicate="intersects")
        return [self._ids[int(idx)] for idx in indices]


def apply_footprints_to_observations(observations: Iterable[FireObservation]) -> int:
    """Reconstruct and attach nominal + PSF footprints to FireObservation ORM objects."""
    updated = 0
    for obs in observations:
        pixel_sample = None
        if obs.extra_attributes and "pixel_sample" in obs.extra_attributes:
            pixel_sample = int(obs.extra_attributes["pixel_sample"])

        nominal_poly, psf_poly, scan_km, track_km = reconstruct_pixel_footprints(
            latitude=obs.latitude,
            longitude=obs.longitude,
            sensor=obs.sensor,
            vza_deg=obs.vza,
            scan_km=obs.scan_size_km,
            track_km=obs.track_size_km,
            pixel_sample=pixel_sample,
        )
        obs.footprint_wkt = nominal_poly
        obs.psf_footprint_wkt = psf_poly
        obs.scan_size_km = scan_km
        obs.track_size_km = track_km
        obs._sync_bbox_from_footprint()
        updated += 1
    return updated
