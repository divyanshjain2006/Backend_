from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import netCDF4 as nc
import numpy as np

from app.schemas.observation import FireObservationCreate
from app.services.adapters.base import BaseIngestionAdapter, build_pixel_footprint
from app.services.qc import evaluate_2026_caveats, standardize_confidence

_PLATFORM_MAP: dict[str, str] = {
    "suomi-npp": "SNPP",
    "suomi npp": "SNPP",
    "snpp": "SNPP",
    "npp": "SNPP",
    "noaa-20": "NOAA-20",
    "noaa20": "NOAA-20",
    "jpss-1": "NOAA-20",
    "noaa-21": "NOAA-21",
    "noaa21": "NOAA-21",
    "jpss-2": "NOAA-21",
}


def _normalize_viirs_platform(raw: str | None) -> str:
    if not raw:
        return "SNPP"
    return _PLATFORM_MAP.get(raw.strip().lower(), raw.strip())


def _get_var(container: Any, *names: str) -> np.ndarray | None:
    for name in names:
        if name in container.variables:
            arr = container.variables[name][:]
            if np.ma.isMaskedArray(arr):
                return arr
            return np.asarray(arr)
    return None


def _scalar_or_none(arr: np.ndarray | None, idx: int) -> float | None:
    if arr is None:
        return None
    val = arr[idx]
    if np.ma.is_masked(val):
        return None
    fval = float(val)
    if np.isnan(fval):
        return None
    return fval


def _int_or_none(arr: np.ndarray | None, idx: int) -> int | None:
    if arr is None:
        return None
    val = arr[idx]
    if np.ma.is_masked(val):
        return None
    return int(val)


def _parse_nc_datetime(ds: nc.Dataset) -> datetime:
    start_date = getattr(ds, "RangeBeginningDate", None)
    start_time = getattr(ds, "RangeBeginningTime", None)
    if start_date and start_time:
        # Handle e.g. "2026-06-15" and "13:45:00.000000" or "13:45:00"
        time_clean = str(start_time).split(".")[0]
        dt = datetime.fromisoformat(f"{start_date}T{time_clean}")
        return dt.replace(tzinfo=timezone.utc)
    time_coverage = getattr(ds, "time_coverage_start", None)
    if time_coverage:
        dt = datetime.fromisoformat(str(time_coverage).replace("Z", "+00:00"))
        return dt.astimezone(timezone.utc)
    return datetime.now(timezone.utc)


class ViirsL2NetCdfAdapter(BaseIngestionAdapter):
    """Adapter for NASA VIIRS Level-2 Active Fire NetCDF4 products (e.g. VNP14IMG)."""

    file_format = "NETCDF4"

    def parse_file(
        self,
        file_path: Path,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], list[FireObservationCreate]]:
        with nc.Dataset(file_path, mode="r") as ds:
            # Support both root-level fire pixel arrays and `fire_pixels` group
            container = ds.groups["fire_pixels"] if "fire_pixels" in ds.groups else ds

            raw_platform = (
                getattr(ds, "Platform_Short_Name", None)
                or getattr(ds, "platform", None)
                or kwargs.get("platform")
            )
            platform = _normalize_viirs_platform(raw_platform)
            sensor = str(
                getattr(ds, "Instrument_Short_Name", None)
                or getattr(ds, "instrument", None)
                or kwargs.get("sensor")
                or "VIIRS"
            ).upper()
            product_name = str(
                getattr(ds, "ShortName", None)
                or getattr(ds, "product_name", None)
                or kwargs.get("product_name")
                or "VNP14IMG"
            )
            granule_dt = _parse_nc_datetime(ds)

            lats = _get_var(container, "FP_latitude", "latitude", "lat")
            lons = _get_var(container, "FP_longitude", "longitude", "lon")
            if lats is None or lons is None:
                raise ValueError(
                    f"NetCDF4 file {file_path.name} missing required latitude/longitude arrays."
                )

            frp_arr = _get_var(container, "FP_power", "frp", "FRP")
            bt_mir_arr = _get_var(container, "FP_T4", "bt_mir", "I4_BT")
            bt_tir_arr = _get_var(container, "FP_T5", "bt_tir", "I5_BT")
            conf_arr = _get_var(container, "FP_confidence", "confidence")
            vza_arr = _get_var(container, "FP_ViewZenAng", "vza", "ViewZenith")
            qa_arr = _get_var(container, "FP_mask", "fire mask", "source_qa")
            track_arr = _get_var(container, "FP_track_size", "track_size_km")
            scan_arr = _get_var(container, "FP_scan_size", "scan_size_km")
            day_arr = _get_var(container, "FP_day", "daynight")

            observations: list[FireObservationCreate] = []
            count = len(lats)

            for idx in range(count):
                lat = _scalar_or_none(lats, idx)
                lon = _scalar_or_none(lons, idx)
                if lat is None or lon is None:
                    continue

                vza = _scalar_or_none(vza_arr, idx)
                bt_mir = _scalar_or_none(bt_mir_arr, idx)
                bt_tir = _scalar_or_none(bt_tir_arr, idx)
                frp_raw = _scalar_or_none(frp_arr, idx)
                track_km = _scalar_or_none(track_arr, idx)
                scan_km = _scalar_or_none(scan_arr, idx)
                source_qa = _int_or_none(qa_arr, idx)

                conf_raw: str | None = None
                if conf_arr is not None and not np.ma.is_masked(conf_arr[idx]):
                    raw_c = conf_arr[idx]
                    if isinstance(raw_c, bytes):
                        conf_raw = raw_c.decode("utf-8", errors="ignore").strip()
                    else:
                        conf_raw = str(raw_c).strip()

                daynight: str | None = None
                if day_arr is not None and not np.ma.is_masked(day_arr[idx]):
                    raw_d = day_arr[idx]
                    if isinstance(raw_d, (int, np.integer)):
                        daynight = "D" if int(raw_d) == 1 else "N"
                    elif isinstance(raw_d, bytes):
                        daynight = raw_d.decode("utf-8", errors="ignore").strip()[:1].upper()
                    else:
                        daynight = str(raw_d).strip()[:1].upper()

                footprint_poly = build_pixel_footprint(lat, lon, scan_km, track_km)
                caveats = evaluate_2026_caveats(
                    sensor=sensor,
                    platform=platform,
                    acq_datetime=granule_dt,
                    vza=vza,
                    bt_mir=bt_mir,
                )

                observations.append(
                    FireObservationCreate(
                        sensor=sensor,
                        platform=platform,
                        product=product_name,
                        acq_datetime=granule_dt,
                        daynight=daynight,
                        latitude=lat,
                        longitude=lon,
                        vza=vza,
                        track_size_km=track_km,
                        scan_size_km=scan_km,
                        footprint_wkt=footprint_poly.wkt if footprint_poly else None,
                        frp_raw=frp_raw,
                        bt_mir=bt_mir,
                        bt_tir=bt_tir,
                        confidence_raw=conf_raw,
                        source_qa=source_qa,
                        confidence_std=standardize_confidence(conf_raw),
                        is_drifted_orbit=caveats.is_drifted_orbit,
                        is_high_vza=caveats.is_high_vza,
                        is_i4_saturated=caveats.is_i4_saturated,
                    )
                )

            asset_meta = {
                "sensor": sensor,
                "platform": platform,
                "product_name": product_name,
                "granule_datetime": granule_dt.isoformat(),
                "global_attributes": {k: str(getattr(ds, k)) for k in ds.ncattrs()},
            }
            return asset_meta, observations
