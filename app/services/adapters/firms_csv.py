from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from app.schemas.observation import FireObservationCreate
from app.services.adapters.base import BaseIngestionAdapter, build_pixel_footprint
from app.services.qc import evaluate_2026_caveats, standardize_confidence

_PLATFORM_ALIASES: dict[str, str] = {
    "t": "Terra",
    "terra": "Terra",
    "a": "Aqua",
    "aqua": "Aqua",
    "n": "SNPP",
    "snpp": "SNPP",
    "suomi-npp": "SNPP",
    "suomi npp": "SNPP",
    "npp": "SNPP",
    "n20": "NOAA-20",
    "noaa-20": "NOAA-20",
    "noaa20": "NOAA-20",
    "j1": "NOAA-20",
    "n21": "NOAA-21",
    "noaa-21": "NOAA-21",
    "noaa21": "NOAA-21",
    "j2": "NOAA-21",
}


def _clean_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    return float(value)


def _clean_int(value: Any) -> int | None:
    if value is None or pd.isna(value):
        return None
    return int(value)


def _clean_str(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip()
    return text if text else None


def _normalize_platform(raw_sat: Any, fallback: str | None = None) -> str:
    cleaned = _clean_str(raw_sat)
    if cleaned is None:
        return fallback or "UNKNOWN"
    return _PLATFORM_ALIASES.get(cleaned.lower(), cleaned)


def _infer_sensor(row: pd.Series, fallback: str | None = None) -> str:
    inst = _clean_str(row.get("instrument"))
    if inst is not None:
        upper = inst.upper()
        if "VIIRS" in upper:
            return "VIIRS"
        if "MODIS" in upper:
            return "MODIS"
        return upper
    if "bright_ti4" in row.index or "bright_ti5" in row.index:
        return "VIIRS"
    if "brightness" in row.index or "bright_t31" in row.index:
        return "MODIS"
    return (fallback or "UNKNOWN").upper()


def _parse_acq_datetime(acq_date: Any, acq_time: Any) -> datetime:
    date_str = str(acq_date).strip()
    time_raw = str(acq_time).strip()
    # FIRMS acq_time can be integer-like or float-like from pandas (e.g. 45, 815.0 -> "0815")
    try:
        numeric_time = int(float(time_raw))
        time_str = str(numeric_time).zfill(4)
        dt = datetime.strptime(f"{date_str} {time_str}", "%Y-%m-%d %H%M")
    except ValueError:
        dt = datetime.fromisoformat(f"{date_str}T{time_raw}")
    return dt.replace(tzinfo=UTC)


class FirmsCsvAdapter(BaseIngestionAdapter):
    """Adapter for NASA FIRMS CSV active-fire exports (MODIS & VIIRS)."""

    file_format = "CSV"

    def parse_file(
        self,
        file_path: Path,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], list[FireObservationCreate]]:
        df = pd.read_csv(file_path).dropna(how="all")
        fallback_sensor: str | None = kwargs.get("sensor")
        fallback_platform: str | None = kwargs.get("platform")
        product_name: str = str(kwargs.get("product_name") or "FIRMS_CSV")

        observations: list[FireObservationCreate] = []
        seen_sensors: set[str] = set()
        seen_platforms: set[str] = set()

        for _, row in df.iterrows():
            sensor = _infer_sensor(row, fallback=fallback_sensor)
            platform = _normalize_platform(row.get("satellite"), fallback=fallback_platform)
            seen_sensors.add(sensor)
            seen_platforms.add(platform)

            lat = float(row["latitude"])
            lon = float(row["longitude"])
            acq_dt = _parse_acq_datetime(row["acq_date"], row["acq_time"])

            scan_km = _clean_float(row.get("scan"))
            track_km = _clean_float(row.get("track"))
            vza = _clean_float(row.get("vza"))

            if sensor == "VIIRS":
                bt_mir = _clean_float(row.get("bright_ti4"))
                bt_tir = _clean_float(row.get("bright_ti5"))
            else:
                bt_mir = _clean_float(row.get("brightness"))
                bt_tir = _clean_float(row.get("bright_t31"))

            frp_raw = _clean_float(row.get("frp"))
            conf_raw = _clean_str(row.get("confidence"))
            source_qa = _clean_int(row.get("source_qa"))
            daynight = _clean_str(row.get("daynight"))
            version = _clean_str(row.get("version"))

            footprint_poly = build_pixel_footprint(lat, lon, scan_km, track_km)
            caveats = evaluate_2026_caveats(
                sensor=sensor,
                platform=platform,
                acq_datetime=acq_dt,
                vza=vza,
                bt_mir=bt_mir,
            )

            extra: dict[str, Any] = {}
            if version is not None:
                extra["version"] = version
            if "type" in row.index and not pd.isna(row["type"]):
                extra["firms_type"] = int(row["type"])

            observations.append(
                FireObservationCreate(
                    sensor=sensor,
                    platform=platform,
                    product=product_name,
                    acq_datetime=acq_dt,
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
                    extra_attributes=extra or None,
                )
            )

        asset_sensor = (
            next(iter(seen_sensors))
            if len(seen_sensors) == 1
            else (fallback_sensor or "MIXED")
        )
        asset_platform = (
            next(iter(seen_platforms))
            if len(seen_platforms) == 1
            else (fallback_platform or "MIXED")
        )
        asset_meta = {
            "sensor": asset_sensor,
            "platform": asset_platform,
            "product_name": product_name,
            "columns": list(df.columns),
            "row_count": len(df),
        }
        return asset_meta, observations
