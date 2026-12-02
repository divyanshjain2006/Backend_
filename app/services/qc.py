from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

VIIRS_I4_SATURATION_TEMP_K = 367.0
HIGH_VZA_THRESHOLD_DEG = 45.0


@dataclass(frozen=True)
class QCCaveats:
    """2026 physical caveat flags evaluated at ingestion time."""

    is_drifted_orbit: bool
    is_high_vza: bool
    is_i4_saturated: bool


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def is_drifted_orbit(platform: str, acq_datetime: datetime) -> bool:
    """Flag Terra (post-2022) and Aqua (post-2024) orbital drift acquisitions."""
    norm_platform = platform.strip().lower()
    year = _ensure_utc(acq_datetime).year
    if norm_platform == "terra":
        return year > 2022
    if norm_platform == "aqua":
        return year > 2024
    return False


def is_high_vza(vza: float | None) -> bool:
    """Flag observations with View Zenith Angle > 45.0 degrees."""
    if vza is None:
        return False
    return vza > HIGH_VZA_THRESHOLD_DEG


def is_i4_saturated(sensor: str, bt_mir: float | None) -> bool:
    """Flag VIIRS I4 brightness temperature saturation/folding (>= 367 K)."""
    if bt_mir is None:
        return False
    if sensor.strip().upper() != "VIIRS":
        return False
    return bt_mir >= VIIRS_I4_SATURATION_TEMP_K


def evaluate_2026_caveats(
    *,
    sensor: str,
    platform: str,
    acq_datetime: datetime,
    vza: float | None = None,
    bt_mir: float | None = None,
) -> QCCaveats:
    """Evaluate all 2026 physical caveats for a single fire observation."""
    return QCCaveats(
        is_drifted_orbit=is_drifted_orbit(platform, acq_datetime),
        is_high_vza=is_high_vza(vza),
        is_i4_saturated=is_i4_saturated(sensor, bt_mir),
    )


def standardize_confidence(confidence_raw: str | int | float | None) -> str | None:
    """Map native MODIS (0-100) or VIIRS (l/n/h) confidence to low/nominal/high."""
    if confidence_raw is None:
        return None

    text = str(confidence_raw).strip().lower()
    if not text:
        return None

    if text in {"l", "low"}:
        return "low"
    if text in {"n", "nom", "nominal"}:
        return "nominal"
    if text in {"h", "high"}:
        return "high"

    try:
        numeric = float(text)
    except ValueError:
        return None

    if numeric < 30.0:
        return "low"
    if numeric < 80.0:
        return "nominal"
    return "high"
