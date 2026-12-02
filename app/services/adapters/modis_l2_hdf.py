from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.schemas.observation import FireObservationCreate
from app.services.adapters.base import BaseIngestionAdapter, build_pixel_footprint
from app.services.qc import evaluate_2026_caveats, standardize_confidence

try:
    from pyhdf.SD import SD, SDC  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional C-level HDF4 dependency
    SD = None
    SDC = None


def _scalar_or_none(arr: np.ndarray | None, idx: int) -> float | None:
    if arr is None:
        return None
    val = float(arr[idx])
    if np.isnan(val):
        return None
    return val


def _int_or_none(arr: np.ndarray | None, idx: int) -> int | None:
    if arr is None:
        return None
    return int(arr[idx])


def extract_modis_observations_from_arrays(
    *,
    arrays: dict[str, np.ndarray],
    platform: str,
    acq_datetime: datetime,
    product_name: str = "MOD14",
) -> list[FireObservationCreate]:
    """Convert extracted MODIS L2 SDS arrays into normalized FireObservationCreate objects.

    Separated from pyhdf file I/O so scientific mapping & QC logic can be unit-tested
    on systems without C-level libhdf4 headers.
    """
    lats = arrays.get("FP_latitude")
    lons = arrays.get("FP_longitude")
    if lats is None or lons is None:
        raise ValueError("MODIS L2 data missing required FP_latitude / FP_longitude arrays.")

    frp_arr = arrays.get("FP_power")
    bt_mir_arr = arrays.get("FP_T21")
    bt_tir_arr = arrays.get("FP_T31")
    conf_arr = arrays.get("FP_confidence")
    vza_arr = arrays.get("FP_ViewZenAng")
    qa_arr = arrays.get("FP_QA")
    track_arr = arrays.get("FP_track_size")
    scan_arr = arrays.get("FP_scan_size")

    observations: list[FireObservationCreate] = []
    for idx in range(len(lats)):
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

        conf_raw = str(int(conf_arr[idx])) if conf_arr is not None else None
        footprint_poly = build_pixel_footprint(lat, lon, scan_km, track_km)
        caveats = evaluate_2026_caveats(
            sensor="MODIS",
            platform=platform,
            acq_datetime=acq_datetime,
            vza=vza,
            bt_mir=bt_mir,
        )

        observations.append(
            FireObservationCreate(
                sensor="MODIS",
                platform=platform,
                product=product_name,
                acq_datetime=acq_datetime,
                daynight=None,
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

    return observations


class ModisL2HdfAdapter(BaseIngestionAdapter):
    """Adapter for NASA MODIS Level-2 Active Fire HDF4 products (MOD14 / MYD14)."""

    file_format = "HDF4"

    def parse_file(
        self,
        file_path: Path,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], list[FireObservationCreate]]:
        if SD is None or SDC is None:
            raise RuntimeError(
                "pyhdf is not installed on this system; cannot read native HDF4 (.hdf) files. "
                "Install libhdf4 and pyhdf to enable HDF4 ingestion."
            )

        hdf = SD(str(file_path), SDC.READ)
        try:
            attrs = hdf.attributes()
            datasets = hdf.datasets()
            arrays: dict[str, np.ndarray] = {}
            for sds_name in (
                "FP_latitude",
                "FP_longitude",
                "FP_power",
                "FP_T21",
                "FP_T31",
                "FP_confidence",
                "FP_ViewZenAng",
                "FP_QA",
                "FP_track_size",
                "FP_scan_size",
            ):
                if sds_name in datasets:
                    arrays[sds_name] = np.asarray(hdf.select(sds_name).get())

            product_name = str(
                kwargs.get("product_name")
                or ("MYD14" if file_path.name.upper().startswith("MYD") else "MOD14")
            )
            platform = str(
                kwargs.get("platform")
                or ("Aqua" if product_name.upper().startswith("MYD") else "Terra")
            )
            acq_dt: datetime = kwargs.get("acq_datetime") or datetime.now(timezone.utc)
        finally:
            hdf.end()

        observations = extract_modis_observations_from_arrays(
            arrays=arrays,
            platform=platform,
            acq_datetime=acq_dt,
            product_name=product_name,
        )
        asset_meta = {
            "sensor": "MODIS",
            "platform": platform,
            "product_name": product_name,
            "hdf_attributes": {k: str(v) for k, v in attrs.items()},
        }
        return asset_meta, observations
