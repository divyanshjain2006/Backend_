from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urlparse

import httpx
from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.adapters.firms_csv import FirmsCsvAdapter
from app.services.adapters.modis_l2_hdf import ModisL2HdfAdapter
from app.services.adapters.viirs_l2_nc import ViirsL2NetCdfAdapter
from app.services.preservation import DuplicateAssetError

FIRMS_AREA_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
CMR_GRANULES_URL = "https://cmr.earthdata.nasa.gov/search/granules.json"

DEFAULT_FIRMS_PRODUCTS = ["MODIS_SP", "VIIRS_SNPP_SP"]
DEFAULT_LAADS_PRODUCTS = ["VNP14IMG", "MYD14"]


class MissingCredentialsError(ValueError):
    """Raised when required NASA API credentials are missing from settings/.env."""


class NasaUpstreamError(RuntimeError):
    """Raised when a NASA FIRMS, CMR, or LAADS DAAC endpoint fails or rate-limits."""


@dataclass(frozen=True)
class FetchedAssetResult:
    """Summary of a single fetched & ingested NASA dataset."""

    product: str
    status: str  # INGESTED, DUPLICATE_SKIPPED, EMPTY, UNSUPPORTED
    asset_id: str | None
    sha256: str | None
    original_filename: str
    observations_ingested: int
    message: str | None = None


def _infer_firms_sensor_platform(source: str) -> tuple[str | None, str | None]:
    upper = source.strip().upper()
    if "MODIS" in upper:
        return "MODIS", None
    if "VIIRS_SNPP" in upper:
        return "VIIRS", "SNPP"
    if "VIIRS_NOAA20" in upper:
        return "VIIRS", "NOAA-20"
    if "VIIRS_NOAA21" in upper:
        return "VIIRS", "NOAA-21"
    if "VIIRS" in upper:
        return "VIIRS", None
    return None, None


def _extract_granule_download_url(entry: dict[str, Any]) -> str | None:
    links = entry.get("links") or []
    for link in links:
        href = str(link.get("href") or "")
        rel = str(link.get("rel") or "")
        if not href.startswith("http"):
            continue
        lower_href = href.lower().split("?")[0]
        if lower_href.endswith((".nc", ".hdf")) and (
            "data#" in rel or rel == "" or "esipfed.org/ns/fedsearch/1.1/data" in rel
        ):
            return href
    # Fallback: any http link ending with .nc or .hdf
    for link in links:
        href = str(link.get("href") or "")
        lower_href = href.lower().split("?")[0]
        if href.startswith("http") and lower_href.endswith((".nc", ".hdf")):
            return href
    return None


def fetch_firms_csv_products(
    db: Session,
    *,
    products: list[str],
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_date: date,
    days: int = 1,
    map_key: str | None = None,
    raw_root: Path | None = None,
    http_client: httpx.Client | None = None,
) -> list[FetchedAssetResult]:
    """Fetch active-fire CSVs from NASA FIRMS Area API and ingest via Layer 1 pipeline."""
    resolved_key = (map_key if map_key is not None else settings.FIRMS_MAP_KEY) or ""
    if not resolved_key.strip():
        raise MissingCredentialsError(
            "FIRMS_MAP_KEY is not configured. Set FIRMS_MAP_KEY in .env to fetch FIRMS Area CSVs."
        )

    adapter = FirmsCsvAdapter()
    results: list[FetchedAssetResult] = []
    bbox_str = f"{min_lon},{min_lat},{max_lon},{max_lat}"
    date_str = start_date.isoformat()

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=60.0)
    try:
        for product in products:
            url = f"{FIRMS_AREA_BASE_URL}/{resolved_key}/{product}/{bbox_str}/{days}/{date_str}"
            try:
                resp = client.get(url)
            except httpx.HTTPError as exc:
                raise NasaUpstreamError(
                    f"Network error contacting NASA FIRMS API for product '{product}': "
                    f"{exc.__class__.__name__}"
                ) from exc

            if resp.status_code == 429:
                raise NasaUpstreamError(
                    f"NASA FIRMS API rate limit exceeded (HTTP 429) for product '{product}'."
                )
            if resp.status_code in (401, 403):
                raise NasaUpstreamError(
                    f"NASA FIRMS API rejected credentials (HTTP {resp.status_code}). "
                    "Check FIRMS_MAP_KEY."
                )
            if resp.status_code >= 400:
                raise NasaUpstreamError(
                    f"NASA FIRMS API returned HTTP {resp.status_code} for product '{product}'."
                )

            text_body = resp.text.strip()
            if text_body.lower().startswith("invalid map_key"):
                raise NasaUpstreamError("NASA FIRMS API rejected FIRMS_MAP_KEY.")

            filename = f"firms_{product}_{date_str}_{days}d.csv"
            lines = [ln for ln in text_body.splitlines() if ln.strip()]
            if len(lines) <= 1:
                results.append(
                    FetchedAssetResult(
                        product=product,
                        status="EMPTY",
                        asset_id=None,
                        sha256=None,
                        original_filename=filename,
                        observations_ingested=0,
                        message="No active-fire detections returned for this bbox/date.",
                    )
                )
                continue

            sensor_hint, platform_hint = _infer_firms_sensor_platform(product)
            tmp_path: Path | None = None
            try:
                with NamedTemporaryFile(delete=False, suffix=".csv") as tmp:
                    tmp.write(resp.content)
                    tmp_path = Path(tmp.name)

                asset, obs_list = adapter.ingest(
                    db=db,
                    file_path=tmp_path,
                    raw_root=raw_root,
                    original_filename=filename,
                    sensor=sensor_hint,
                    platform=platform_hint,
                    product_name=product,
                )
                results.append(
                    FetchedAssetResult(
                        product=product,
                        status="INGESTED",
                        asset_id=asset.id,
                        sha256=asset.sha256,
                        original_filename=filename,
                        observations_ingested=len(obs_list),
                    )
                )
            except DuplicateAssetError as exc:
                results.append(
                    FetchedAssetResult(
                        product=product,
                        status="DUPLICATE_SKIPPED",
                        asset_id=exc.existing_asset.id,
                        sha256=exc.sha256,
                        original_filename=filename,
                        observations_ingested=0,
                        message="Identical SHA-256 asset already registered.",
                    )
                )
            finally:
                if tmp_path is not None and tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)
    finally:
        if owns_client:
            client.close()

    return results


def fetch_laads_l2_granules(
    db: Session,
    *,
    products: list[str],
    min_lat: float,
    max_lat: float,
    min_lon: float,
    max_lon: float,
    start_date: date,
    days: int = 1,
    earthdata_token: str | None = None,
    raw_root: Path | None = None,
    http_client: httpx.Client | None = None,
) -> list[FetchedAssetResult]:
    """Search NASA CMR for L2 granules, stream-download via Bearer token, and ingest."""
    resolved_token = (
        earthdata_token if earthdata_token is not None else settings.EARTHDATA_TOKEN
    ) or ""
    if not resolved_token.strip():
        raise MissingCredentialsError(
            "EARTHDATA_TOKEN is not configured. Set EARTHDATA_TOKEN in .env to download "
            "LAADS L2 granules."
        )

    end_date = start_date + timedelta(days=max(0, days - 1))
    temporal = f"{start_date.isoformat()}T00:00:00Z,{end_date.isoformat()}T23:59:59Z"
    bbox_str = f"{min_lon},{min_lat},{max_lon},{max_lat}"
    auth_headers = {"Authorization": f"Bearer {resolved_token}"}

    viirs_adapter = ViirsL2NetCdfAdapter()
    modis_adapter = ModisL2HdfAdapter()
    results: list[FetchedAssetResult] = []

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=120.0, follow_redirects=True)
    try:
        for product in products:
            try:
                cmr_resp = client.get(
                    CMR_GRANULES_URL,
                    params={
                        "short_name": product,
                        "bounding_box": bbox_str,
                        "temporal": temporal,
                        "page_size": 50,
                    },
                )
            except httpx.HTTPError as exc:
                raise NasaUpstreamError(
                    f"Network error querying NASA CMR for '{product}': {exc.__class__.__name__}"
                ) from exc

            if cmr_resp.status_code == 429:
                raise NasaUpstreamError("NASA CMR rate limit exceeded (HTTP 429).")
            if cmr_resp.status_code >= 400:
                raise NasaUpstreamError(
                    f"NASA CMR returned HTTP {cmr_resp.status_code} for '{product}'."
                )

            entries = (cmr_resp.json().get("feed") or {}).get("entry") or []
            if not entries:
                results.append(
                    FetchedAssetResult(
                        product=product,
                        status="EMPTY",
                        asset_id=None,
                        sha256=None,
                        original_filename=f"{product}_{start_date.isoformat()}",
                        observations_ingested=0,
                        message="No CMR granules found for this bbox/temporal window.",
                    )
                )
                continue

            for entry in entries:
                dl_url = _extract_granule_download_url(entry)
                if not dl_url:
                    continue

                filename = Path(urlparse(dl_url).path).name or f"{product}.nc"
                suffix = Path(filename).suffix.lower()
                if suffix not in (".nc", ".hdf"):
                    continue

                tmp_path: Path | None = None
                try:
                    with client.stream("GET", dl_url, headers=auth_headers) as stream_resp:
                        if stream_resp.status_code == 429:
                            raise NasaUpstreamError("NASA LAADS download rate-limited (HTTP 429).")
                        if stream_resp.status_code in (401, 403):
                            raise NasaUpstreamError(
                                f"Earthdata authentication failed (HTTP {stream_resp.status_code}). "
                                "Check EARTHDATA_TOKEN."
                            )
                        if stream_resp.status_code >= 400:
                            raise NasaUpstreamError(
                                f"Granule download failed with HTTP {stream_resp.status_code} "
                                f"for {filename}."
                            )

                        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                            for chunk in stream_resp.iter_bytes(chunk_size=65536):
                                tmp.write(chunk)
                            tmp_path = Path(tmp.name)

                    adapter = viirs_adapter if suffix == ".nc" else modis_adapter
                    asset, obs_list = adapter.ingest(
                        db=db,
                        file_path=tmp_path,
                        raw_root=raw_root,
                        original_filename=filename,
                        product_name=product,
                    )
                    results.append(
                        FetchedAssetResult(
                            product=product,
                            status="INGESTED",
                            asset_id=asset.id,
                            sha256=asset.sha256,
                            original_filename=filename,
                            observations_ingested=len(obs_list),
                        )
                    )
                except DuplicateAssetError as exc:
                    results.append(
                        FetchedAssetResult(
                            product=product,
                            status="DUPLICATE_SKIPPED",
                            asset_id=exc.existing_asset.id,
                            sha256=exc.sha256,
                            original_filename=filename,
                            observations_ingested=0,
                            message="Identical SHA-256 granule already registered.",
                        )
                    )
                finally:
                    if tmp_path is not None and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
    finally:
        if owns_client:
            client.close()

    return results
