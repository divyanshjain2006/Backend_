from __future__ import annotations

import logging
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.models.domain import FireObservation, RawAsset
from app.schemas.observation import (
    FetchedAssetSummary,
    FetchNasaRequest,
    FetchNasaResponse,
    FireObservationRead,
    IngestionResponse,
    RawAssetRead,
)
from app.services.adapters.base import BaseIngestionAdapter
from app.services.adapters.firms_csv import FirmsCsvAdapter
from app.services.adapters.modis_l2_hdf import ModisL2HdfAdapter
from app.services.adapters.viirs_l2_nc import ViirsL2NetCdfAdapter
from app.services.nasa_fetcher import (
    DEFAULT_FIRMS_PRODUCTS,
    DEFAULT_LAADS_PRODUCTS,
    MissingCredentialsError,
    NasaUpstreamError,
    fetch_firms_csv_products,
    fetch_laads_l2_granules,
)
from app.services.preservation import DuplicateAssetError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/ingestion", tags=["Ingestion & Provenance"])
ingest_router = APIRouter(prefix="/api/v1/ingest", tags=["Ingestion & Provenance"])


def _run_upload_ingestion(
    *,
    adapter: BaseIngestionAdapter,
    db: Session,
    upload: UploadFile,
    suffix: str,
    **kwargs: object,
) -> IngestionResponse:
    original_name = upload.filename or f"upload{suffix}"
    tmp_path: Path | None = None
    try:
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(upload.file, tmp)
            tmp_path = Path(tmp.name)

        asset, observations = adapter.ingest(
            db=db,
            file_path=tmp_path,
            original_filename=original_name,
            **kwargs,
        )
    except DuplicateAssetError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": str(exc),
                "sha256": exc.sha256,
                "existing_asset_id": exc.existing_asset.id,
            },
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail={"message": str(exc)},
        ) from exc
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"message": f"Missing required column or field in uploaded file: {exc}"},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"message": str(exc)},
        ) from exc
    except Exception as exc:
        # Catch malformed CSV/parser errors (e.g. pandas EmptyDataError / ParserError)
        if exc.__class__.__name__ in {"EmptyDataError", "ParserError", "UnicodeDecodeError"}:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"message": f"Malformed input file: {exc}"},
            ) from exc
        logger.exception("Unhandled error during file upload ingestion")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"message": str(exc), "type": exc.__class__.__name__},
        ) from exc
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    caveat_counts = {
        "drifted_orbit": sum(1 for obs in observations if obs.is_drifted_orbit),
        "high_vza": sum(1 for obs in observations if obs.is_high_vza),
        "i4_saturated": sum(1 for obs in observations if obs.is_i4_saturated),
    }

    return IngestionResponse(
        asset=RawAssetRead.model_validate(asset),
        observations_ingested=len(observations),
        caveat_counts=caveat_counts,
    )


@router.post(
    "/firms-csv",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_firms_csv(
    file: UploadFile = File(...),
    sensor: str | None = Form(default=None),
    platform: str | None = Form(default=None),
    product_name: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> IngestionResponse:
    """Ingest a NASA FIRMS CSV active-fire file with SHA-256 provenance."""
    norm_sensor = sensor.strip().upper() if sensor and sensor.strip() else None
    if norm_sensor is not None and norm_sensor not in {"MODIS", "VIIRS"}:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={
                "message": f"Invalid sensor '{sensor}'. Expected 'MODIS', 'VIIRS', or blank for auto-inference."
            },
        )
    norm_platform = platform.strip() if platform and platform.strip() else None
    norm_product = product_name.strip() if product_name and product_name.strip() else None

    return _run_upload_ingestion(
        adapter=FirmsCsvAdapter(),
        db=db,
        upload=file,
        suffix=".csv",
        sensor=norm_sensor,
        platform=norm_platform,
        product_name=norm_product,
    )


@router.post(
    "/viirs-nc",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_viirs_netcdf(
    file: UploadFile = File(...),
    platform: str | None = Form(default=None),
    product_name: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> IngestionResponse:
    """Ingest a NASA VIIRS Level-2 NetCDF4 active-fire file (e.g. VNP14IMG)."""
    return _run_upload_ingestion(
        adapter=ViirsL2NetCdfAdapter(),
        db=db,
        upload=file,
        suffix=".nc",
        platform=platform,
        product_name=product_name,
    )


@router.post(
    "/modis-hdf",
    response_model=IngestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def ingest_modis_hdf(
    file: UploadFile = File(...),
    platform: str | None = Form(default=None),
    product_name: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> IngestionResponse:
    """Ingest a NASA MODIS Level-2 HDF4 active-fire file (MOD14 / MYD14)."""
    return _run_upload_ingestion(
        adapter=ModisL2HdfAdapter(),
        db=db,
        upload=file,
        suffix=".hdf",
        platform=platform,
        product_name=product_name,
    )


@router.get("/assets", response_model=list[RawAssetRead])
def list_raw_assets(
    sensor: str | None = Query(default=None),
    platform: str | None = Query(default=None),
    limit: int = Query(default=100, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[RawAssetRead]:
    """List registered raw satellite assets in the provenance registry."""
    stmt = select(RawAsset).order_by(RawAsset.ingested_at.desc()).offset(offset).limit(limit)
    if sensor:
        stmt = stmt.where(RawAsset.sensor == sensor)
    if platform:
        stmt = stmt.where(RawAsset.platform == platform)
    assets = db.scalars(stmt).all()
    return [RawAssetRead.model_validate(a) for a in assets]


@router.get("/assets/{asset_id}", response_model=RawAssetRead)
def get_raw_asset(asset_id: str, db: Session = Depends(get_db)) -> RawAssetRead:
    """Retrieve a single raw asset provenance record by UUID."""
    asset = db.get(RawAsset, asset_id)
    if asset is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="RawAsset not found")
    return RawAssetRead.model_validate(asset)


@router.get("/observations", response_model=list[FireObservationRead])
def list_observations(
    raw_asset_id: str | None = Query(default=None),
    sensor: str | None = Query(default=None),
    platform: str | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=2000),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> list[FireObservationRead]:
    """Query ingested fire observations with optional provenance/instrument filters."""
    stmt = (
        select(FireObservation)
        .order_by(FireObservation.acq_datetime.desc())
        .offset(offset)
        .limit(limit)
    )
    if raw_asset_id:
        stmt = stmt.where(FireObservation.raw_asset_id == raw_asset_id)
    if sensor:
        stmt = stmt.where(FireObservation.sensor == sensor)
    if platform:
        stmt = stmt.where(FireObservation.platform == platform)
    rows = db.scalars(stmt).all()
    return [FireObservationRead.model_validate(r) for r in rows]


@ingest_router.post(
    "/fetch-nasa",
    response_model=FetchNasaResponse,
    status_code=status.HTTP_200_OK,
)
def fetch_nasa_observations(
    payload: FetchNasaRequest,
    db: Session = Depends(get_db),
) -> FetchNasaResponse:
    """Fetch live NASA FIRMS CSVs or LAADS/CMR L2 granules and ingest with full provenance."""
    if payload.min_lat >= payload.max_lat or payload.min_lon >= payload.max_lon:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid bounding box: min_lat < max_lat and min_lon < max_lon required.",
        )

    try:
        if payload.source_type == "FIRMS_CSV":
            products = payload.products or DEFAULT_FIRMS_PRODUCTS
            results = fetch_firms_csv_products(
                db=db,
                products=products,
                min_lat=payload.min_lat,
                max_lat=payload.max_lat,
                min_lon=payload.min_lon,
                max_lon=payload.max_lon,
                start_date=payload.start_date,
                days=payload.days,
            )
        else:
            products = payload.products or DEFAULT_LAADS_PRODUCTS
            results = fetch_laads_l2_granules(
                db=db,
                products=products,
                min_lat=payload.min_lat,
                max_lat=payload.max_lat,
                min_lon=payload.min_lon,
                max_lon=payload.max_lon,
                start_date=payload.start_date,
                days=payload.days,
            )
    except MissingCredentialsError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except NasaUpstreamError as exc:
        raise HTTPException(status_code=status.HTTP_502_BAD_GATEWAY, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_501_NOT_IMPLEMENTED, detail=str(exc)) from exc

    summaries = [
        FetchedAssetSummary(
            product=r.product,
            status=r.status,
            asset_id=r.asset_id,
            sha256=r.sha256,
            original_filename=r.original_filename,
            observations_ingested=r.observations_ingested,
            message=r.message,
        )
        for r in results
    ]
    return FetchNasaResponse(
        source_type=payload.source_type,
        total_observations_ingested=sum(s.observations_ingested for s in summaries),
        assets=summaries,
    )
