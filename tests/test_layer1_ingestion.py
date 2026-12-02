from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.main import app
from app.models.domain import FireObservation, RawAsset
from app.services.adapters.firms_csv import FirmsCsvAdapter
from app.services.adapters.modis_l2_hdf import (
    ModisL2HdfAdapter,
    extract_modis_observations_from_arrays,
)
from app.services.preservation import DuplicateAssetError, compute_sha256
from app.services.qc import evaluate_2026_caveats


@pytest.fixture()
def db_session(tmp_path: Path):
    """Provide an isolated SQLite database session per test."""
    db_file = tmp_path / "test_skh_fire.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(
        bind=engine, autoflush=False, autocommit=False, expire_on_commit=False
    )
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()


@pytest.fixture()
def api_client(db_session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide a FastAPI TestClient wired to the isolated test DB and raw dir."""
    raw_dir = tmp_path / "raw_storage"
    monkeypatch.setattr("app.services.preservation.settings.RAW_DATA_DIR", raw_dir)

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_wkt_geometry_roundtrip_and_bbox_sync(db_session: Session) -> None:
    asset = RawAsset(
        sha256="a" * 64,
        original_filename="dummy.csv",
        stored_path="/tmp/dummy.csv",
        file_format="CSV",
        sensor="MODIS",
        platform="Terra",
        file_size_bytes=123,
    )
    db_session.add(asset)
    db_session.flush()

    poly = Polygon([(77.0, 28.0), (77.02, 28.0), (77.02, 28.02), (77.0, 28.02), (77.0, 28.0)])
    obs = FireObservation(
        raw_asset_id=asset.id,
        sensor="MODIS",
        platform="Terra",
        acq_datetime=datetime(2026, 5, 1, 10, 30, tzinfo=UTC),
        latitude=28.01,
        longitude=77.01,
    )
    obs.footprint = poly
    db_session.add(obs)
    db_session.commit()
    db_session.expire_all()

    loaded = db_session.get(FireObservation, obs.id)
    assert loaded is not None
    assert isinstance(loaded.footprint_wkt, Polygon)
    assert loaded.footprint_wkt.equals(poly)
    assert loaded.min_lon == pytest.approx(77.0)
    assert loaded.min_lat == pytest.approx(28.0)
    assert loaded.max_lon == pytest.approx(77.02)
    assert loaded.max_lat == pytest.approx(28.02)


def test_qc_2026_physical_caveats() -> None:
    # Terra post-2022 -> drifted; Terra in 2022 -> not drifted
    c_terra_2026 = evaluate_2026_caveats(
        sensor="MODIS",
        platform="Terra",
        acq_datetime=datetime(2026, 3, 1, tzinfo=UTC),
        vza=46.0,
        bt_mir=370.0,
    )
    assert c_terra_2026.is_drifted_orbit is True
    assert c_terra_2026.is_high_vza is True
    assert c_terra_2026.is_i4_saturated is False  # MODIS, not VIIRS I4

    c_terra_2022 = evaluate_2026_caveats(
        sensor="MODIS",
        platform="Terra",
        acq_datetime=datetime(2022, 12, 31, tzinfo=UTC),
        vza=45.0,
        bt_mir=320.0,
    )
    assert c_terra_2022.is_drifted_orbit is False
    assert c_terra_2022.is_high_vza is False  # strictly > 45.0

    # Aqua post-2024 -> drifted; Aqua in 2024 -> not drifted
    c_aqua_2025 = evaluate_2026_caveats(
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=datetime(2025, 1, 15, tzinfo=UTC),
    )
    assert c_aqua_2025.is_drifted_orbit is True

    c_aqua_2024 = evaluate_2026_caveats(
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=datetime(2024, 11, 15, tzinfo=UTC),
    )
    assert c_aqua_2024.is_drifted_orbit is False

    # VIIRS I4 saturation >= 367 K
    c_viirs_sat = evaluate_2026_caveats(
        sensor="VIIRS",
        platform="NOAA-20",
        acq_datetime=datetime(2026, 6, 1, tzinfo=UTC),
        vza=30.0,
        bt_mir=367.0,
    )
    assert c_viirs_sat.is_drifted_orbit is False
    assert c_viirs_sat.is_high_vza is False
    assert c_viirs_sat.is_i4_saturated is True


def test_firms_csv_ingestion_preservation_and_dedup(
    db_session: Session, tmp_path: Path
) -> None:
    csv_path = tmp_path / "firms_modis_terra.csv"
    csv_content = (
        "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight\n"
        "28.6139,77.2090,345.2,1.1,1.0,2026-04-15,0515,Terra,MODIS,88,6.1NRT,298.4,42.7,D\n"
        "28.7041,77.1025,312.0,,1.2,2026-04-15,515,Terra,MODIS,45,6.1NRT,,11.3,D\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8")
    raw_root = tmp_path / "raw"
    original_sha = compute_sha256(csv_path)

    adapter = FirmsCsvAdapter()
    asset, observations = adapter.ingest(db=db_session, file_path=csv_path, raw_root=raw_root)

    # Raw file copied into data/raw/{sensor}/{platform}/ and source untouched
    assert asset.sha256 == original_sha
    assert asset.record_count == 2
    stored_file = Path(asset.stored_path)
    assert stored_file.exists()
    assert stored_file.parent == raw_root / "modis" / "terra"
    assert compute_sha256(stored_file) == original_sha
    assert csv_path.read_text(encoding="utf-8") == csv_content

    # First observation has full footprint & native measurements
    obs0, obs1 = observations
    assert obs0.frp_raw == pytest.approx(42.7)
    assert obs0.bt_mir == pytest.approx(345.2)
    assert obs0.bt_tir == pytest.approx(298.4)
    assert obs0.confidence_raw == "88"
    assert obs0.confidence_std == "high"
    assert obs0.is_drifted_orbit is True
    assert obs0.footprint_wkt is not None
    assert obs0.min_lat is not None and obs0.max_lat is not None

    # Second observation is missing `scan` and `bright_t31`: must remain None (never invented)
    assert obs1.scan_size_km is None
    assert obs1.footprint_wkt is None
    assert obs1.bt_tir is None
    assert obs1.confidence_std == "nominal"

    # Duplicate SHA-256 import must be rejected
    with pytest.raises(DuplicateAssetError):
        adapter.ingest(db=db_session, file_path=csv_path, raw_root=raw_root)


def test_viirs_netcdf4_ingestion_and_api_endpoints(
    api_client: TestClient, tmp_path: Path
) -> None:
    nc_path = tmp_path / "VNP14IMG.A2026166.nc"
    with nc.Dataset(nc_path, mode="w", format="NETCDF4") as ds:
        ds.Platform_Short_Name = "Suomi-NPP"
        ds.Instrument_Short_Name = "VIIRS"
        ds.ShortName = "VNP14IMG"
        ds.RangeBeginningDate = "2026-06-15"
        ds.RangeBeginningTime = "13:45:00"

        grp = ds.createGroup("fire_pixels")
        grp.createDimension("fire", 2)
        grp.createVariable("FP_latitude", "f4", ("fire",))[:] = np.array([30.1, 30.2], dtype=np.float32)
        grp.createVariable("FP_longitude", "f4", ("fire",))[:] = np.array([78.1, 78.2], dtype=np.float32)
        grp.createVariable("FP_power", "f4", ("fire",))[:] = np.array([85.5, 12.0], dtype=np.float32)
        grp.createVariable("FP_T4", "f4", ("fire",))[:] = np.array([368.5, 330.0], dtype=np.float32)
        grp.createVariable("FP_T5", "f4", ("fire",))[:] = np.array([300.1, 295.0], dtype=np.float32)
        grp.createVariable("FP_ViewZenAng", "f4", ("fire",))[:] = np.array([50.2, 20.0], dtype=np.float32)
        grp.createVariable("FP_mask", "i4", ("fire",))[:] = np.array([9, 8], dtype=np.int32)
        grp.createVariable("FP_track_size", "f4", ("fire",))[:] = np.array([0.375, 0.375], dtype=np.float32)
        grp.createVariable("FP_scan_size", "f4", ("fire",))[:] = np.array([0.375, 0.375], dtype=np.float32)

    with nc_path.open("rb") as fh:
        resp = api_client.post(
            "/api/v1/ingestion/viirs-nc",
            files={"file": ("VNP14IMG.A2026166.nc", fh, "application/x-netcdf")},
        )
    assert resp.status_code == 201, resp.text
    payload = resp.json()
    assert payload["observations_ingested"] == 2
    assert payload["asset"]["sensor"] == "VIIRS"
    assert payload["asset"]["platform"] == "SNPP"
    assert payload["caveat_counts"] == {
        "drifted_orbit": 0,
        "high_vza": 1,
        "i4_saturated": 1,
    }

    # Re-uploading identical NetCDF4 file must return HTTP 409 Conflict
    with nc_path.open("rb") as fh:
        dup_resp = api_client.post(
            "/api/v1/ingestion/viirs-nc",
            files={"file": ("VNP14IMG.A2026166.nc", fh, "application/x-netcdf")},
        )
    assert dup_resp.status_code == 409

    # Query assets and observations endpoints
    assets_resp = api_client.get("/api/v1/ingestion/assets")
    assert assets_resp.status_code == 200
    assert len(assets_resp.json()) == 1

    obs_resp = api_client.get("/api/v1/ingestion/observations", params={"sensor": "VIIRS"})
    assert obs_resp.status_code == 200
    rows = obs_resp.json()
    assert len(rows) == 2
    assert any(r["is_i4_saturated"] and r["is_high_vza"] for r in rows)


def test_modis_l2_array_extraction_and_optional_pyhdf(tmp_path: Path) -> None:
    observations = extract_modis_observations_from_arrays(
        arrays={
            "FP_latitude": np.array([29.5]),
            "FP_longitude": np.array([76.5]),
            "FP_power": np.array([55.0]),
            "FP_T21": np.array([355.0]),
            "FP_T31": np.array([297.0]),
            "FP_confidence": np.array([92]),
            "FP_ViewZenAng": np.array([48.5]),
            "FP_QA": np.array([9]),
        },
        platform="Aqua",
        acq_datetime=datetime(2026, 2, 10, 8, 0, tzinfo=UTC),
        product_name="MYD14",
    )
    assert len(observations) == 1
    obs = observations[0]
    assert obs.sensor == "MODIS"
    assert obs.platform == "Aqua"
    assert obs.is_drifted_orbit is True
    assert obs.is_high_vza is True
    assert obs.is_i4_saturated is False
    assert obs.source_qa == 9
    assert obs.footprint_wkt is None  # no scan/track size provided

    # If pyhdf is not installed, ModisL2HdfAdapter.parse_file raises a clear RuntimeError
    from app.services.adapters import modis_l2_hdf

    if modis_l2_hdf.SD is None:
        dummy_hdf = tmp_path / "MYD14.hdf"
        dummy_hdf.write_bytes(b"not-a-real-hdf")
        with pytest.raises(RuntimeError, match="pyhdf"):
            ModisL2HdfAdapter().parse_file(dummy_hdf)


def test_init_db_creates_all_8_tables_and_firms_validation(
    api_client: TestClient, tmp_path: Path
) -> None:
    from sqlalchemy import inspect

    from app.core.database import init_db

    fresh_engine = create_db_engine(f"sqlite:///{tmp_path / 'fresh.db'}")
    init_db(target_engine=fresh_engine)
    tables = set(inspect(fresh_engine).get_table_names())
    fresh_engine.dispose()

    expected_tables = {
        "raw_assets",
        "fire_observations",
        "qc_results",
        "processing_runs",
        "grid_calendar_cells",
        "observation_opportunities",
        "candidate_associations",
        "measurement_results",
    }
    assert expected_tables.issubset(tables)

    # Invalid sensor -> 422
    bad_sensor_resp = api_client.post(
        "/api/v1/ingestion/firms-csv",
        data={"sensor": "LANDSAT"},
        files={"file": ("test.csv", b"latitude,longitude\n26.9,75.8\n", "text/csv")},
    )
    assert bad_sensor_resp.status_code == 422
    assert "Invalid sensor" in bad_sensor_resp.json()["detail"]["message"]

    # Missing required CSV columns (acq_date/acq_time) -> 422 instead of 500
    missing_col_resp = api_client.post(
        "/api/v1/ingestion/firms-csv",
        data={"sensor": ""},
        files={"file": ("missing.csv", b"latitude,longitude\n26.9,75.8\n", "text/csv")},
    )
    assert missing_col_resp.status_code == 422
    assert "Missing required column" in missing_col_resp.json()["detail"]["message"]

    # Float acq_time (e.g. 815.0) + blank trailing row -> 201 Created
    punjab_csv = (
        "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight\n"
        "30.9010,75.8573,341.2,1.1,1.0,2025-10-28,815.0,Aqua,MODIS,89,6.1NRT,298.1,44.5,D\n"
        ",,,,,,,,,,,,,\n"
    )
    ok_resp = api_client.post(
        "/api/v1/ingestion/firms-csv",
        data={"sensor": ""},
        files={"file": ("punjab_modis.csv", punjab_csv.encode("utf-8"), "text/csv")},
    )
    assert ok_resp.status_code == 201, ok_resp.text
    assert ok_resp.json()["observations_ingested"] == 1
