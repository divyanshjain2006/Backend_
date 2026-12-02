from __future__ import annotations

import csv
import io
from datetime import datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.main import app
from app.models.domain import FireObservation
from app.services.adapters.firms_csv import FirmsCsvAdapter
from app.services.adapters.viirs_l2_nc import ViirsL2NetCdfAdapter
from app.services.track_b.grid import build_grid_cell_spec


@pytest.fixture()
def db_session(tmp_path: Path):
    """Provide an isolated SQLite database session per test."""
    db_file = tmp_path / "test_layer5.db"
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
    """Provide a FastAPI TestClient wired to the isolated test DB."""
    monkeypatch.setattr("app.services.preservation.settings.RAW_DATA_DIR", tmp_path / "raw")

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _seed_end_to_end_data(db_session: Session, tmp_path: Path) -> tuple[str, str, str, str]:
    """Ingest synthetic MODIS FIRMS CSV and VIIRS L2 NetCDF4 into isolated DB."""
    raw_root = tmp_path / "raw"

    # 1. MODIS Aqua FIRMS CSV
    csv_path = tmp_path / "modis_aqua.csv"
    csv_path.write_text(
        "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight\n"
        "26.9200,75.8200,348.0,1.2,1.1,2020-04-15,0800,Aqua,MODIS,90,6.1NRT,299.0,65.0,D\n"
        "26.9210,75.8210,335.0,1.2,1.1,2019-04-15,0800,Aqua,MODIS,85,6.1NRT,297.0,45.0,D\n",
        encoding="utf-8",
    )
    m_asset, m_obs = FirmsCsvAdapter().ingest(db=db_session, file_path=csv_path, raw_root=raw_root)

    # 2. VIIRS VNP14IMG NetCDF4
    nc_path = tmp_path / "VNP14IMG.A2020106.nc"
    with nc.Dataset(nc_path, mode="w", format="NETCDF4") as ds:
        ds.Platform_Short_Name = "Suomi-NPP"
        ds.Instrument_Short_Name = "VIIRS"
        ds.ShortName = "VNP14IMG"
        ds.RangeBeginningDate = "2020-04-15"
        ds.RangeBeginningTime = "08:05:00"
        ds.createDimension("pix", 3)
        ds.createVariable("latitude", "f8", ("pix",))[:] = np.array([26.9205, 26.9215, 26.9700])
        ds.createVariable("longitude", "f8", ("pix",))[:] = np.array([75.8205, 75.8215, 75.8700])
        ds.createVariable("FP_power", "f8", ("pix",))[:] = np.array([32.0, 28.0, np.nan])
        ds.createVariable("FP_T4", "f8", ("pix",))[:] = np.array([368.0, 340.0, np.nan])
        ds.createVariable("FP_T5", "f8", ("pix",))[:] = np.array([300.0, 298.0, np.nan])
        ds.createVariable("FP_ViewZenAng", "f8", ("pix",))[:] = np.array([15.0, 15.0, 15.0])
        ds.createVariable("fire mask", "i4", ("pix",))[:] = np.array([9, 8, 5])

    v_asset, v_obs = ViirsL2NetCdfAdapter().ingest(db=db_session, file_path=nc_path, raw_root=raw_root)
    return m_asset.sha256, v_asset.sha256, m_obs[0].id, v_obs[0].id


def test_end_to_end_pipeline_forensic_inspector_and_exports(
    db_session: Session, api_client: TestClient, tmp_path: Path
) -> None:
    m_sha, v_sha, m_obs_id, v_obs_id = _seed_end_to_end_data(db_session, tmp_path)

    # 1. Run Track B calendar
    cal_resp = api_client.post(
        "/api/v1/track-b/run",
        json={
            "min_lat": 26.8,
            "max_lat": 27.1,
            "min_lon": 75.7,
            "max_lon": 76.0,
            "start_date": "2019-01-01",
            "end_date": "2021-12-31",
            "n_boot": 50,
        },
    )
    assert cal_resp.status_code == 200, cal_resp.text
    cal_run_id = cal_resp.json()["run_id"]

    # 2. Run Track A footprints, opportunity, bipartite match, and FRP operator
    fp_resp = api_client.post("/api/v1/track-a/footprints/build", json={})
    assert fp_resp.status_code == 200

    opp_resp = api_client.post(
        "/api/v1/track-a/opportunity/evaluate",
        json={
            "min_lat": 26.8,
            "max_lat": 27.1,
            "min_lon": 75.7,
            "max_lon": 76.0,
            "start_date": "2020-04-15",
            "end_date": "2020-04-15",
        },
    )
    assert opp_resp.status_code == 200

    match_resp = api_client.post(
        "/api/v1/track-a/match/run",
        json={
            "min_lat": 26.8,
            "max_lat": 27.1,
            "min_lon": 75.7,
            "max_lon": 76.0,
            "start_dt": "2020-04-15T07:00:00Z",
            "end_dt": "2020-04-15T09:00:00Z",
            "method": "FOOTPRINT_PSF_GRAPH",
        },
    )
    assert match_resp.status_code == 200
    match_run_id = match_resp.json()["run_id"]

    frp_resp = api_client.post(
        "/api/v1/track-a/frp/harmonize",
        json={"match_run_id": match_run_id},
    )
    assert frp_resp.status_code == 200
    frp_run_id = frp_resp.json()["run_id"]

    # 3. Forensic Evidence Inspector: Observation & Cell-Day
    ev_obs_resp = api_client.get(f"/api/v1/analytics/evidence/observation/{m_obs_id}")
    assert ev_obs_resp.status_code == 200, ev_obs_resp.text
    ev_obs = ev_obs_resp.json()
    assert ev_obs["raw_asset"]["sha256"] == m_sha
    assert len(ev_obs["candidate_associations"]) >= 1
    assert len(ev_obs["measurement_results"]) == 1
    assert "DIRECT_SOURCE_OBSERVATION" in ev_obs["evidence_tags"]
    assert "MODEL_ADJUSTED" in ev_obs["evidence_tags"]

    cell_id = build_grid_cell_spec(26.92, 75.82, 0.05).grid_cell_id
    ev_cell_resp = api_client.get(
        "/api/v1/analytics/evidence/cell-day",
        params={"grid_cell_id": cell_id, "date_utc": "2020-04-15"},
    )
    assert ev_cell_resp.status_code == 200, ev_cell_resp.text
    ev_cell = ev_cell_resp.json()
    assert ev_cell["observations_count"] >= 2
    assert len(ev_cell["calendar_cells"]) >= 1
    asset_shas = {a["sha256"] for a in ev_cell["contributing_raw_assets"]}
    assert m_sha in asset_shas and v_sha in asset_shas

    # 4. Auditable Exports: GeoJSON, CSV, Manifest
    for rid in (cal_run_id, match_run_id, frp_run_id):
        geo_resp = api_client.get(f"/api/v1/export/{rid}", params={"format": "geojson"})
        assert geo_resp.status_code == 200
        assert geo_resp.json()["type"] == "FeatureCollection"
        assert "attachment;" in geo_resp.headers["content-disposition"]

        csv_resp = api_client.get(f"/api/v1/export/{rid}", params={"format": "csv"})
        assert csv_resp.status_code == 200
        rows = list(csv.reader(io.StringIO(csv_resp.text)))
        assert len(rows) >= 2  # header + at least 1 row

        man_resp = api_client.get(f"/api/v1/export/{rid}", params={"format": "manifest"})
        assert man_resp.status_code == 200
        man_data = man_resp.json()
        assert man_data["run_id"] == rid
        man_shas = {a["sha256"] for a in man_data["contributing_raw_assets"]}
        assert m_sha in man_shas and v_sha in man_shas


def test_sensitivity_sweep_and_ablation_runner(
    db_session: Session, api_client: TestClient, tmp_path: Path
) -> None:
    _seed_end_to_end_data(db_session, tmp_path)

    sens_resp = api_client.post(
        "/api/v1/analytics/experiments/sensitivity",
        json={
            "min_lat": 26.8,
            "max_lat": 27.1,
            "min_lon": 75.7,
            "max_lon": 76.0,
            "start_dt": "2020-04-15T07:00:00Z",
            "end_dt": "2020-04-15T09:00:00Z",
            "spatial_thresholds_km": [0.5, 2.0],
            "temporal_windows_min": [15.0, 60.0],
        },
    )
    assert sens_resp.status_code == 200, sens_resp.text
    sens_data = sens_resp.json()
    assert sens_data["grid_points"] == 4
    assert len(sens_data["matrix"]) == 4

    ab_resp = api_client.post(
        "/api/v1/analytics/experiments/ablation",
        json={
            "min_lat": 26.8,
            "max_lat": 27.1,
            "min_lon": 75.7,
            "max_lon": 76.0,
            "start_dt": "2020-04-15T07:00:00Z",
            "end_dt": "2020-04-15T09:00:00Z",
            "calendar_start": "2019-01-01",
            "calendar_end": "2021-12-31",
            "n_boot": 30,
        },
    )
    assert ab_resp.status_code == 200, ab_resp.text
    ab_data = ab_resp.json()
    for key in (
        "A0_full_framework",
        "A1_point_baseline_vs_psf",
        "A2_forced_1to1_vs_many_to_many",
        "A3_opportunity_awareness",
        "A4_raw_vs_sofiev_frp_operator",
        "A5_raw_hotspots_vs_eb_cell_days",
    ):
        assert key in ab_data["ablations"]


def test_detailed_health_and_cors_headers(api_client: TestClient) -> None:
    resp = api_client.get(
        "/api/v1/health",
        headers={"Origin": "http://localhost:5173"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["database_dialect"] == "sqlite"
    assert "table_counts" in data
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
