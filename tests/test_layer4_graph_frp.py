from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.main import app
from app.models.domain import CandidateAssociation, FireObservation, MeasurementResult, RawAsset
from app.services.track_a.footprints import utm_epsg_for_point
from app.services.track_a.frp_operator import compute_detection_limit_mw
from app.services.track_a.matcher import run_bipartite_matching


@pytest.fixture()
def db_session(tmp_path: Path):
    """Provide an isolated SQLite database session per test."""
    db_file = tmp_path / "test_layer4.db"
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
def api_client(db_session: Session):
    """Provide a FastAPI TestClient wired to the isolated test DB."""

    def _override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = _override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def _seed_assets(db: Session) -> tuple[RawAsset, RawAsset]:
    m_asset = RawAsset(
        sha256="d" * 64,
        original_filename="MOD14.hdf",
        stored_path="/tmp/MOD14.hdf",
        file_format="HDF4",
        sensor="MODIS",
        platform="Aqua",
        file_size_bytes=100,
    )
    v_asset = RawAsset(
        sha256="e" * 64,
        original_filename="VNP14IMG.nc",
        stored_path="/tmp/VNP14IMG.nc",
        file_format="NETCDF4",
        sensor="VIIRS",
        platform="SNPP",
        file_size_bytes=100,
    )
    db.add_all([m_asset, v_asset])
    db.flush()
    return m_asset, v_asset


def test_bipartite_graph_1_to_n_and_n_to_m_topology(db_session: Session) -> None:
    m_asset, v_asset = _seed_assets(db_session)
    acq_m = datetime(2026, 4, 15, 8, 0, tzinfo=timezone.utc)
    acq_v = datetime(2026, 4, 15, 8, 5, tzinfo=timezone.utc)

    # Cluster 1 (1:4 MULTIPLE_CANDIDATES): 1 off-nadir MODIS overlapping 4 VIIRS pixels
    m_star = FireObservation(
        raw_asset_id=m_asset.id,
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=acq_m,
        latitude=26.90,
        longitude=75.80,
        vza=50.0,
        frp_raw=80.0,
    )
    v_star = [
        FireObservation(
            raw_asset_id=v_asset.id,
            sensor="VIIRS",
            platform="SNPP",
            acq_datetime=acq_v,
            latitude=26.90 + (i - 1.5) * 0.002,
            longitude=75.80 + (i - 1.5) * 0.002,
            vza=20.0,
            frp_raw=19.0,
        )
        for i in range(4)
    ]

    # Cluster 2 (2:3 AMBIGUOUS_GROUP): 2 overlapping MODIS x 3 overlapping VIIRS
    m_amb = [
        FireObservation(
            raw_asset_id=m_asset.id,
            sensor="MODIS",
            platform="Aqua",
            acq_datetime=acq_m,
            latitude=27.20,
            longitude=76.10 + i * 0.004,
            vza=40.0,
            frp_raw=50.0,
        )
        for i in range(2)
    ]
    v_amb = [
        FireObservation(
            raw_asset_id=v_asset.id,
            sensor="VIIRS",
            platform="SNPP",
            acq_datetime=acq_v,
            latitude=27.20,
            longitude=76.10 + j * 0.002,
            vza=20.0,
            frp_raw=22.0,
        )
        for j in range(3)
    ]

    # Isolated pixel (UNMATCHED)
    v_iso = FireObservation(
        raw_asset_id=v_asset.id,
        sensor="VIIRS",
        platform="SNPP",
        acq_datetime=acq_v,
        latitude=27.60,
        longitude=76.50,
        vza=10.0,
        frp_raw=5.0,
    )

    db_session.add_all([m_star] + v_star + m_amb + v_amb + [v_iso])
    db_session.commit()

    run, assocs, summary = run_bipartite_matching(
        db=db_session,
        min_lat=26.5,
        max_lat=28.0,
        min_lon=75.5,
        max_lon=77.0,
        start_dt=datetime(2026, 4, 15, 7, 0, tzinfo=timezone.utc),
        end_dt=datetime(2026, 4, 15, 9, 0, tzinfo=timezone.utc),
        method="FOOTPRINT_PSF_GRAPH",
    )

    assert run.status == "COMPLETED"
    assert summary["component_topology"]["MULTIPLE_CANDIDATES"] == 1
    assert summary["component_topology"]["AMBIGUOUS_GROUP"] == 1
    assert summary["unmatched_count"] == 1
    # 4 edges in 1:4 + 6 edges in 2:3 = 10 edges retained without 1:1 pruning
    assert len(assocs) == 10

    star_edges = [a for a in assocs if a.modis_obs_id == m_star.id]
    assert len(star_edges) == 4
    assert all(e.relationship_status == "MULTIPLE_CANDIDATES" for e in star_edges)
    assert all(e.modis_degree == 4 and e.viirs_degree == 1 for e in star_edges)

    amb_edges = [a for a in assocs if a.modis_obs_id in {m_amb[0].id, m_amb[1].id}]
    assert len(amb_edges) == 6
    assert all(e.relationship_status == "AMBIGUOUS_GROUP" for e in amb_edges)


def test_psf_wing_rescue_when_nominal_iou_is_zero(db_session: Session) -> None:
    m_asset, v_asset = _seed_assets(db_session)
    lat, lon = 26.92, 75.82
    acq = datetime(2026, 4, 20, 8, 0, tzinfo=timezone.utc)

    # MODIS at VZA=30 -> scan_km ~ 1.45 km (nominal half-width ~ 0.725 km).
    # Place VIIRS 0.6 km outside nominal edge (~1.325 km east of MODIS center) -> inside PSF wing!
    epsg = utm_epsg_for_point(lat, lon)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    cx, cy = to_utm.transform(lon, lat)
    v_lon, v_lat = to_wgs.transform(cx + 1325.0, cy)

    m_obs = FireObservation(
        raw_asset_id=m_asset.id,
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=acq,
        latitude=lat,
        longitude=lon,
        vza=30.0,
        frp_raw=45.0,
    )
    v_obs = FireObservation(
        raw_asset_id=v_asset.id,
        sensor="VIIRS",
        platform="SNPP",
        acq_datetime=acq,
        latitude=v_lat,
        longitude=v_lon,
        vza=15.0,
        frp_raw=40.0,
    )
    db_session.add_all([m_obs, v_obs])
    db_session.commit()

    _run, assocs, _summary = run_bipartite_matching(
        db=db_session,
        min_lat=26.5,
        max_lat=27.5,
        min_lon=75.5,
        max_lon=76.5,
        start_dt=datetime(2026, 4, 20, 7, 0, tzinfo=timezone.utc),
        end_dt=datetime(2026, 4, 20, 9, 0, tzinfo=timezone.utc),
        method="FOOTPRINT_PSF_GRAPH",
        max_boundary_dist_km=0.1,
    )
    assert len(assocs) == 1
    edge = assocs[0]
    assert edge.iou == pytest.approx(0.0)
    assert edge.psf_weighted_overlap > 0.0
    assert edge.edge_score > 0.0


def test_frp_detection_limit_physics() -> None:
    d_viirs_night = compute_detection_limit_mw("VIIRS", "NIGHT", 0.14)
    d_modis_night = compute_detection_limit_mw("MODIS", "NIGHT", 1.0)
    d_modis_day = compute_detection_limit_mw("MODIS", "DAY", 1.0)
    d_modis_edge = compute_detection_limit_mw("MODIS", "DAY", 4.5)

    assert d_viirs_night == pytest.approx(0.7, abs=0.05)
    assert d_modis_night == pytest.approx(3.7, abs=0.05)
    assert d_modis_day == pytest.approx(5.7, abs=0.05)
    assert d_viirs_night < d_modis_night < d_modis_day < d_modis_edge


def test_end_to_end_layer4_api_routes_and_raw_preservation(
    db_session: Session, api_client: TestClient
) -> None:
    m_asset, v_asset = _seed_assets(db_session)
    acq = datetime(2026, 5, 5, 8, 0, tzinfo=timezone.utc)

    m_obs = FireObservation(
        raw_asset_id=m_asset.id,
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=acq,
        latitude=26.92,
        longitude=75.82,
        vza=25.0,
        frp_raw=60.0,
    )
    v_obs = FireObservation(
        raw_asset_id=v_asset.id,
        sensor="VIIRS",
        platform="SNPP",
        acq_datetime=acq,
        latitude=26.921,
        longitude=75.821,
        vza=15.0,
        frp_raw=55.0,
        is_i4_saturated=True,
    )
    db_session.add_all([m_obs, v_obs])
    db_session.commit()

    # 1. POST /api/v1/track-a/match/run
    match_resp = api_client.post(
        "/api/v1/track-a/match/run",
        json={
            "min_lat": 26.5,
            "max_lat": 27.5,
            "min_lon": 75.5,
            "max_lon": 76.5,
            "start_dt": "2026-05-05T07:00:00Z",
            "end_dt": "2026-05-05T09:00:00Z",
            "method": "FOOTPRINT_PSF_GRAPH",
        },
    )
    assert match_resp.status_code == 200, match_resp.text
    match_data = match_resp.json()
    run_id = match_data["run_id"]
    assert match_data["summary"]["total_edges"] == 1
    assert match_data["geojson"]["type"] == "FeatureCollection"
    assert len(match_data["geojson"]["features"]) == 1

    # 2. GET /api/v1/track-a/match/graph/{run_id}
    graph_resp = api_client.get(f"/api/v1/track-a/match/graph/{run_id}")
    assert graph_resp.status_code == 200, graph_resp.text
    graph_data = graph_resp.json()
    assert len(graph_data["nodes"]) == 2
    assert len(graph_data["edges"]) == 1
    assert len(graph_data["components"]) == 1

    # 3. POST /api/v1/track-a/frp/harmonize
    frp_resp = api_client.post(
        "/api/v1/track-a/frp/harmonize",
        json={"match_run_id": run_id},
    )
    assert frp_resp.status_code == 200, frp_resp.text
    frp_data = frp_resp.json()
    assert frp_data["status"] == "COMPLETED"
    assert frp_data["diagnostics"]["results_count"] == 2
    assert frp_data["diagnostics"]["saturated_viirs_count"] == 1
    assert "raw_comparison" in frp_data["diagnostics"]
    assert "operator_projected_comparison" in frp_data["diagnostics"]

    # Verify FireObservation.frp_raw remained 100% unmodified while MeasurementResult saved frp_projected
    db_session.expire_all()
    assert db_session.get(FireObservation, m_obs.id).frp_raw == pytest.approx(60.0)
    assert db_session.get(FireObservation, v_obs.id).frp_raw == pytest.approx(55.0)
    m_results = db_session.query(MeasurementResult).filter_by(run_id=frp_data["run_id"]).all()
    assert len(m_results) == 2
    assert all(r.frp_projected is not None for r in m_results)
