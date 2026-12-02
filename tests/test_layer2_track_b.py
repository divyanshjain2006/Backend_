from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.main import app
from app.models.domain import FireObservation, GridCalendarCell, QCResult, RawAsset
from app.services.track_b.calibration import fit_empirical_bayes_calibration
from app.services.track_b.grid import aggregate_active_cell_days, build_grid_cell_spec


@pytest.fixture()
def db_session(tmp_path: Path):
    """Provide an isolated SQLite database session per test."""
    db_file = tmp_path / "test_layer2_track_b.db"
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


def _seed_raw_asset(db: Session, tag: str, sensor: str, platform: str) -> RawAsset:
    asset = RawAsset(
        sha256=f"{tag:0<64}"[:64],
        original_filename=f"{tag}.csv",
        stored_path=f"/tmp/{tag}.csv",
        file_format="CSV",
        sensor=sensor,
        platform=platform,
        file_size_bytes=100,
    )
    db.add(asset)
    db.flush()
    return asset


def test_viirs_pixel_collapse_and_grid_determinism(db_session: Session) -> None:
    asset = _seed_raw_asset(db_session, "viirs_collapse", "VIIRS", "SNPP")
    spec = build_grid_cell_spec(26.92, 75.82, resolution_deg=0.05)
    assert spec.grid_cell_id == "CELL_005_N2690_E07580"

    # 6 VIIRS pixels inside the same 0.05 deg cell on the same day & daytime overpass
    acq = datetime(2020, 4, 10, 8, 0, tzinfo=timezone.utc)  # LST ~13:03 -> DAY
    obs_list = [
        FireObservation(
            raw_asset_id=asset.id,
            sensor="VIIRS",
            platform="SNPP",
            acq_datetime=acq,
            latitude=26.91 + i * 0.005,
            longitude=75.81 + i * 0.005,
            frp_raw=10.0,
        )
        for i in range(6)
    ]
    aggs = aggregate_active_cell_days(obs_list, resolution_deg=0.05)
    assert len(aggs) == 1
    only_agg = next(iter(aggs.values()))
    assert only_agg.raw_viirs_pixels == 6
    assert only_agg.raw_viirs_cell_days == 1.0
    assert only_agg.day_night == "DAY"


def test_drifted_aqua_and_invalid_qc_excluded_from_calibration(db_session: Session) -> None:
    aqua_asset = _seed_raw_asset(db_session, "aqua_cal", "MODIS", "Aqua")
    viirs_asset = _seed_raw_asset(db_session, "viirs_cal", "VIIRS", "SNPP")

    obs_list: list[FireObservation] = []
    # 4 clean overlap days (Aqua + VIIRS -> ratio 1.0)
    for d in range(4):
        dt = datetime(2018, 3, 1 + d, 8, 0, tzinfo=timezone.utc)
        obs_list.append(
            FireObservation(
                raw_asset_id=aqua_asset.id,
                sensor="MODIS",
                platform="Aqua",
                acq_datetime=dt,
                latitude=26.92,
                longitude=75.82,
                is_drifted_orbit=False,
            )
        )
        obs_list.append(
            FireObservation(
                raw_asset_id=viirs_asset.id,
                sensor="VIIRS",
                platform="SNPP",
                acq_datetime=dt,
                latitude=26.92,
                longitude=75.82,
                is_drifted_orbit=False,
            )
        )

    # Drifted post-2024 Aqua nighttime record + INVALID QC record
    drifted_obs = FireObservation(
        raw_asset_id=aqua_asset.id,
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=datetime(2025, 3, 10, 20, 0, tzinfo=timezone.utc),
        latitude=26.92,
        longitude=75.82,
        is_drifted_orbit=True,
    )
    invalid_obs = FireObservation(
        raw_asset_id=aqua_asset.id,
        sensor="MODIS",
        platform="Aqua",
        acq_datetime=datetime(2018, 3, 15, 8, 0, tzinfo=timezone.utc),
        latitude=26.92,
        longitude=75.82,
        is_drifted_orbit=False,
    )
    db_session.add_all(obs_list + [drifted_obs, invalid_obs])
    db_session.flush()
    db_session.add(QCResult(observation_id=invalid_obs.id, qc_status="INVALID"))
    db_session.commit()

    # Calibration window includes 2012-2025 to verify drifted_obs is still excluded
    model = fit_empirical_bayes_calibration(
        obs_list + [drifted_obs, invalid_obs],
        calibration_start=date(2012, 1, 20),
        calibration_end=date(2025, 12, 31),
        n_boot=50,
    )
    assert model.excluded_drifted_count == 1
    assert model.excluded_invalid_qc_count == 1
    assert model.prior_mean_mu0 == pytest.approx(1.0)


def test_empirical_bayes_shrinkage_sparse_vs_dense(db_session: Session) -> None:
    aqua_asset = _seed_raw_asset(db_session, "eb_aqua", "MODIS", "Aqua")
    viirs_asset = _seed_raw_asset(db_session, "eb_viirs", "VIIRS", "SNPP")

    obs: list[FireObservation] = []
    # Dense cell A (26.92, 75.82): 20 days where Aqua=1, VIIRS=1 -> r_A = 1.0
    for d in range(20):
        dt = datetime(2016, 4, 1, 8, 0, tzinfo=timezone.utc) + timedelta(days=d)
        obs.append(
            FireObservation(
                raw_asset_id=aqua_asset.id,
                sensor="MODIS",
                platform="Aqua",
                acq_datetime=dt,
                latitude=26.92,
                longitude=75.82,
            )
        )
        obs.append(
            FireObservation(
                raw_asset_id=viirs_asset.id,
                sensor="VIIRS",
                platform="SNPP",
                acq_datetime=dt,
                latitude=26.92,
                longitude=75.82,
            )
        )

    # Dense cell B (27.12, 76.02): 20 days where Aqua=0 (mostly), VIIRS=1 -> r_B = 0.25
    for d in range(20):
        dt = datetime(2016, 4, 1, 8, 0, tzinfo=timezone.utc) + timedelta(days=d)
        obs.append(
            FireObservation(
                raw_asset_id=viirs_asset.id,
                sensor="VIIRS",
                platform="SNPP",
                acq_datetime=dt,
                latitude=27.12,
                longitude=76.02,
            )
        )
        if d < 5:
            obs.append(
                FireObservation(
                    raw_asset_id=aqua_asset.id,
                    sensor="MODIS",
                    platform="Aqua",
                    acq_datetime=dt,
                    latitude=27.12,
                    longitude=76.02,
                )
            )

    # Sparse cell C (27.32, 76.22): only 1 day with VIIRS=1, Aqua=0 -> raw r_C = 0.0
    obs.append(
        FireObservation(
            raw_asset_id=viirs_asset.id,
            sensor="VIIRS",
            platform="SNPP",
            acq_datetime=datetime(2016, 4, 5, 8, 0, tzinfo=timezone.utc),
            latitude=27.32,
            longitude=76.22,
        )
    )

    model = fit_empirical_bayes_calibration(obs, resolution_deg=0.05, n_boot=50)
    dense_key = (build_grid_cell_spec(26.92, 75.82, 0.05).grid_cell_id, "MAM", "DAY")
    sparse_key = (build_grid_cell_spec(27.32, 76.22, 0.05).grid_cell_id, "MAM", "DAY")

    dense_cal = model.strata[dense_key]
    sparse_cal = model.strata[sparse_key]

    # Dense cell has higher shrinkage weight than sparse cell
    assert dense_cal.shrinkage_weight > sparse_cal.shrinkage_weight
    # Sparse cell raw ratio is 0.0, but shrunk ratio is pulled strongly toward regional prior mu0
    assert sparse_cal.raw_ratio == pytest.approx(0.0)
    assert sparse_cal.shrunk_ratio > 0.3
    assert abs(sparse_cal.shrunk_ratio - model.prior_mean_mu0) < abs(0.0 - model.prior_mean_mu0)


def test_multi_year_step_jump_reduction_and_api_routes(
    db_session: Session, api_client: TestClient
) -> None:
    """Synthetic 2010-2025 dataset with 4.5x VIIRS pixel inflation starting in 2012."""
    aqua_asset = _seed_raw_asset(db_session, "sim_aqua", "MODIS", "Aqua")
    viirs_asset = _seed_raw_asset(db_session, "sim_viirs", "VIIRS", "SNPP")

    obs_batch: list[FireObservation] = []
    # 2010-2025: 10 active fire days every April in cell (26.92, 75.82)
    for year in range(2010, 2026):
        for day_offset in range(10):
            dt = datetime(year, 4, 5 + day_offset, 8, 0, tzinfo=timezone.utc)
            is_drifted = year > 2024
            obs_batch.append(
                FireObservation(
                    raw_asset_id=aqua_asset.id,
                    sensor="MODIS",
                    platform="Aqua",
                    acq_datetime=dt,
                    latitude=26.92,
                    longitude=75.82,
                    is_drifted_orbit=is_drifted,
                )
            )
            # Starting 2012, VIIRS detects 4-5 pixels per MODIS pixel (4.5x average inflation)
            if year >= 2012:
                n_viirs_pixels = 5 if (day_offset % 2 == 0) else 4
                for p in range(n_viirs_pixels):
                    obs_batch.append(
                        FireObservation(
                            raw_asset_id=viirs_asset.id,
                            sensor="VIIRS",
                            platform="SNPP",
                            acq_datetime=dt,
                            latitude=26.91 + p * 0.002,
                            longitude=75.81 + p * 0.002,
                            is_drifted_orbit=False,
                        )
                    )

    # Add one extreme anomaly day in 2023 across a second cell to test anomalies endpoint
    for extra_cell_idx in range(4):
        obs_batch.append(
            FireObservation(
                raw_asset_id=viirs_asset.id,
                sensor="VIIRS",
                platform="SNPP",
                acq_datetime=datetime(2023, 4, 20, 8, 0, tzinfo=timezone.utc),
                latitude=27.02 + extra_cell_idx * 0.06,
                longitude=75.92,
                is_drifted_orbit=False,
            )
        )

    db_session.add_all(obs_batch)
    db_session.commit()

    # 1. Trigger Track B run via API
    run_resp = api_client.post(
        "/api/v1/track-b/run",
        json={
            "min_lat": 26.5,
            "max_lat": 27.5,
            "min_lon": 75.5,
            "max_lon": 76.5,
            "start_date": "2010-01-01",
            "end_date": "2025-12-31",
            "resolution_deg": 0.05,
            "calibration_start": "2012-01-20",
            "calibration_end": "2021-12-31",
            "n_boot": 100,
        },
    )
    assert run_resp.status_code == 200, run_resp.text
    run_data = run_resp.json()
    run_id = run_data["run_id"]
    assert run_data["status"] == "COMPLETED"
    assert run_data["cells_generated"] > 0

    # Verify >85% reduction in the artificial 2012 VIIRS launch step-jump
    jump_reduction = run_data["diagnostics"]["jump_reduction_pct"]
    assert jump_reduction is not None
    assert jump_reduction > 85.0

    # Verify block-bootstrap 95% CI invariant across all persisted GridCalendarCell rows
    persisted_cells = db_session.query(GridCalendarCell).filter_by(run_id=run_id).all()
    assert len(persisted_cells) == run_data["cells_generated"]
    for c in persisted_cells:
        assert c.ci_lower_95 is not None and c.ci_upper_95 is not None
        assert c.ci_lower_95 <= c.harmonized_cell_days <= c.ci_upper_95

    # 2. Query calendar endpoint (monthly aggregation + GeoJSON)
    cal_resp = api_client.get(
        "/api/v1/track-b/calendar",
        params={"run_id": run_id, "aggregation": "monthly"},
    )
    assert cal_resp.status_code == 200, cal_resp.text
    cal_data = cal_resp.json()
    assert cal_data["aggregation"] == "monthly"
    assert len(cal_data["time_series"]) > 0
    assert cal_data["geojson"]["type"] == "FeatureCollection"
    assert len(cal_data["geojson"]["features"]) > 0

    # 3. Query anomalies endpoint
    anom_resp = api_client.get(
        "/api/v1/track-b/anomalies",
        params={"run_id": run_id, "threshold": 0.0},
    )
    assert anom_resp.status_code == 200, anom_resp.text
    anom_data = anom_resp.json()
    assert anom_data["count"] > 0
