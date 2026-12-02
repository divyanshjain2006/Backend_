from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pyproj import Transformer
from shapely.geometry import Point, box
from sqlalchemy.orm import Session, sessionmaker

from app.core.database import Base, create_db_engine, get_db
from app.main import app
from app.models.domain import FireObservation, ObservationOpportunity, RawAsset
from app.services.adapters.firms_csv import FirmsCsvAdapter
from app.services.track_a.footprints import (
    SwathSpatialIndex,
    reconstruct_pixel_footprints,
    utm_epsg_for_point,
)


@pytest.fixture()
def db_session(tmp_path: Path):
    """Provide an isolated SQLite database session per test."""
    db_file = tmp_path / "test_layer3.db"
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


def test_off_nadir_expansion_and_modis_psf_buffer() -> None:
    lat, lon = 26.92, 75.82

    # 1. Off-nadir MODIS (VZA=50 deg) has significantly larger area than nadir (VZA=0 deg)
    nom_nadir, _psf_nadir, scan_0, track_0 = reconstruct_pixel_footprints(
        latitude=lat, longitude=lon, sensor="MODIS", vza_deg=0.0
    )
    nom_50, psf_50, scan_50, track_50 = reconstruct_pixel_footprints(
        latitude=lat, longitude=lon, sensor="MODIS", vza_deg=50.0
    )
    assert scan_0 == pytest.approx(1.0)
    assert track_0 == pytest.approx(1.0)
    assert scan_50 > 2.5
    assert track_50 > 1.3
    assert nom_50.area > nom_nadir.area * 3.0

    # 2. PSF-buffered MODIS polygon captures a VIIRS pixel 0.6 km outside nominal edge
    # At VZA=30 deg, MODIS scan_km ~ 1.45 km (half-width ~ 0.725 km).
    # A VIIRS pixel 0.6 km outside nominal edge (~1.325 km east of MODIS center)
    # misses the nominal polygon but intersects the PSF-extended polygon.
    nom_30, psf_30, scan_30, _ = reconstruct_pixel_footprints(
        latitude=lat, longitude=lon, sensor="MODIS", vza_deg=30.0
    )
    epsg = utm_epsg_for_point(lat, lon)
    to_utm = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    to_wgs = Transformer.from_crs(f"EPSG:{epsg}", "EPSG:4326", always_xy=True)
    cx, cy = to_utm.transform(lon, lat)
    offset_m = (scan_30 * 1000.0) / 2.0 + 600.0  # 0.6 km outside nominal edge
    v_lon, v_lat = to_wgs.transform(cx + offset_m, cy)
    viirs_nom, viirs_psf, v_scan, v_track = reconstruct_pixel_footprints(
        latitude=v_lat, longitude=v_lon, sensor="VIIRS", vza_deg=30.0
    )
    assert v_scan <= 0.80 and v_track <= 0.80
    assert viirs_psf.equals(viirs_nom)  # VIIRS preserves crisp nominal footprint

    viirs_pt = Point(v_lon, v_lat)
    assert not nom_30.intersects(viirs_pt)
    assert psf_30.intersects(viirs_pt)


def test_strtree_spatial_index_500_footprints() -> None:
    items = []
    for i in range(550):
        x = 75.0 + (i % 25) * 0.05
        y = 26.0 + (i // 25) * 0.05
        items.append((f"cell_{i}", box(x, y, x + 0.04, y + 0.04)))

    index = SwathSpatialIndex(items)
    assert len(index) == 550

    query_geom = box(75.09, 26.09, 75.16, 26.16)
    bbox_hits = index.query_bbox(query_geom)
    exact_hits = index.query_intersects(query_geom)
    assert len(bbox_hits) >= len(exact_hits) >= 4
    assert "cell_52" in exact_hits


def test_l2_opportunity_classification_and_csv_safety_guard(
    db_session: Session, api_client: TestClient, tmp_path: Path
) -> None:
    # Create a synthetic VNP14IMG NetCDF4 granule covering 3 of 4 cells in [26.0..26.1] x [75.0..75.1]
    # Cells:
    #   (26.025, 75.025) -> DETECTED (fire mask = 8)
    #   (26.025, 75.075) -> VALID_NO_DETECTION (fire mask = 5)
    #   (26.075, 75.025) -> CLOUD_OBSCURED (fire mask = 4)
    #   (26.075, 75.075) -> NOT_COVERED (outside swath triangle!)
    nc_path = tmp_path / "VNP14IMG.A2026120.nc"
    lats = np.array([26.01, 26.04, 26.01, 26.04, 26.06, 26.09], dtype=np.float64)
    lons = np.array([75.01, 75.04, 75.06, 75.09, 75.01, 75.04], dtype=np.float64)
    masks = np.array([8, 5, 5, 5, 4, 4], dtype=np.int32)

    with nc.Dataset(nc_path, mode="w", format="NETCDF4") as ds:
        ds.Platform_Short_Name = "Suomi-NPP"
        ds.Instrument_Short_Name = "VIIRS"
        ds.ShortName = "VNP14IMG"
        ds.RangeBeginningDate = "2026-04-30"
        ds.RangeBeginningTime = "08:00:00"
        ds.createDimension("pix", len(lats))
        ds.createVariable("latitude", "f8", ("pix",))[:] = lats
        ds.createVariable("longitude", "f8", ("pix",))[:] = lons
        ds.createVariable("fire mask", "i4", ("pix",))[:] = masks

    nc_asset = RawAsset(
        sha256="b" * 64,
        original_filename=nc_path.name,
        stored_path=str(nc_path),
        file_format="NETCDF4",
        sensor="VIIRS",
        platform="SNPP",
        product_name="VNP14IMG",
        file_size_bytes=nc_path.stat().st_size,
    )
    db_session.add(nc_asset)
    db_session.commit()

    # Evaluate opportunity via API
    opp_resp = api_client.post(
        "/api/v1/track-a/opportunity/evaluate",
        json={
            "min_lat": 26.0,
            "max_lat": 26.1,
            "min_lon": 75.0,
            "max_lon": 75.1,
            "start_date": "2026-04-30",
            "end_date": "2026-04-30",
            "resolution_deg": 0.05,
            "min_valid_fraction": 0.5,
            "raw_asset_id": nc_asset.id,
        },
    )
    assert opp_resp.status_code == 200, opp_resp.text
    opp_data = opp_resp.json()
    assert opp_data["opportunities_evaluated"] == 4
    counts = opp_data["state_counts"]
    assert counts["DETECTED"] == 1
    assert counts["VALID_NO_DETECTION"] == 1
    assert counts["CLOUD_OBSCURED"] == 1
    assert counts["NOT_COVERED"] == 1

    # Verify valid_area_fraction values
    rows = db_session.query(ObservationOpportunity).filter_by(run_id=opp_data["run_id"]).all()
    by_state = {r.opportunity_state: r for r in rows}
    assert by_state["VALID_NO_DETECTION"].valid_area_fraction == pytest.approx(1.0)
    assert by_state["CLOUD_OBSCURED"].valid_area_fraction == pytest.approx(0.0)
    assert by_state["NOT_COVERED"].valid_area_fraction == pytest.approx(0.0)

    # CSV Safety Guard: FIRMS CSV-only asset must strictly assign UNKNOWN
    csv_path = tmp_path / "firms_modis.csv"
    csv_path.write_text(
        "latitude,longitude,brightness,scan,track,acq_date,acq_time,satellite,instrument,confidence,version,bright_t31,frp,daynight\n"
        "26.02,75.02,340.0,1.0,1.0,2026-04-30,0800,Aqua,MODIS,85,6.1NRT,298.0,35.0,D\n",
        encoding="utf-8",
    )
    csv_asset, _ = FirmsCsvAdapter().ingest(
        db=db_session, file_path=csv_path, raw_root=tmp_path / "raw"
    )
    csv_opp_resp = api_client.post(
        "/api/v1/track-a/opportunity/evaluate",
        json={
            "min_lat": 26.0,
            "max_lat": 26.1,
            "min_lon": 75.0,
            "max_lon": 75.1,
            "start_date": "2026-04-30",
            "end_date": "2026-04-30",
            "resolution_deg": 0.05,
            "raw_asset_id": csv_asset.id,
        },
    )
    assert csv_opp_resp.status_code == 200, csv_opp_resp.text
    csv_counts = csv_opp_resp.json()["state_counts"]
    assert csv_counts["UNKNOWN"] == 4
    assert csv_counts["VALID_NO_DETECTION"] == 0


def test_track_a_footprints_build_and_disagreements_endpoints(
    db_session: Session, api_client: TestClient
) -> None:
    modis_asset = RawAsset(
        sha256="c" * 64,
        original_filename="MOD14.hdf",
        stored_path="/tmp/MOD14.hdf",
        file_format="HDF4",
        sensor="MODIS",
        platform="Terra",
        file_size_bytes=100,
    )
    db_session.add(modis_asset)
    db_session.flush()

    obs = FireObservation(
        raw_asset_id=modis_asset.id,
        sensor="MODIS",
        platform="Terra",
        acq_datetime=datetime(2026, 5, 1, 8, 0, tzinfo=timezone.utc),
        latitude=26.92,
        longitude=75.82,
        vza=40.0,
    )
    db_session.add(obs)
    db_session.flush()

    # Seed paired MODIS vs VIIRS ObservationOpportunity records for disagreement query
    from app.models.domain import ProcessingRun

    run = ProcessingRun(track_type="TRACK_A_OPPORTUNITY", status="COMPLETED")
    db_session.add(run)
    db_session.flush()
    db_session.add_all(
        [
            ObservationOpportunity(
                run_id=run.id,
                grid_cell_id="CELL_005_N2690_E07580",
                date_utc=date(2026, 5, 1),
                sensor="MODIS",
                platform="Terra",
                opportunity_state="CLOUD_OBSCURED",
                cell_lat=26.925,
                cell_lon=75.825,
            ),
            ObservationOpportunity(
                run_id=run.id,
                grid_cell_id="CELL_005_N2690_E07580",
                date_utc=date(2026, 5, 1),
                sensor="VIIRS",
                platform="SNPP",
                opportunity_state="DETECTED",
                cell_lat=26.925,
                cell_lon=75.825,
            ),
        ]
    )
    db_session.commit()

    fp_resp = api_client.post(
        "/api/v1/track-a/footprints/build",
        json={"raw_asset_id": modis_asset.id},
    )
    assert fp_resp.status_code == 200, fp_resp.text
    fp_data = fp_resp.json()
    assert fp_data["observations_updated"] == 1
    assert fp_data["geojson"]["type"] == "FeatureCollection"
    assert len(fp_data["geojson"]["features"]) == 2  # nominal + psf

    dis_resp = api_client.get(
        "/api/v1/track-a/opportunity/disagreements",
        params={"run_id": run.id},
    )
    assert dis_resp.status_code == 200, dis_resp.text
    dis_data = dis_resp.json()
    assert dis_data["total_paired_cell_days"] == 1
    assert dis_data["viirs_only_breakdown"] == {"CLOUD_OBSCURED": 1}
