# SKH MODIS–VIIRS Active-Fire Harmonization Backend

A scientific, provenance-first **Two-Track Hybrid Harmonization** backend for **MODIS** (`MOD14`/`MYD14`, 1 km) and **VIIRS** (`VNP14IMG`/`VJ114IMG`/`VJ214IMG`, 375 m) active-fire observations, built with **FastAPI**, **SQLAlchemy 2.0**, **Pydantic v2**, and **Shapely**.

---

## Why MODIS and VIIRS Cannot Be Naively Combined

Simply merging MODIS and VIIRS hotspot CSVs introduces severe scientific artifacts:
1. **4×–8× Spatial Resolution Inflation**: VIIRS (375 m) splits a single MODIS (1 km) fire into 4–8 detections, creating an artificial step-jump in hotspot counts starting at the 2012 SNPP launch.
2. **Off-Nadir Bow-Tie & PSF Distortion**: MODIS pixels stretch from $1.0 \times 1.0\text{ km}$ at nadir to $\sim 4.8 \times 2.0\text{ km}$ at swath edge ($\text{VZA} \approx 55^\circ$), and MODIS's triangular along-scan Point Spread Function (PSF) receives $\sim 50\%$ of its thermal signal from outside the nominal pixel boundary.
3. **2026 Orbital Drift Caveats**: Terra (post-2022) and Aqua (post-2024) are drifting out of their sun-synchronous orbits, biasing raw multi-decadal trends if mixed uncalibrated.
4. **Detection Threshold Asymmetry**: Nighttime VIIRS detects fires down to $\sim 0.7\text{ MW}$, whereas daytime MODIS requires $\sim 5.7\text{ MW}$ at nadir (and $>18\text{ MW}$ at swath edge).

This backend solves all four problems through a **Two-Track Hybrid Architecture** backed by immutable SHA-256 provenance.

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
|  LAYER 1: INGESTION, PROVENANCE & 2026 QC                         |
|  FIRMS CSV | VIIRS L2 NetCDF4 | MODIS L2 HDF4                     |
|  -> SHA-256 Immutable RawAsset + Native Measurements + QC Flags   |
+---------------------------------+---------------------------------+
                                  |
         +------------------------+------------------------+
         v                                                 v
+-----------------------------------+   +-----------------------------------+
|  TRACK A: SWATH & FRP PHYSICS     |   |  TRACK B: MULTI-DECADAL CALENDAR  |
|  (Layers 3 & 4)                   |   |  (Layer 2)                        |
|                                   |   |                                   |
|  1. UTM Bow-Tie + MODIS PSF Poly  |   |  1. 0.05° Grid + LST Day/Night    |
|  2. L2 Observation Opportunity    |   |  2. Fire-Active Cell-Days (0/1)   |
|     (6 states, CSV->UNKNOWN guard)|   |  3. Drift-Safe Empirical Bayes    |
|  3. Many-to-Many Bipartite Graph  |   |     Partial Pooling (Aqua anchor) |
|     (1:1, 1:N, N:M, STRtree)      |   |  4. Day-Block Bootstrap 95% CIs   |
|  4. Sofiev (2026) FRP Operator    |   |  5. DOY ±7d Climatology Z-Scores  |
+-----------------+-----------------+   +-----------------+-----------------+
                  |                                       |
                  +-------------------+-------------------+
                                      v
+-------------------------------------------------------------------+
|  LAYER 5: EXPLAINABILITY, EXPERIMENTS & AUDITABLE EXPORTS         |
|  - Forensic Evidence Cards (Observation & Cell-Day Lineage)       |
|  - Spatial-Temporal Sensitivity Sweep & A0–A5 Ablation Suite      |
|  - GeoJSON (RFC-7946), Tabular CSV, & SHA-256 Reproducibility     |
|    manifest.json                                                  |
+-------------------------------------------------------------------+
```

---

## Key Scientific Innovations

- **Orbital Drift Protection**: Automatically flags `Terra` (post-2022) and `Aqua` (post-2024) via `is_drifted_orbit`, `is_high_vza` ($\text{VZA} > 45^\circ$), and `is_i4_saturated` ($\text{VIIRS } I4 \ge 367\text{ K}$), strictly excluding drifted orbits from calibration fitting.
- **MODIS Along-Scan Triangular PSF Buffering**: Reconstructs off-nadir pixels in local UTM (`pyproj`) and builds both `footprint_wkt` (nominal) and `psf_footprint_wkt` ($\pm 0.5 \times \text{scan\_km}$ tapered along-scan buffer) while keeping VIIRS 375 m footprints crisp.
- **Level-2 Observation Opportunity Masks**: Classifies swath cells into `DETECTED`, `VALID_NO_DETECTION`, `CLOUD_OBSCURED`, `INVALID_QUALITY`, `NOT_COVERED`, or `UNKNOWN` (enforcing `UNKNOWN` on CSV-only inputs so missing swath data is never misrepresented as clear-sky non-detection).
- **Many-to-Many Bipartite Graph (`G = (M, V, E)`)**: Retains all qualifying edges in `CandidateAssociation` (`SINGLE_CANDIDATE`, `MULTIPLE_CANDIDATES`, `AMBIGUOUS_GROUP`) without forced 1:1 nearest-neighbor pruning.
- **Sofiev & Kouznetsov (2026) FRP Observation Operators**: Models pixel-area-dependent detection limits $D_p = \lambda A_p + \mu$ and sigmoid detection responses $\Xi_{\text{pix}}$ to project MODIS and VIIRS FRP symmetrically without ever modifying `frp_raw`.
- **Fire-Active Cell-Day Empirical Bayes Calibration**: Collapses multi-pixel VIIRS clusters to binary cell-days, shrinks sparse cells toward the regional/biome prior $\mu_0$, and computes day-block bootstrap 95% confidence intervals.

---

## Repository Directory Tree

```text
Backend_/
├── requirements.txt
├── .env.example
├── README.md
├── app/
│   ├── main.py                         # FastAPI app, CORS, lifespan, /api/v1/health
│   ├── core/
│   │   ├── config.py                   # Pydantic Settings (.env)
│   │   └── database.py                 # Sync SQLAlchemy 2.0 (SQLite / PostgreSQL)
│   ├── models/
│   │   └── domain.py                   # RawAsset, FireObservation, QCResult, ProcessingRun,
│   │                                   # GridCalendarCell, ObservationOpportunity,
│   │                                   # CandidateAssociation, MeasurementResult
│   ├── schemas/                        # Pydantic v2 request/response schemas
│   ├── services/
│   │   ├── preservation.py             # SHA-256 hashing & immutable raw storage
│   │   ├── qc.py                       # 2026 physical caveats & confidence mapping
│   │   ├── adapters/                   # FIRMS CSV, VIIRS L2 NetCDF4, MODIS L2 HDF4
│   │   ├── track_a/                    # Footprints/STRtree, Opportunity, Matcher, FRP Operator
│   │   ├── track_b/                    # Spatial Grid, Empirical Bayes Calibration, Calendar
│   │   └── analytics/                  # Forensic Inspector, Sensitivity/Ablation, Exporters
│   └── api/
│       ├── routes_ingestion.py         # /api/v1/ingestion/*
│       ├── routes_calendar.py          # /api/v1/track-b/*
│       ├── routes_swath.py             # /api/v1/track-a/*
│       └── routes_analytics.py         # /api/v1/analytics/* & /api/v1/export/*
└── tests/
    ├── test_layer1_ingestion.py
    ├── test_layer2_track_b.py
    ├── test_layer3_geometry_opportunity.py
    ├── test_layer4_graph_frp.py
    └── test_layer5_analytics_exports.py
```

---

## Quickstart Installation & Running Guide

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> **Note on HDF4 (`MOD14`/`MYD14`)**: `pyhdf` requires system `libhdf4` headers and is optional. FIRMS CSV, VIIRS NetCDF4, and all automated tests run out-of-the-box without `libhdf4`.

### 2. Configure `.env`

```bash
cp .env.example .env
```

By default, the backend uses SQLite (`sqlite:///./data/skh_fire.db`). To switch to PostgreSQL + PostGIS without changing any ORM models, update `DATABASE_URL` in `.env`:

```env
DATABASE_URL="postgresql+psycopg://postgres:postgres@localhost:5432/skh_fire"
```

### 3. Run the API server

```bash
uvicorn app.main:app --reload
```

- **Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Detailed Health Check**: `GET http://127.0.0.1:8000/api/v1/health`

### 4. Run the full test suite

```bash
python3 -m pytest -v
```

---

## Running on GitHub Codespaces

This repository includes a pre-configured `.devcontainer/` setup with Python 3.11, Node.js 20, native geospatial/HDF/NetCDF system libraries (`GDAL`, `GEOS`, `PROJ`, `HDF4`, `HDF5`, `NetCDF4`, `SpatiaLite`), and automatic port forwarding.

1. **Open in Codespaces**: Click **Code -> Codespaces -> Create codespace on main** on GitHub.
   - `.devcontainer/setup.sh` automatically installs all system & Python dependencies, creates `data/raw/*` and `data/exports/`, generates `.env`, and runs `pytest -q`.
2. **Start the Backend**:
   ```bash
   ./run_codespaces.sh
   ```
   This exports `PYTHONPATH=.` and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload`.
3. **Access Swagger UI**:
   - Open the **Ports** tab in VS Code / Codespaces, find port **8000 (`FastAPI Backend (Swagger /docs)`)** (pre-configured as `public` visibility), and append `/docs` to the forwarded URL (`https://<codespace>-8000.app.github.dev/docs`).
   - Dynamic `https://*.app.github.dev` frontend preview origins (e.g., port `5173`) are automatically permitted via `CORS_ORIGIN_REGEX`.

---

## End-to-End API Walkthrough (`curl` Examples)

### 1. Ingest a FIRMS CSV and a VIIRS L2 NetCDF4 Granule

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/ingestion/firms-csv" \
  -F "file=@/path/to/modis_firms.csv"

curl -X POST "http://127.0.0.1:8000/api/v1/ingestion/viirs-nc" \
  -F "file=@/path/to/VNP14IMG.nc"
```

### 2. Run Track B Historical Calendar & Anomaly Detection

```bash
curl -X POST "http://127.0.0.1:8000/api/v1/track-b/run" \
  -H "Content-Type: application/json" \
  -d '{
    "min_lat": 26.0, "max_lat": 28.0,
    "min_lon": 75.0, "max_lon": 77.0,
    "start_date": "2010-01-01", "end_date": "2025-12-31",
    "resolution_deg": 0.05
  }'
```

### 3. Run Track A Footprints, Opportunity, Bipartite Matching & FRP Operator

```bash
# Reconstruct nominal + MODIS PSF footprints
curl -X POST "http://127.0.0.1:8000/api/v1/track-a/footprints/build" \
  -H "Content-Type: application/json" -d '{}'

# Evaluate L2 Observation Opportunities
curl -X POST "http://127.0.0.1:8000/api/v1/track-a/opportunity/evaluate" \
  -H "Content-Type: application/json" \
  -d '{
    "min_lat": 26.0, "max_lat": 28.0, "min_lon": 75.0, "max_lon": 77.0,
    "start_date": "2020-04-01", "end_date": "2020-04-30"
  }'

# Run Many-to-Many Bipartite Graph Matching
curl -X POST "http://127.0.0.1:8000/api/v1/track-a/match/run" \
  -H "Content-Type: application/json" \
  -d '{
    "min_lat": 26.0, "max_lat": 28.0, "min_lon": 75.0, "max_lon": 77.0,
    "start_dt": "2020-04-15T00:00:00Z", "end_dt": "2020-04-16T00:00:00Z",
    "method": "FOOTPRINT_PSF_GRAPH"
  }'

# Harmonize FRP via Sofiev (2026) Observation Operators
curl -X POST "http://127.0.0.1:8000/api/v1/track-a/frp/harmonize" \
  -H "Content-Type: application/json" \
  -d '{"match_run_id": "<MATCH_RUN_ID>"}'
```

### 4. Inspect Forensic Evidence & Export Auditable Packages

```bash
# Forensic evidence card for an observation
curl "http://127.0.0.1:8000/api/v1/analytics/evidence/observation/<OBS_ID>"

# Export GeoJSON, CSV, or reproducibility manifest.json
curl -O "http://127.0.0.1:8000/api/v1/export/<RUN_ID>?format=geojson"
curl -O "http://127.0.0.1:8000/api/v1/export/<RUN_ID>?format=csv"
curl -O "http://127.0.0.1:8000/api/v1/export/<RUN_ID>?format=manifest"
```

---

## Scientific Caveats & Attribution

- **NASA FIRMS / LAADS DAAC**: Cite MODIS Collection 6.1 (`MOD14`/`MYD14`) and VIIRS Collection 2 (`VNP14IMG`/`VJ114IMG`/`VJ214IMG`) active-fire products when publishing results.
- **Observation Operators**: Pixel-level and grid-cell FRP harmonization operators follow Sofiev & Kouznetsov (2026) (`SOFIEV_2026_V1`).
- **Caveats**: Drifted-orbit MODIS acquisitions (`Terra > 2022`, `Aqua > 2024`), off-nadir high-VZA pixels (`> 45°`), and saturated VIIRS I4 pixels (`>= 367 K`) are explicitly flagged and preserved—never silently altered.
