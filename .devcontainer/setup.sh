#!/usr/bin/env bash
set -euo pipefail

# Resolve repository root regardless of current working directory
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[1/5] Installing system geospatial & HDF/NetCDF libraries..."
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends \
  gdal-bin \
  libgdal-dev \
  libgeos-dev \
  libproj-dev \
  libhdf4-dev \
  libhdf5-dev \
  libnetcdf-dev \
  sqlite3 \
  libsqlite3-mod-spatialite

echo "[2/5] Upgrading pip and installing Python dependencies..."
python3 -m pip install --upgrade pip
pip install -r "$REPO_ROOT/requirements.txt"

echo "[3/5] Creating raw data & export directories..."
mkdir -p \
  "$REPO_ROOT/data/raw/modis/terra" \
  "$REPO_ROOT/data/raw/modis/aqua" \
  "$REPO_ROOT/data/raw/viirs/snpp" \
  "$REPO_ROOT/data/raw/viirs/noaa20" \
  "$REPO_ROOT/data/raw/viirs/noaa21" \
  "$REPO_ROOT/data/exports"

echo "[4/5] Ensuring .env exists..."
if [ ! -f "$REPO_ROOT/.env" ]; then
  cat > "$REPO_ROOT/.env" <<'EOF'
DATABASE_URL=sqlite:///./data/skh_fire.db
RAW_DATA_DIR=./data/raw
CORS_ORIGIN_REGEX=^https://.*\.app\.github\.dev$|^http://localhost:(5173|3000)$
EOF
  echo "Created default .env"
fi

echo "[5/5] Running pytest verification..."
PYTHONPATH="$REPO_ROOT" pytest -q "$REPO_ROOT/tests"
echo "Codespaces setup complete!"
