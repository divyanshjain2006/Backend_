from __future__ import annotations

import hashlib
import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.domain import RawAsset


class DuplicateAssetError(Exception):
    """Raised when a file with an already-registered SHA-256 hash is ingested."""

    def __init__(self, sha256: str, existing_asset: RawAsset) -> None:
        self.sha256 = sha256
        self.existing_asset = existing_asset
        super().__init__(
            f"Duplicate raw asset detected (sha256={sha256}, existing_id={existing_asset.id})."
        )


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file without loading it all into memory."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _sanitize_segment(value: str) -> str:
    """Normalize sensor/platform directory names safely."""
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value.strip())
    return cleaned or "unknown"


def preserve_raw_file(
    db: Session,
    source_path: Path,
    sensor: str,
    platform: str,
    file_format: str,
    product_name: str | None = None,
    metadata_json: dict[str, Any] | None = None,
    raw_root: Path | None = None,
    original_filename: str | None = None,
) -> RawAsset:
    """Hash, deduplicate, copy, and register a raw satellite file in RawAsset.

    The source file is never modified. If an identical SHA-256 already exists in
    the registry, DuplicateAssetError is raised before copying.
    """
    if not source_path.is_file():
        raise FileNotFoundError(f"Source file does not exist: {source_path}")

    sha256 = compute_sha256(source_path)
    existing = db.scalar(select(RawAsset).where(RawAsset.sha256 == sha256))
    if existing is not None:
        raise DuplicateAssetError(sha256=sha256, existing_asset=existing)

    root = raw_root or settings.RAW_DATA_DIR
    sensor_dir = _sanitize_segment(sensor.lower())
    platform_dir = _sanitize_segment(platform.lower())
    target_dir = root / sensor_dir / platform_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    filename = original_filename or source_path.name
    dest_path = target_dir / f"{sha256[:12]}_{filename}"
    shutil.copy2(source_path, dest_path)

    asset = RawAsset(
        sha256=sha256,
        original_filename=filename,
        stored_path=str(dest_path),
        file_format=file_format.upper(),
        sensor=sensor,
        platform=platform,
        product_name=product_name,
        file_size_bytes=source_path.stat().st_size,
        record_count=0,
        metadata_json=metadata_json,
    )
    db.add(asset)
    db.flush()
    return asset
