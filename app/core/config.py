from pathlib import Path
from typing import Optional

from pydantic_settings import BaseSettings, SettingsConfigDict

# Repository root (Backend_/)
BASE_DIR = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    APP_NAME: str = "SKH Fire Harmonization Backend"
    APP_ENV: str = "development"
    DEBUG: bool = True

    # SQLite-first default; switch to postgresql+psycopg://... without ORM changes.
    DATABASE_URL: str = "sqlite:///./data/skh_fire.db"

    # Root directory for immutable raw satellite file preservation.
    RAW_DATA_DIR: Path = BASE_DIR / "data" / "raw"

    # Allowed frontend origins for CORS (local Vite + dynamic GitHub Codespaces URLs)
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
    ]
    CORS_ORIGIN_REGEX: str = r"^https://.*\.app\.github\.dev$|^http://localhost:(5173|3000)$"

    # Optional NASA data acquisition credentials (never expose in API responses or manifests)
    FIRMS_MAP_KEY: Optional[str] = None
    EARTHDATA_TOKEN: Optional[str] = None

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
