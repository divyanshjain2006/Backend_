"""Ingestion adapters for FIRMS CSV, VIIRS L2 NetCDF4, and MODIS L2 HDF4."""

from app.services.adapters.base import BaseIngestionAdapter, build_pixel_footprint
from app.services.adapters.firms_csv import FirmsCsvAdapter
from app.services.adapters.modis_l2_hdf import ModisL2HdfAdapter
from app.services.adapters.viirs_l2_nc import ViirsL2NetCdfAdapter

__all__ = [
    "BaseIngestionAdapter",
    "build_pixel_footprint",
    "FirmsCsvAdapter",
    "ViirsL2NetCdfAdapter",
    "ModisL2HdfAdapter",
]
