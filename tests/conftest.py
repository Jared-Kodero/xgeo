"""Shared fixtures. ERA5 is downloaded once with cdsapi and cached.

Credentials come from ~/.cdsapirc or the CDSAPI_URL and CDSAPI_KEY variables.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
import xarray as xr

CACHE = Path(os.environ.get("XGEO_TEST_DATA", Path.home() / ".cache/xgeo-tests"))
REQUEST = {
    "product_type": ["reanalysis"],
    "variable": [
        "vertical_velocity",
        "u_component_of_wind",
        "v_component_of_wind",
        "temperature",
    ],
    "year": ["2020"],
    "month": ["08"],
    "day": ["04"],
    "time": ["17:00", "18:00", "19:00"],
    "pressure_level": ["1000", "925", "850", "700", "500", "300", "250", "200"],
    "area": [46, -78, 38, -68],
    "data_format": "netcdf",
    "download_format": "unarchived",
}


@pytest.fixture(scope="session")
def era5() -> xr.Dataset:
    path = CACHE / "isaias_20200804.nc"
    if not path.exists():
        if "CDSAPI_KEY" not in os.environ and not (Path.home() / ".cdsapirc").exists():
            pytest.skip("ERA5 tests need ~/.cdsapirc or CDSAPI_URL and CDSAPI_KEY")
        import cdsapi

        CACHE.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        cdsapi.Client().retrieve("reanalysis-era5-pressure-levels", REQUEST, partial)
        partial.rename(path)

    ds = xr.load_dataset(path).drop_vars(["expver", "number"], errors="ignore")
    ds = ds.rename(
        valid_time="time", longitude="lon", latitude="lat", pressure_level="level"
    )
    ds.w.attrs.update(long_name="omega", units="Pa/s")
    ds.lon.attrs.update(long_name="Longitude", units="")
    ds.lat.attrs.update(long_name="Latitude", units="")
    ds.level.attrs.update(long_name="Pressure", units="hPa")
    return ds


@pytest.fixture
def t850(era5: xr.Dataset) -> xr.DataArray:
    return era5.t.sel(level=850)


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")
