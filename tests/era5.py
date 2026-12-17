"""ERA5 subset for Hurricane Isaias, downloaded with cdsapi to the temp directory."""

import tempfile
from pathlib import Path

import cdsapi
import xarray as xr

PATH = Path(tempfile.gettempdir()) / "xgeo-tests" / "isaias_20200804_5h.nc"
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
    "time": ["17:00", "18:00", "19:00", "20:00", "21:00"],
    "pressure_level": ["1000", "925", "850", "700", "500", "300", "250", "200"],
    "area": [46, -78, 38, -68],
    "data_format": "netcdf",
    "download_format": "unarchived",
}


def load() -> xr.Dataset:
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        partial = PATH.with_suffix(".part")
        cdsapi.Client().retrieve("reanalysis-era5-pressure-levels", REQUEST, partial)
        partial.rename(PATH)

    ds = xr.load_dataset(PATH).drop_vars(["expver", "number"], errors="ignore")
    ds = ds.rename(
        valid_time="time", longitude="lon", latitude="lat", pressure_level="level"
    )
    ds.w.attrs.update(long_name="omega", units="Pa/s")
    ds.lon.attrs.update(long_name="Longitude", units="")
    ds.lat.attrs.update(long_name="Latitude", units="")
    ds.level.attrs.update(long_name="Pressure", units="hPa")
    return ds
