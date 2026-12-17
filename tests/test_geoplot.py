import numpy as np
import pytest
import xarray as xr
import xgeo as xg


def render(plot, path) -> None:
    plot.figure.savefig(path, dpi=50)
    assert path.stat().st_size > 1000


@pytest.mark.parametrize(
    "method", ["default", "pcolormesh", "contourf", "contour", "imshow", "scatter"]
)
def test_methods(t850: xr.DataArray, tmp_path, method: str) -> None:
    render(xg.plot.geoplot(t850.isel(time=0), method=method), tmp_path / "plot.png")


@pytest.mark.parametrize("projection", ["PlateCarree", "Mercator", "LambertConformal"])
def test_projections(t850: xr.DataArray, tmp_path, projection: str) -> None:
    render(
        xg.plot.geoplot(t850.isel(time=0), projection=projection), tmp_path / "plot.png"
    )


def test_facets(t850: xr.DataArray, tmp_path) -> None:
    plot = xg.plot.geoplot(t850, col="time")
    assert plot.is_faceted
    render(plot, tmp_path / "plot.png")


def test_vectors(era5: xr.Dataset, t850: xr.DataArray, tmp_path) -> None:
    wind = era5.sel(level=850).isel(time=0)
    plot = xg.plot.geoplot(t850.isel(time=0), vectors=(wind.u, wind.v))
    render(plot, tmp_path / "plot.png")


def test_significance(t850: xr.DataArray, tmp_path) -> None:
    field = t850.isel(time=0)
    p = xr.full_like(field, 0.5).where(field < float(field.median()), 0.01)
    render(xg.plot.geoplot(field, significance=p), tmp_path / "plot.png")


def test_color_limits(t850: xr.DataArray) -> None:
    plot = xg.plot.geoplot(t850.isel(time=0), method="pcolormesh", vmin=280, vmax=300)
    assert np.allclose(plot.mappable.get_clim(), (280, 300))


@pytest.mark.xfail(
    strict=True,
    raises=AttributeError,
    reason="get_cax calls .transformed on the None tight bbox of a hidden GeoAxes xaxis",
)
def test_horizontal_colorbar(t850: xr.DataArray, tmp_path) -> None:
    plot = xg.plot.geoplot(t850.isel(time=0), colorbar_orientation="horizontal")
    render(plot, tmp_path / "plot.png")
