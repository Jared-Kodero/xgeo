"""Input normalization, backend-independent helpers, projection and figure layout."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cartopy.crs as ccrs
import cartopy.mpl.geoaxes as cgeo
import xarray as xr
from matplotlib.axes import Axes

from ..core.climtools import get_fsig
from ..core.xr_utils import add_cyclic_point, get_spatial_dims, wrap_lon

if TYPE_CHECKING:
    from collections.abc import Mapping
    from typing import Any


def normalize_subsample(
    subsample: int | tuple[int, int] | list[int],
) -> tuple[int, int]:
    """Normalize a scalar or two-element spatial stride.

    Parameters
    ----------
    subsample : int or tuple of int
        Spatial stride. A scalar is applied to both dimensions.

    Returns
    -------
    tuple of int
        The normalized ``(x_stride, y_stride)`` pair.

    Raises
    ------
    ValueError
        If the stride does not contain exactly two positive integers.
    """
    if isinstance(subsample, int):
        result = (subsample, subsample)
    else:
        if len(subsample) != 2:
            raise ValueError("subsample must contain exactly two values")
        result = (int(subsample[0]), int(subsample[1]))
    if result[0] < 1 or result[1] < 1:
        raise ValueError("subsample values must be greater than or equal to 1")
    return result


def norm_input(
    data: xr.DataArray,
    *,
    x: str | None = None,
    y: str | None = None,
    col: str | None = None,
    row: str | None = None,
    col_wrap: int | None = None,
    cyclic: bool = False,
) -> tuple[xr.DataArray, str, str, str | None, str | None]:
    """Normalize and validate the scalar plotting input.

    Parameters
    ----------
    data : xarray.DataArray
        Scalar field to normalize.
    x, y : str, optional
        Horizontal coordinate names. They are inferred when omitted.
    col, row : str, optional
        Facet dimensions.
    col_wrap : int, optional
        Maximum number of columns for one-dimensional faceting.
    cyclic : bool, default False
        Append a cyclic point along the horizontal coordinate.

    Returns
    -------
    data : xarray.DataArray
        Squeezed field normalized to the ``[-180, 180)`` longitude convention.
    x, y : str
        Resolved horizontal coordinate names.
    col, row : str, optional
        Validated facet dimensions.

    Raises
    ------
    ValueError
        If the field cannot be reduced to two spatial dimensions plus at most
        two facet dimensions, or if required coordinates are absent.
    """
    if x is None or y is None:
        inferred_x, inferred_y = get_spatial_dims(data)
        x = x or inferred_x
        y = y or inferred_y
    if x not in data.coords:
        raise ValueError(f"x coordinate {x!r} is not present in data.coords")
    if y not in data.coords:
        raise ValueError(f"y coordinate {y!r} is not present in data.coords")
    if cyclic:
        data = add_cyclic_point(data, lon=x)
    data = wrap_lon(data, lon=x).squeeze()
    allowed_dimensions = {x, y}
    if col is not None:
        allowed_dimensions.add(col)
    if row is not None:
        allowed_dimensions.add(row)
    unresolved = [dim for dim in data.dims if dim not in allowed_dimensions]
    if unresolved:
        raise ValueError(
            f"data contains unresolved non-spatial dimensions {unresolved!r}; select them or assign them to col or row"
        )
    expected_ndim = 2 + int(col is not None) + int(row is not None)
    if data.ndim != expected_ndim:
        raise ValueError(
            f"expected {expected_ndim} dimensions after normalization, got {data.ndim}: {data.dims!r}"
        )
    return data, x, y, col, row


def select_facet(data: xr.DataArray, selector: Mapping[str, Any]) -> xr.DataArray:
    """Select and squeeze one facet from an input field.

    Parameters
    ----------
    data : xarray.DataArray
        Field containing the facet coordinates.
    selector : mapping of str to object
        Coordinate-value selector for one panel.

    Returns
    -------
    xarray.DataArray
        Selected two-dimensional field.
    """
    return data.sel(dict(selector)).squeeze() if selector else data.squeeze()


def is_geoaxes(ax: Axes | cgeo.GeoAxes, kwargs: Mapping[str, Any]) -> dict:
    """Inject a ``PlateCarree`` data transform when ``ax`` is a GeoAxes."""
    if isinstance(ax, cgeo.GeoAxes):
        kwargs["transform"] = ccrs.PlateCarree()

    return kwargs


def is_defined(**kwargs: Any) -> dict[str, Any]:
    return {name: value for name, value in kwargs.items() if value is not None}


def get_function_inputs(function: Any, kwargs: Mapping[str, Any]) -> dict[str, Any]:
    accepted = get_fsig(function)
    return {name: value for name, value in kwargs.items() if name in accepted}
