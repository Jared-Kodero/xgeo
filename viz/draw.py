"""Axis-level drawing: scalar fields, hillshading, map ticks and features."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from itertools import product
from typing import TYPE_CHECKING, Any, Literal

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import cartopy.mpl.geoaxes as cgeo
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from cartopy.mpl.ticker import LatitudeFormatter, LongitudeFormatter
from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import PathCollection, QuadMesh
from matplotlib.colors import Colormap, LightSource, Normalize
from matplotlib.contour import QuadContourSet
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from matplotlib.ticker import AutoMinorLocator, MaxNLocator

from ..core.climtools import get_fsig
from .options import ContourLabels, Hillshade, Layer
from .utils import is_defined, is_geoaxes, select_facet

if TYPE_CHECKING:
    from matplotlib.text import Text

    from .geoplot import GeoPlot


#: Mean Earth radius in metres (IUGG), used to convert degree grids to metres.
EARTH_RADIUS_M = 6371008.8


def hillshade_spacing(
    da: xr.DataArray,
    *,
    x: str,
    y: str,
    spacing: Literal["auto", "pixel"] | tuple[float, float] = "auto",
) -> tuple[float, float]:
    """Resolve the horizontal cell spacing ``(dx, dy)`` for a hillshade.

    Parameters
    ----------
    da : xarray.DataArray
        Field whose one-dimensional ``x`` and ``y`` coordinates define the grid.
    x, y : str
        Horizontal coordinate names.
    spacing : {"auto", "pixel"} or tuple of float, default "auto"
        ``"pixel"`` returns ``(1, 1)``. A tuple is returned unchanged.
        ``"auto"`` converts degree coordinates to metres using the mean cell
        step and the mean latitude, treats coordinates in metres or kilometres
        as metres, and otherwise returns ``(1, 1)``.

    Returns
    -------
    tuple of float
        Positive ``(dx, dy)``. The vertical unit of the field is assumed to
        match the returned unit.
    """
    if not isinstance(spacing, str):
        return float(spacing[0]), float(spacing[1])
    if spacing == "pixel":
        return 1.0, 1.0

    def unit(name: str) -> str | None:
        attrs = da[name].attrs
        label = str(attrs.get("units", "")).strip().lower()
        if label.startswith("degree") or label in {"deg", "degrees"}:
            return "degrees"
        if label in {"m", "meter", "meters", "metre", "metres"}:
            return "m"
        if label in {"km", "kilometer", "kilometers", "kilometre", "kilometres"}:
            return "km"
        if label == "" and (
            str(attrs.get("standard_name", "")).lower() in {"latitude", "longitude"}
            or name.lower() in {"lat", "latitude", "lon", "longitude"}
        ):
            return "degrees"
        return None

    if da[x].ndim != 1 or da[y].ndim != 1 or da[x].size < 2 or da[y].size < 2:
        return 1.0, 1.0
    step_x = float(np.nanmean(np.abs(np.diff(da[x].values.astype(float)))))
    step_y = float(np.nanmean(np.abs(np.diff(da[y].values.astype(float)))))
    if not (np.isfinite(step_x) and np.isfinite(step_y)) or step_x <= 0 or step_y <= 0:
        return 1.0, 1.0
    unit_x, unit_y = unit(x), unit(y)
    if unit_x == "degrees" and unit_y == "degrees":
        mean_lat = float(np.nanmean(da[y].values.astype(float)))
        cos_lat = max(np.cos(np.deg2rad(mean_lat)), 1e-6)
        return (
            EARTH_RADIUS_M * cos_lat * np.deg2rad(step_x),
            EARTH_RADIUS_M * np.deg2rad(step_y),
        )
    factors = {"m": 1.0, "km": 1000.0}
    if unit_x in factors and unit_y in factors:
        return step_x * factors[unit_x], step_y * factors[unit_y]
    return 1.0, 1.0


def compute_hillshade(
    da: xr.DataArray,
    z_factor: float = 1.0,
    azimuth: float = 315.0,
    altitude: float = 45.0,
    dx: float = 1.0,
    dy: float = 1.0,
    fraction: float = 1.0,
) -> xr.DataArray:
    """Compute grayscale relief with Matplotlib, preserving xarray metadata.

    Parameters
    ----------
    da : xarray.DataArray
        Two-dimensional elevation field in (y, x) dimension order. Each axis
        must contain at least two cells. Coordinate order determines gradient
        direction; without coordinates, the first row is assumed to be north.
    z_factor : float, default 1.0
        Vertical exaggeration applied to the elevation.
    azimuth : float, default 315.0
        Light direction in degrees clockwise from north.
    altitude : float, default 45.0
        Light height in degrees above the horizon.
    dx, dy : float, default 1.0
        Positive horizontal cell spacing in the unit of the elevation. The
        default of one makes the result depend on grid resolution; see
        :func:`hillshade_spacing` for physical spacing.
    fraction : float, default 1.0
        Contrast of the illumination, passed to
        :meth:`matplotlib.colors.LightSource.hillshade`. Values above one darken
        and increase the contrast of the shaded slopes.

    Returns
    -------
    xarray.DataArray
        Illumination between zero and one, retaining dimensions, coordinates,
        name, attributes, and missing cells from the input.
    """
    if da.ndim != 2 or min(da.shape) < 2:
        raise ValueError(
            "hillshade requires a 2D field with at least two cells per axis"
        )
    if not (np.isfinite(dx) and np.isfinite(dy)) or dx <= 0 or dy <= 0:
        raise ValueError("dx and dy must be positive and finite")
    if not np.isfinite(fraction) or fraction <= 0:
        raise ValueError("fraction must be positive and finite")
    y, x = da.dims
    # LightSource assumes the first row is north; account for coordinate order.
    sign_x = -1 if x in da.coords and da[x][-1] < da[x][0] else 1
    sign_y = -1 if y in da.coords and da[y][-1] > da[y][0] else 1
    shaded = LightSource(azdeg=azimuth, altdeg=altitude).hillshade(
        np.ma.masked_invalid(da.values),
        vert_exag=z_factor,
        dx=sign_x * dx,
        dy=sign_y * dy,
        fraction=fraction,
    )
    return da.copy(data=shaded).where(np.isfinite(da))


def style_contours(artist: QuadContourSet, rasterized: bool) -> None:
    if hasattr(artist, "set_edgecolor"):
        artist.set_edgecolor("face")
    if hasattr(artist, "set_rasterized"):
        artist.set_rasterized(rasterized)
        return
    for collection in artist.collections:
        collection.set_rasterized(rasterized)


def add_contour_labels(
    fig: Figure,
    ax: Axes | cgeo.GeoAxes,
    artist: QuadContourSet,
    *,
    fmt: str | Mapping[float, str] = "%1.0f",
    fontsize: float = 8.0,
    inline: bool = True,
    colors: str | Sequence[str] | None = None,
    levels: Sequence[float] | None = None,
    inline_spacing: float = 5.0,
    rightside_up: bool = True,
    use_clabeltext: bool = False,
    manual: bool | Sequence[tuple[float, float]] = False,
    zorder: float | None = None,
) -> list[Text]:
    """Label a line-contour primitive.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing ``ax``. The argument makes the primitive interface
        consistent with the other plotting functions.
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        Axis containing the contour set.
    artist : matplotlib.contour.QuadContourSet
        Line-contour primitive.
    fmt : str or mapping, default "%1.0f"
        Contour-label format.
    fontsize : float, default 8
        Label font size in points.
    inline : bool, default True
        Draw labels inline with contour lines.
    colors : str or sequence of str, optional
        Label colors.
    levels : sequence of float, optional
        Contour levels to label. All levels are labelled when omitted.
    inline_spacing : float, default 5
        Gap in points on each side of an inline label.
    rightside_up : bool, default True
        Rotate labels so that the text is never upside down.
    use_clabeltext : bool, default False
        Use ``ClabelText`` so that labels follow the line when the aspect ratio
        changes.
    manual : bool or sequence of (float, float), default False
        ``True`` places labels by mouse click; a sequence gives data coordinates.
    zorder : float, optional
        Drawing order of the labels.

    Returns
    -------
    list of matplotlib.text.Text
        Created text primitives.
    """

    extra: dict[str, Any] = {} if zorder is None else {"zorder": zorder}
    labels = ax.clabel(
        artist,
        levels=levels,
        fmt=fmt,
        fontsize=fontsize,
        inline=inline,
        colors=colors,
        inline_spacing=inline_spacing,
        rightside_up=rightside_up,
        use_clabeltext=use_clabeltext,
        manual=manual,
        **extra,
    )
    return list(labels)


#: Scalar-color arguments that each method applies. ``rasterized`` is handled
#: by :func:`style_contours` for the contour methods and is not sent to xarray.
_SCALAR_KEYS = {
    "default": ("x", "y", "cmap", "norm", "vmin", "vmax", "robust", "rasterized"),
    "pcolormesh": ("x", "y", "cmap", "norm", "vmin", "vmax", "robust", "rasterized"),
    "imshow": ("x", "y", "cmap", "norm", "vmin", "vmax", "robust", "rasterized"),
    "contourf": (
        "x",
        "y",
        "cmap",
        "norm",
        "vmin",
        "vmax",
        "levels",
        "extend",
        "robust",
    ),
    "contour": ("x", "y", "cmap", "norm", "vmin", "vmax", "levels", "extend"),
    "scatter": ("x", "y", "cmap", "norm", "vmin", "vmax"),
}


def plot_field(
    method: Literal[
        "default", "pcolormesh", "contourf", "contour", "imshow", "scatter"
    ],
    data: xr.DataArray | tuple[np.ndarray, np.ndarray],
    fig: Figure,
    ax: Axes | cgeo.GeoAxes,
    *,
    x: str | None = None,
    y: str | None = None,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    levels: int | Sequence[float] | np.ndarray | None = None,
    extend: Literal["neither", "both", "min", "max"] | None = None,
    robust: bool = False,
    rasterized: bool = False,
    zorder: float = 1.0,
    add_labels: bool = False,
    hillshade: Hillshade | None = None,
    **kwargs: Any,
) -> Artist | ScalarMappable:
    """Draw one scalar layer and return its Matplotlib primitive.

    This is the single drawing function behind ``GeoPlot``, ``FacetedPlot`` and
    ``Adder``. It calls the xarray plotting method that matches ``method``
    (``data.plot`` for ``"default"``), always with ``add_colorbar=False`` and,
    on a Cartopy axis, with a ``PlateCarree`` data transform.

    The scalar-color arguments are sent only to the methods that use them:
    ``levels`` and ``extend`` to the contour methods, ``robust`` to every method
    except ``"contour"`` and ``"scatter"``, and ``rasterized`` to every method
    except ``"scatter"``. Unused arguments are ignored. Every other keyword
    (``colors``, ``alpha``, ``linewidths``, ``linestyles``, ``interpolation``,
    ``origin``, ``hue``, ``markersize``, ``s``, ``c``, ``marker``,
    ``edgecolors``, ``plotnonfinite`` and so on) is forwarded unchanged.

    Parameters
    ----------
    method : {"default", "pcolormesh", "contourf", "contour", "imshow", "scatter"}
        Plotting method.
    data : xarray.DataArray or tuple of numpy.ndarray
        Two-dimensional field. ``"scatter"`` also accepts a two-element
        ``(x, y)`` tuple of point coordinates, drawn with :meth:`Axes.scatter`
        and without xarray normalization.
    fig : matplotlib.figure.Figure
        Figure containing ``ax``.
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        Destination axis.
    x, y : str, optional
        Horizontal coordinate names. Not used for tuple input.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap.
    norm : matplotlib.colors.Normalize, optional
        Color normalization.
    vmin, vmax : float, optional
        Scalar color limits.
    levels : int or sequence of float, optional
        Contour levels.
    extend : {"neither", "both", "min", "max"}, optional
        Out-of-range contour coloring.
    robust : bool, default False
        Use percentile-based color limits.
    rasterized : bool, default False
        Rasterize the primitive.
    zorder : float, default 1
        Drawing order.
    add_labels : bool, default False
        Let xarray add axis labels and a title. Not used for tuple input.
    hillshade : Hillshade, optional
        Grayscale relief drawn beneath the field at
        ``zorder - hillshade.zorder_offset`` (``0.1`` by default), with the
        plotting method ``hillshade.method``. The field uses
        ``hillshade.field_alpha`` unless ``alpha`` is supplied. Requires ``x``
        and ``y`` and gridded input.
    **kwargs
        Additional keyword arguments forwarded to the xarray plotting method or
        to :meth:`Axes.scatter` for tuple input. For ``"scatter"``, ``size`` is
        an alias for ``s``, and ``s`` takes precedence when both are given.

    Returns
    -------
    matplotlib primitive
        ``QuadMesh`` for ``"pcolormesh"`` and ``"default"``, ``QuadContourSet``
        for the contour methods, ``AxesImage`` for ``"imshow"`` and
        ``PathCollection`` for ``"scatter"``.

    Raises
    ------
    ValueError
        If ``method`` is not a supported scalar plotting method, or if
        ``hillshade`` is given without gridded data and ``x`` and ``y``.
    TypeError
        If tuple data is used with a method other than ``"scatter"``.
    """
    if method not in _SCALAR_KEYS:
        raise ValueError(f"unsupported plot method {method!r}")
    points = isinstance(data, tuple)
    if points and method != "scatter":
        raise TypeError("tuple data is only supported by the 'scatter' method")

    if hillshade is not None:
        if points or x is None or y is None:
            raise ValueError("hillshade requires gridded data with x and y names")
        dx, dy = hillshade_spacing(data, x=x, y=y, spacing=hillshade.spacing)
        shaded = compute_hillshade(
            data.transpose(y, x),
            z_factor=hillshade.vert_exag,
            azimuth=hillshade.azimuth,
            altitude=hillshade.altitude,
            dx=dx,
            dy=dy,
            fraction=hillshade.fraction,
        )
        plot_field(
            hillshade.method,
            shaded,
            fig,
            ax,
            x=x,
            y=y,
            cmap=hillshade.cmap,
            vmin=hillshade.vmin,
            vmax=hillshade.vmax,
            levels=hillshade.levels,
            alpha=hillshade.alpha,
            rasterized=(
                rasterized if hillshade.rasterized is None else hillshade.rasterized
            ),
            zorder=zorder - hillshade.zorder_offset,
            **{k: kwargs[k] for k in ("transform", "infer_intervals") if k in kwargs},
        )
        if hillshade.field_alpha is not None:
            kwargs.setdefault("alpha", hillshade.field_alpha)

    scalar = {
        "x": x,
        "y": y,
        "cmap": cmap,
        "norm": norm,
        "vmin": vmin,
        "vmax": vmax,
        "levels": levels,
        "extend": extend,
        "robust": robust,
        "rasterized": rasterized,
    }
    keys = _SCALAR_KEYS[method]
    if points:
        keys = tuple(key for key in keys if key not in ("x", "y"))
    options = is_defined(**{key: scalar[key] for key in keys}, zorder=zorder)
    if not points:
        options.update(add_labels=add_labels, add_colorbar=False)
    options.update(kwargs)
    if method == "scatter":
        size = options.pop("size", None)
        if size is not None:
            options.setdefault("s", size)
    options = is_geoaxes(ax, options)

    if points:
        return ax.scatter(*data, **options)
    plotter = data.plot if method == "default" else getattr(data.plot, method)
    artist = plotter(ax=ax, **options)
    if method in ("contour", "contourf"):
        style_contours(artist, rasterized)
    return artist


@dataclass(frozen=True, slots=True, eq=False)
class Field(Layer):
    """Scalar field overlay drawn with an xarray plotting method.

    Parameters
    ----------
    data : xarray.DataArray or tuple of numpy.ndarray
        Overlay field. The ``"scatter"`` method also accepts a two-element
        ``(x, y)`` tuple of point coordinates, drawn directly on each axis
        without xarray normalization or facet selection.
    method : {"default", "pcolormesh", "contourf", "contour", "imshow", "scatter"}
        Xarray plotting method.
    x, y : str, optional
        Horizontal coordinate names. The plot's names are used when omitted.
    cmap, norm, vmin, vmax : optional
        Scalar-color mapping parameters.
    levels : int or sequence of float, optional
        Contour levels.
    colors : str or sequence of str, optional
        Explicit contour colors.
    extend : {"neither", "both", "min", "max"}, optional
        Out-of-range coloring.
    robust : bool, default False
        Use percentile-based limits where supported.
    alpha : float, optional
        Layer opacity.
    rasterized : bool, default False
        Rasterize dense output where supported.
    zorder : float, optional
        Drawing order. Default 3 for ``"contour"`` and ``"scatter"``, else 2.
    add_labels : bool, default False
        Let xarray add labels.
    linewidths, linestyles : optional
        Line contour widths and styles.
    interpolation, origin : optional
        Image interpolation method and origin for ``"imshow"``.
    hue, markersize : str or xarray.DataArray, optional
        Variables controlling scatter point color and size, for DataArray input.
    s, c, marker, edgecolors, colorizer, plotnonfinite : optional
        Scatter marker area, colors, style, edge colors, colorizer and
        non-finite handling.
    size : float, optional
        Constant marker area, an alias of ``s``. ``s`` takes precedence.
    clabel : bool or ContourLabels, default False
        Label each contour set; see :class:`ContourLabels`.
    kwargs : mapping, optional
        Further arguments forwarded to the xarray plotting method, or to
        :meth:`Axes.scatter` for tuple input.
    """

    data: xr.DataArray | tuple[np.ndarray, np.ndarray]
    _: KW_ONLY
    method: Literal[
        "default", "pcolormesh", "contourf", "contour", "imshow", "scatter"
    ] = "default"
    x: str | None = None
    y: str | None = None
    cmap: str | Colormap | None = None
    norm: Normalize | None = None
    vmin: float | None = None
    vmax: float | None = None
    levels: int | Sequence[float] | np.ndarray | None = None
    colors: str | Sequence[str] | None = None
    extend: Literal["neither", "both", "min", "max"] | None = None
    robust: bool = False
    alpha: float | None = None
    rasterized: bool = False
    zorder: float | None = None
    add_labels: bool = False
    linewidths: float | Sequence[float] | None = None
    linestyles: str | Sequence[str] | None = None
    interpolation: str | None = None
    origin: Literal["upper", "lower"] | None = None
    hue: str | xr.DataArray | None = None
    markersize: str | xr.DataArray | None = None
    s: float | np.ndarray | None = None
    c: Any = None
    marker: str | None = None
    edgecolors: str | Sequence[str] | None = None
    colorizer: Any = None
    plotnonfinite: bool | None = None
    size: float | None = None
    clabel: bool | ContourLabels = False
    kwargs: Mapping[str, Any] = field(default_factory=dict)

    def draw(self, plot: GeoPlot) -> None:
        """Draw the field on every populated axis of ``plot`` and register it."""
        with plt.rc_context(plot.rc):
            params = self.arguments(exclude=("data", "method", "clabel", "kwargs"))
            params.setdefault(
                "zorder", 3.0 if self.method in ("contour", "scatter") else 2.0
            )
            params |= self.kwargs
            points = isinstance(self.data, tuple)
            if points:
                for name in ("hue", "markersize", "add_labels"):
                    params.pop(name, None)
                data = self.data
            else:
                data = plot.normalize(self.data)
                params["x"] = self.x or plot.x
                params["y"] = self.y or plot.y
            label_options = ContourLabels.coerce(self.clabel)
            artists: list[ScalarPrimitive] = []
            labels: list[list[Text]] = []
            for axis, selector in plot.iter_axes():
                artist = plot_field(
                    self.method,
                    data if points else select_facet(data, selector),
                    plot.figure,
                    axis,
                    **params,
                )
                artists.append(artist)
                if label_options is not None:
                    labels.append(
                        add_contour_labels(
                            plot.figure, axis, artist, **label_options.arguments()
                        )
                    )
            plot.register_layer(
                self.method,
                artists,
                labels=labels if self.method == "contour" else None,
            )


def get_map_aspect(
    *,
    data: xr.DataArray | None = None,
    extent: tuple[float, float, float, float] | None = None,
    x: str | None = None,
    y: str | None = None,
    facet_dims: Sequence[str] = (),
) -> float:
    """Infer the horizontal-to-vertical aspect ratio of a map domain.

    Parameters
    ----------
    data : xarray.DataArray, optional
        Field used to infer coordinate spans or grid shape.
    extent : tuple of float, optional
        Geographic extent ``(lon_min, lon_max, lat_min, lat_max)``.
    x, y : str, optional
        Horizontal coordinate names.
    facet_dims : sequence of str, default ()
        Dimensions excluded when grid shape is used.

    Returns
    -------
    float
        Positive map aspect ratio.
    """
    if extent is not None:
        lon_min, lon_max, lat_min, lat_max = extent
        lon_span = abs(lon_max - lon_min)
        lat_span = abs(lat_max - lat_min)
        return max(lon_span / max(lat_span, np.finfo(float).eps), 0.1)
    if data is None:
        raise ValueError("data or extent must be provided")
    if x is not None and y is not None and x in data.coords and y in data.coords:
        lon_span = float(data[x].max() - data[x].min())
        lat_span = float(data[y].max() - data[y].min())
        return max(abs(lon_span) / max(abs(lat_span), np.finfo(float).eps), 0.1)
    spatial_dims = [dim for dim in data.dims if dim not in facet_dims]
    if len(spatial_dims) < 2:
        raise ValueError("at least two spatial dimensions are required")
    return max(data.sizes[spatial_dims[-1]] / data.sizes[spatial_dims[-2]], 0.1)


def get_facet_figsize(
    *,
    data: xr.DataArray,
    x: str,
    y: str,
    nrows: int,
    ncols: int,
    panel_width: float = 5.0,
    colorbar_padding: float = 0.8,
) -> tuple[float, float]:
    """Compute a figure size for a faceted map layout.

    Parameters
    ----------
    data : xarray.DataArray
        Plotting field.
    x, y : str
        Horizontal coordinate names.
    nrows, ncols : int
        Facet-grid shape.
    panel_width : float, default 5
        Width of one panel in inches.
    colorbar_padding : float, default 0.8
        Additional vertical space in inches.

    Returns
    -------
    tuple of float
        Figure width and height in inches.
    """
    extent = (
        float(data[x].min()),
        float(data[x].max()),
        float(data[y].min()),
        float(data[y].max()),
    )
    aspect = get_map_aspect(data=data, extent=extent, x=x, y=y)
    panel_height = panel_width / aspect
    return ncols * panel_width, nrows * panel_height + colorbar_padding


def get_projection(
    projection: Literal[
        "PlateCarree",
        "Mercator",
        "Robinson",
        "Mollweide",
        "Orthographic",
        "LambertConformal",
        "AlbersEqualArea",
        "Stereographic",
        "NorthPolarStereo",
        "SouthPolarStereo",
    ]
    | None,
    longitude: xr.DataArray,
    latitude: xr.DataArray,
) -> tuple[ccrs.Projection, str]:
    """Construct a Cartopy projection for a map domain.

    Parameters
    ----------
    projection : str, optional
        Explicit Cartopy projection name. A domain-dependent projection is
        selected when omitted.
    longitude, latitude : xarray.DataArray
        Horizontal coordinates used to infer the domain center and span.

    Returns
    -------
    projection_object : cartopy.crs.Projection
        Constructed projection instance.
    projection_name : str
        Resolved projection class name.
    """
    if isinstance(projection, ccrs.Projection):
        return projection, type(projection).__name__

    lon_w = float(longitude.min())
    lon_e = float(longitude.max())
    lat_s = float(latitude.min())
    lat_n = float(latitude.max())
    lon_c = 0.5 * (lon_w + lon_e)
    lat_c = 0.5 * (lat_s + lat_n)
    true_scale_latitude: float | None = None
    standard_parallels: tuple[float, ...] | None = None
    cutoff: float | None = None
    if projection is None:
        d_lon = lon_e - lon_w
        d_lat = lat_n - lat_s
        if d_lon >= 300.0 and d_lat >= 120.0:
            projection = "Robinson"
        elif d_lon >= 300.0:
            projection = "PlateCarree"
        elif abs(lat_c) >= 70.0 or lat_n >= 85.0 or lat_s <= -85.0:
            if lat_c >= 0.0:
                projection = "NorthPolarStereo"
                true_scale_latitude = float(np.clip(lat_c, 60.0, 89.0))
            else:
                projection = "SouthPolarStereo"
                true_scale_latitude = float(np.clip(lat_c, -89.0, -60.0))
        elif abs(lat_c) <= 25.0 or lat_s * lat_n < 0.0:
            projection = "PlateCarree"
        else:
            projection = "LambertConformal"
            if d_lat < 1.0:
                standard_parallels = (lat_c,)
            else:
                standard_parallels = (
                    lat_s + d_lat / 6.0,
                    lat_n - d_lat / 6.0,
                )
            cutoff = -30.0 if lat_c >= 0.0 else 30.0
    projection_class = getattr(ccrs, projection, None)
    known = isinstance(projection_class, type) and issubclass(
        projection_class, ccrs.Projection
    )
    if not known:
        raise ValueError(
            f"Unknown projection {projection!r}. Pass a Cartopy projection name or a cartopy.crs.Projection instance."
        )
    accepted = get_fsig(projection_class)
    options: dict[str, Any] = {}
    if "central_longitude" in accepted:
        options["central_longitude"] = lon_c
    if "central_latitude" in accepted:
        options["central_latitude"] = lat_c
    if "cutoff" in accepted and cutoff is not None:
        options["cutoff"] = cutoff
    if "standard_parallels" in accepted and standard_parallels is not None:
        options["standard_parallels"] = standard_parallels
    if "true_scale_latitude" in accepted and true_scale_latitude is not None:
        options["true_scale_latitude"] = true_scale_latitude
    return projection_class(**options), projection


type AxesType = Axes | cgeo.GeoAxes


type ScalarPrimitive = (
    Artist | ScalarMappable | QuadMesh | QuadContourSet | AxesImage | PathCollection
)


def create_figure(
    *,
    projection: ccrs.Projection,
    figsize: tuple[float, float] | None = None,
    nrows: int = 1,
    ncols: int = 1,
    squeeze: bool = False,
    sharex: bool = True,
    sharey: bool = True,
    w_pad: float = 6 / 72,
    h_pad: float = 8 / 72,
    layout: str | None = None,
) -> tuple[Figure, np.ndarray]:
    """Create a Cartopy figure with consistent facet padding.

    Parameters
    ----------
    projection : cartopy.crs.Projection
        Projection assigned to every axis.
    figsize : tuple of float, optional
        Figure size in inches. The Matplotlib default is used when omitted.
    nrows, ncols : int, default 1
        Grid shape.
    squeeze : bool, default False
        Passed to :func:`matplotlib.pyplot.subplots`. The axes are returned as
        an object array in either case.
    sharex, sharey : bool, default True
        Share horizontal and vertical axis limits across panels.
    w_pad, h_pad : float
        Padding around the panels in inches, applied when a layout engine is
        active.
    layout : str, optional
        Matplotlib layout engine, for example ``"compressed"``.

    Returns
    -------
    figure : matplotlib.figure.Figure
        Created figure.
    axes : numpy.ndarray
        Object array of axes, with shape ``(nrows, ncols)`` unless ``squeeze``
        removes singleton dimensions.
    """

    figure, axes = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=figsize,
        squeeze=squeeze,
        sharex=sharex,
        sharey=sharey,
        subplot_kw={"projection": projection},
        layout=layout,
    )

    layout_engine = figure.get_layout_engine()
    if layout_engine is not None:
        layout_engine.set(
            w_pad=w_pad,
            h_pad=h_pad,
            wspace=0.0,
            hspace=0.0,
        )

    return figure, np.asarray(axes, dtype=object)


def selector_title(selector: Mapping[str, Any]) -> str:
    """Format a compact panel title from a facet selector."""
    values: list[str] = []
    for name, value in selector.items():
        if np.issubdtype(np.asarray(value).dtype, np.datetime64):
            value = pd.to_datetime(value).strftime("%Y-%m-%d %H:%M")
        values.append(f"{name} = {value}")
    return ", ".join(values)


def facet_layout(
    data: xr.DataArray,
    *,
    x: str,
    y: str,
    col: str | None,
    row: str | None,
    col_wrap: int | None,
    projection: ccrs.Projection,
    figsize: tuple[float, float] | None,
    sharex: bool,
    sharey: bool,
) -> tuple[Figure, np.ndarray, list[tuple[AxesType, dict[str, Any]]]]:
    """Create the figure of a faceted plot and pair every populated axis with a selector.

    Parameters
    ----------
    data : xarray.DataArray
        Normalized scalar field containing one or two facet dimensions.
    x, y : str
        Horizontal coordinate names.
    col, row : str, optional
        Column and row facet dimensions.
    col_wrap : int, optional
        Maximum number of columns when only ``col`` is supplied.
    projection : cartopy.crs.Projection
        Projection assigned to every panel.
    figsize : tuple of float, optional
        Figure size in inches. A domain-aware size is inferred when omitted.
    sharex, sharey : bool
        Share axis limits across facet panels. On PlateCarree and Mercator
        maps this also limits tick labels to the outer panels.

    Returns
    -------
    figure : matplotlib.figure.Figure
        Facet figure.
    axes : numpy.ndarray
        Two-dimensional axis array. Unpopulated axes are hidden.
    panels : list of tuple
        Populated axes paired with xarray selectors.
    """
    if row is not None and col is not None:
        selectors = [
            dict(zip((row, col), pair))
            for pair in product(data[row].values, data[col].values)
        ]
        nrows, ncols = data[row].size, data[col].size
    elif row is not None:
        selectors = [{row: value} for value in data[row].values]
        nrows, ncols = len(selectors), 1
    else:
        selectors = [{col: value} for value in data[col].values]
        ncols = col_wrap or int(np.ceil(np.sqrt(len(selectors))))
        nrows = int(np.ceil(len(selectors) / ncols))
    figure, axes = create_figure(
        projection=projection,
        figsize=figsize
        or get_facet_figsize(data=data, x=x, y=y, nrows=nrows, ncols=ncols),
        nrows=nrows,
        ncols=ncols,
        sharex=sharex,
        sharey=sharey,
        layout="compressed",
        squeeze=False,
    )
    for axis in axes.flat[len(selectors) :]:
        axis.set_visible(False)
    return figure, axes, list(zip(axes.flat, selectors))


def clip_grid(
    grid: xr.Dataset, x: str, y: str, extent: tuple[float, float, float, float]
) -> xr.Dataset:
    """Restrict a longitude-latitude grid to ``(lon_min, lon_max, lat_min, lat_max)``.

    One-dimensional coordinates are sliced; two-dimensional coordinates are masked
    with NaN outside the extent.
    """

    lon_min, lon_max, lat_min, lat_max = extent
    lon, lat = grid[x], grid[y]
    if lon.ndim == 1 and lat.ndim == 1:
        return grid.sel({x: slice(lon_min, lon_max), y: slice(lat_min, lat_max)})

    inside = (lon >= lon_min) & (lon <= lon_max) & (lat >= lat_min) & (lat <= lat_max)
    return grid.reset_coords().where(inside)


def add_xy_ticks(
    fig: Figure,
    ax: cgeo.GeoAxes,
    grid: xr.Dataset,
    xticks_bins: int = 5,
    yticks_bins: int = 5,
    *,
    x: str = "lon",
    y: str = "lat",
    direction: Literal["out", "in", "inout"] = "out",
    minor_ticks: bool = False,
    xminor: int | None = None,
    yminor: int | None = None,
    major_tick_length: float | None = None,
    major_tick_width: float | None = None,
    minor_tick_length: float | None = None,
    minor_tick_width: float | None = None,
    top_ticks: bool | None = None,
    right_ticks: bool | None = None,
    degree_symbol: str = "",
    direction_label: bool = False,
    top_labels: bool = False,
    right_labels: bool = False,
    bottom_labels: bool = True,
    left_labels: bool = True,
    gridlines: bool = False,
    gridline_color: str | None = None,
    gridline_linestyle: str | None = None,
    gridline_linewidth: float | None = None,
    gridline_alpha: float | None = None,
) -> None:
    """Add longitude and latitude ticks to a Cartopy axis.

    By default the labels are signed numbers without a degree symbol or
    hemisphere letter, and the tick marks point outward.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing ``ax``.
    ax : cartopy.mpl.geoaxes.GeoAxes
        Axis to modify.
    grid : xarray.Dataset
        Dataset holding the longitude and latitude coordinates ``x`` and ``y``.
    xticks_bins, yticks_bins : int, default 5
        Maximum number of longitude and latitude tick intervals.
    x, y : str, default "lon", "lat"
        Names of the longitude and latitude coordinates in ``grid``.
    direction : {"out", "in", "inout"}, default "out"
        Tick-mark direction.
    minor_ticks : bool, default False
        Show minor ticks.
    xminor, yminor : int, optional
        Minor intervals per major interval. Requires ``minor_ticks``.
    major_tick_length, minor_tick_length : float, optional
        Major and minor tick lengths in points.
    major_tick_width, minor_tick_width : float, optional
        Major and minor tick widths in points.
    top_ticks, right_ticks : bool, optional
        Enable tick marks on the corresponding map edges.
    degree_symbol : str, default ""
        Text appended to every tick label.
    direction_label : bool, default False
        Append the hemisphere letter (N, S, E, W) to the labels.
    top_labels, right_labels : bool, default False
        Label the top and right edges as well as the bottom and left edges.
    bottom_labels, left_labels : bool, default True
        Label the bottom and left edges.
    gridlines : bool, default False
        Draw grid lines through the ticks.
    gridline_color : str, optional
        Grid-line color. Matplotlib's grid color when omitted.
    gridline_linestyle : str, optional
        Grid-line style. Matplotlib's grid style when omitted.
    gridline_linewidth : float, optional
        Grid-line width in points. Matplotlib's grid width when omitted.
    gridline_alpha : float, optional
        Grid-line opacity, in [0, 1]. Opaque when omitted.
    """

    line_style = is_defined(
        color=gridline_color,
        linestyle=gridline_linestyle,
        linewidth=gridline_linewidth,
        alpha=gridline_alpha,
    )
    lon = grid[x]
    lat = grid[y]

    xticks = MaxNLocator(nbins=xticks_bins).tick_values(
        float(lon.min()), float(lon.max())
    )
    yticks = MaxNLocator(nbins=yticks_bins).tick_values(
        float(lat.min()), float(lat.max())
    )

    ax.tick_params(
        axis="both",
        direction=direction,
        which="major",
        **is_defined(
            length=major_tick_length,
            width=major_tick_width,
            top=top_ticks,
            right=right_ticks,
        ),
    )
    ax.tick_params(
        axis="both",
        direction=direction,
        which="minor",
        **is_defined(
            length=minor_tick_length,
            width=minor_tick_width,
            top=top_ticks,
            right=right_ticks,
        ),
    )
    if minor_ticks:
        ax.minorticks_on()
        if xminor is not None:
            ax.xaxis.set_minor_locator(AutoMinorLocator(xminor))
        if yminor is not None:
            ax.yaxis.set_minor_locator(AutoMinorLocator(yminor))
    else:
        ax.minorticks_off()

    fmt_opts = {"direction_label": direction_label, "degree_symbol": degree_symbol}

    if isinstance(ax.projection, (ccrs.PlateCarree, ccrs.Mercator)):
        ax.set_xticks(xticks, crs=ccrs.PlateCarree())
        ax.set_yticks(yticks, crs=ccrs.PlateCarree())
        ax.xaxis.set_major_formatter(LongitudeFormatter(**fmt_opts))
        ax.yaxis.set_major_formatter(LatitudeFormatter(**fmt_opts))
        ax.tick_params(axis="x", labelbottom=bottom_labels)
        ax.tick_params(axis="y", labelleft=left_labels)
        if top_labels:
            ax.tick_params(axis="x", top=True, labeltop=True)
        if right_labels:
            ax.tick_params(axis="y", right=True, labelright=True)
        if gridlines:
            ax.gridlines(
                crs=ccrs.PlateCarree(),
                draw_labels=False,
                xlocs=xticks,
                ylocs=yticks,
                **line_style,
            )
        return

    gridliner = ax.gridlines(
        crs=ccrs.PlateCarree(),
        draw_labels=True,
        xlocs=xticks,
        ylocs=yticks,
        **line_style,
    )
    gridliner.top_labels = top_labels
    gridliner.right_labels = right_labels
    gridliner.bottom_labels = bottom_labels
    gridliner.left_labels = left_labels
    gridliner.x_inline = False
    gridliner.y_inline = False
    gridliner.xlines = gridlines
    gridliner.ylines = gridlines
    gridliner.rotate_labels = False
    gridliner.xformatter = LongitudeFormatter(**fmt_opts)
    gridliner.yformatter = LatitudeFormatter(**fmt_opts)


def add_map_features(
    fig: Figure,
    ax: Axes | cgeo.GeoAxes,
    *,
    global_extent: bool = False,
    set_extent: tuple[float, float, float, float] | None = None,
    coastlines: bool = True,
    states: bool = True,
    borders: bool = True,
    lakes: bool = False,
    rivers: bool = False,
    ocean: bool = True,
    land: bool = True,
    resolution: Literal["110m", "50m", "10m"] | None = None,
    coastline_color: str | None = None,
    coastline_linewidth: float | None = None,
    edgecolor: str | None = None,
    linewidth: float | None = None,
    states_alpha: float = 0.3,
    borders_alpha: float = 0.3,
    boundary_linestyle: str = "-",
    boundary_color: str | None = None,
    boundary_linewidth: float | None = None,
    boundary_zorder: float = 3,
    states_color: str | None = None,
    states_linestyle: str | None = None,
    states_linewidth: float | None = None,
    states_zorder: float | None = None,
    borders_color: str | None = None,
    borders_linestyle: str | None = None,
    borders_linewidth: float | None = None,
    borders_zorder: float | None = None,
    coastline_alpha: float | None = None,
    coastline_zorder: float | None = None,
    lakes_linewidth: float | None = None,
    rivers_linewidth: float | None = None,
    water_color: str | None = None,
    water_zorder: float = 2,
    land_color: str = "#54585f",
    ocean_color: str | None = None,
    background_zorder: float = 0,
) -> list[Artist]:
    """Add geographic context to an existing axis.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure containing ``ax``.
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        Axis to modify.
    global_extent : bool, default False
        Set the map to a global extent.
    set_extent : tuple of float, optional
        Explicit extent ``(lon_min, lon_max, lat_min, lat_max)`` in degrees.
    coastlines, states, borders : bool, default True
        Add common boundary features.
    lakes, rivers : bool, default False
        Add inland-water features.
    ocean, land : bool, default True
        Control land and ocean background fills. With ``ocean`` true and ``land``
        false the land is masked with ``land_color``; with ``land`` true and
        ``ocean`` false the ocean is masked with ``ocean_color``.
    resolution : {"110m", "50m", "10m"}, optional
        Natural Earth scale of every feature. Cartopy's default of ``"110m"``
        is used when omitted.
    coastline_color : str, optional
        Coastline color. Cartopy's default is used when omitted.
    coastline_linewidth : float, optional
        Coastline width in points.
    edgecolor : str, optional
        Map frame edge color. Unchanged when omitted.
    linewidth : float, optional
        Map frame spine width in points. Unchanged when omitted.
    states_alpha, borders_alpha : float, default 0.3
        Opacity of the state and country boundaries.
    boundary_linestyle : str, default "-"
        Line style of the state and country boundaries.
    boundary_color : str, optional
        Color of the state and country boundaries. Cartopy's default is used
        when omitted.
    boundary_linewidth : float, optional
        Width of the state and country boundaries in points.
    boundary_zorder : float, default 3
        Drawing order of the state and country boundaries.
    states_color, borders_color : str, optional
        Color of the state or the country boundaries alone. Overrides
        ``boundary_color`` for that feature.
    states_linestyle, borders_linestyle : str, optional
        Line style of the state or the country boundaries alone. Overrides
        ``boundary_linestyle`` for that feature.
    states_linewidth, borders_linewidth : float, optional
        Width in points of the state or the country boundaries alone. Overrides
        ``boundary_linewidth`` for that feature.
    states_zorder, borders_zorder : float, optional
        Drawing order of the state or the country boundaries alone. Overrides
        ``boundary_zorder`` for that feature.
    coastline_alpha : float, optional
        Coastline opacity, in [0, 1]. Opaque when omitted.
    coastline_zorder : float, optional
        Drawing order of the coastlines. Cartopy's default is used when
        omitted.
    lakes_linewidth, rivers_linewidth : float, optional
        Outline width of the lakes and width of the rivers in points.
        Cartopy's default is used when omitted.
    water_color : str, optional
        Color of lakes and rivers. Cartopy's default is used when omitted.
    water_zorder : float, default 2
        Drawing order of lakes and rivers.
    land_color : str, default "#54585f"
        Color of the land mask.
    ocean_color : str, optional
        Color of the ocean mask. Cartopy's default is used when omitted.
    background_zorder : float, default 0
        Drawing order of the land and ocean masks.

    Returns
    -------
    list of matplotlib.artist.Artist
        Feature artists added to the axis.

    Raises
    ------
    TypeError
        If ``ax`` is not a Cartopy geographic axis.
    """

    if not isinstance(ax, cgeo.GeoAxes):
        raise TypeError("map features require a cartopy.mpl.geoaxes.GeoAxes")
    for spine in ax.spines.values():
        if edgecolor is not None:
            spine.set_edgecolor(edgecolor)
        if linewidth is not None:
            spine.set_linewidth(linewidth)
    if global_extent:
        ax.set_global()
    if set_extent is not None:
        ax.set_extent(set_extent, crs=ccrs.PlateCarree())
    artists: list[Artist] = []

    def scaled(feature: cfeature.Feature) -> cfeature.Feature:
        return feature if resolution is None else feature.with_scale(resolution)

    def line_style(**options: Any) -> dict[str, Any]:
        return {name: value for name, value in options.items() if value is not None}

    def boundary(
        alpha: float,
        color: str | None,
        linestyle: str | None,
        linewidth: float | None,
        zorder: float | None,
    ) -> dict[str, Any]:
        """Shared boundary style, overridden by the values set for one feature."""
        return line_style(
            alpha=alpha,
            edgecolor=boundary_color if color is None else color,
            linestyle=boundary_linestyle if linestyle is None else linestyle,
            linewidth=boundary_linewidth if linewidth is None else linewidth,
            zorder=boundary_zorder if zorder is None else zorder,
        )

    feature_specs: tuple[tuple[bool, cfeature.Feature, dict[str, Any]], ...] = (
        (
            coastlines,
            cfeature.COASTLINE,
            line_style(
                edgecolor=coastline_color,
                linewidth=coastline_linewidth,
                alpha=coastline_alpha,
                zorder=coastline_zorder,
            ),
        ),
        (
            states,
            cfeature.STATES,
            boundary(
                states_alpha,
                states_color,
                states_linestyle,
                states_linewidth,
                states_zorder,
            ),
        ),
        (
            borders,
            cfeature.BORDERS,
            boundary(
                borders_alpha,
                borders_color,
                borders_linestyle,
                borders_linewidth,
                borders_zorder,
            ),
        ),
        (
            lakes,
            cfeature.LAKES,
            line_style(
                zorder=water_zorder,
                facecolor=water_color,
                edgecolor=water_color,
                linewidth=lakes_linewidth,
            ),
        ),
        (
            rivers,
            cfeature.RIVERS,
            line_style(
                zorder=water_zorder,
                edgecolor=water_color,
                linewidth=rivers_linewidth,
            ),
        ),
    )
    for enabled, feature, options in feature_specs:
        if enabled:
            artists.append(ax.add_feature(scaled(feature), **options))
    if ocean and not land:
        artists.append(
            ax.add_feature(
                scaled(cfeature.LAND), facecolor=land_color, zorder=background_zorder
            )
        )
    elif land and not ocean:
        artists.append(
            ax.add_feature(
                scaled(cfeature.OCEAN),
                zorder=background_zorder,
                **line_style(facecolor=ocean_color),
            )
        )
    return artists
