"""Vector, significance and grid-boundary layers."""

from __future__ import annotations

import warnings
from dataclasses import KW_ONLY, dataclass
from typing import TYPE_CHECKING, Any, Literal

import cartopy.crs as ccrs
import cartopy.mpl.geoaxes as cgeo
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import Colormap, Normalize
from matplotlib.figure import Figure
from matplotlib.quiver import QuiverKey
from matplotlib.transforms import Bbox

from ..core.xr_utils import get_spatial_dims, set_edges_to_nan
from .colorbar import format_scalar
from .options import Layer
from .utils import is_defined, is_geoaxes, normalize_subsample, select_facet

if TYPE_CHECKING:
    from matplotlib.collections import PathCollection
    from matplotlib.contour import QuadContourSet
    from matplotlib.lines import Line2D
    from matplotlib.quiver import Quiver

    from .geoplot import GeoPlot


@dataclass(frozen=True, slots=True, eq=False)
class VectorField(Layer):
    """Vector components drawn as a quiver layer.

    Parameters
    ----------
    u, v : xarray.DataArray
        Zonal and meridional components. For animations they must contain the
        animation dimension.
    x, y : str, optional
        Horizontal coordinate names. The plot's names are used when omitted.
    subsample : int or tuple of int, default (1, 1)
        Spatial stride used to thin the arrows, as ``(x, y)`` or one value for
        both directions.
    add_key : bool, default True
        Add one shared reference key.
    key_magnitude : float, optional
        Reference magnitude of the key. Chosen from the data when omitted.
    key_units : str, optional
        Units appended to the key label.
    powerlimits : tuple of int, optional
        Decimal exponents ``(lower, upper)`` outside which the key magnitude is
        written in scientific notation, formatted by the same
        ``ScalarFormatter`` as the colorbar. Defaults to
        ``ColorbarStyle.powerlimits`` (``(-3, 3)`` unless changed).
    scale : float, optional
        Data units per arrow length unit (see ``scale_units``). Larger values
        give shorter arrows.
    scale_units : {"width", "height", "dots", "inches", "x", "y", "xy"}, optional
        Unit of arrow length for ``scale``.
    units : {"width", "height", "dots", "inches", "x", "y", "xy"}, optional
        Unit of the arrow width and head dimensions.
    color : str, optional
        Arrow color.
    width : float, optional
        Arrow-shaft width in ``units``.
    headwidth, headlength, headaxislength : float, optional
        Arrow-head width, length and axis length in multiples of the shaft
        width.
    minshaft, minlength : float, optional
        Length below which an arrow is drawn with a shrunken head, and below
        which it is drawn as a dot, in multiples of the head length and shaft
        width.
    pivot : {"tail", "mid", "middle", "tip"}, optional
        Arrow anchor on its grid point.
    alpha : float, optional
        Arrow opacity, in [0, 1].
    zorder : float, default 4.0
        Drawing order.
    angles : {"uv", "xy"}, optional
        Arrow direction convention of :meth:`matplotlib.axes.Axes.quiver`.
        ``"xy"`` points arrows from each grid point toward the next in data
        coordinates, which keeps them tangent to the map on a projected axis.
        Default ``"xy"``.
    key_fontsize : float, optional
        Font size of the quiver-key label in points. Default 10.
    key_gap : float, optional
        Gap in points between the quiver key and the lowest axis decoration
        above it. Default 4.
    cmap : str or matplotlib.colors.Colormap, optional
        Color the arrows by vector magnitude with this colormap instead of a
        single ``color``; the two are mutually exclusive. The arrows are
        a scalar mappable, so ``plot.add.colorbar(plot.quiver)`` adds a
        colorbar (for a faceted plot pass one element of ``plot.quiver``).
    vmin, vmax : float, optional
        Magnitude limits of ``cmap``. Default to 0 and the largest magnitude of
        the plotted field, shared by every panel and animation frame.
    key_color : str, optional
        Color of the quiver-key arrow and label. Black when omitted.
    key_align : {"left", "center", "right"}, optional
        Horizontal alignment of the quiver key along the lower edge of the
        axes. Default ``"left"``. The vertical position stays automatic, below
        the axis decorations.
    """

    u: xr.DataArray
    v: xr.DataArray
    _: KW_ONLY
    x: str | None = None
    y: str | None = None
    subsample: int | tuple[int, int] = (1, 1)
    add_key: bool = True
    key_magnitude: float | None = None
    key_units: str | None = None
    powerlimits: tuple[int, int] | None = None
    scale: float | None = None
    scale_units: Literal["width", "height", "dots", "inches", "x", "y", "xy"] | None = (
        None
    )
    units: Literal["width", "height", "dots", "inches", "x", "y", "xy"] | None = None
    color: str | None = None
    width: float | None = None
    headwidth: float | None = None
    headlength: float | None = None
    headaxislength: float | None = None
    minshaft: float | None = None
    minlength: float | None = None
    pivot: Literal["tail", "mid", "middle", "tip"] | None = None
    alpha: float | None = None
    zorder: float = 4.0
    angles: Literal["uv", "xy"] | None = None
    key_fontsize: float | None = None
    key_gap: float | None = None
    cmap: str | Colormap | None = None
    vmin: float | None = None
    vmax: float | None = None
    key_color: str | None = None
    key_align: Literal["left", "center", "right"] | None = None

    def draw(self, plot: GeoPlot) -> None:
        """Draw the arrows on every populated axis of ``plot`` and register them."""
        with plt.rc_context(plot.rc):
            u, v = xr.align(
                plot.normalize(self.u), plot.normalize(self.v), join="exact"
            )
            style = self.arguments(exclude=("u", "v", "x", "y"))
            style.setdefault("powerlimits", plot.colorbar_style.powerlimits)
            add_key = style.pop("add_key", True)
            if add_key and "key_magnitude" not in style:
                style["key_magnitude"] = get_quiver_key_mag(u, v)
            if "cmap" in style:
                style.setdefault("vmin", 0.0)
                if "vmax" not in style:
                    style["vmax"] = float(np.hypot(u, v).max())
            artists: list[Quiver] = []
            keys: list[QuiverKey | None] = []
            for axis, selector in plot.iter_axes():
                artist, key = plot_quiver(
                    select_facet(u, selector),
                    select_facet(v, selector),
                    plot.figure,
                    axis,
                    x=self.x or plot.x,
                    y=self.y or plot.y,
                    add_key=add_key and axis is plot.key_axis,
                    **style,
                )
                artists.append(artist)
                keys.append(key)
            plot.quiver = artists if plot.is_faceted else artists[0]
            plot.quiver_key = next((key for key in keys if key is not None), None)
            plot.register_layer("quiver", artists, keys=keys)


def get_quiver_key_mag(u: xr.DataArray, v: xr.DataArray) -> float:
    """Return a round reference magnitude near the 75th percentile speed.

    The percentile is rounded, in log space, to the nearest of 1, 2, 2.5 or 5
    times a power of ten so the key reads, for example, ``200`` rather than
    ``228.20``.
    """
    speed = float(((u**2 + v**2) ** 0.5).quantile(0.75, skipna=True).values)
    if not np.isfinite(speed) or speed <= 0.0:
        return 1.0
    exponent = np.floor(np.log10(speed))
    steps = np.array([1.0, 2.0, 2.5, 5.0, 10.0])
    step = steps[np.argmin(np.abs(np.log(steps * 10.0**exponent / speed)))]
    return float(step * 10.0**exponent)


class AutoQuiverKey(QuiverKey):
    """Quiver key that positions itself below the decorations of its axes.

    The position is recomputed at every draw, so the key cannot be left
    overlapping tick labels, Cartopy gridliner labels or an axis label that were
    added, or a layout that changed, after the key was created. The arrow tail is
    aligned with the left edge of the axes frame and the label sits to the right
    of the arrow. The key is placed ``gap_points`` below the lowest of

    * the tight bounding box of the parent axes, excluding the key itself, and
    * any other axes of the figure lying directly beneath the parent axes and
      overlapping it horizontally (for example a horizontal colorbar).

    ``align`` chooses where the key sits along that lower edge: ``"left"``
    (default), ``"center"`` or ``"right"`` relative to the axes frame.

    ``get_window_extent`` returns the arrow and label extent, so
    ``bbox_inches="tight"`` and layout engines include the key.
    """

    gap_points = 4.0
    align = "left"

    def _place(self, renderer: Any) -> None:
        """Set ``X`` and ``Y`` (axes coordinates) from the current layout."""
        ax = self.Q.axes
        in_layout = self.get_in_layout()
        self.set_in_layout(False)
        try:
            decorations = ax.get_tightbbox(renderer)
            bottom = ax.bbox.y0 if decorations is None else decorations.y0
            for other in ax.get_figure(root=True).axes:
                if other is ax or not (other.get_visible() and other.get_in_layout()):
                    continue
                box = other.get_tightbbox(renderer)
                if (
                    box is not None
                    and box.y1 <= ax.bbox.y0 + 1.0
                    and box.x1 > ax.bbox.x0
                    and box.x0 < ax.bbox.x1
                ):
                    bottom = min(bottom, box.y0)
        finally:
            self.set_in_layout(in_layout)
        arrow = self._arrow_extent(renderer)
        text = self.text.get_window_extent(renderer)
        half_height = 0.5 * max(arrow.height, text.height)
        gap = renderer.points_to_pixels(self.gap_points)
        # labelpos "E" pivots the arrow on its tip, so the tip sits at X and the
        # tail one arrow length to the left. The key spans the arrow, the label
        # offset and the label.
        width = arrow.width + self._text_shift()[0] + text.width
        left = {
            "left": ax.bbox.x0,
            "center": ax.bbox.x0 + 0.5 * (ax.bbox.width - width),
            "right": ax.bbox.x1 - width,
        }[self.align]
        self.X, self.Y = ax.transAxes.inverted().transform(
            (left + arrow.width, bottom - gap - half_height)
        )

    def _arrow_extent(self, renderer: Any) -> Bbox:
        """Display-space extent of the key arrow, relative to its anchor."""
        self._init()
        vertices = self.Q.get_transform().transform(self.vector.get_paths()[0].vertices)
        return Bbox.from_extents(*vertices.min(axis=0), *vertices.max(axis=0))

    def draw(self, renderer: Any) -> None:
        self._place(renderer)
        super().draw(renderer)

    def get_window_extent(self, renderer: Any = None) -> Bbox:
        if renderer is None:
            renderer = self.get_figure(root=True)._get_renderer()
        self._place(renderer)
        position = self.get_transform().transform((self.X, self.Y))
        arrow = self._arrow_extent(renderer).translated(*position)
        self.text.set_position(position + self._text_shift())
        return Bbox.union([arrow, self.text.get_window_extent(renderer)])


def plot_quiver(
    u: xr.DataArray,
    v: xr.DataArray,
    fig: Figure,
    ax: Axes | cgeo.GeoAxes,
    *,
    x: str = "lon",
    y: str = "lat",
    subsample: int | tuple[int, int] | list[int] = (1, 1),
    add_key: bool = True,
    key_magnitude: float | None = None,
    key_units: str | None = None,
    powerlimits: tuple[int, int] = (-3, 3),
    scale: float | None = None,
    color: str | None = None,
    width: float | None = None,
    zorder: float = 4.0,
    angles: Literal["uv", "xy"] = "xy",
    key_fontsize: float = 10.0,
    key_gap: float = AutoQuiverKey.gap_points,
    cmap: str | Colormap | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    key_color: str | None = None,
    key_align: Literal["left", "center", "right"] = "left",
    **kwargs: Any,
) -> tuple[Quiver, QuiverKey | None]:
    """Draw vector arrows and optionally add a quiver key.

    The key is an :class:`AutoQuiverKey`: it is placed automatically below the
    tick labels, gridliner labels and axis label of ``ax`` (and below a
    horizontal colorbar beneath ``ax``), aligned along the lower edge of the axes
    as chosen by ``key_align``, and repositions itself whenever the figure is
    drawn. Its vertical position cannot be set by the caller.

    Parameters
    ----------
    u, v : xarray.DataArray
        Zonal and meridional vector components.
    fig : matplotlib.figure.Figure
        Figure containing ``ax``.
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        Destination axis.
    x, y : str, default "lon", "lat"
        Horizontal coordinate names.
    subsample : int or tuple of int, default (1, 1)
        Spatial stride used to thin vectors.
    add_key : bool, default True
        Add a reference vector key.
    key_magnitude : int or float, optional
        Reference magnitude. Defaults to the 75th percentile speed of the drawn
        vectors rounded to 1, 2, 2.5 or 5 times a power of ten.
    key_units : str, optional
        Units appended to the key label. Matching component ``units``
        attributes are used when omitted.
    powerlimits : tuple of int, default (-3, 3)
        Decimal exponents outside which the key magnitude is written in
        scientific notation. The label is produced by the same
        ``ScalarFormatter`` configuration as the colorbar tick labels (see
        :func:`format_scalar`), so both switch at the same magnitude.
    scale : float, optional
        Matplotlib quiver scale.
    color : str, optional
        Arrow color.
    width : float, optional
        Arrow-shaft width.
    zorder : float, default 4
        Drawing order.
    angles : {"uv", "xy"}, default "xy"
        Arrow direction convention of :meth:`Axes.quiver`.
    key_fontsize : float, default 10
        Font size of the quiver-key label in points.
    key_gap : float, default 4
        Gap in points between the key and the lowest axis decoration above it.
    cmap : str or matplotlib.colors.Colormap, optional
        Color the arrows by vector magnitude. Mutually exclusive with ``color``.
        The returned quiver is then a scalar mappable that a colorbar can
        describe.
    vmin, vmax : float, optional
        Magnitude limits of ``cmap``. Default to 0 and the largest magnitude of
        the drawn vectors.
    key_color : str, optional
        Color of the key arrow and label. Black when omitted.
    key_align : {"left", "center", "right"}, default "left"
        Horizontal alignment of the key along the lower edge of the axes.
    **kwargs
        Additional arguments forwarded to :meth:`Axes.quiver`.

    Returns
    -------
    quiver : matplotlib.quiver.Quiver
        Vector primitive.
    quiver_key : AutoQuiverKey or None
        Reference key when requested.
    """
    placement = sorted({"key_x", "key_y"}.intersection(kwargs))
    if placement:
        raise TypeError(
            f"{', '.join(placement)} is not supported: the quiver key is placed "
            + "automatically below the axis decorations"
        )
    if cmap is not None and color is not None:
        raise ValueError("cmap and color are mutually exclusive")
    if key_align not in ("left", "center", "right"):
        raise ValueError("key_align must be 'left', 'center' or 'right'")

    x_stride, y_stride = normalize_subsample(subsample)
    if (x not in u.coords or y not in u.coords) or (
        x not in v.coords or y not in v.coords
    ):
        x, y = get_spatial_dims(u)

    selection = {
        x: slice(None, None, x_stride),
        y: slice(None, None, y_stride),
    }
    u_selected = u.isel(selection)
    v_selected = v.isel(selection)

    u_selected = set_edges_to_nan(u_selected, dims=(x, y))
    v_selected = set_edges_to_nan(v_selected, dims=(x, y))

    x_values = u_selected.coords[x]
    y_values = u_selected.coords[y]
    if x_values.ndim == 2 and y_values.ndim == 2:
        x2d = np.asarray(x_values.values)
        y2d = np.asarray(y_values.values)
    else:
        x2d, y2d = np.meshgrid(x_values.values, y_values.values)

    options = is_defined(scale=scale, color=color, width=width, zorder=zorder)
    options.update(kwargs)
    options = is_geoaxes(ax, options)

    components = [np.asarray(u_selected.values), np.asarray(v_selected.values)]
    if cmap is not None:
        magnitude = np.hypot(*components)
        options["cmap"] = cmap
        options["norm"] = Normalize(
            0.0 if vmin is None else vmin,
            float(np.nanmax(magnitude)) if vmax is None else vmax,
        )
        components.append(magnitude)

    quiver = ax.quiver(x2d, y2d, *components, angles=angles, **options)

    quiver_key: QuiverKey | None = None
    if add_key:
        if key_magnitude is None:
            key_magnitude = get_quiver_key_mag(u_selected, v_selected)
        key_magnitude = float(key_magnitude)

        if key_units is None:
            u_units = str(u_selected.attrs.get("units", ""))
            v_units = str(v_selected.attrs.get("units", ""))
            if u_units != v_units:
                raise ValueError("u and v units must match when adding a quiver key")
            key_units = u_units

        magnitude_label = format_scalar(key_magnitude, powerlimits)
        label = f"{magnitude_label} {key_units or ''}".strip()

        key_style = (
            {}
            if key_color is None and cmap is None
            else {"color": key_color or "k", "labelcolor": key_color or "k"}
        )
        quiver_key = AutoQuiverKey(
            quiver,
            X=0.0,
            Y=0.0,
            U=key_magnitude,
            label=label,
            labelpos="E",
            coordinates="axes",
            zorder=zorder,
            fontproperties={"size": key_fontsize},
            **key_style,
        )
        quiver_key.gap_points = float(key_gap)
        quiver_key.align = key_align
        ax.add_artist(quiver_key)
        quiver_key.set_clip_on(False)
        quiver_key.text.set_clip_on(False)
        quiver_key.set_in_layout(True)

    plt.sca(ax)
    return quiver, quiver_key


@dataclass(frozen=True, slots=True, eq=False)
class Significance(Layer):
    """Pointwise significance markers.

    Parameters
    ----------
    pvalues : xarray.DataArray
        Pointwise p-values on the plotted grid.
    x, y : str, optional
        Horizontal coordinate names. The plot's names are used when omitted.
    level : float or None, default 0.05
        Markers are drawn where ``pvalues`` is below this threshold. ``None``
        marks every point.
    color : str, default "grey"
        Marker face color.
    alpha : float, default 0.3
        Marker opacity, in [0, 1].
    marker : str, optional
        Matplotlib marker style.
    edgecolors : str, optional
        Marker-edge color.
    subsample : int or tuple of int, default (1, 1)
        Spatial stride used to thin the markers, as ``(x, y)`` or one value for
        both directions.
    size : float, default 0.25
        Marker area in points squared.
    zorder : float, default 3.0
        Drawing order.
    hatch : str, optional
        Matplotlib hatch pattern, for example ``"///"`` or ``".."``. The
        significant region is then filled with hatching, drawn in ``color`` (or
        ``edgecolors`` when given) with the opacity ``alpha``, instead of
        markers. ``marker`` and ``size`` are ignored.
    """

    pvalues: xr.DataArray
    _: KW_ONLY
    x: str | None = None
    y: str | None = None
    level: float | None = 0.05
    color: str = "grey"
    alpha: float = 0.3
    marker: str | None = None
    edgecolors: str | None = None
    subsample: int | tuple[int, int] = (1, 1)
    size: float = 0.25
    zorder: float = 3.0
    hatch: str | None = None

    def draw(self, plot: GeoPlot) -> None:
        """Draw the markers on every populated axis of ``plot`` and register them."""
        pvalues = plot.normalize(self.pvalues)
        artists = [
            plot_significance(
                select_facet(pvalues, selector),
                plot.figure,
                axis,
                x=self.x or plot.x,
                y=self.y or plot.y,
                level=self.level,
                color=self.color,
                alpha=self.alpha,
                marker=self.marker,
                edgecolors=self.edgecolors,
                subsample=self.subsample,
                size=self.size,
                zorder=self.zorder,
                hatch=self.hatch,
            )
            for axis, selector in plot.iter_axes()
        ]
        plot.register_layer("significance", artists)


def plot_significance(
    data: xr.DataArray,
    fig: Figure,
    ax: Axes | cgeo.GeoAxes,
    *,
    x: str = "lon",
    y: str = "lat",
    level: float | None = 0.05,
    color: str = "grey",
    alpha: float = 0.3,
    marker: str | None = None,
    edgecolors: str | None = None,
    subsample: int | tuple[int, int] | list[int] = (1, 1),
    size: float = 0.25,
    zorder: float = 3.0,
    hatch: str | None = None,
) -> PathCollection | QuadContourSet:
    """Draw markers or hatching where a p-value field is below a threshold.

    Parameters
    ----------
    data : xarray.DataArray
        Pointwise p-values.
    fig : matplotlib.figure.Figure
        Figure containing ``ax``.
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        Destination axis.
    x, y : str, default "lon", "lat"
        Horizontal coordinate names.
    level : float, default 0.05, if None, all points are plotted
        Significance threshold.
    color : str, default "grey"
        Marker face color.
    alpha : float, default 0.3
        Marker opacity.
    marker : str, optional
        Marker style.
    edgecolors : str, optional
        Marker-edge color. Defaults to ``color``.
    subsample : int or tuple of int, default (1, 1)
        Spatial stride used to thin markers.
    size : float, default 0.25
        Marker area.
    zorder : float, default 3
        Drawing order.
    hatch : str, optional
        Matplotlib hatch pattern, for example ``"///"``. The significant region
        is then hatched, in ``edgecolors`` (default ``color``) with opacity
        ``alpha``, instead of marked. ``marker`` and ``size`` are ignored.

    Returns
    -------
    matplotlib.collections.PathCollection or matplotlib.contour.QuadContourSet
        Created significance-marker primitive, or the hatched region when
        ``hatch`` is set.
    """

    if x not in data.coords or y not in data.coords:
        x, y = get_spatial_dims(data)
    x_stride, y_stride = normalize_subsample(subsample)
    selected = data.isel(
        {
            x: slice(None, None, x_stride),
            y: slice(None, None, y_stride),
        }
    )
    if hatch is not None:
        significant = selected.notnull() if not level else selected < level
        x_values, y_values = selected.coords[x], selected.coords[y]
        if x_values.ndim == 2 and y_values.ndim == 2:
            x2d, y2d = np.asarray(x_values.values), np.asarray(y_values.values)
            region = significant.values
        else:
            x2d, y2d = np.meshgrid(x_values.values, y_values.values)
            region = significant.transpose(y_values.dims[0], x_values.dims[0]).values
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # no significant points
            hatched = ax.contourf(
                x2d,
                y2d,
                region.astype(float),
                levels=[0.5, 1.5],
                colors="none",
                hatches=[hatch],
                zorder=zorder,
                **is_geoaxes(ax, {}),
            )
        for artist in (
            [hatched] if hasattr(hatched, "set_edgecolor") else hatched.collections
        ):
            artist.set_edgecolor(edgecolors or color)
            artist.set_alpha(alpha)
        return hatched

    keep = (selected < level) if level else xr.ones_like(selected, dtype=bool)
    xs, ys = (
        coord.transpose(*selected.dims).values[keep.values]
        for coord in xr.broadcast(selected[x], selected[y], selected)[:2]
    )
    options = is_geoaxes(
        ax,
        {
            "color": color,
            "alpha": alpha,
            "s": size,
            "marker": marker,
            "edgecolors": edgecolors or color,
            "zorder": zorder,
        },
    )
    return ax.scatter(xs, ys, **options)


def add_grid_boundary(
    ax: Axes | cgeo.GeoAxes,
    lon: np.ndarray,
    lat: np.ndarray,
    *,
    transform: ccrs.CRS,
    linewidth: float = 1,
    color: str = "black",
    zorder: float = 1,
) -> Line2D:
    """Draw the exterior boundary of a longitude-latitude grid.

    Parameters
    ----------
    ax : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
        Destination axis.
    lon, lat : numpy.ndarray
        Matching two-dimensional coordinate arrays, or one-dimensional
        coordinates that are expanded with ``numpy.meshgrid``.
    transform : cartopy.crs.CRS
        Coordinate system of ``lon`` and ``lat``.
    linewidth : float, default 1
        Line width in points.
    color : str, default "black"
        Line color.
    zorder : float, default 1
        Drawing order.

    Returns
    -------
    matplotlib.lines.Line2D
        Closed line tracing the grid perimeter.

    Raises
    ------
    ValueError
        If ``lon`` and ``lat`` do not have matching shapes after expansion.
    """

    lon = np.asarray(lon)
    lat = np.asarray(lat)

    if lon.ndim == 1 and lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)

    if lon.shape != lat.shape or lon.ndim != 2:
        raise ValueError("lon and lat must be matching 1-D or 2-D arrays.")

    boundary_lon = np.concatenate(
        [
            lon[0, :],  # northern/southern grid edge
            lon[1:, -1],  # right edge
            lon[-1, -2::-1],  # opposite horizontal edge
            lon[-2:0:-1, 0],  # left edge
            lon[0, :1],  # close polygon
        ]
    )

    boundary_lat = np.concatenate(
        [
            lat[0, :],
            lat[1:, -1],
            lat[-1, -2::-1],
            lat[-2:0:-1, 0],
            lat[0, :1],
        ]
    )

    (line,) = ax.plot(
        boundary_lon,
        boundary_lat,
        color=color,
        linewidth=linewidth,
        transform=transform,
        zorder=zorder,
    )
    return line


@dataclass(frozen=True, slots=True, eq=False)
class GridBoundary(Layer):
    """Exterior boundary of the plotted longitude-latitude grid.

    Parameters
    ----------
    linewidth : float, default 1.5
        Width of the boundary line, in points.
    color : str, default "black"
        Matplotlib-compatible color specification for the boundary line.
    zorder : float, default 1
        Drawing order of the boundary. Artists with higher values are drawn
        above artists with lower values.
    """

    linewidth: float = 1.5
    color: str = "black"
    zorder: float = 1

    def draw(self, plot: GeoPlot) -> None:
        """Draw the boundary on every populated axis of ``plot`` and register it."""
        artists = [
            add_grid_boundary(
                axis,
                lon=plot.grid[plot.x].values,
                lat=plot.grid[plot.y].values,
                transform=ccrs.PlateCarree(),
                linewidth=self.linewidth,
                color=self.color,
                zorder=self.zorder,
            )
            for axis, _ in plot.iter_axes()
        ]
        plot.register_layer("grid_boundary", artists)
