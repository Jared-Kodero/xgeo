"""Colorbars and color-mapping parameters."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal, NamedTuple

import cartopy.mpl.geoaxes as cgeo
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colorbar import Colorbar
from matplotlib.colors import (
    BoundaryNorm,
    Colormap,
    ListedColormap,
    Normalize,
)
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, MaxNLocator, ScalarFormatter
from xarray.plot.facetgrid import FacetGrid

from .cmaps import classify_cmap, slice_cmap
from .utils import is_defined


def make_scalar_formatter(
    powerlimits: tuple[int, int] = (-3, 3),
    *,
    use_math_text: bool = True,
    use_offset: bool | None = None,
) -> ScalarFormatter:
    """Return the scientific-notation formatter shared by colorbars and quiver keys.

    Parameters
    ----------
    powerlimits : tuple of int, default (-3, 3)
        Decimal exponents ``(lower, upper)`` passed to
        :meth:`matplotlib.ticker.ScalarFormatter.set_powerlimits`. A tick
        label or key magnitude whose order of magnitude is at most *lower* or
        at least *upper* is written in scientific notation.
    use_math_text : bool, default True
        Typeset the exponent with mathtext.
    use_offset : bool, optional
        Use an offset in addition to the power of ten. Matplotlib's default
        applies when omitted.

    Returns
    -------
    matplotlib.ticker.ScalarFormatter
        New formatter with scientific notation enabled.
    """
    formatter = ScalarFormatter(useOffset=use_offset, useMathText=use_math_text)
    formatter.set_scientific(True)
    formatter.set_powerlimits(powerlimits)
    return formatter


def format_scalar(value: float, powerlimits: tuple[int, int] = (-3, 3)) -> str:
    """Format a single number exactly as a colorbar tick would be formatted.

    The number is passed through the same :class:`~matplotlib.ticker.ScalarFormatter`
    configuration used by :func:`colorbar`, so a quiver key and a colorbar that
    share *powerlimits* switch to scientific notation at the same magnitude and
    use the same ``m x 10^n`` typesetting.

    Parameters
    ----------
    value : float
        Number to format.
    powerlimits : tuple of int, default (-3, 3)
        Decimal exponents outside which scientific notation is used.

    Returns
    -------
    str
        Plain text such as ``"200"`` or ``"0.05"``, or mathtext such as
        ``"$2.5\\times10^{-5}$"``.
    """
    value = float(value)
    if value == 0.0 or not np.isfinite(value):
        return f"{value:g}"
    formatter = make_scalar_formatter(
        powerlimits, use_math_text=False, use_offset=False
    )
    formatter.create_dummy_axis()
    formatter.axis.set_view_interval(min(0.0, value), max(0.0, value))
    formatter.set_locs([value])
    significand = formatter(value)
    exponent = int(formatter.get_offset().replace("\N{MINUS SIGN}", "-")[2:] or 0)
    if exponent == 0:
        return significand
    return rf"${significand}\times10^{{{exponent}}}$"


_ALIGN = {"left": 0.0, "center": 0.5, "right": 1.0}


def get_cax(
    *,
    fig: plt.Figure = None,
    axes: plt.Axes = None,
    subplots: bool = False,
    orientation: Literal["vertical", "horizontal"] = "vertical",
    adjust: bool = True,
    pad_bottom: bool | None = None,
    thickness: float | None = None,
    pad: float | None = None,
    label_pad: float | None = None,
    facet_length: float = 0.5,
    length: float | None = None,
    align: Literal["center", "left", "right"] = "center",
) -> plt.Axes:
    """
    Create a new set of axes for a colorbar by stealing space from ``axes``.

    Parameters
    ----------
    fig : matplotlib.figure.Figure, optional
        Figure to which the colorbar axes are added. Defaults to the current
        figure.
    axes : matplotlib.axes.Axes or numpy.ndarray of Axes, optional
        Axes from which space is taken. Defaults to the current axes.
    subplots : bool, default False
        If True, position the colorbar relative to a grid of subplots.
    orientation : {"vertical", "horizontal"}, optional
        Colorbar orientation. Default "vertical".
    adjust : bool, optional
        Whether to call ``plt.tight_layout()`` first. Default is True.
    pad_bottom : bool, optional
        Force additional space below a horizontal auxiliary axis. When omitted,
        infer the requirement from visible x-axis labels on the target axis.
    thickness : float, optional
        Thickness of the colorbar as a figure fraction on a 5 by 4.8 inch
        figure; it is rescaled for other figure sizes so that the physical
        thickness is constant. Default 0.03 (vertical) or 0.04 (horizontal).
    pad : float, optional
        Gap between the axes and the colorbar, in the same units as
        ``thickness``. Default 0.04 (vertical) or 0.05 (horizontal).
    label_pad : float, optional
        Fixed gap below the axes of a horizontal colorbar that has tick labels or
        an x-axis label there, in the same units as ``thickness``. Default
        ``None`` measures the rendered tick labels and x-axis label, so the
        colorbar sits ``pad`` below them at any font size.
    facet_length : float, default 0.5
        Fraction of the panel grid spanned by the colorbar when there is more
        than one row (vertical) or column (horizontal).
    length : float, optional
        Length of a horizontal colorbar as a fraction of the axes width (or of
        the panel grid width), in (0, 1]. Overrides ``facet_length`` and, for a
        single panel, the default of the full axes width.
    align : {"center", "left", "right"}, default "center"
        Horizontal placement of a horizontal colorbar below the axes or panel
        grid. Only visible when the bar is shorter than the span it aligns to.

    Returns
    -------
    matplotlib.axes.Axes
        New axes for the colorbar.
    """

    def _has_visible_xtick_labels(ax: plt.Axes) -> bool:
        return any(
            label.get_visible() and bool(label.get_text().strip())
            for label in ax.get_xticklabels()
        )

    def _has_visible_xlabel(ax: plt.Axes) -> bool:
        label = ax.xaxis.label
        return label.get_visible() and bool(ax.get_xlabel().strip())

    if fig is None:
        fig = plt.gcf()
    if axes is None:
        axes = plt.gca()

    if adjust:
        fig.tight_layout()

    # Cartopy applies the geographic aspect and final active axes position during
    # a draw. Resolve that geometry before deriving an auxiliary colorbar axis.
    fig.canvas.draw()

    def _create_cax(y0, x0, y1, x1, x_len, y_len, ax):
        # Vertical uses y0, y_len, x1. Horizontal uses y0, x0, x_len.
        # Hold the bar thickness and gaps constant in inches: a figure-fraction
        # value times the figure size in inches is a physical length, so a fixed
        # fraction grows on larger figures. Scale the short dimension by
        # ref / size. Leave the long dimension (y_len, x_len) unscaled since it
        # tracks the axes extent.

        needs_bottom_padding = (
            pad_bottom
            if pad_bottom is not None
            else _has_visible_xtick_labels(ax) or _has_visible_xlabel(ax)
        )

        ref_width = 5
        ref_height = 4.8

        fig_w, fig_h = fig.get_size_inches()
        scale_w = ref_width / fig_w
        scale_h = ref_height / fig_h

        if orientation == "vertical":
            gap = 0.04 if pad is None else pad
            bar = 0.03 if thickness is None else thickness
            bottommost = y0
            height = y_len
            renderer = fig.canvas.get_renderer()
            axes_box = ax.get_window_extent(renderer)
            labels_x1 = max(
                (
                    box.x1
                    for tick in ax.yaxis.get_major_ticks()
                    if tick.label2.get_visible()
                    and tick.label2.get_text()
                    and axes_box.y0
                    <= (box := tick.label2.get_window_extent(renderer)).y0
                    <= axes_box.y1
                ),
                default=0.0,
            )
            labels_x1 /= fig.bbox.width
            rightmost = max(x1, labels_x1) + gap * scale_w
            width = bar * scale_w
            cax = fig.add_axes([rightmost, bottommost, width, height])

        elif orientation == "horizontal":
            y_pad = 0.05 if pad is None else pad

            bar = 0.04 if thickness is None else thickness
            top = y0
            if needs_bottom_padding and label_pad is None:
                renderer = fig.canvas.get_renderer()
                top = (
                    ax.xaxis.get_tightbbox(renderer)
                    .transformed(fig.transFigure.inverted())
                    .y0
                )
                y_pad += bar
            elif needs_bottom_padding:
                y_pad = label_pad

            rightmost = x0
            width = x_len
            bottommost = min(top, y0) - y_pad * scale_h
            height = bar * scale_h
            cax = fig.add_axes([rightmost, bottommost, width, height])

        return cax

    if not subplots:
        pos = axes.get_position()
        fig_x_len = pos.x1 - pos.x0
        fig_y_len = pos.y1 - pos.y0
        x_len = fig_x_len * (length or 1.0)
        x0 = pos.x0 + _ALIGN[align] * (fig_x_len - x_len)
        cax = _create_cax(pos.y0, x0, pos.y1, pos.x1, x_len, fig_y_len, axes)
        plt.sca(axes)
        return cax

    # subplots branch
    if isinstance(axes, plt.Axes):
        nrows, ncols = 1, 1
    elif axes.ndim == 2:
        nrows, ncols = axes.shape
    elif axes.ndim == 1:
        last_ax = fig.axes[-1]
        nrows = last_ax.get_subplotspec().rowspan.stop
        ncols = last_ax.get_subplotspec().colspan.stop
    else:
        raise ValueError("axes must be a single Axes or a 1D/2D array of Axes.")

    axes = np.reshape(axes, (nrows, ncols))
    right_axes = axes[:, -1]  # all rows, last column
    bottom_axes = axes[-1, :]  # last row, all columns

    top_right_ax = right_axes[0].get_position()
    bot_right_ax = right_axes[-1].get_position()
    left_bot_ax = bottom_axes[0].get_position()
    right_bot_ax = bottom_axes[-1].get_position()

    grid_bottom = bot_right_ax.y0
    grid_top = top_right_ax.y1
    grid_left = left_bot_ax.x0
    grid_right = right_bot_ax.x1

    grid_x_len = grid_right - grid_left
    grid_y_len = grid_top - grid_bottom

    # Vertical colorbar: use the full grid height for at most two rows.
    # For larger grids, use 60% of the grid height and center the bar.
    if nrows > 1:
        vertical_y_len = facet_length * grid_y_len
        vertical_y0 = 0.5 * (grid_bottom + grid_top) - 0.5 * vertical_y_len
    else:
        vertical_y_len = grid_y_len
        vertical_y0 = grid_bottom

    # Horizontal colorbar: use one axis width for at most two columns.
    # For larger grids, use 50% of the grid width and center the bar.
    if ncols > 1:
        span_left, span_len = grid_left, grid_x_len
        horizontal_x_len = (length or facet_length) * grid_x_len
    else:
        span_left, span_len = right_bot_ax.x0, right_bot_ax.x1 - right_bot_ax.x0
        horizontal_x_len = (length or 1.0) * span_len

    horizontal_x0 = span_left + _ALIGN[align] * (span_len - horizontal_x_len)

    cax = _create_cax(
        vertical_y0,
        horizontal_x0,
        grid_top,
        right_bot_ax.x1,
        horizontal_x_len,
        vertical_y_len,
        axes[-1, -1],
    )

    return cax


def colorbar(
    mappable: ScalarMappable | FacetGrid,
    cax: Axes | None = None,
    ax: Axes | cgeo.GeoAxes | np.ndarray | None = None,
    use_gridspec: bool = True,
    *,
    fig: Figure | None = None,
    orientation: Literal["vertical", "horizontal"] = "vertical",
    subplots: bool = False,
    adjust: bool = True,
    pad_bottom: bool | None = None,
    drawedges: bool = True,
    extend: Literal["neither", "both", "min", "max"] | None = None,
    label: str | None = None,
    ticks: Sequence[float] | np.ndarray | None = None,
    tick_labels: Sequence[str] | None = None,
    powerlimits: tuple[int, int] = (-3, 3),
    minimal_ticks: bool | None = None,
    scalar_formatter: bool = True,
    thickness: float | None = None,
    pad: float | None = None,
    label_pad: float | None = None,
    facet_length: float = 0.5,
    length: float | None = None,
    align: Literal["center", "left", "right"] = "center",
    minimal_ticks_threshold: int = 6,
    linewidth: float | None = None,
    edgecolor: str | None = None,
    major_tick_length: float | None = None,
    major_tick_width: float | None = None,
    ticks_visible: bool | None = None,
    zero_white: bool = False,
    **kwargs,
) -> Colorbar:
    """Add a colorbar for a scalar mappable or xarray facet grid.

    For a ``FacetGrid``, one representative mappable supplies the color
    mapping while the complete facet axes array determines colorbar layout.
    All facet panels are therefore expected to share the same normalization,
    colormap, and contour levels.

    Parameters
    ----------
    mappable : matplotlib.cm.ScalarMappable or xarray.plot.FacetGrid
        Scalar plotting primitive or faceted xarray plot described by the
        colorbar.
    cax : matplotlib.axes.Axes, optional
        Axes into which the colorbar will be drawn. If ``None``, a new
        Axes is created relative to *ax*.
    ax : matplotlib.axes.Axes or numpy.ndarray, optional
        Parent Axes or array of Axes used to position the colorbar. For a
        ``FacetGrid``, defaults to ``facet.axs``.
    use_gridspec : bool, default True
        If *cax* is ``None`` and *ax* is positioned with a subplotspec,
        position *cax* with a subplotspec.
    fig : matplotlib.figure.Figure, optional
        Parent figure. For a ``FacetGrid``, defaults to ``facet.fig``.
    orientation : {"vertical", "horizontal"}, default "vertical"
        Colorbar orientation.
    subplots : bool, default False
        Position the colorbar relative to a subplot grid. Automatically
        enabled when *ax* is a NumPy array.
    adjust : bool, default True
        Apply layout adjustment before creating the colorbar axis.
    pad_bottom : bool, optional
        Force additional space below a horizontal colorbar. When omitted,
        infer the requirement from the target axis labels.
    drawedges : bool, default True
        Draw edges between color intervals.
    extend : {"neither", "both", "min", "max"}, optional
        Out-of-range extension behavior.
    label : str, optional
        Colorbar label.
    ticks : sequence of float, optional
        Explicit tick positions. Automatic discrete ticks are thinned so
        adjacent color boundaries are not all labeled.
    tick_labels : sequence of str, optional
        Explicit tick labels.
    powerlimits : tuple of int, default (-3, 3)
        Decimal exponents ``(lower, upper)`` for scientific notation in the
        automatic tick labels (see :func:`make_scalar_formatter`). Used only
        when *scalar_formatter* is True and no explicit labels are given.
    minimal_ticks : bool, optional
        If True, label every other boundary of a colorbar that has more than
        six contour or norm boundaries. Disabled when omitted.
    scalar_formatter : bool, default True
        Format automatic tick labels with a math-text ``ScalarFormatter`` using
        *powerlimits*. If False, keep the default Matplotlib formatter.
    thickness, pad, label_pad, facet_length, length, align : optional
        Size and placement of an automatically created colorbar axis; see
        :func:`get_cax`. Ignored when *cax* is given.
    minimal_ticks_threshold : int, default 6
        Number of colour boundaries above which *minimal_ticks* thins the
        labels.
    linewidth : float, optional
        Colorbar outline width in points.
    edgecolor : str, optional
        Colorbar outline edge color.
    major_tick_length, major_tick_width : float, optional
        Colorbar major tick dimensions in points.
    ticks_visible : bool, optional
        ``False`` hides all tick marks, major and minor, and keeps the labels.
    zero_white : bool, default False
        Thin the ticks outward from zero so they stay symmetric when the zero
        boundary was removed by :func:`center_zero_white`.
    **kwargs
        Additional keyword arguments passed directly to ``Figure.colorbar``.

    Returns
    -------
    matplotlib.colorbar.Colorbar
        Created colorbar.
    """
    if isinstance(mappable, FacetGrid):
        facet = mappable

        if not facet._mappables:
            raise ValueError("FacetGrid contains no color-mappable artists.")

        mappable = facet._mappables[-1]

        if ax is None:
            ax = facet.axs

        if fig is None:
            fig = facet.fig

    if ax is None:
        ax = getattr(mappable, "axes", None)

    if isinstance(ax, np.ndarray):
        subplots = True
        target_ax = ax.flat[0]
    else:
        target_ax = ax

    if fig is None:
        if target_ax is not None:
            fig = target_ax.figure
        else:
            fig = plt.gcf()

    if cax is None:
        cax = get_cax(
            fig=fig,
            axes=ax,
            orientation=orientation,
            subplots=subplots,
            adjust=adjust,
            pad_bottom=pad_bottom,
            thickness=thickness,
            pad=pad,
            label_pad=label_pad,
            facet_length=facet_length,
            length=length,
            align=align,
        )
        cax.set_label("<colorbar>")

    colorbar = fig.colorbar(
        mappable,
        cax=cax,
        ax=None if isinstance(ax, np.ndarray) else ax,
        use_gridspec=use_gridspec,
        orientation=orientation,
        drawedges=drawedges,
        extend=extend,
        **kwargs,
    )

    if ticks is not None:
        colorbar.set_ticks(ticks)
    elif tick_labels is None and minimal_ticks:
        boundaries = getattr(mappable, "levels", None)

        if boundaries is None and isinstance(mappable.norm, BoundaryNorm):
            boundaries = mappable.norm.boundaries

        if boundaries is not None:
            boundaries = np.asarray(boundaries, dtype=float)

            if boundaries.size > minimal_ticks_threshold:
                nbins = max(boundaries.size - 1, 1)
                if zero_white and boundaries.min() < 0 < boundaries.max():
                    boundaries = np.union1d(boundaries, 0.0)
                    boundaries = boundaries[np.abs(boundaries).argmin() % 2 :: 2]
                    nbins = None
                colorbar.locator = FixedLocator(boundaries, nbins=nbins)
                colorbar.update_ticks()

    if tick_labels is not None:
        if orientation == "horizontal":
            colorbar.ax.set_xticklabels(tick_labels)
        else:
            colorbar.ax.set_yticklabels(tick_labels)
    elif scalar_formatter:
        colorbar.formatter = make_scalar_formatter(powerlimits)
        colorbar.update_ticks()

        if orientation == "vertical":
            offset_text = colorbar.ax.yaxis.get_offset_text()
            offset_text.set_x(0.5)
            offset_text.set_horizontalalignment("center")
        else:
            offset_text = colorbar.ax.xaxis.get_offset_text()
            offset_text.set_x(1.0)
            offset_text.set_horizontalalignment("right")

    if label is not None:
        colorbar.set_label(label)

    if linewidth is not None:
        colorbar.outline.set_linewidth(linewidth)
    if edgecolor is not None:
        colorbar.outline.set_edgecolor(edgecolor)
    tick_style = is_defined(length=major_tick_length, width=major_tick_width)
    if tick_style:
        colorbar.ax.tick_params(which="major", **tick_style)
    if ticks_visible is False:
        colorbar.ax.tick_params(which="both", length=0)

    return colorbar


def center_zero_white(
    levels: np.ndarray | None, cmap: Colormap
) -> tuple[np.ndarray | None, Colormap]:
    """Centre one band on zero and colour it white.

    Dropping the zero boundary of symmetric levels leaves an odd number of
    bands, so the central band spans ``-step`` to ``step`` and takes the
    colormap midpoint, which is set to white.
    """
    if levels is not None:
        levels = levels[~np.isclose(levels, 0)]
    colors = cmap(np.arange(cmap.N))
    colors[cmap.N // 2] = 1.0
    return levels, ListedColormap(colors, name=cmap.name)


class CmapParams(NamedTuple):
    vmin: float | None
    vmax: float | None
    levels: np.ndarray | None
    cmap: Colormap
    extend: str | None = None
    norm: Normalize | None = None


def resolve_cmap_params(
    vmin: float | None = None,
    vmax: float | None = None,
    levels: int | Sequence[float] | np.ndarray | None = None,
    cmap: Colormap | str | None = None,
    data: xr.DataArray | np.ndarray | None = None,
    robust: bool = False,
    extend: str | None = None,
    norm: Normalize | None = None,
    symmetrical: bool = False,
    zero_white: bool = False,
    discrete: bool = False,
) -> CmapParams:
    """Normalize plotting limits and level boundaries.

    Parameters
    ----------
    vmin : float, optional
        Minimum data value to map to the colormap.
    vmax : float, optional
        Maximum data value to map to the colormap.
    levels : int, sequence of float, or np.ndarray, optional
        The number of contour/bin levels (if an integer), or the explicit
        array of boundary values.
    cmap : Colormap or str, optional
        The colormap instance or name to use.
    data : xr.DataArray or np.ndarray, optional
        Data array used to compute data statistics and quantiles when
        limits or levels are not explicitly provided.
    robust : bool, default False
        If True, computes quantiles using the 2nd and 98th percentiles
        instead of the 0.1st and 99.9th percentiles.
    extend : str, optional
        Controls the colorbar extension for out-of-bounds data
        ('neither', 'min', 'max', or 'both').
    norm : Normalize, optional
        A pre-existing Matplotlib normalization instance to harmonize with.
    symmetrical : bool, default False
        If True, forces colormap limits and levels to be symmetric around zero.
    sequential_center : float, default 0
        The center value around which to symmetrize the colormap when `symmetrical` is True. ie
        for sequential lets say val is 50. 50 tick must be shown and centered on the colormap.
    zero_white : bool, default False
        If True and the scale is divergent, centre one band on zero and colour
        it white (see :func:`center_zero_white`).
    discrete : bool, default False
        If True, resamples the colormap to match the number of levels and
        returns a configured `BoundaryNorm`.

    Returns
    -------
    CmapParams
        A named tuple containing the resolved `vmin`, `vmax`, `levels`,
        `cmap`, `extend`, and `norm`.
    """

    vmin_was_none = vmin is None
    vmax_was_none = vmax is None
    cmap = plt.get_cmap(cmap) if isinstance(cmap, str) else cmap

    # 1. Harmonize norm with vmin and vmax
    if norm is not None:
        if norm.vmin is None:
            norm.vmin = vmin
        else:
            if not vmin_was_none and vmin != norm.vmin:
                raise ValueError("Cannot supply vmin and a norm with a different vmin.")
            vmin = norm.vmin

        if norm.vmax is None:
            norm.vmax = vmax
        else:
            if not vmax_was_none and vmax != norm.vmax:
                raise ValueError("Cannot supply vmax and a norm with a different vmax.")
            vmax = norm.vmax

    if isinstance(norm, BoundaryNorm):
        levels = norm.boundaries
        if extend is None and norm.extend != "neither":
            extend = norm.extend

    # 2. Extract data statistics/quantiles if data is provided
    d_lo = q_lo = q_hi = d_hi = np.nan
    if data is not None:
        quantiles = [0.0, 0.02, 0.98, 1.0] if robust else [0.0, 0.001, 0.999, 1.0]
        if not isinstance(data, xr.DataArray):
            q_vals = np.nanquantile(data, quantiles)
        else:
            q_vals = data.quantile(quantiles, skipna=True).compute().values
        d_lo, q_lo, q_hi, d_hi = (float(q) for q in q_vals)

    # 3. Resolve levels, limits, and divergence
    explicit_levels = isinstance(levels, (list, tuple, np.ndarray))

    if explicit_levels:
        resolved_levels = np.asarray(levels)
        divergent = bool((resolved_levels < 0).any() and (resolved_levels > 0).any())
    else:
        divergent = False

        if np.isfinite(q_lo) and np.isfinite(q_hi):
            span = q_hi - q_lo
            zero_fraction = -q_lo / span if span > 0.0 else 0.0
            crosses_zero = q_lo < 0.0 < q_hi
            divergent = crosses_zero and 0.25 <= zero_fraction <= 0.75

            if divergent:
                bound = max(abs(q_lo), abs(q_hi))
                data_vmin, data_vmax = -bound, bound
            elif crosses_zero and zero_fraction < 0.25:
                data_vmin, data_vmax = 0.0, q_hi
            elif crosses_zero and zero_fraction > 0.75:
                data_vmin, data_vmax = q_lo, 0.0
            else:
                data_vmin, data_vmax = q_lo, q_hi

            if vmin is None:
                vmin = data_vmin
            if vmax is None:
                vmax = data_vmax

        if symmetrical and vmin is not None and vmax is not None:
            bound = max(abs(vmin), abs(vmax))
            vmin, vmax = -bound, bound

    # From here onward, one flag represents either explicit symmetry or
    # automatically detected divergence.
    divergent = symmetrical or divergent

    if not explicit_levels:
        if isinstance(levels, int):
            resolved_levels = (
                np.linspace(vmin, vmax, levels)
                if (vmin is not None and vmax is not None)
                else None
            )
        elif levels is None:
            locator = MaxNLocator(nbins=10, symmetric=divergent)
            resolved_levels = locator.tick_values(vmin, vmax)
        else:
            raise TypeError(f"unsupported levels type: {type(levels).__name__}")

    # 4. Determine outermost plotted boundaries
    if resolved_levels is not None:
        lower, upper = resolved_levels.min(), resolved_levels.max()
    else:
        lower, upper = vmin, vmax

    # 5. Slice diverging colormaps for single-signed ranges
    if cmap is not None and not divergent and classify_cmap(cmap) == "diverging":
        if lower is not None and lower >= 0.0:
            cmap = slice_cmap(cmap, span=(0.5, 1.0))
        elif upper is not None and upper <= 0.0:
            cmap = slice_cmap(cmap, span=(0.0, 0.5))

    # 6. Infer colorbar extension if not explicitly provided
    if extend is None:
        if divergent:
            extend = "both"
        elif not np.isnan(d_lo):
            ext_min = lower is not None and d_lo < lower
            ext_max = upper is not None and d_hi > upper

            if ext_min and ext_max:
                extend = "both"
            elif ext_min:
                extend = "min"
            elif ext_max:
                extend = "max"
            else:
                extend = "neither"
        else:
            extend = "neither"

    # 7. Fallback colormap selection
    cmap = cmap or plt.get_cmap("RdBu_r" if divergent else "viridis")

    if zero_white and divergent:
        resolved_levels, cmap = center_zero_white(resolved_levels, cmap)

    # 8. Handle discrete resampling and BoundaryNorm when requested
    if discrete and resolved_levels is not None:
        extend = extend or "neither"
        ext_opts = {"neither": 0, "min": 1, "max": 1, "both": 2}
        cmap = cmap.resampled(len(resolved_levels) - 1 + ext_opts[extend])
        norm = BoundaryNorm(resolved_levels, ncolors=cmap.N, extend=extend)

    return CmapParams(vmin, vmax, resolved_levels, cmap, extend=extend, norm=norm)
