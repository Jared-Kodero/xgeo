"""Option base class, layer base class and the option groups of ``geoplot``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal, Self

import xarray as xr

if TYPE_CHECKING:
    from matplotlib.colors import Colormap, Normalize

    from .geoplot import GeoPlot


class _Unset:
    """Marks a layered field that no layer has set."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False

    def __reduce__(self) -> str:
        return "UNSET"


UNSET: Any = _Unset()


def option(default: Any = None) -> Any:
    """Declare a layered field: ``UNSET`` until given, ``default`` once resolved."""
    return field(default=UNSET, metadata={"default": default})


class Option:
    """Shared construction logic for option dataclasses."""

    __slots__ = ()

    @classmethod
    def defaults(cls) -> Self:
        """Return the instance with every layered field at its declared default."""
        return cls(
            **{
                f.name: f.metadata["default"]
                for f in fields(cls)
                if "default" in f.metadata
            }
        )

    def given(self) -> dict[str, Any]:
        """Return the fields that were set, including those set to ``None``."""
        return {
            f.name: value
            for f in fields(self)
            if (value := getattr(self, f.name)) is not UNSET
        }

    def over(self, other: Self | None) -> Self:
        """Return a copy with the fields that ``other`` sets applied on top."""
        return self if other is None else replace(self, **other.given())

    def get(self, name: str) -> Any:
        """Return a field, mapping ``UNSET`` to ``None``."""
        return None if (value := getattr(self, name)) is UNSET else value

    @classmethod
    def coerce(cls, value: bool | Self | None) -> Self | None:
        """Convert a user value to an option instance.

        ``None`` and ``False`` disable the group, ``True`` selects the defaults
        and an instance is returned unchanged. Any other value, including a
        mapping, raises ``TypeError``.
        """
        match value:
            case None | False:
                return None
            case True:
                return cls()
            case cls():
                return value
        raise TypeError(
            f"expected a bool, {cls.__name__} or None, got {type(value).__name__}"
        )

    def arguments(self, *, exclude: Sequence[str] = ()) -> dict[str, Any]:
        """Return the fields that are neither ``None`` nor ``UNSET`` as keyword arguments.

        ``None`` marks "use the callee default", so omitting it keeps the
        callee in control of every unset value. ``exclude`` drops fields that
        are passed separately.
        """
        return {
            f.name: value
            for f in fields(self)
            if f.name not in exclude
            and (value := getattr(self, f.name)) is not None
            and value is not UNSET
        }


@dataclass(frozen=True, kw_only=True, slots=True, eq=False)
class Layer(Option):
    """A data layer drawn on every populated axis of a :class:`GeoPlot`.

    Subclasses are dataclasses that carry their data as positional fields and
    their styling as keyword-only fields. Pass an instance to
    :meth:`GeoPlot.add`, or to ``geoplot`` and ``animate`` through the
    ``vectors`` and ``significance`` arguments.
    """

    @classmethod
    def coerce(cls, value: Any) -> Self | None:
        """Convert a user value to a layer.

        A tuple is unpacked as positional fields, a mapping as keyword fields
        and a single :class:`xarray.DataArray` as the first field. ``None`` and
        ``False`` disable the layer.
        """
        match value:
            case tuple():
                return cls(*value)
            case xr.DataArray():
                return cls(value)
            case Mapping():
                return cls(**value)
            case _:
                return super(Layer, cls).coerce(value)

    def draw(self, plot: GeoPlot) -> None:
        """Draw the layer on every populated axis of ``plot`` and register it."""
        raise NotImplementedError

    def isel(self, **indexers: Any) -> Self:
        """Return the layer with every :class:`xarray.DataArray` field indexed."""
        return replace(
            self,
            **{
                field.name: value.isel(indexers)
                for field in fields(self)
                if isinstance(value := getattr(self, field.name), xr.DataArray)
            },
        )


@dataclass(frozen=True, kw_only=True, slots=True)
class Hillshade(Option):
    """Grayscale relief drawn beneath a scalar field.

    Parameters
    ----------
    vert_exag : float, default 1.0
        Vertical exaggeration. With physical spacing (``spacing="auto"`` on a
        degree or metre grid) and elevation in metres, 1.0 is unexaggerated.
        Use a different value to compensate for other elevation units or to
        emphasize relief.
    azimuth : float, default 315.0
        Light direction in degrees clockwise from north, in [0, 360].
    altitude : float, default 45.0
        Light height in degrees above the horizon, in [0, 90].
    alpha : float, default 1.0
        Opacity of the grayscale layer, in [0, 1].
    field_alpha : float or None, default 0.65
        Opacity given to the plotted field unless ``alpha`` is passed explicitly.
        ``None`` leaves the field opacity unchanged.
    cmap : str or matplotlib.colors.Colormap, default "gray"
        Colormap of the relief layer, applied to illumination in [0, 1].
    spacing : {"auto", "pixel"} or tuple of float, default "auto"
        Horizontal cell spacing used for the surface gradient, in the same
        units as the elevation. ``"auto"`` converts a degree grid to metres
        (mean cell step, central latitude) and uses projected coordinates given
        in metres or kilometres as metres. Grids with other or unknown units
        fall back to ``"pixel"``, which uses unit spacing and therefore makes the
        shading depend on grid resolution. A tuple sets ``(dx, dy)`` directly.
    method : {"default", "pcolormesh", "imshow", "contourf"}, default "default"
        Plotting method of the relief layer. It is independent of the ``method``
        of the field drawn above it. ``"default"`` lets xarray choose, which
        gives a ``QuadMesh`` for a two-dimensional grid, the same as
        ``"pcolormesh"``. ``"imshow"`` requires a regular grid, and on a map
        whose projection is centred away from 0 degrees longitude it is placed
        correctly only when ``MapFeatures.extent`` is set (as for
        ``method="imshow"`` of the field itself). ``"contourf"`` draws banded
        relief; set ``levels`` to control the number of bands.
    levels : int or sequence of float, optional
        Illumination levels of the relief layer. Used only by
        ``method="contourf"``. Chosen by xarray when omitted.
    vmin, vmax : float, default 0.0, 1.0
        Illumination values mapped to the ends of ``cmap``. Illumination lies in
        [0, 1]; a narrower range stretches the contrast of the relief.
    fraction : float, default 1.0
        Contrast of the illumination, passed to
        :meth:`matplotlib.colors.LightSource.hillshade`. Values above one darken
        and increase the contrast of the shaded slopes, values below one brighten
        them.
    zorder_offset : float, default 0.1
        Amount by which the relief layer is drawn below the field. A positive
        value keeps the relief beneath the field.
    rasterized : bool, optional
        Rasterize the relief layer. The setting of the field is used when
        omitted.
    """

    vert_exag: float = 1.0
    azimuth: float = 315.0
    altitude: float = 45.0
    alpha: float = 1.0
    field_alpha: float | None = 0.65
    cmap: str | Colormap = "gray"
    spacing: Literal["auto", "pixel"] | tuple[float, float] = "auto"
    method: Literal["default", "pcolormesh", "imshow", "contourf"] = "default"
    levels: int | Sequence[float] | None = None
    vmin: float = 0.0
    vmax: float = 1.0
    fraction: float = 1.0
    zorder_offset: float = 0.1
    rasterized: bool | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class ContourLabels(Option):
    """Line-contour label settings.

    Parameters
    ----------
    fmt : str or mapping of float to str, default "%1.0f"
        Label format or per-level labels.
    fontsize : float, default 8.0
        Label font size.
    inline : bool, default True
        Break the contour line under each label.
    colors : str or sequence of str, optional
        Label colors.
    levels : sequence of float, optional
        Contour levels to label. All levels are labelled when omitted.
    inline_spacing : float, default 5.0
        Gap in points left on each side of a label when ``inline`` is true.
    rightside_up : bool, default True
        Rotate labels so that the text is never upside down.
    use_clabeltext : bool, default False
        Use ``ClabelText`` so that labels follow the line when the axes are
        redrawn with a different aspect ratio.
    manual : bool or sequence of (float, float), default False
        ``True`` places labels by mouse click. A sequence places them at the
        given data coordinates.
    zorder : float, optional
        Drawing order of the labels.
    """

    fmt: str | Mapping[float, str] = "%1.0f"
    fontsize: float = 8.0
    inline: bool = True
    colors: str | Sequence[str] | None = None
    levels: Sequence[float] | None = None
    inline_spacing: float = 5.0
    rightside_up: bool = True
    use_clabeltext: bool = False
    manual: bool | Sequence[tuple[float, float]] = False
    zorder: float | None = None


@dataclass(frozen=True, kw_only=True, slots=True)
class MapTicks(Option):
    """Longitude and latitude tick settings.

    Fields that are not given are unset: they take the :class:`MapTheme` preset
    value or, failing that, the default given below.

    Parameters
    ----------
    xbins, ybins : int, default 5
        Maximum number of longitude and latitude tick intervals.
    direction : {"out", "in", "inout"}, optional
        Tick-mark direction. Default ``"out"``.
    minor_ticks : bool, optional
        Show minor ticks. Default ``False``.
    xminor, yminor : int, optional
        Minor intervals per major interval; ``3`` gives two minor ticks between
        majors. Requires ``minor_ticks``.
    major_tick_length, minor_tick_length : float, optional
        Tick lengths in points. Use Matplotlib defaults when omitted.
    major_tick_width, minor_tick_width : float, optional
        Tick widths in points. Use Matplotlib defaults when omitted.
    top_ticks, right_ticks : bool, optional
        Enable tick marks on the top and right edges when provided.
    degree_symbol : str, optional
        Text appended to every tick label. Default ``""``, so labels are plain
        signed numbers.
    direction_label : bool, optional
        Append the hemisphere letter (N, S, E, W) to the labels instead of using
        signed numbers. Default ``False``.
    top_labels, right_labels : bool, optional
        Label the top and right edges as well as the bottom and left edges.
        Default ``False``.
    gridlines : bool, optional
        Draw grid lines through the ticks. Default ``False``.
    gridline_color : str, optional
        Grid-line color. Matplotlib's grid color when omitted.
    gridline_linestyle : str, optional
        Grid-line style, for example ``"--"`` or ``":"``. Matplotlib's grid
        style when omitted.
    gridline_linewidth : float, optional
        Grid-line width in points. Matplotlib's grid width when omitted.
    gridline_alpha : float, optional
        Grid-line opacity, in [0, 1]. Opaque when omitted.

    The ``gridline_*`` fields take effect only when ``gridlines`` is true.
    """

    xbins: int = option(5)
    ybins: int = option(5)
    direction: Literal["out", "in", "inout"] | None = option()
    minor_ticks: bool | None = option()
    xminor: int | None = option()
    yminor: int | None = option()
    major_tick_length: float | None = option()
    major_tick_width: float | None = option()
    minor_tick_length: float | None = option()
    minor_tick_width: float | None = option()
    top_ticks: bool | None = option()
    right_ticks: bool | None = option()
    degree_symbol: str | None = option()
    direction_label: bool | None = option()
    top_labels: bool | None = option()
    right_labels: bool | None = option()
    gridlines: bool | None = option()
    gridline_color: str | None = option()
    gridline_linestyle: str | None = option()
    gridline_linewidth: float | None = option()
    gridline_alpha: float | None = option()

    def tick_arguments(self) -> dict[str, Any]:
        """Return the keyword arguments of :func:`~xgeo.viz.draw.add_xy_ticks`.

        ``xbins`` and ``ybins`` become ``xticks_bins`` and ``yticks_bins``; unset
        fields are omitted so that the callee defaults apply.
        """
        arguments = self.arguments(exclude=("xbins", "ybins"))
        arguments["xticks_bins"] = self.get("xbins")
        arguments["yticks_bins"] = self.get("ybins")
        return arguments


@dataclass(frozen=True, kw_only=True, slots=True)
class ColorbarStyle(Option):
    """Colorbar styling beyond ``colorbar``, ``colorbar_label`` and ``colorbar_orientation``.

    Fields that are not given are unset: they take the :class:`MapTheme` preset
    value or, failing that, the default given below.

    Parameters
    ----------
    drawedges : bool, default True
        Draw colorbar interval edges. Contour-filled plots always draw them.
    minimal_ticks : bool, default True
        Skip every other tick when the labels would be crowded.
    scalar_formatter : bool, default True
        Format automatic tick labels with a math-text ``ScalarFormatter``.
    powerlimits : tuple of int, default (-3, 3)
        Decimal exponents ``(lower, upper)`` for the ``ScalarFormatter``: tick
        labels whose order of magnitude is at most ``lower`` or at least
        ``upper`` use scientific notation. Also the default for the quiver key
        (``VectorField.powerlimits``), so both switch at the same magnitude.
    ticks : sequence of float, optional
        Explicit tick locations.
    tick_labels : sequence of str, optional
        Labels for ``ticks``.
    thickness : float, optional
        Thickness of an automatically placed colorbar, as a figure fraction on a
        5 by 4.8 inch figure (it scales with the figure size so the physical
        thickness stays constant). Default 0.03 for a vertical and 0.04 for a
        horizontal colorbar.
    pad : float, optional
        Gap between the axes and the colorbar, in the same units as
        ``thickness``. Default 0.04 for a vertical and 0.05 for a horizontal
        colorbar.
    label_pad : float, optional
        Fixed gap below the axes of a horizontal colorbar when tick labels or
        an x-axis label sit there. Default ``None`` measures the rendered labels
        and places the colorbar ``pad`` below them, so it clears them at any
        font size. Ignored for a vertical colorbar.
    facet_length : float, optional
        Length of the colorbar as a fraction of the panel grid when the grid has
        more than one row (vertical colorbar) or more than one column (horizontal
        colorbar), in (0, 1]. Default 0.5.
    length : float, optional
        Length of a horizontal colorbar as a fraction of the axes width (or of
        the panel grid width), in (0, 1]. Overrides ``facet_length``. Default is
        the full axes width for a single panel.
    align : {"center", "left", "right"}, optional
        Placement of a horizontal colorbar below the axes or panel grid; visible
        when ``length`` is below 1. Default "center".
    minimal_ticks_threshold : int, optional
        Number of colour boundaries above which ``minimal_ticks`` thins the
        labels. Default 6.
    linewidth : float, optional
        Colorbar outline width in points; use Matplotlib defaults if omitted.
    edgecolor : str, optional
        Colorbar outline edge color; use Matplotlib defaults if omitted.
    major_tick_length, major_tick_width : float, optional
        Colorbar major tick dimensions in points; default to Matplotlib settings.
    ticks_visible : bool, optional
        ``False`` hides all colorbar tick marks, major and minor, and keeps the
        labels. Unchanged when omitted.
    """

    drawedges: bool = option(True)
    minimal_ticks: bool = option(True)
    scalar_formatter: bool = option(True)
    powerlimits: tuple[int, int] = option((-3, 3))
    ticks: Sequence[float] | None = option()
    tick_labels: Sequence[str] | None = option()
    thickness: float | None = option()
    pad: float | None = option()
    label_pad: float | None = option()
    facet_length: float | None = option()
    length: float | None = option()
    align: Literal["center", "left", "right"] | None = option()
    minimal_ticks_threshold: int | None = option()
    linewidth: float | None = option()
    edgecolor: str | None = option()
    major_tick_length: float | None = option()
    major_tick_width: float | None = option()
    ticks_visible: bool | None = option()


@dataclass(frozen=True, kw_only=True, slots=True)
class MapFeatures(Option):
    """Cartopy map features, extent and grid outline.

    Fields that are not given are unset: they take the :class:`MapTheme` preset
    value or, failing that, the default given below.

    Parameters
    ----------
    coastlines, borders, states : bool, default True
        Boundary features.
    ocean, land : bool, default True
        Background fills.
    lakes, rivers : bool, default False
        Inland-water features.
    global_extent : bool, default False
        Use a global map extent.
    extent : tuple of float, optional
        Explicit extent ``(lon_min, lon_max, lat_min, lat_max)``.
    grid_bounds : bool, default False
        Outline the outer perimeter of the plotted grid domain.

    The remaining fields are advanced settings. Each one left as ``None`` keeps
    the default given below.

    resolution : {"110m", "50m", "10m"}, optional
        Natural Earth scale of every feature. Default ``"110m"``. Finer scales
        are downloaded by Cartopy on first use. Note that state boundaries at
        110m cover the United States only.
    coastline_color : str, optional
        Coastline color. Cartopy default when omitted.
    coastline_linewidth : float, optional
        Coastline width in points. Matplotlib default when omitted.
    edgecolor : str, optional
        Map frame edge color. Unchanged when omitted.
    linewidth : float, optional
        Map frame spine width in points. Unchanged when omitted.
    states_alpha, borders_alpha : float, optional
        Opacity of the state and country boundaries, in [0, 1]. Default 0.3.
    boundary_linestyle : str, optional
        Line style of the state and country boundaries. Default ``"-"``.
    boundary_color : str, optional
        Color of state and country boundaries. Cartopy default when omitted.
    boundary_linewidth : float, optional
        Width of state and country boundaries in points. Matplotlib default when omitted.
    boundary_zorder : float, optional
        Drawing order of the state and country boundaries. Default 3.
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
        Color of lakes and rivers. Default is Cartopy's water color.
    water_zorder : float, optional
        Drawing order of lakes and rivers. Default 2.
    land_color : str, optional
        Color of the land fill that masks the land when ``ocean`` is true and
        ``land`` is false. Default ``"#54585f"``.
    ocean_color : str, optional
        Color of the ocean fill used when ``land`` is true and ``ocean`` is
        false. Default is Cartopy's ocean color.
    background_zorder : float, optional
        Drawing order of the land and ocean fills. Default 0.
    grid_bounds_linewidth : float, optional
        Width of the ``grid_bounds`` outline in points. Default 1.
    grid_bounds_color : str, optional
        Color of the ``grid_bounds`` outline. Default ``"black"``.
    grid_bounds_zorder : float, optional
        Drawing order of the ``grid_bounds`` outline. Default 1.
    """

    coastlines: bool = option(True)
    borders: bool = option(True)
    states: bool = option(True)
    ocean: bool = option(True)
    land: bool = option(True)
    lakes: bool = option(False)
    rivers: bool = option(False)
    global_extent: bool = option(False)
    extent: tuple[float, float, float, float] | None = option()
    grid_bounds: bool = option(False)
    resolution: Literal["110m", "50m", "10m"] | None = option()
    coastline_color: str | None = option()
    coastline_linewidth: float | None = option()
    edgecolor: str | None = option()
    linewidth: float | None = option()
    states_alpha: float | None = option()
    borders_alpha: float | None = option()
    boundary_linestyle: str | None = option()
    boundary_color: str | None = option()
    boundary_linewidth: float | None = option()
    boundary_zorder: float | None = option()
    states_color: str | None = option()
    states_linestyle: str | None = option()
    states_linewidth: float | None = option()
    states_zorder: float | None = option()
    borders_color: str | None = option()
    borders_linestyle: str | None = option()
    borders_linewidth: float | None = option()
    borders_zorder: float | None = option()
    coastline_alpha: float | None = option()
    coastline_zorder: float | None = option()
    lakes_linewidth: float | None = option()
    rivers_linewidth: float | None = option()
    water_color: str | None = option()
    water_zorder: float | None = option()
    land_color: str | None = option()
    ocean_color: str | None = option()
    background_zorder: float | None = option()
    grid_bounds_linewidth: float | None = option()
    grid_bounds_color: str | None = option()
    grid_bounds_zorder: float | None = option()

    _GRID_BOUNDS = (
        "grid_bounds",
        "grid_bounds_linewidth",
        "grid_bounds_color",
        "grid_bounds_zorder",
    )

    def feature_arguments(self) -> dict[str, Any]:
        """Return the keyword arguments of :func:`~xgeo.viz.draw.add_map_features`.

        The extent (passed as ``set_extent``) and the grid-boundary fields are
        excluded, and unset fields are omitted so that the callee defaults apply.
        """
        return self.arguments(exclude=("extent", *self._GRID_BOUNDS))

    def boundary_arguments(self) -> dict[str, Any]:
        """Return the set fields of the grid-boundary outline.

        The keys are ``linewidth``, ``color`` and ``zorder``, the keyword
        arguments of :func:`~xgeo.viz.overlays.add_grid_boundary`.
        """
        names = {
            "linewidth": self.get("grid_bounds_linewidth"),
            "color": self.get("grid_bounds_color"),
            "zorder": self.get("grid_bounds_zorder"),
        }
        return {name: value for name, value in names.items() if value is not None}


@dataclass(frozen=True, slots=True)
class Threshold:
    """One value range of ``plot3d``, drawn with its own style.

    ``threshold`` of :func:`~xgeo.viz.plot3d.plot3d` is a list of these. A
    point belongs to the range when ``lo <= value < hi``, where the value is
    the variable mapped to ``"c"``. Ranges must not overlap, and values outside
    all of them are not drawn. Fields left as ``None`` fall back to the
    ``plot3d`` arguments.

    Parameters
    ----------
    name : str
        Unique label, used for the colorbar and as the key of the artist.
    lo, hi : float, optional
        Lower (inclusive) and upper (exclusive) bound; ``None`` is open.
    cmap : str or matplotlib.colors.Colormap, optional
        Colormap of the range.
    vmin, vmax, center : float, optional
        Color limits and midpoint. Unset limits fall back to the bounds, then
        to the data.
    norm : matplotlib.colors.Normalize, optional
        Explicit normalization.
    alpha : float or (float, float), optional
        Opacity. For ``volume``, ``(weakest, strongest)`` or one fixed value.
    opacity : float, optional
        ``volume`` only: multiplier in [0, 1] on the opacity.
    gamma : float, optional
        ``volume`` only: above 1 makes weak values fainter.
    levels : int or sequence of float, optional
        ``contourf`` only: contour levels of the range.
    c : str, optional
        ``particles`` only: name of a coordinate of ``da`` that this range
        draws instead of the variable mapped to ``"c"``, for example rain water
        beside cloud water.
    kwargs : mapping, optional
        Other arguments of the Matplotlib call for this range, for example
        ``{"marker": "^"}``. Not used by ``surface`` or ``volume``.

    Examples
    --------
    >>> [Threshold("low", hi=-1, cmap="Blues_r"), Threshold("high", lo=1, cmap="Reds")]
    """

    name: str
    _: KW_ONLY
    lo: float | None = None
    hi: float | None = None
    cmap: str | Colormap | None = None
    vmin: float | None = None
    vmax: float | None = None
    center: float | None = None
    norm: Normalize | None = None
    alpha: float | tuple[float, float] | None = None
    opacity: float | None = None
    gamma: float | None = None
    levels: int | Sequence[float] | None = None
    kwargs: Mapping[str, Any] | None = None
    c: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("a threshold needs a non-empty name")
        if self.lo is not None and self.hi is not None and not self.lo < self.hi:
            raise ValueError(f"threshold {self.name!r} needs lo < hi")
        reserved = {f.name for f in fields(self)} & set(self.kwargs or {})
        if reserved:
            raise ValueError(f"set {sorted(reserved)} as fields, not in kwargs")

    def options(self) -> dict[str, Any]:
        """Return the range and the set options as one flat mapping."""
        given = {
            f.name: value
            for f in fields(self)
            if f.name not in ("name", "_", "lo", "hi", "kwargs")
            and (value := getattr(self, f.name)) is not None
        }
        return {"range": (self.lo, self.hi), **given, **(self.kwargs or {})}
