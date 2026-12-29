"""Stateful Cartopy plot container and the ``geoplot`` entry point."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import cartopy.crs as ccrs
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.artist import Artist
from matplotlib.cm import ScalarMappable
from matplotlib.contour import QuadContourSet

from ..core.xr_utils import add_cyclic_point, wrap_lon
from .colorbar import colorbar as make_colorbar
from .colorbar import resolve_cmap_params
from .draw import (
    AxesType,
    ScalarPrimitive,
    add_contour_labels,
    add_map_features,
    add_xy_ticks,
    clip_grid,
    create_figure,
    facet_layout,
    get_projection,
    plot_field,
    selector_title,
)
from .options import (
    ColorbarStyle,
    ContourLabels,
    Hillshade,
    Layer,
    MapFeatures,
    MapTicks,
)
from .overlays import Significance, VectorField, add_grid_boundary
from .theme import (
    enable_interactive_features,
    interactive_backend,
    resolve_options,
)
from .utils import norm_input, select_facet

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping, Sequence
    from typing import Any, Self

    from matplotlib.colorbar import Colorbar
    from matplotlib.colors import Colormap, Normalize
    from matplotlib.quiver import Quiver, QuiverKey
    from matplotlib.text import Text


class GeoPlot:
    """Container and controller for a scalar Cartopy map.

    Create it with :func:`geoplot`, which documents every argument. ``GeoPlot``
    owns normalized input data, figure construction, scalar rendering and all
    returned Matplotlib primitives; layers are added with :meth:`add`.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Figure containing the plot.
    axes : matplotlib.axes.Axes or numpy.ndarray
        Single map axis or facet-axis array.
    artist : matplotlib primitive or list
        Base scalar primitive or one primitive per facet.
    colorbar : matplotlib.colorbar.Colorbar or None
        Base or most recently added colorbar.
    quiver : matplotlib.quiver.Quiver, list, or None
        Most recently added vector primitive or primitives.
    quiver_key : matplotlib.quiver.QuiverKey or None
        Shared vector key.
    layers : list of dict
        Registered layers in drawing order.

    See Also
    --------
    set_options : Standing map theme, features, colorbar and rc defaults.
    """

    def __init__(
        self,
        da: xr.DataArray,
        *,
        x: str | None = None,
        y: str | None = None,
        col: str | None = None,
        row: str | None = None,
        col_wrap: int | None = None,
        figsize: tuple[float, float] | None = None,
        sharex: bool = True,
        sharey: bool = True,
        interactive: bool = False,
        method: Literal[
            "default", "pcolormesh", "contourf", "contour", "imshow", "scatter"
        ] = "default",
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
        | None = None,
        cmap: str | Colormap | None = None,
        norm: Normalize | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        units: str | None = None,
        levels: int | Sequence[float] | np.ndarray | None = None,
        extend: Literal["neither", "both", "min", "max"] | None = None,
        robust: bool = False,
        symmetrical: bool = False,
        zero_white: bool = False,
        rasterized: bool = False,
        title: str | dict | None = None,
        colorbar: bool = True,
        colorbar_label: str | None = None,
        colorbar_orientation: Literal["vertical", "horizontal"] | None = None,
        colorbar_style: ColorbarStyle | None = None,
        features: MapFeatures | None = None,
        map_ticks: bool | MapTicks | None = None,
        cbar_ticks: bool | None = None,
        significance: Significance | xr.DataArray | None = None,
        vectors: VectorField | tuple[xr.DataArray, xr.DataArray] | None = None,
        clabel: bool | ContourLabels = False,
        hillshade: bool | Hillshade = False,
        cyclic: bool = False,
        **kwargs: Any,
    ) -> None:

        interactive_backend(interactive)

        options = resolve_options(
            method=method,
            colorbar_style=colorbar_style,
            features=features,
            hillshade=hillshade,
            clabel=clabel,
            map_ticks=map_ticks,
            cbar_ticks=cbar_ticks,
        )
        significance = Significance.coerce(significance)
        vectors = VectorField.coerce(vectors)
        #: rc parameters of the map theme. Every method that draws or adds a layer
        #: runs under ``plt.rc_context(self.rc)``, so a later colorbar or quiver key
        #: matches the plot even after ``set_options`` has changed.
        self.rc: Mapping[str, Any] = options.rc
        with plt.rc_context(self.rc):
            style = options.colorbar_style
            style = replace(style, drawedges=method == "contourf" or style.drawedges)
            map_options = options.features
            title = (
                {"label": title or ""}
                if title is None or isinstance(title, str)
                else dict(title)
            )
            label = title.pop("label", "")

            self.data, self.x, self.y, self.col, self.row = norm_input(
                da,
                x=x,
                y=y,
                col=col,
                row=row,
                col_wrap=col_wrap,
                cyclic=cyclic,
            )
            self.method = method
            self.cyclic = cyclic
            self.projection_object, self.projection = get_projection(
                projection,
                self.data[self.x],
                self.data[self.y],
            )
            self.layers: list[dict[str, Any]] = []
            self.map_features: list[Artist] = []
            self.contour_labels: list[Text] | list[list[Text]] = []
            self.colorbar: Colorbar | None = None
            self.quiver: Quiver | list[Quiver] | None = None
            self.quiver_key: QuiverKey | None = None
            #: Colorbar styling; ``add_colorbar`` starts from these fields.
            self.colorbar_style: ColorbarStyle = style
            self.grid: xr.Dataset = self.data.coords.to_dataset()[[self.x, self.y]]
            if map_options.extent is not None:
                self.grid = clip_grid(self.grid, self.x, self.y, map_options.extent)

            cmap_params = resolve_cmap_params(
                vmin,
                vmax,
                levels,
                cmap,
                self.data,
                robust=robust,
                extend=extend,
                norm=norm,
                symmetrical=symmetrical,
                zero_white=zero_white,
                discrete=style.drawedges and method != "contourf",
            )
            self.vmin = cmap_params.vmin
            self.vmax = cmap_params.vmax
            self.levels = cmap_params.levels
            self.cmap = cmap_params.cmap
            self.norm = cmap_params.norm
            self.extend = cmap_params.extend
            self.zero_white = zero_white

            # An explicit norm owns the color limits.
            if self.norm is not None:
                self.vmin = self.norm.vmin
                self.vmax = self.norm.vmax

            if self.is_faceted:
                self.figure, self.axes, self.panels = facet_layout(
                    self.data,
                    x=self.x,
                    y=self.y,
                    col=self.col,
                    row=self.row,
                    col_wrap=col_wrap,
                    projection=self.projection_object,
                    figsize=figsize,
                    sharex=sharex,
                    sharey=sharey,
                )
            else:
                self.figure, axes_array = create_figure(
                    projection=self.projection_object,
                    figsize=figsize,
                    nrows=1,
                    ncols=1,
                    squeeze=False,
                )
                self.axes = axes_array[0, 0]
                self.panels = [(self.axes, {})]

            artists: list[ScalarPrimitive] = []
            labels: list[list[Text]] = []
            for index, (axis, selector) in enumerate(self.panels):
                self.map_features += add_map_features(
                    self.figure,
                    axis,
                    set_extent=map_options.extent,
                    **map_options.feature_arguments(),
                )
                if options.map_ticks is not None:
                    add_xy_ticks(
                        self.figure,
                        axis,
                        self.grid,
                        x=self.x,
                        y=self.y,
                        **(
                            {
                                "bottom_labels": not (
                                    sharex
                                    and index + self.axes.shape[1] < len(self.panels)
                                ),
                                "left_labels": not (
                                    sharey and index % self.axes.shape[1]
                                ),
                            }
                            if self.is_faceted
                            else {}
                        ),
                        **options.map_ticks.tick_arguments(),
                    )
                artist = plot_field(
                    method,
                    select_facet(self.data, selector),
                    self.figure,
                    axis,
                    x=self.x,
                    y=self.y,
                    cmap=self.cmap,
                    norm=self.norm,
                    vmin=self.vmin,
                    vmax=self.vmax,
                    levels=self.levels,
                    extend=self.extend,
                    robust=robust,
                    rasterized=rasterized,
                    hillshade=options.hillshade,
                    **kwargs,
                )
                artists.append(artist)
                if map_options.grid_bounds:
                    add_grid_boundary(
                        axis,
                        self.grid[self.x].values,
                        self.grid[self.y].values,
                        transform=ccrs.PlateCarree(),
                        **map_options.boundary_arguments(),
                    )
                if (
                    options.contour_labels is not None
                    and method == "contour"
                    and isinstance(artist, QuadContourSet)
                ):
                    labels.append(
                        add_contour_labels(
                            self.figure,
                            axis,
                            artist,
                            **options.contour_labels.arguments(),
                        )
                    )
                if self.is_faceted:
                    axis.set_title(selector_title(selector))
                else:
                    axis.set_title(label, **title)
            if self.is_faceted:
                self.figure.suptitle(label, **title)
                self.artist: ScalarPrimitive | list[ScalarPrimitive] = artists
                self.contour_labels = labels
            else:
                self.artist = artists[0]
                self.contour_labels = labels[0] if labels else []

            self.layers.append(
                {
                    "kind": method,
                    "artists": self.base_artists,
                    "labels": self.contour_labels,
                    "base": True,
                }
            )
            if significance is not None:
                self.add(significance)
            if vectors is not None:
                self.add(vectors)
            if colorbar and method != "contour":
                if colorbar_label is None:
                    long_name = str(self.data.attrs.get("long_name", "")).title()
                    inferred_units = units or self.data.attrs.get(
                        "units", self.data.name
                    )
                    colorbar_label = f"{long_name}\n[{inferred_units}]".strip()
                self.add_colorbar(
                    orientation=colorbar_orientation or "vertical",
                    label=colorbar_label,
                    extend=self.extend,
                    adjust=False,
                )

            self.figure.canvas.draw()

            if interactive:
                for ax, _ in self.iter_axes():
                    enable_interactive_features(ax)

            self.figure.canvas.draw_idle()

    @property
    def is_faceted(self) -> bool:
        """Whether the plot uses a facet layout."""
        return self.col is not None or self.row is not None

    @property
    def base_artists(self) -> list[ScalarPrimitive]:
        """Return base scalar primitives as a list.

        Returns
        -------
        list
            One element for a single-axis plot or one element per facet.
        """
        return self.artist if isinstance(self.artist, list) else [self.artist]

    @property
    def mappable(self) -> ScalarMappable:
        """Return the base primitive used for color mapping."""
        return self.base_artists[-1]

    @property
    def key_axis(self) -> AxesType:
        """Return the lowest axis in the leftmost occupied column.

        A shared quiver key is placed on this axis.
        """
        positions = [(axis.get_position(), axis) for axis, _ in self.panels]
        left = min(position.x0 for position, _ in positions)
        return min(
            (position.y0, axis)
            for position, axis in positions
            if np.isclose(position.x0, left)
        )[1]

    def iter_axes(self) -> Iterator[tuple[AxesType, dict[str, Any]]]:
        """Yield populated axes and facet selectors.

        Yields
        ------
        axis : matplotlib.axes.Axes or cartopy.mpl.geoaxes.GeoAxes
            Destination axis.
        selector : dict
            Empty for a single-axis plot or a facet selector.
        """
        yield from self.panels

    def register_layer(
        self,
        kind: str,
        artists: Sequence[Any],
        *,
        labels: Sequence[Any] | None = None,
        keys: Sequence[Any] | None = None,
    ) -> None:
        """Register the primitives of a layer and keep line contours on top.

        Parameters
        ----------
        kind : str
            Layer identifier.
        artists : sequence
            Created primitives.
        labels : sequence, optional
            Associated text labels.
        keys : sequence, optional
            Associated quiver keys.
        """
        layer: dict[str, Any] = {"kind": kind, "artists": list(artists)}
        if labels is not None:
            layer["labels"] = list(labels)
        if keys is not None:
            layer["keys"] = list(keys)
        self.layers.append(layer)
        contour_layers = [layer for layer in self.layers if layer["kind"] == "contour"]
        for number, contour_layer in enumerate(contour_layers, start=1):
            for artist in contour_layer["artists"]:
                artist.set_zorder(100.0 + number)

    def normalize(self, data: xr.DataArray) -> xr.DataArray:
        """Return ``data`` on the plot's longitude convention and cyclic point."""
        if self.x not in data.coords:
            raise ValueError(f"x coordinate {self.x!r} is not present in related input")
        if self.cyclic:
            data = add_cyclic_point(data, lon=self.x)
        return wrap_lon(data, lon=self.x)

    def add(self, layer: Layer) -> Self:
        """Draw ``layer`` on every populated axis.

        Parameters
        ----------
        layer : Layer
            :class:`Field`, :class:`VectorField`, :class:`Significance` or
            :class:`GridBoundary`.

        Returns
        -------
        GeoPlot
            This plot, to support chaining.
        """
        layer.draw(self)
        return self

    def add_colorbar(
        self,
        mappable: ScalarMappable | None = None,
        *,
        orientation: Literal["vertical", "horizontal"] = "vertical",
        label: str | None = None,
        extend: Literal["neither", "both", "min", "max"] | None = None,
        style: ColorbarStyle | None = None,
        adjust: bool = True,
    ) -> Self:
        """Add a colorbar for a scalar primitive.

        Parameters
        ----------
        mappable : matplotlib.cm.ScalarMappable, optional
            Primitive described by the colorbar. The base mappable is used when
            omitted.
        orientation : {"vertical", "horizontal"}, default "vertical"
            Colorbar orientation.
        label : str, optional
            Colorbar label.
        extend : {"neither", "both", "min", "max"}, optional
            Out-of-range extension behavior.
        style : ColorbarStyle, optional
            Styling and layout of this colorbar. Fields set here replace those
            of the plot's own ``colorbar_style``.
        adjust : bool, default True
            Call ``tight_layout`` before creating the colorbar axis.

        Returns
        -------
        GeoPlot
            This plot, to support chaining.
        """
        with plt.rc_context(self.rc):
            given = ColorbarStyle.coerce(style)
            chosen = (
                self.colorbar_style
                if given is None
                else replace(self.colorbar_style, **given.arguments())
            )
            self.colorbar = make_colorbar(
                mappable or self.mappable,
                ax=self.axes,
                fig=self.figure,
                orientation=orientation,
                subplots=self.is_faceted,
                adjust=adjust,
                pad_bottom=True if self.quiver_key is not None else None,
                extend=extend,
                label=label,
                zero_white=self.zero_white,
                **chosen.arguments(),
            )
            self.register_layer("colorbar", [self.colorbar])
            return self

    def __repr__(self) -> str:
        """Return a compact representation of stored plot state."""
        axes_count = len(list(self.iter_axes()))
        _method = f"method={self.method!r}, "
        if self.method == "default":
            _method = ""
        return (
            f"GeoPlot({_method}projection={self.projection!r}, "
            f"axes={axes_count}, layers={len(self.layers)}, "
            f"colorbar={self.colorbar is not None})"
        )


def geoplot(
    da: xr.DataArray,
    *,
    x: str | None = None,
    y: str | None = None,
    col: str | None = None,
    row: str | None = None,
    col_wrap: int | None = None,
    figsize: tuple[float, float] | None = None,
    sharex: bool = True,
    sharey: bool = True,
    interactive: bool = False,
    method: Literal[
        "default", "pcolormesh", "contourf", "contour", "imshow", "scatter"
    ] = "default",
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
    | None = None,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    units: str | None = None,
    levels: int | Sequence[float] | np.ndarray | None = None,
    extend: Literal["neither", "both", "min", "max"] | None = None,
    robust: bool = False,
    symmetrical: bool = False,
    zero_white: bool = False,
    rasterized: bool = False,
    title: str | dict | None = None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    colorbar_orientation: Literal["vertical", "horizontal"] | None = None,
    colorbar_style: ColorbarStyle | None = None,
    features: MapFeatures | None = None,
    map_ticks: bool | MapTicks | None = None,
    cbar_ticks: bool | None = None,
    significance: Significance | xr.DataArray | None = None,
    vectors: VectorField | tuple[xr.DataArray, xr.DataArray] | None = None,
    clabel: bool | ContourLabels = False,
    hillshade: bool | Hillshade = False,
    cyclic: bool = False,
    **kwargs: Any,
) -> GeoPlot:
    """Create a fully typed :class:`GeoPlot` container.

    Parameters
    ----------
    da : xarray.DataArray
        Scalar field to plot.
    x, y : str, optional
        Horizontal coordinate names.
    col, row : str, optional
        Facet dimensions.
    col_wrap : int, optional
        Maximum number of facet columns.
    figsize : tuple of float, optional
        Figure size in inches.
    sharex, sharey : bool, default True
        Share axis limits across facet panels. On PlateCarree and Mercator
        maps this also limits tick labels to the outer panels. Ignored for
        non-faceted plots.
    interactive : bool, optional
        If True, configures matplotlib for interactive use in Jupyter notebooks.
    method : {"default", "pcolormesh", "contourf", "contour", "imshow", "scatter"}
        Base scalar plotting method.
    projection : {"PlateCarree", "Mercator", "Robinson", "Mollweide", "Orthographic", "LambertConformal", "AlbersEqualArea", "Stereographic", "NorthPolarStereo", "SouthPolarStereo"}, optional
        Display projection.
    cmap, norm, vmin, vmax, units, levels, extend : optional
        Base scalar and colorbar configuration.
    robust, rasterized : bool, default False
        Base scalar rendering options.
    symmetrical : bool, default False
        Use symmetrical color limits around zero where supported.
    zero_white : bool, default False
        Centre a band on zero and colour it white on divergent scales.
    title : str or dict, optional
        Plot title. A dict holds ``label`` and keyword arguments for
        :meth:`matplotlib.axes.Axes.set_title` or :meth:`matplotlib.figure.Figure.suptitle`.
    colorbar : bool, default True
        Add a base colorbar for scalar plots other than line contours.
        Line contours use inline contour labels instead.
    colorbar_label : str, optional
        Explicit base colorbar label.
    colorbar_orientation : {"vertical", "horizontal"}, optional
        Base colorbar orientation. Vertical when omitted.
    colorbar_style : ColorbarStyle, optional
        Colorbar styling and layout; see :class:`ColorbarStyle` for all fields.
        ``powerlimits`` also sets the scientific-notation threshold of the quiver
        key unless overridden in ``vectors``.
    features : MapFeatures, optional
        Map features, extent and grid outline; see :class:`MapFeatures` for all
        fields.
    map_ticks : bool, MapTicks or None, default None
        Inherit the theme's geographic ticks; ``False`` disables them.
    cbar_ticks : bool, optional
        Show colorbar tick marks. ``None`` inherits the theme, which hides them
        for ``default`` and ``ncl``.
    significance : Significance or DataArray, optional
        Pointwise p-values drawn as significance markers. A bare
        :class:`xarray.DataArray` uses the :class:`Significance` defaults;
        styling fields are documented on :class:`Significance`.
    vectors : VectorField or (u, v) tuple, optional
        Vector components drawn as a quiver layer. A ``(u, v)`` tuple uses the
        :class:`VectorField` defaults; styling fields are documented on
        :class:`VectorField`.
    clabel : bool or ContourLabels, default False
        Label line contours. Line contours are always labelled.
        Label fields are documented on :class:`ContourLabels`.
    hillshade : bool or Hillshade, default False
        Draw grayscale relief beneath the field in the plot. ``True`` uses the
        :class:`Hillshade` defaults: azimuth 315, altitude 45, vertical
        exaggeration 1 and physical cell spacing for degree and metre grids.
        The field uses alpha 0.65 unless an explicit ``alpha`` is supplied.
        Shading is computed per facet and animation frame.
    cyclic : bool, default False
        Append a cyclic horizontal point.
    **kwargs
        Additional method-specific plotting arguments.

    Returns
    -------
    GeoPlot
        Plot container holding the figure, axes, and all primitives.

    See Also
    --------
    set_options : Standing map theme, features, colorbar and rc defaults.
    """
    kwargs0 = locals()
    kwargs1 = kwargs0.pop("kwargs")
    return GeoPlot(**kwargs0, **kwargs1)
