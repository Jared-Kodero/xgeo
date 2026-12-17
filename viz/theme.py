"""Map themes, global plot options and the interactive backend."""

from __future__ import annotations

import shutil
import sys
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple, Self, TypedDict, Unpack

import cartopy.crs as ccrs
import cartopy.mpl.geoaxes as cgeo
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from IPython.display import clear_output
from matplotlib import font_manager
from matplotlib.axes import Axes

from .options import ColorbarStyle, ContourLabels, Hillshade, MapFeatures, MapTicks

mpl_default_backend = matplotlib.get_backend()


mpl_backend_changed = False


def set_preview_quality():
    if "ipykernel" not in sys.modules:
        return

    import matplotlib_inline as plt_inline

    plt_inline.backend_inline.set_matplotlib_formats("retina")


def interactive_backend(interactive: bool) -> None:
    """Configure matplotlib for interactive use in Jupyter notebooks."""

    global mpl_backend_changed

    if interactive != mpl_backend_changed:
        plt.close("all")
        clear_output(wait=True)

        if interactive:
            try:
                matplotlib.use("module://ipympl.backend_nbagg")
            except Exception:  # noqa: BLE001
                matplotlib.use("nbagg")  # fallback
            mpl_backend_changed = True
        else:
            matplotlib.use(mpl_default_backend)
            set_preview_quality()
            mpl_backend_changed = False


def enable_interactive_features(ax: Axes | cgeo.GeoAxes) -> str:

    def format_coord(x: float, y: float) -> str:
        lon, lat = ccrs.PlateCarree().transform_point(
            x,
            y,
            src_crs=ax.projection,
        )

        if not np.isfinite(lon) or not np.isfinite(lat):
            return ""

        return f"lat={round(lat, 2)} lon={round(lon, 2)}"

    ax.format_coord = format_coord


type MapThemeName = Literal["default", "ncl", "ferret", "grads", "gmt"]


_HELVETICA = {"font.family": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"]}


@dataclass(frozen=True, slots=True)
class MapTheme:
    """Cartopy-only feature, tick and colorbar style presets.

    Explicit :class:`MapFeatures`, :class:`MapTicks`, and :class:`ColorbarStyle`
    values override preset fields. ``rc`` holds Matplotlib rc parameters that are
    applied only while a plot is built and drawn, then restored. No font is
    downloaded or installed: ``font.family`` is a fallback list that Matplotlib
    resolves against the installed fonts. While a plot is built the preset's
    ``rc`` overrides a global :class:`xgeo.plot.Theme`, and ``set_options(rc=...)``
    overrides the preset. The colorbar remains vertical unless set separately.
    """

    features: MapFeatures
    ticks: MapTicks | None
    colorbar: ColorbarStyle
    rc: Mapping[str, Any] = field(default_factory=dict)


_TICKS = MapTicks(direction="out", degree_symbol="°", direction_label=True)

THEMES: dict[MapThemeName, MapTheme] = {
    # The original plotting appearance, without colorbar ticks.
    "default": MapTheme(MapFeatures(), None, ColorbarStyle(ticks_visible=False)),
    # Fine gray coastlines and GeoCAT-viz style ticks on all four sides.
    "ncl": MapTheme(
        MapFeatures(
            linewidth=0.9,
            edgecolor="0.2",
            coastline_linewidth=0.55,
            coastline_color="0.35",
            boundary_linewidth=0.5,
            boundary_color="0.4",
        ),
        replace(
            _TICKS,
            minor_ticks=True,
            xminor=3,
            yminor=3,
            major_tick_length=8.0,
            major_tick_width=0.9,
            minor_tick_length=4.0,
            minor_tick_width=0.4,
            top_ticks=False,
            right_ticks=True,
        ),
        ColorbarStyle(linewidth=0.7, edgecolor="0.2", ticks_visible=False),
        _HELVETICA,
    ),
    # Ferret-inspired geographic axes and simple coastal outlines.
    "ferret": MapTheme(
        MapFeatures(
            linewidth=0.8,
            edgecolor="0.2",
            coastline_linewidth=0.7,
            coastline_color="0.2",
            borders=False,
            states=False,
        ),
        replace(
            _TICKS,
            minor_ticks=False,
            major_tick_length=5.0,
            major_tick_width=0.75,
            top_ticks=False,
            right_ticks=False,
        ),
        ColorbarStyle(linewidth=0.6, edgecolor="0.2", ticks_visible=False),
    ),
    # GrADS-inspired meteorological map outlines and axis ticks.
    "grads": MapTheme(
        MapFeatures(
            linewidth=1.0,
            edgecolor="0.1",
            coastline_linewidth=0.85,
            coastline_color="0.15",
            boundary_linewidth=0.5,
            boundary_color="0.4",
            states=False,
        ),
        replace(
            _TICKS,
            minor_ticks=False,
            major_tick_length=4.5,
            major_tick_width=0.9,
            top_ticks=False,
            right_ticks=False,
        ),
        ColorbarStyle(linewidth=0.8, edgecolor="0.1", ticks_visible=False),
    ),
    # GMT-inspired four-sided geographic annotations and ticks.
    "gmt": MapTheme(
        MapFeatures(
            linewidth=1.65,
            edgecolor="0.1",
            coastline_linewidth=0.7,
            coastline_color="0.1",
            borders=False,
            states=False,
        ),
        replace(
            _TICKS,
            minor_ticks=True,
            major_tick_length=6.0,
            major_tick_width=0.55,
            minor_tick_length=3.0,
            minor_tick_width=0.6,
            top_ticks=True,
            right_ticks=True,
            top_labels=True,
            right_labels=True,
        ),
        ColorbarStyle(linewidth=0.8, edgecolor="0.1", ticks_visible=True),
        _HELVETICA,
    ),
}


@dataclass(slots=True)
class Theme:
    """Matplotlib and seaborn theme for publication-quality figures.

    Sets figure dimensions, font scaling, line widths and optional LaTeX
    rendering to match single- or double-column journal layouts. Call
    :meth:`apply` to activate it, or use it as a context manager: the theme is
    applied on entry and the previous rc parameters are restored on exit::

        with xgeo.plot.Theme(column_width="single"):
            xgeo.plot.geoplot(da)

    Parameters
    ----------
    interactive : bool, default False
        Configure matplotlib for interactive use in Jupyter environments.
    font_scale : float, default 1.5
        Scaling factor for fonts passed to ``seaborn.set_theme``.
    line_width : float, default 1.5
        Default line width for plot elements applied via matplotlib rcParams.
    tick_direction : {"in", "out"}, default "in"
        Direction of major and minor axis ticks.
    legend_frame : bool, default False
        Whether to draw a bounding box frame around legends.
    font_size : int, optional
        Base font size for text elements.
    font_family : {"sans-serif", "serif"}, default "sans-serif"
        Matplotlib font family of all text.
    column_width : {"single", "double"}, optional
        Target journal layout width. ``"single"`` sets ``font_scale`` and
        ``line_width`` to 1 and the default figure size to 4.5 x 4 inches.
        ``"double"`` sets the default figure size to 7 x 4 inches and keeps
        ``font_scale`` and ``line_width``. The figure size is the default for
        single-axis maps; an explicit ``figsize`` takes precedence, and faceted
        maps infer their size from the domain.
    latex : bool, default False
        Enable LaTeX text rendering for all plot text via matplotlib rcParams.
        Requires a working LaTeX installation.
    palette : str, default "colorblind"
        Seaborn color palette name.
    context : {"paper", "notebook", "talk", "poster"}, default "paper"
        Seaborn plotting context affecting font sizes and element scales.
    style : {"white", "dark", "whitegrid", "darkgrid", "ticks"}, default "ticks"
        Seaborn aesthetic style.
    spine : bool, default True
        Whether to retain top and right axis spines.
    grid : bool, default False
        Whether to display background grid lines.
    rc_params : dict, optional
        Matplotlib rc parameters applied after the options above, overriding
        them where they overlap.
    """

    interactive: bool = False
    font_scale: float = 1.5
    line_width: float = 1.5
    tick_direction: Literal["in", "out"] = "in"
    legend_frame: bool = False
    font_size: int | None = None
    font_family: Literal["sans-serif", "serif"] = "sans-serif"
    column_width: Literal["single", "double"] | None = None
    latex: bool = False
    palette: Literal["pastel", "deep", "muted", "bright", "dark", "colorblind"] = (
        "colorblind"
    )
    context: Literal["paper", "notebook", "talk", "poster"] = "paper"
    style: Literal["white", "dark", "whitegrid", "darkgrid", "ticks"] = "ticks"
    spine: bool = True
    grid: bool = False
    rc_params: dict | None = None
    _rc_default: dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __enter__(self) -> Self:
        self.apply()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.reset()

    def reset(self) -> None:
        """Restore the rc parameters that were active before :meth:`apply`."""
        interactive_backend(False)
        plt.rcParams.update(self._rc_default)

    def apply(self, rc_params: dict | None = None) -> None:
        """Apply the configured plotting theme.

        Parameters
        ----------
        rc_params : dict, optional
            Matplotlib rc parameters applied last, after the configured theme
            and the ``rc_params`` given at construction.
        """

        interactive_backend(self.interactive)
        self._rc_default = dict(plt.rcParams)

        font_scale = self.font_scale
        line_width = self.line_width

        if self.column_width == "single":
            font_scale = 1
            line_width = 1
            fig_size = (4.5, 4)
        elif self.column_width == "double":
            fig_size = (7, 4)
        else:
            fig_size = None

        if self.latex and shutil.which("latex") is None:
            file_dir = Path(__file__).resolve().parent
            script = file_dir / "data" / "script" / "latex.install"
            warnings.warn(
                "LaTeX was requested but no `latex` executable was found.\n"
                + f"Run the following installation script:\n\t{script}"
            )
            self.latex = False

        rc: dict[str, object] = {
            "lines.linewidth": line_width,
            "xtick.direction": self.tick_direction,
            "ytick.direction": self.tick_direction,
            "xtick.bottom": True,
            "ytick.left": True,
            "ytick.minor.visible": True,
            "xtick.minor.visible": True,
            "savefig.dpi": 1200,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "text.usetex": self.latex,
            "svg.fonttype": "none",
            "font.family": self.font_family,
            "axes.grid": self.grid,
            "grid.linestyle": "--",
            "legend.frameon": self.legend_frame,
        }

        if not self.spine:
            rc["axes.spines.top"] = False
            rc["axes.spines.right"] = False

        if fig_size:
            rc["figure.figsize"] = fig_size

        if self.font_size:
            rc.update(
                {
                    "font.size": self.font_size,
                    "axes.titlesize": self.font_size + 1,
                    "axes.labelsize": self.font_size,
                    "axes.titlepad": self.font_size - 2,
                    "xtick.labelsize": self.font_size,
                    "ytick.labelsize": self.font_size,
                    "legend.fontsize": self.font_size,
                    "legend.title_fontsize": self.font_size,
                    "figure.titlesize": self.font_size + 2,
                    "figure.labelsize": self.font_size,
                }
            )

        if self.rc_params:
            rc.update(self.rc_params)

        if rc_params:
            rc.update(rc_params)

        sns.set_theme(
            style=self.style,
            font=self.font_family,
            context=self.context,
            font_scale=font_scale,
            palette=self.palette,
            rc=rc,
        )


class Options(TypedDict, total=False):
    """Keys accepted by :func:`set_options`."""

    map_theme: MapThemeName | MapTheme
    features: MapFeatures | None
    colorbar_style: ColorbarStyle | None
    map_ticks: MapTicks | None
    rc: Mapping[str, Any]


OPTIONS: dict[str, Any] = {
    "map_theme": "default",
    "features": None,
    "colorbar_style": None,
    "map_ticks": None,
    "rc": {},
}


class set_options:
    """Set standing plot options, globally or for a ``with`` block.

    The options are style defaults that are independent of the data. A keyword
    given in a plotting call overrides them; they override the theme preset.
    Options are read when a plot is created, so a block only affects plots
    created inside it. Used as a function, the new values stay in force until
    changed again.

    Parameters
    ----------
    map_theme : {"default", "ncl", "ferret", "grads", "gmt"} or MapTheme
        Style preset. Change a preset's font or any other rc parameter with
        ``rc`` rather than building a new :class:`MapTheme`.
    features : MapFeatures or None
        Default map features, applied over the preset.
    colorbar_style : ColorbarStyle or None
        Default colorbar styling, applied over the preset.
    map_ticks : MapTicks or None
        Default geographic ticks, applied over the preset. ``None`` keeps the
        preset's ticks.
    rc : mapping
        Matplotlib rc parameters, including the font, applied only while a plot
        is built, drawn or extended, then restored. They override the preset's
        ``rc``, which in turn overrides a global :class:`xgeo.plot.Theme`.

    Examples
    --------
    >>> xgeo.plot.set_options(map_theme="ncl")
    >>> with xgeo.plot.set_options(map_theme="ncl", rc={"font.family": "serif"}):
    ...     xgeo.plot.geoplot(da)
    """

    def __init__(self, **options: Unpack[Options]) -> None:
        self.old = {key: OPTIONS[key] for key in options}
        OPTIONS.update(options)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        OPTIONS.update(self.old)


def get_options() -> dict[str, Any]:
    """Return a copy of the options currently set by :func:`set_options`."""
    return dict(OPTIONS)


class ResolvedOptions(NamedTuple):
    """Grouped options after layering. ``None`` marks a disabled optional group."""

    colorbar_style: ColorbarStyle
    features: MapFeatures
    hillshade: Hillshade | None
    contour_labels: ContourLabels | None
    map_ticks: MapTicks | None
    rc: Mapping[str, Any]


def resolve_options(
    *,
    method: Literal[
        "default", "pcolormesh", "contourf", "contour", "imshow", "scatter"
    ],
    colorbar_style: ColorbarStyle | None,
    features: MapFeatures | None,
    hillshade: bool | Hillshade,
    clabel: bool | ContourLabels,
    map_ticks: bool | MapTicks | None,
    cbar_ticks: bool | None,
) -> ResolvedOptions:
    """Layer class defaults, the theme preset, :func:`set_options` and the call.

    Later layers win. ``map_ticks=None`` inherits the preset and the
    ``set_options`` ticks, ``False`` disables geographic ticks and ``True``
    enables them with the preset's settings or, for the default theme, the
    :class:`MapTicks` defaults. The rc parameters are those of the preset, then
    ``set_options(rc=...)``; a ``font.family`` list is cut to the installed
    families so a preference list never makes Matplotlib warn about a missing
    font.
    """
    preset = OPTIONS["map_theme"]
    if isinstance(preset, str):
        preset = THEMES[preset]
    resolved_colorbar = (
        ColorbarStyle.defaults()
        .over(preset.colorbar)
        .over(OPTIONS["colorbar_style"])
        .over(colorbar_style)
    )
    if cbar_ticks is not None:
        resolved_colorbar = replace(resolved_colorbar, ticks_visible=cbar_ticks)
    inherited_ticks = (
        None
        if preset.ticks is None and OPTIONS["map_ticks"] is None
        else MapTicks.defaults().over(preset.ticks).over(OPTIONS["map_ticks"])
    )
    if map_ticks is False:
        resolved_ticks = None
    elif map_ticks is None:
        resolved_ticks = inherited_ticks
    else:
        resolved_ticks = (inherited_ticks or MapTicks.defaults()).over(
            MapTicks.coerce(map_ticks)
        )
    contour_labels = ContourLabels.coerce(clabel)
    if contour_labels is None and method == "contour":
        contour_labels = ContourLabels()
    rc = {**preset.rc, **OPTIONS["rc"]}
    if isinstance(family := rc.get("font.family"), list):
        installed = {font.name for font in font_manager.fontManager.ttflist}
        generic = {"serif", "sans-serif", "monospace", "cursive", "fantasy"}
        rc["font.family"] = [
            name for name in family if name in installed or name in generic
        ]
    return ResolvedOptions(
        colorbar_style=resolved_colorbar,
        features=MapFeatures.defaults()
        .over(preset.features)
        .over(OPTIONS["features"])
        .over(features),
        hillshade=Hillshade.coerce(hillshade),
        contour_labels=contour_labels,
        map_ticks=resolved_ticks,
        rc=rc,
    )
