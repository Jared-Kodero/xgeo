"""Public plotting namespace, exposed as ``xgeo.plot``.

The implementation is grouped by topic into sibling modules; this file only
re-exports the public API.
"""

from __future__ import annotations

from .animate import Animate, animate
from .animate3d import Animate3D, animate3d
from .colorbar import colorbar, resolve_cmap_params
from .draw import Field, create_figure
from .geoplot import GeoPlot, geoplot
from .options import (
    ColorbarStyle,
    ContourLabels,
    Hillshade,
    Layer,
    MapFeatures,
    MapTicks,
    Threshold,
)
from .overlays import (
    GridBoundary,
    Significance,
    VectorField,
    plot_quiver,
    plot_significance,
)
from .plot3d import plot3d
from .theme import MapTheme, Theme, get_options, set_options, set_preview_quality

__all__ = [
    "Animate",
    "Animate3D",
    "ColorbarStyle",
    "ContourLabels",
    "Field",
    "GeoPlot",
    "GridBoundary",
    "Hillshade",
    "Layer",
    "MapFeatures",
    "MapTheme",
    "MapTicks",
    "Significance",
    "Theme",
    "Threshold",
    "VectorField",
    "animate",
    "animate3d",
    "colorbar",
    "create_figure",
    "geoplot",
    "get_options",
    "plot3d",
    "plot_quiver",
    "plot_significance",
    "resolve_cmap_params",
    "set_options",
]

set_preview_quality()
