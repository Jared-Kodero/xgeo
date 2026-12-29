"""xgeo: geospatial analysis, plotting, and storage for climate data.

The top level holds only the light shared utilities: ``LockedLogger``,
``LockFile``, ``locked_print``, ``exclude_key`` and
``nproc``. Everything else is reached through its module:

- ``plot``      Cartopy map plotting. Entry point :func:`xgeo.plot.geoplot`.
                Standing style defaults: :func:`xgeo.plot.set_options`.
                The layers ``Field``, ``VectorField``, ``Significance`` and
                ``GridBoundary``, the option groups ``Hillshade``,
                ``MapFeatures``, ``MapTicks``, ``ColorbarStyle``,
                ``ContourLabels`` and ``MapTheme``, and ``Theme`` live here.
- ``cmaps``     Colormap registry spanning local IPCC tables, matplotlib,
  and cmocean.
- ``xr_utils``  Geospatial operations on xarray objects: ``regrid``, ``mask``,
  ``fillgaps``, ``sel_transect``, ``wrap_lon``, ``add_cyclic_point``,
  ``add_local_solar_time`` and ``SetupDask``.
- ``xnpy``      Memory-mapped array storage: ``save``, ``open_dataset``,
  ``open_dataframe`` and ``load_array``.
- ``grib_io``   GRIB input and output: ``open_grib``, ``save_grib`` and
  ``get_grib_codes``.
- ``stats``     Trends, correlations, and difference-of-means testing.
- ``preprocess``  Dataset-specific preprocessing (ERA5, IMERG, CMORPH, GPCP).
- ``calc``      Derived meteorological quantities (needs MetPy).
- ``operator``  The standard operators plus common transformations.
- ``climtools`` Process utilities, including ``SharedMemoryObject``.

Serial NetCDF output uses xarray's native ``to_netcdf`` method.

Two access patterns are supported and are equivalent::

    import xgeo as xg
    xg.plot.geoplot(da, method="contourf")

    import xgeo
    da.xgeo.plot.geoplot(method="contourf")

Importing the package registers the ``.xgeo`` accessor on
``xarray.DataArray`` and ``xarray.Dataset`` and, inside a Jupyter
kernel, applies the widget CSS fix and switches inline figures to retina
resolution.

Submodules and heavy libraries are declared with ``lazy import`` (PEP 810), so
each one loads on first use. A missing dependency therefore raises at first use.
Regridding requires ``xesmf`` and ``calc`` requires ``metpy``.
"""

from __future__ import annotations

import warnings

import cf_xarray  # noqa: F401  registers the .cf accessor
import cmocean  # noqa: F401  registers the cmo.* colormaps
import seaborn  # noqa: F401  registers rocket, mako and the other seaborn colormaps
import xarray  # must load before core.climtools (circular import)

from .core.accessors import fix_xarray
from .core.climtools import (
    LockedLogger,
    LockFile,
    apply_widget_css,
    exclude_key,
    locked_print,
    nproc,
    set_preview_quality,
)
lazy from .core import (
    calc,
    climtools,
    grib_io,
    operator,
    preprocess,
    stats,
    xnpy,
    xr_utils,
)
lazy from .viz import cmaps, plot

warnings.filterwarnings("ignore")
warnings.filterwarnings("always", module=r"xgeo\..*")

#: Light shared utilities and the public submodules.
__all__ = [
    "LockFile",
    "LockedLogger",
    "calc",
    "climtools",
    "cmaps",
    "exclude_key",
    "grib_io",
    "locked_print",
    "nproc",
    "operator",
    "plot",
    "preprocess",
    "stats",
    "xnpy",
    "xr_utils",
]


try:
    fix_xarray()
except Exception:
    ...

apply_widget_css()
set_preview_quality()
xarray.set_options(display_expand_attrs=False)
