"""PyVista volume rendering of a gridded 3D field in an xarray object."""

import re
import sys
from copy import copy
from pathlib import Path
from typing import Any

import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.font_manager import findfont
from matplotlib.ticker import MaxNLocator
from shapely import box, get_coordinates, get_parts

from ..core.xr_utils import wrap_lon
from .colorbar import make_scalar_formatter
from .options import MapFeatures, Threshold
from .overlays import VectorField, normalize_subsample


def axis_label(array: xr.DataArray, name: str, units: str | None = None) -> str:
    """Long name (or name) of a variable, with its units."""
    text = array.attrs.get("long_name", name)
    units = units or array.attrs.get("units")
    return f"{text} ({pretty_units(units)})" if units else text


def pretty_units(units: str) -> str:
    """Units with ``**-1`` style exponents as superscripts."""
    digits = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return re.sub(r"\*\*(-?\d+)", lambda m: m[1].translate(digits), units)


def magnitude_label(u: xr.DataArray, v: xr.DataArray, units: str | None = None) -> str:
    """Label of the magnitude of (u, v), from their long_name and units."""
    first, second = (a.attrs.get("long_name", "") for a in (u, v))
    if first and first == second:
        text = first
    else:
        shared = [
            w
            for w in first.split()
            if w in second.split() and w not in ("component", "of")
        ]
        text = " ".join([*shared, "magnitude"])
    units = units or u.attrs.get("units")
    return f"{text} ({pretty_units(units)})" if units else text


def scalar_bar_format(
    clim: tuple[float, float], n_labels: int
) -> tuple[float, str, str]:
    """Display factor, label format and title suffix, as on a geoplot colorbar."""
    ticks = np.linspace(*clim, n_labels)
    formatter = make_scalar_formatter((-3, 3), use_math_text=False, use_offset=False)
    formatter.create_dummy_axis()
    formatter.axis.set_view_interval(*clim)
    formatter.set_locs(ticks)
    decimals = max(len(formatter(t).partition(".")[2]) for t in ticks)
    exponent = int(formatter.get_offset().replace("\N{MINUS SIGN}", "-")[2:] or 0)
    suffix = f" [{pretty_units(f'×10**{exponent}')}]" if exponent else ""
    return 10.0**-exponent, f"{{:.{decimals}f}}", suffix


def get_variable(data: xr.DataArray | xr.Dataset, name: str) -> xr.DataArray:
    """Variable, coordinate or dimension of data."""
    if isinstance(data, xr.DataArray) and name == data.name:
        return data
    return data[name]


def transfer_function(
    threshold: list[Threshold], clim: tuple[float, float]
) -> tuple[ListedColormap, np.ndarray]:
    """Colormap and opacity (0 to 255) over clim; values outside all ranges are clear."""
    values = np.linspace(*clim, 256)
    colors, opacity = np.ones((256, 4)), np.zeros(256)
    for t in threshold:
        lo = clim[0] if t.lo is None else t.lo
        hi = clim[1] if t.hi is None else t.hi
        inside = (values >= lo) & (values <= hi)
        unit = (values[inside] - lo) / (hi - lo)
        vmin = lo if t.vmin is None else t.vmin
        vmax = hi if t.vmax is None else t.vmax
        if t.norm is not None:
            norm = copy(t.norm)
        elif t.center is not None:
            norm = TwoSlopeNorm(t.center, vmin, vmax)
        else:
            norm = Normalize(vmin, vmax)
        colors[inside] = plt.get_cmap(t.cmap)(norm(values[inside]))
        strength = 1 - unit if hi <= 0 else unit
        opacity[inside] = (
            255 * (1 if t.opacity is None else t.opacity) * strength ** (t.gamma or 1)
        )
    return ListedColormap(colors), opacity


def plot3d(
    data: xr.DataArray | xr.Dataset,
    mapping: dict[str, str],
    outfile: str | Path,
    *,
    threshold: list[Threshold],
    clim: tuple[float, float],
    units: str | None = None,
    colorbar_label: str | None = None,
    quiver: VectorField | tuple[xr.DataArray, xr.DataArray] | None = None,
    view: tuple[float, float] = (27, -62),
    zoom: float = 1.0,
    invert_z: bool | None = None,
    geographic: bool = True,
    features: MapFeatures | None = None,
    title: str = "",
    size: tuple[int, int] = (1500, 1150),
    dpi: int = 300,
    spine_width: float = 3.0,
    display_inline: bool = True,
) -> Path:
    """Volume render a 3D field with PyVista and save it as a PNG.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        One time step.
    mapping : dict
        Names of the 1D "x", "y", "z" dimensions and the 3D field "c".
    outfile : str or Path
        Output PNG.
    threshold : list of Threshold
        Visible value ranges of "c", each with its cmap, opacity and gamma.
        Values outside all ranges are transparent.
    clim : (float, float)
        Color limits of "c".
    units : str, optional
        Units of "c" in the colorbar label. Taken from its attributes when omitted.
    colorbar_label : str, optional
        Explicit colorbar label. Built from the ``long_name`` and units of "c"
        when omitted.
    quiver : VectorField or (u, v) tuple, optional
        Horizontal arrows, passed like ``vectors`` in :func:`geoplot`. Arrows
        are drawn on every z level present in u and v. ``subsample``, ``cmap``,
        ``vmin``, ``vmax`` and ``key_units`` of a :class:`VectorField` are used.
        The colorbar label comes from the ``long_name`` and ``units`` of u and
        v; ``key_units`` overrides the units.
    view : (float, float)
        Camera elevation and azimuth in degrees.
    zoom : float
        Values above 1 move the camera in.
    invert_z : bool, optional
        By default True when z has positive="down" or pressure units.
    geographic : bool
        x and y are longitude and latitude in degrees: scale the box by
        cos(latitude) and draw coastlines. Longitudes in 0 to 360 are wrapped
        to -180 to 180, unless the domain crosses the dateline.
    features : MapFeatures, optional
        Coastlines, states, borders, lakes and rivers, their resolution, colors
        and line widths, as in :func:`geoplot`. By default coastlines and states
        are drawn in gray at 50m. Fills and line styles do not apply.
    dpi : int
        Resolution. ``size`` is in pixels at 300 dpi and scales with it.
    spine_width : float
        Line width of the three labelled axes, in pixels at 300 dpi. Tick marks and the
        wall grid, which is drawn at the tick values, are thinner.
    display_inline : bool
        Show the image when running in Jupyter.

    Returns
    -------
    pathlib.Path
        The saved PNG.
    """
    import pyvista as pv

    font_file = findfont("DejaVu Sans")
    size = (round(size[0] * dpi / 300), round(size[1] * dpi / 300))
    scale = min(size[0] / 1500, size[1] / 1150)
    x, y, z, c = (get_variable(data, mapping[k]) for k in "xyzc")
    if invert_z is None:
        invert_z = z.attrs.get("positive") == "down" or z.attrs.get(
            "units", ""
        ).lower() in ("pa", "hpa", "mb", "mbar", "millibars")
    dims = [mapping[k] for k in "xyz"]
    arrows_of = VectorField.coerce(quiver)
    u, v = (None, None) if arrows_of is None else (arrows_of.u, arrows_of.v)
    lon = c[dims[0]].values
    wrapped = (lon + 180) % 360 - 180
    # Wrapping a domain that crosses the dateline would split it across the globe.
    if geographic and lon.max() > 180 and np.ptp(wrapped) <= np.ptp(lon):
        c = wrap_lon(c, lon=dims[0])
        if arrows_of is not None:
            u, v = (wrap_lon(a, lon=dims[0]) for a in (u, v))
    c = c.sortby(dims).transpose(*dims)
    lims = [(float(c[d].min()), float(c[d].max())) for d in dims]
    fine = c.interp(
        {d: np.linspace(*lim, n) for d, lim, n in zip(dims, lims, (240, 200, 130))}
    )
    if invert_z:
        fine = fine.isel({dims[2]: slice(None, None, -1)})

    (x0, x1), (y0, y1), (z0, z1) = lims
    X = 1.25
    stretch = np.cos(np.radians((y0 + y1) / 2)) if geographic else 1
    Y = X * (y1 - y0) / ((x1 - x0) * stretch)
    Z = 0.72
    size_box = np.array([X, Y, Z])

    def place(px: Any, py: Any, pz: Any) -> np.ndarray:
        h = (z1 - pz) if invert_z else (pz - z0)
        return np.column_stack(
            np.broadcast_arrays(
                (px - x0) / (x1 - x0) * X, (py - y0) / (y1 - y0) * Y, h / (z1 - z0) * Z
            )
        )

    grid = pv.ImageData(
        dimensions=fine.shape, spacing=size_box / (np.array(fine.shape) - 1)
    )
    factor, fmt, suffix = scalar_bar_format(clim, 5)
    grid["c"] = factor * fine.fillna(0).values.ravel(order="F")

    pl = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    pl.set_background("white")
    cmap, opacity = transfer_function(threshold, clim)
    volume = pl.add_volume(
        grid,
        cmap=cmap,
        clim=(factor * clim[0], factor * clim[1]),
        opacity=opacity,
        opacity_unit_distance=0.028,
        shade=True,
        ambient=0.4,
        diffuse=0.75,
        specular=0.25,
        scalar_bar_args={
            "title": f"{colorbar_label or axis_label(c, mapping['c'], units)}{suffix}\n",
            "vertical": False,
            "position_x": 0.02,
            "position_y": 0.015,
            "width": 0.2,
            "height": 0.085,
            "color": "#222222",
            "n_labels": 5,
            "fmt": fmt,
            "title_font_size": round(16 * scale),
            "label_font_size": round(15 * scale),
        },
    )
    volume.prop.interpolation_type = "linear"

    walls = [
        ((X / 2, Y / 2, 0), (0, 0, 1), X, Y),
        ((X / 2, Y, Z / 2), (0, 1, 0), Z, X),
        ((0, Y / 2, Z / 2), (1, 0, 0), Z, Y),
    ]
    for center, normal, i, j in walls:
        plane = pv.Plane(
            center=center,
            direction=normal,
            i_size=i,
            j_size=j,
            i_resolution=14,
            j_resolution=14,
        )
        pl.add_mesh(plane, color="#f4f4f4", lighting=False)
    if geographic:
        gray = "#7a7a7a"
        style = MapFeatures(
            coastlines=True,
            states=True,
            borders=False,
            lakes=False,
            rivers=False,
            resolution="50m",
            coastline_color=gray,
            boundary_color=gray,
            water_color=gray,
        ).over(features)
        get = style.get
        layers = [
            (
                get("coastlines"),
                cfeature.COASTLINE,
                get("coastline_color"),
                get("coastline_linewidth"),
                get("coastline_alpha"),
            ),
            *(
                (
                    get(kind),
                    feature,
                    get(f"{kind}_color") or get("boundary_color"),
                    get(f"{kind}_linewidth") or get("boundary_linewidth"),
                    get(f"{kind}_alpha"),
                )
                for kind, feature in (
                    ("states", cfeature.STATES),
                    ("borders", cfeature.BORDERS),
                )
            ),
            *(
                (get(kind), feature, get("water_color"), get(f"{kind}_linewidth"), None)
                for kind, feature in (
                    ("lakes", cfeature.LAKES),
                    ("rivers", cfeature.RIVERS),
                )
            ),
        ]
        for show, feature, color, width, alpha in layers:
            if not show:
                continue
            for geom in feature.with_scale(get("resolution") or "50m").geometries():
                for part in get_parts(
                    geom.boundary if "Polygon" in geom.geom_type else geom
                ):
                    # The second copy covers domains that extend past the dateline.
                    for shift in (0, 360):
                        clip = box(x0 - shift, y0, x1 - shift, y1)
                        for line in get_parts(part.intersection(clip)):
                            xy = get_coordinates(line)
                            if len(xy) > 1:
                                pts = place(
                                    xy[:, 0] + shift, xy[:, 1], z1 if invert_z else z0
                                )
                                pts[:, 2] = 0.003
                                pl.add_mesh(
                                    pv.lines_from_points(pts),
                                    color=color,
                                    opacity=1 if alpha is None else alpha,
                                    line_width=(width or 1) * scale,
                                    lighting=False,
                                )

    if arrows_of is not None:
        u, v = (a if dims[2] in a.dims else a.expand_dims(dims[2]) for a in (u, v))
        x_step, y_step = normalize_subsample(arrows_of.subsample)
        sample = xr.Dataset({"u": u, "v": v}).isel(
            {dims[0]: slice(None, None, x_step), dims[1]: slice(None, None, y_step)}
        )
        flat = sample.stack(point=dims)
        px, py, pz = (flat[d].values for d in dims)
        uu, vv = flat.u.values, flat.v.values
        magnitude = np.hypot(uu, vv)
        vmin = 0.0 if arrows_of.vmin is None else arrows_of.vmin
        vmax = float(np.hypot(u, v).max()) if arrows_of.vmax is None else arrows_of.vmax
        direction = np.column_stack(
            [
                uu / ((x1 - x0) * (np.cos(np.radians(py)) if geographic else 1)) * X,
                vv / (y1 - y0) * Y,
                0 * uu,
            ]
        )
        direction /= np.linalg.norm(direction, axis=1, keepdims=True).clip(1e-12)
        cloud = pv.PolyData(place(px, py, pz))
        cloud["direction"] = direction
        cloud["length"] = 0.085 * magnitude / vmax
        factor, fmt, suffix = scalar_bar_format((vmin, vmax), 4)
        cloud["magnitude"] = factor * magnitude
        arrows = cloud.glyph(
            orient="direction",
            scale="length",
            geom=pv.Arrow(tip_length=0.38, tip_radius=0.17, shaft_radius=0.055),
        )
        pl.add_mesh(
            arrows,
            scalars="magnitude",
            cmap=arrows_of.cmap or "viridis",
            clim=(factor * vmin, factor * vmax),
            lighting=False,
            scalar_bar_args={
                "title": f"{magnitude_label(u, v, arrows_of.key_units)}{suffix}\n",
                "vertical": False,
                "position_x": 0.02,
                "position_y": 0.13,
                "width": 0.2,
                "height": 0.085,
                "color": "#222222",
                "n_labels": 4,
                "fmt": fmt,
                "title_font_size": round(16 * scale),
                "label_font_size": round(15 * scale),
            },
        )

    def labels(points: np.ndarray, text: list[str], font: int = 19) -> None:
        pl.add_point_labels(
            points,
            text,
            font_size=round(font * scale),
            font_file=font_file,
            bold=False,
            text_color="#222222",
            shape=None,
            show_points=False,
            always_visible=True,
            justification_horizontal="center",
            justification_vertical="center",
        )

    def ticks(lo: float, hi: float) -> np.ndarray:
        t = MaxNLocator(10, steps=[1, 2, 5, 10]).tick_values(lo, hi)
        return t[(t >= lo) & (t <= hi)]

    bottom = z1 if invert_z else z0
    tx, ty, tz = ticks(x0, x1), ticks(y0, y1), ticks(z0, z1)
    ty = ty[ty < y1]  # the corner label would collide with the lowest z tick
    labels(place(tx, y0, bottom) + [0, -0.09, 0], [f"{v:g}" for v in tx])
    labels(place(x1, ty, bottom) + [0.12, 0, 0], [f"{v:g}" for v in ty])
    labels(place(x1, y1, tz) + [0.08, 0.02, 0.012], [f"{v:g}" for v in tz])
    labels(
        np.array(
            [[X / 2, -0.25, 0], [X + 0.32, Y / 2, 0], [X + 0.12, Y + 0.08, Z + 0.12]]
        ),
        [axis_label(a, mapping[k]) for k, a in zip("xyz", (x, y, z))],
        20,
    )
    top = z0 if invert_z else z1
    grid_lines = [
        *((place(v, y0, bottom)[0], place(v, y1, bottom)[0]) for v in tx),
        *((place(x0, v, bottom)[0], place(x1, v, bottom)[0]) for v in ty),
        *((place(v, y1, bottom)[0], place(v, y1, top)[0]) for v in tx),
        *((place(x0, y1, v)[0], place(x1, y1, v)[0]) for v in tz),
        *((place(x0, v, bottom)[0], place(x0, v, top)[0]) for v in ty),
        *((place(x0, y0, v)[0], place(x0, y1, v)[0]) for v in tz),
    ]
    tick_marks = [
        *(
            (place(v, y0, bottom)[0], place(v, y0, bottom)[0] + [0, -0.03, 0])
            for v in tx
        ),
        *(
            (place(x1, v, bottom)[0], place(x1, v, bottom)[0] + [0.03, 0, 0])
            for v in ty
        ),
        *((place(x1, y1, v)[0], place(x1, y1, v)[0] + [0.03, 0, 0]) for v in tz),
    ]
    for lines, color, width in (
        (grid_lines, "#dcdcdc", scale),
        (tick_marks, "#333333", 1.5 * scale),
        (
            [((0, 0, 0), (X, 0, 0)), ((X, 0, 0), (X, Y, 0)), ((X, Y, 0), (X, Y, Z))],
            "#333333",
            spine_width * scale,
        ),
    ):
        for a, b in lines:
            pl.add_mesh(pv.Line(a, b), color=color, line_width=width, lighting=False)
    pl.add_text(
        title,
        position="upper_edge",
        font_size=round(15 * scale),
        color="#222222",
        font_file=font_file,
    )
    for bar in pl.scalar_bars.values():
        for text in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
            text.SetFontFamily(4)  # VTK_FONT_FILE
            text.SetFontFile(font_file)
            text.SetBold(False)

    elev, azim = np.radians(view)
    focus = size_box / 2 + [0.08, 0, -0.03]
    eye = 4.6 * np.array(
        [np.cos(elev) * np.cos(azim), np.cos(elev) * np.sin(azim), np.sin(elev)]
    )
    pl.camera_position = [focus + eye, focus, (0, 0, 1)]
    pl.camera.view_angle = 27 / zoom
    pl.screenshot(outfile)
    pl.close()
    if display_inline and "ipykernel" in sys.modules:
        from IPython.display import Image, display

        display(Image(filename=outfile))
    return Path(outfile)
