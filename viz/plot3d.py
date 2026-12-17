"""PyVista volume rendering of a gridded 3D field in an xarray object."""

import re
import sys
from pathlib import Path
from typing import Any

import cartopy.feature as cfeature
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.font_manager import findfont
from matplotlib.ticker import MaxNLocator
from shapely import box, get_coordinates, get_parts

from .options import Threshold


def axis_label(array: xr.DataArray, name: str) -> str:
    """Long name (or name) of a variable, with its units."""
    text = array.attrs.get("long_name", name)
    units = array.attrs.get("units")
    return f"{text} ({pretty_units(units)})" if units else text


def pretty_units(units: str) -> str:
    """Units with ``**-1`` style exponents as superscripts."""
    digits = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return re.sub(r"\*\*(-?\d+)", lambda m: m[1].translate(digits), units)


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
        colors[inside] = plt.get_cmap(t.cmap)(unit)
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
    wind_levels: tuple[float, ...] = (),
    wind_stride: int = 4,
    wind_clim: tuple[float, float] = (0, 60),
    wind_cmap: str = "viridis",
    view: tuple[float, float] = (27, -62),
    zoom: float = 1.0,
    invert_z: bool | None = None,
    geographic: bool = True,
    title: str = "",
    size: tuple[int, int] = (1500, 1150),
    dpi: int = 300,
    display_inline: bool = True,
) -> Path:
    """Volume render a 3D field with PyVista and save it as a PNG.

    Parameters
    ----------
    data : xarray.DataArray or xarray.Dataset
        One time step. Needs a Dataset when wind is drawn.
    mapping : dict
        Names of the 1D "x", "y", "z" dimensions and the 3D field "c", plus
        "u" and "v" when ``wind_levels`` is given.
    outfile : str or Path
        Output PNG.
    threshold : list of Threshold
        Visible value ranges of "c", each with its cmap, opacity and gamma.
        Values outside all ranges are transparent.
    clim : (float, float)
        Color limits of "c".
    wind_levels : tuple of float
        z levels on which to draw horizontal wind arrows. Empty draws none.
    wind_stride, wind_clim, wind_cmap
        Arrow spacing in grid points, and the speed limits and colormap.
    view : (float, float)
        Camera elevation and azimuth in degrees.
    zoom : float
        Values above 1 move the camera in.
    invert_z : bool, optional
        By default True when z has positive="down" or pressure units.
    geographic : bool
        x and y are longitude and latitude in degrees: scale the box by
        cos(latitude) and draw coastlines.
    dpi : int
        Resolution. ``size`` is in pixels at 300 dpi and scales with it.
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
    grid["c"] = fine.fillna(0).values.ravel(order="F")

    pl = pv.Plotter(off_screen=True, window_size=size, lighting="three lights")
    pl.set_background("white")
    cmap, opacity = transfer_function(threshold, clim)
    volume = pl.add_volume(
        grid,
        cmap=cmap,
        clim=clim,
        opacity=opacity,
        opacity_unit_distance=0.028,
        shade=True,
        ambient=0.4,
        diffuse=0.75,
        specular=0.25,
        scalar_bar_args={
            "title": f"{axis_label(c, mapping['c'])}\n",
            "vertical": False,
            "position_x": 0.02,
            "position_y": 0.015,
            "width": 0.2,
            "height": 0.085,
            "color": "#222222",
            "n_labels": 5,
            "fmt": "{:.1f}",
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
        pl.add_mesh(
            plane.extract_all_edges(), color="#e2e2e2", line_width=scale, lighting=False
        )
    if geographic:
        for feature in (cfeature.COASTLINE, cfeature.STATES):
            clip = box(x0, y0, x1, y1)
            for geom in feature.with_scale("50m").geometries():
                for part in get_parts(
                    geom.boundary if "Polygon" in geom.geom_type else geom
                ):
                    for line in get_parts(part.intersection(clip)):
                        xy = get_coordinates(line)
                        if len(xy) > 1:
                            pts = place(xy[:, 0], xy[:, 1], z1 if invert_z else z0)
                            pts[:, 2] = 0.003
                            pl.add_mesh(
                                pv.lines_from_points(pts),
                                color="#7a7a7a",
                                line_width=scale,
                                lighting=False,
                            )

    if wind_levels:
        u, v = (get_variable(data, mapping[k]) for k in "uv")
        step = slice(None, None, wind_stride)
        sample = xr.Dataset({"u": u, "v": v}).sel({dims[2]: list(wind_levels)})
        flat = sample.isel({dims[0]: step, dims[1]: step}).stack(point=dims)
        px, py, pz = (flat[d].values for d in dims)
        uu, vv = flat.u.values, flat.v.values
        speed = np.hypot(uu, vv)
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
        cloud["length"] = 0.085 * speed / wind_clim[1]
        cloud["speed"] = speed
        arrows = cloud.glyph(
            orient="direction",
            scale="length",
            geom=pv.Arrow(tip_length=0.38, tip_radius=0.17, shaft_radius=0.055),
        )
        units = u.attrs.get("units", "m/s")
        pl.add_mesh(
            arrows,
            scalars="speed",
            cmap=wind_cmap,
            clim=wind_clim,
            lighting=False,
            scalar_bar_args={
                "title": f"wind speed ({pretty_units(units)})\n",
                "vertical": False,
                "position_x": 0.02,
                "position_y": 0.13,
                "width": 0.2,
                "height": 0.085,
                "color": "#222222",
                "n_labels": 4,
                "fmt": "{:.0f}",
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
    for a, b in [
        ((0, 0, 0), (X, 0, 0)),
        ((X, 0, 0), (X, Y, 0)),
        ((X, Y, 0), (X, Y, Z)),
    ]:
        pl.add_mesh(pv.Line(a, b), color="#333333", line_width=scale, lighting=False)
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
