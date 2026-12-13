"""3D Matplotlib plots from an xarray.DataArray."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LogNorm, Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import map_coordinates
from skimage.measure import marching_cubes

from .options import Threshold
from .particles import sample_particles
from .theme import interactive_backend

KINDS = (
    "scatter",
    "line",
    "trisurf",
    "surface",
    "wireframe",
    "contourf",
    "voxels",
    "quiver",
    "volume",
    "isosurface",
    "particles",
)
THRESHOLD_KINDS = (
    "scatter",
    "surface",
    "contourf",
    "voxels",
    "quiver",
    "volume",
    "isosurface",
    "particles",
)
GROUP_COLOR_KEYS = ("cmap", "alpha", "vmin", "vmax", "center", "norm")


class NothingToDraw(ValueError):
    """No value of the data falls where the plot would draw it."""


def arrow_length(u, v, w, x, y, z, fraction=0.1):
    """Quiver ``length`` giving a longest arrow of ``fraction`` of its axis."""
    largest = 0.0
    for component, coordinate in ((u, x), (v, y), (w, z)):
        component = np.abs(np.asarray(component, dtype=float))
        coordinate = np.asarray(coordinate, dtype=float)
        span = np.nanmax(coordinate) - np.nanmin(coordinate)
        if span > 0 and np.isfinite(component).any():
            largest = max(largest, np.nanmax(component) / span)
    return fraction / largest if largest else 1.0


def colorbar_grid(fig, bars):
    """Colorbars in two columns right of the axes, for (mappable, label) pairs.

    The figure must leave the right quarter free. Positions are fixed, so any
    number of bars stays on the figure.
    """
    rows = (len(bars) + 1) // 2
    height = 0.8 / rows
    for index, (mappable, text) in enumerate(bars):
        row, column = divmod(index, 2)
        bottom = 0.1 + (rows - 1 - row) * height + 0.1 * height
        cax = fig.add_axes((0.79 + 0.11 * column, bottom, 0.018, 0.8 * height))
        fig.colorbar(mappable, cax=cax, label=text)


def interpolate_data(da, mapping, data, step):
    """Linearly interpolate the mapped variables to a regular (x, y, z) grid.

    Only axes that are 1D dimension coordinates of da can be resampled. A step
    of None keeps that axis, and step=None halves the finest spacing of each.
    """
    if step is not None and (np.ndim(step) != 1 or len(step) != 3):
        raise ValueError("interp_step must be (x_step, y_step, z_step)")
    targets = {}
    for index, axis in enumerate("xyz"):
        dim = mapping[axis]
        wanted = None if step is None else step[index]
        if dim not in da.dims or dim not in da.coords:
            if wanted is not None:
                raise ValueError(f'cannot interpolate "{dim}": not a dimension of da')
            continue
        if step is not None and wanted is None:
            continue
        values = np.asarray(da[dim].values, dtype=float)
        if values.size < 2:
            continue
        if wanted is None:
            wanted = np.min(np.abs(np.diff(values))) / 2
        if not wanted > 0:
            raise ValueError("interp_step values must be positive")
        lo, hi = values.min(), values.max()
        # Both end points are kept; the step is shortened if it does not divide.
        count = int(np.ceil((hi - lo) / wanted - 1e-6)) + 1
        new = np.linspace(lo, hi, count)
        targets[dim] = new[::-1] if values[0] > values[-1] else new
    if not targets:
        raise ValueError("interpolate needs x, y or z to be a dimension of da")
    out = {}
    for key, values in data.items():
        new = {d: targets[d] for d in values.dims if d in targets}
        out[key] = values.compute().interp(new) if new else values
    return out


def plot3d(
    da: xr.DataArray,
    mapping: dict,
    kind: str = "scatter",
    *,
    cmap: str = "viridis",
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = None,
    norm: Normalize | None = None,
    threshold: list[Threshold] | None = None,
    invert_z: bool = True,
    interpolate: bool = False,
    interp_step: tuple | None = None,
    colorbar: bool = True,
    ax: Axes3D | None = None,
    view: tuple = (25, -60),
    aspect: tuple | None = None,
    zoom: float = 1.0,
    proj_type: str | None = None,
    interactive: bool = False,
    title: str | None = None,
    **kwargs,
):
    """Plot a DataArray and its coordinates in 3D.

    Parameters
    ----------
    da : xarray.DataArray
        Subset or mask before calling (da.sel, da.isel, da.where).
        Points that are NaN in any mapped array are dropped (scatter,
        trisurf, quiver); NaN "c" cells are left empty (voxels, contourf).
        da.where masks the data only, not the coordinates, so it has an
        effect only if da.name is in mapping.
    mapping : dict
        Names of da (da.name), its coordinates or its dimensions. Required: "x", "y", "z".
        Optional: "c" (color), "s" (marker size, scatter only; values are
        used directly as points**2), "u", "v", "w" (quiver; da itself or coordinates of da).
    kind : str
        One of KINDS. "surface" and "wireframe" need 2D x, y, z.
        "contourf" stacks horizontal slices; "voxels" needs 1D x, y, z.
        Both require 1D x, y, z and a 3D "c".
        "volume" is a translucent point rendering of "c" (required): opacity
        grows with the strength of each value. x, y, z may be 1D coordinates
        or multidimensional (for example a 3D height). All points form one
        collection, so Matplotlib depth-sorts threshold groups together.
        Its keyword arguments are:

        alpha : (min, max) or float
            Opacity of the weakest and strongest values; a float fixes it.
            Default (0.05, 0.9) with threshold, otherwise (0, 0.9). May also
            be set per threshold group, as may "gamma".
        opacity : float
            Overall multiplier in [0, 1] on those opacities. Default 1. May
            also be set per threshold group.
        gamma : float
            Exponent on the strength; above 1 makes weak values fainter.
        upsample : int
            Linear interpolation factor per axis for a denser, smoother
            volume (1D x, y, z only). This adds no information.
        s : float
            Particle size in points**2 (or map "s"). Default 8.

        Strength is the normalized value, reversed for a threshold range that
        ends at or below zero, and the distance from the midpoint if "center"
        is set.
        "isosurface" draws surfaces of constant "c", for example a vortex,
        updraft or reflectivity boundary. x, y, z may be 1D coordinates or 3D.
        All surfaces form one collection, so they are depth-sorted together.
        Its keyword arguments are:

        levels : float or sequence of float
            Values to contour. With threshold, set them per Threshold; the
            default is the finite bounds of each range. Without threshold the
            default is halfway between the data minimum and maximum.
        alpha : float
            Opacity. By default nested surfaces grow more opaque inward.
        opacity : float
            Overall multiplier in [0, 1].
        step_size : int
            Marching-cubes stride; larger is coarser and faster.

        Without explicit color limits, the color scale spans the whole field.

        "particles" renders a cloud-like body: particles are placed at random
        inside grid cells in proportion to the field strength and darkened by
        the material between them and the light. x, y, z must be 1D
        coordinates. Nothing is added to the data, so fine structure appears
        only if the data resolve it. Shading darkens colors relative to the
        colorbar; pass shadow=0 to read values from color. Its keyword
        arguments are:

        s, alpha : float
            Marker size in points**2 and opacity of one particle.
        density : float
            Particles per whole domain volume at full strength.
        max_particles : int
        shadow : float
            Extinction toward the light; 0 disables shading.
        light : (x, y, z)
            Direction toward the light.
        ambient : float
            Brightness in full shadow, in [0, 1].
        gamma, opacity : float
            As for "volume".
        seed : int

        "quiver" draws the components in data units. Unless "length" is given,
        the longest arrow spans a tenth of an axis. Arrowheads are distorted
        when the axis ranges differ greatly; pass arrow_length_ratio=0 then.
    center : float, optional
        Value at the colormap midpoint (diverging data).
    vmin, vmax, norm : optional
        Fix these to share one color scale across panels.
    threshold : list of Threshold, optional
        Split points into ranges of their "c" value (required in mapping),
        each with its own name, style and colorbar; see
        :class:`~xgeo.viz.options.Threshold`. For THRESHOLD_KINDS only.
        Example::

            [Threshold("cold", hi=-1, cmap="Blues_r"),
             Threshold("neutral", lo=-1, hi=1, cmap="Greys", alpha=0.1),
             Threshold("warm", lo=1, cmap="Reds")]
    invert_z : bool
        Default True, so that pressure decreases upward. Pass False when z
        increases upward, for example height or echo top.
    interpolate : bool
        Linearly interpolate to a finer (or coarser) grid before plotting, for
        data that is too sparse to show structure. It adds no information, and
        missing values spread to neighboring points.
    interp_step : (x_step, y_step, z_step), optional
        New grid spacing, in the units of each coordinate, for example
        (0.05, 0.05, 25) for degrees and hPa. None for an axis keeps it. By
        default the finest spacing of each axis is halved.
    ax : Axes3D, optional
    view : (elev, azim) or (elev, azim, roll)
        Camera angles in degrees.
    zoom : float, optional
        Size of the box in the panel; below 1 leaves more room for labels.
    proj_type : {"persp", "ortho"}, optional
        Camera projection. "ortho" removes perspective foreshortening.
    interactive : bool
        Switch to the widget backend (ipympl) in Jupyter, so the figure can be
        rotated with the mouse. As in geoplot, switching backends closes open
        figures, so this cannot be combined with "ax"; for your own figure,
        run ``%matplotlib widget`` before creating it.
    aspect : (x, y, z), optional
        Relative box lengths, passed to Axes3D.set_box_aspect.
    **kwargs : passed to the Matplotlib plotting call.

    Returns
    -------
    fig, ax, artist (a list for "contourf" and for colored "quiver"; one
        collection for "volume").
        With threshold, artist is a dict keyed by the names of the ranges drawn
        (except "surface" and "volume", which are one artist).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    missing = {"x", "y", "z"} - set(mapping)
    if missing:
        raise KeyError(f"mapping lacks {sorted(missing)}")
    if kind == "quiver" and not {"u", "v", "w"} <= set(mapping):
        raise KeyError('quiver needs "u", "v", "w" in mapping')
    needs_c = ("contourf", "voxels", "volume", "isosurface", "particles")
    if kind in needs_c and "c" not in mapping:
        raise KeyError(f'{kind} needs "c" in mapping')
    if interactive and ax is not None:
        raise ValueError("interactive=True cannot be used with an existing ax")

    if threshold is not None:
        if not isinstance(threshold, (list, tuple)) or not all(
            isinstance(item, Threshold) for item in threshold
        ):
            raise TypeError("threshold must be a list of Threshold")
        names = [item.name for item in threshold]
        if len(set(names)) != len(names):
            raise ValueError(f"threshold names must be unique, got {names}")
        for item in threshold:
            opaque = ("volume", "isosurface", "particles")
            if kind not in opaque and item.opacity is not None:
                raise ValueError(f'"opacity" needs kind in {opaque}')
            if kind != "particles" and item.c is not None:
                raise ValueError('"c" needs kind="particles"')
            if kind not in ("volume", "particles") and item.gamma is not None:
                raise ValueError('"gamma" needs kind="volume" or "particles"')
            if kind not in ("contourf", "isosurface") and item.levels is not None:
                raise ValueError('"levels" needs kind="contourf" or "isosurface"')
            if kind in ("volume", "isosurface", "particles") and item.kwargs:
                raise ValueError(f'{kind} does not use Threshold "kwargs"')
        threshold = {item.name: item.options() for item in threshold}

    if threshold is not None:
        if kind not in THRESHOLD_KINDS:
            raise ValueError(f"threshold is not supported for {kind}")
        if "c" not in mapping:
            raise KeyError('threshold needs "c" in mapping')
        if not threshold:
            raise ValueError("threshold is empty")
        if "levels" in kwargs:
            raise ValueError('with threshold, set "levels" per group')

        def bounds(opts):
            lo, hi = opts["range"]
            return (-np.inf if lo is None else lo, np.inf if hi is None else hi)

        # Ranges of different variables are independent of each other.
        for name in {opts.get("c") for opts in threshold.values()}:
            spans = sorted(
                bounds(opts) for opts in threshold.values() if opts.get("c") == name
            )
            if any(a[1] > b[0] for a, b in itertools.pairwise(spans)):
                raise ValueError("threshold ranges overlap")
        if kind == "surface":
            for opts in threshold.values():
                extra = set(opts) - set(GROUP_COLOR_KEYS) - {"range"}
                if extra:
                    raise ValueError(f"surface groups do not accept {sorted(extra)}")

    def get(name):
        if name == da.name:
            return da
        if name in da.coords or name in da.dims:
            return da[name]
        raise KeyError(f"{name!r} is not da.name, a coordinate or a dimension of da")

    data = {key: get(name).reset_coords(drop=True) for key, name in mapping.items()}
    for options in (threshold or {}).values():
        if "c" in options:
            data[f"c:{options['c']}"] = get(options["c"]).reset_coords(drop=True)
    if interpolate:
        data = interpolate_data(da, mapping, data, interp_step)
    elif interp_step is not None:
        raise ValueError("interp_step needs interpolate=True")

    own_figure = ax is None
    if ax is None:
        interactive_backend(interactive)
        extra_width = 1.5 * (len(threshold) - 1) if threshold and colorbar else 0
        fig = plt.figure(figsize=(8 + extra_width, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
    else:
        fig = ax.figure

    def make_norm(values, norm=norm, vmin=vmin, vmax=vmax, center=center):
        if norm is not None:
            return norm
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise NothingToDraw("no finite values to color")
        lo = values.min() if vmin is None else vmin
        hi = values.max() if vmax is None else vmax
        if center is None:
            return Normalize(lo, hi)
        half = max(abs(hi - center), abs(center - lo)) or 1.0
        return TwoSlopeNorm(center, center - half, center + half)

    def split(values, keys=None):
        """Color groups of values; a single group without threshold.

        keys limits the groups to those threshold names.
        """
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(values)
        if threshold is None:
            cnorm = make_norm(values)
            cnorm.autoscale_None(values[finite])
            return [
                {
                    "key": None,
                    "mask": finite,
                    "cmap": plt.get_cmap(cmap),
                    "norm": cnorm,
                    "opts": {},
                    "span": (cnorm.vmin, cnorm.vmax),
                }
            ]
        groups = []
        for key, options in threshold.items():
            if keys is not None and key not in keys:
                continue
            opts = dict(options)
            lo, hi = opts.pop("range")
            mask = finite.copy()
            if lo is not None:
                mask &= values >= lo
            if hi is not None:
                mask &= values < hi
            if not mask.any():
                continue
            inside = values[mask]
            a = inside.min() if lo is None else lo
            b = inside.max() if hi is None else hi
            if kind == "isosurface":
                # A surface sits on a bound, so color against the whole field.
                a, b = values[finite].min(), values[finite].max()
            own_limits = {"vmin", "vmax", "center"} & set(opts)
            gnorm = opts.pop("norm", None if own_limits else norm)
            low = opts.pop("vmin", vmin)
            high = opts.pop("vmax", vmax)
            mid = opts.pop("center", center)
            if gnorm is None:
                gnorm = make_norm(
                    inside,
                    norm=None,
                    vmin=a if low is None else low,
                    vmax=b if high is None else high,
                    center=mid,
                )
            gnorm.autoscale_None(inside)
            groups.append(
                {
                    "key": key,
                    "mask": mask,
                    "cmap": plt.get_cmap(opts.pop("cmap", cmap)),
                    "norm": gnorm,
                    "opts": opts,
                    "span": (a, b),
                }
            )
        if not groups and keys is None:
            raise NothingToDraw("no values fall in any threshold range")
        return groups

    def scalar_mappable(group):
        return plt.cm.ScalarMappable(norm=group["norm"], cmap=group["cmap"])

    def rgba(group, values):
        alpha = group["opts"].get("alpha", kwargs.get("alpha"))
        return group["cmap"](group["norm"](values), alpha=alpha)

    mappable = None
    bars = []  # (mappable, group name)
    drawn = {}  # group name -> artist

    if kind in ("contourf", "voxels"):
        dims = []
        for key in "xyz":
            if data[key].ndim != 1:
                raise ValueError(f"{kind} needs 1D {key}")
            dims.append(data[key].dims[0])
        field = data["c"].transpose(*dims)  # (x, y, z)
        x, y, z = (np.asarray(data[k].values, dtype=float) for k in "xyz")
        values = np.asarray(field.values, dtype=float)
        groups = split(values)

        def limits(a):
            lo, hi = a.min(), a.max()
            return (lo - 0.5, hi + 0.5) if lo == hi else (lo, hi)

        if kind == "contourf":
            if x.size < 2 or y.size < 2:
                raise ValueError("contourf needs at least two points in x and y")
            levels = kwargs.pop("levels", None)
            kwargs.setdefault("alpha", 0.6)
            X, Y = np.meshgrid(x, y, indexing="ij")
            for group in groups:
                opts = {**kwargs, **group["opts"]}
                a, b = group["span"]
                if a == b:
                    a, b = a - 0.5, b + 0.5
                glevels = opts.pop("levels", levels)
                # One set of levels for every slice, also for an integer count.
                if glevels is None or np.isscalar(glevels):
                    count = 15 if glevels is None else int(glevels) + 1
                    if isinstance(group["norm"], LogNorm):
                        a = max(a, group["norm"].vmin)
                        glevels = np.geomspace(a, b, count)
                    else:
                        glevels = np.linspace(a, b, count)
                artist = []
                for k, height in enumerate(z):
                    # The whole field is passed so that adjacent groups meet
                    # without gaps; the levels restrict what is filled.
                    layer = np.ma.masked_invalid(values[:, :, k])
                    if layer.count() == 0:
                        continue
                    if threshold is not None and (
                        layer.max() < glevels[0] or layer.min() > glevels[-1]
                    ):
                        continue
                    artist.append(
                        ax.contourf(
                            X,
                            Y,
                            layer,
                            zdir="z",
                            offset=height,
                            levels=glevels,
                            cmap=group["cmap"],
                            norm=group["norm"],
                            **opts,
                        )
                    )
                drawn[group["key"]] = artist
                bars.append((scalar_mappable(group), group["key"]))
            ax.set(xlim=limits(x), ylim=limits(y), zlim=limits(z))
        else:

            def edges(a):
                if a.size == 1:
                    return np.r_[a[0] - 0.5, a[0] + 0.5]
                mid = (a[:-1] + a[1:]) / 2
                return np.r_[2 * a[0] - mid[0], mid, 2 * a[-1] - mid[-1]]

            X, Y, Z = np.meshgrid(edges(x), edges(y), edges(z), indexing="ij")
            kwargs.setdefault("shade", False)
            for group in groups:
                opts = {**kwargs, **group["opts"]}
                drawn[group["key"]] = ax.voxels(
                    X,
                    Y,
                    Z,
                    group["mask"],
                    facecolors=rgba(group, values),
                    **opts,
                )
                bars.append((scalar_mappable(group), group["key"]))
    elif kind == "isosurface":
        levels = kwargs.pop("levels", None)
        opacity = kwargs.pop("alpha", None)
        scale = kwargs.pop("opacity", 1.0)
        step_size = int(kwargs.pop("step_size", 1))
        if all(data[k].ndim == 1 for k in "xyz"):
            dims = [data[k].dims[0] for k in "xyz"]
            field = data["c"].transpose(*dims)
            axes = [np.asarray(data[k].values, dtype=float) for k in "xyz"]
            coords = np.meshgrid(*axes, indexing="ij")
        else:
            arrays = xr.broadcast(*(data[k] for k in "xyzc"))
            dims = arrays[0].dims
            coords = [np.asarray(a.transpose(*dims).values, float) for a in arrays[:3]]
            field = arrays[3].transpose(*dims)
        values = np.asarray(field.values, dtype=float)
        if values.ndim != 3 or min(values.shape) < 2:
            raise ValueError("isosurface needs 3D data with two points per axis")
        finite = np.isfinite(values)
        for coordinate in coords:
            finite &= np.isfinite(coordinate)
        groups = split(np.where(finite, values, np.nan))
        low, high = values[finite].min(), values[finite].max()
        # Missing values are excluded from the surface, not filled with data.
        filled = np.where(finite, values, low)
        coords = [np.nan_to_num(c) for c in coords]
        span = np.array([np.ptp(c[finite]) or 1.0 for c in coords])
        light = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])
        triangles, colors = [], []
        for group in groups:
            wanted = group["opts"].get("levels", levels)
            if wanted is None and threshold is not None:
                wanted = [
                    b for b in threshold[group["key"]]["range"] if b is not None
                ] or None
            if wanted is None:
                wanted = (low + high) / 2
            wanted = np.sort(np.atleast_1d(np.asarray(wanted, dtype=float)))
            # Inner surfaces of a negative feature are the most negative ones.
            if wanted[-1] <= 0:
                wanted = wanted[::-1]
            factor = group["opts"].get("opacity", scale)
            if not 0 <= factor <= 1:
                raise ValueError("opacity must be between 0 and 1")
            fixed = group["opts"].get("alpha", opacity)
            ramp = [0.85] if wanted.size == 1 else np.linspace(0.25, 0.9, wanted.size)
            used = False
            for level, alpha in zip(wanted, ramp):
                if not low < level < high:
                    continue
                try:
                    vertices, faces, *_ = marching_cubes(
                        filled,
                        level,
                        step_size=step_size,
                        mask=None if finite.all() else finite,
                        allow_degenerate=False,
                    )
                except RuntimeError, ValueError:  # the level is not crossed
                    continue
                points = np.column_stack(
                    [map_coordinates(c, vertices.T, order=1) for c in coords]
                )
                mesh = points[faces]
                scaled = mesh / span
                normal = np.cross(
                    scaled[:, 1] - scaled[:, 0], scaled[:, 2] - scaled[:, 0]
                )
                normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-30
                shade = 0.6 + 0.4 * np.abs(normal @ light)
                base = group["cmap"](group["norm"](level))
                color = np.tile(base, (len(mesh), 1))
                color[:, :3] *= shade[:, None]
                color[:, 3] = factor * (alpha if fixed is None else fixed)
                triangles.append(mesh)
                colors.append(color)
                used = True
            if used:
                bars.append((scalar_mappable(group), group["key"]))
        if not triangles:
            raise NothingToDraw("no isosurface at the requested levels")
        kwargs.setdefault("linewidths", 0)
        artist = Poly3DCollection(
            np.concatenate(triangles), facecolors=np.concatenate(colors), **kwargs
        )
        ax.add_collection3d(artist)
        ax.set(
            **{
                f"{k}lim": (c[finite].min(), c[finite].max() + (np.ptp(c[finite]) == 0))
                for k, c in zip("xyz", coords)
            }
        )
    elif kind == "particles":
        size = kwargs.pop("s", 3.2)
        base_alpha = kwargs.pop("alpha", 0.42)
        gamma = kwargs.pop("gamma", 1.0)
        scale = kwargs.pop("opacity", 1.0)
        if proj_type is None:
            proj_type = "persp"
        sampling = {
            key: kwargs.pop(key)
            for key in (
                "density",
                "max_particles",
                "shadow",
                "light",
                "ambient",
                "seed",
            )
            if key in kwargs
        }
        if any(data[k].ndim != 1 for k in "xyz") or data["c"].ndim != 3:
            raise ValueError("particles needs 3D data with 1D x, y, z coordinates")
        dims = [data[k].dims[0] for k in "xyz"]
        coords = [np.asarray(data[k].values, dtype=float) for k in "xyz"]
        # Each variable that is drawn, with the thresholds that use it.
        sources = {}
        for name, options in (threshold or {None: {}}).items():
            source = f"c:{options['c']}" if "c" in options else "c"
            sources.setdefault(source, []).append(name)
        groups = []
        for source, keys in sources.items():
            values = np.asarray(data[source].transpose(*dims).values, dtype=float)
            values = np.where(np.isfinite(values), values, np.nan)
            if not np.isfinite(values).any():
                continue
            found = split(values, keys if threshold is not None else None)
            groups += [(values, group) for group in found]
        layers = []
        for values, group in groups:
            opts = group["opts"]
            factor = opts.get("opacity", scale)
            if not 0 <= factor <= 1:
                raise ValueError("opacity must be between 0 and 1")
            bounds = (None, None)
            if threshold is not None:
                bounds = threshold[group["key"]]["range"]

            def strength(found, group=group, bounds=bounds, opts=opts):
                lo, hi = bounds
                unit = np.clip(np.ma.filled(group["norm"](found), 0), 0, 1)
                if isinstance(group["norm"], TwoSlopeNorm):
                    unit = np.abs(2 * unit - 1)
                elif hi is not None and hi <= 0:  # strongest is most negative
                    unit = 1 - unit
                inside = np.isfinite(found)
                if lo is not None:
                    inside &= found >= lo
                if hi is not None:
                    inside &= found <= hi
                return np.where(inside, unit ** opts.get("gamma", gamma), 0.0)

            def color(found, group=group):
                return group["cmap"](group["norm"](found))

            layers.append((values, strength, color, factor))
            bars.append((scalar_mappable(group), group["key"]))
        if not layers:
            raise NothingToDraw("no values fall inside the threshold ranges")
        points, rgb, factors = sample_particles(
            coords, layers, invert_z=invert_z, **sampling
        )
        if not len(points):
            raise NothingToDraw("no visible points")
        rgba = np.column_stack([rgb, base_alpha * factors])
        kwargs.setdefault("linewidths", 0)
        kwargs.setdefault("depthshade", False)
        artist = ax.scatter(*points.T, c=rgba, s=size, **kwargs)
        for key, coordinate in zip("xyz", coords):
            getattr(ax, f"set_{key}lim")(coordinate.min(), coordinate.max())
    elif kind == "volume":
        upsample = int(kwargs.pop("upsample", 1))
        opacity = kwargs.pop("alpha", None)
        gamma = kwargs.pop("gamma", 1.0)
        scale = kwargs.pop("opacity", 1.0)
        size = kwargs.pop("s", 8)
        if upsample > 1:
            if any(data[k].ndim != 1 for k in "xyz"):
                raise ValueError("upsample needs 1D x, y, z")
            dims = [data[k].dims[0] for k in "xyz"]
            field = data["c"].transpose(*dims)
            coarse = [np.asarray(data[k].values, dtype=float) for k in "xyz"]
            fine = [
                np.interp(
                    np.arange((a.size - 1) * upsample + 1) / upsample,
                    np.arange(a.size),
                    a,
                )
                for a in coarse
            ]
            # Interpolate in index space, so axes may be descending.
            interp = RegularGridInterpolator(
                [np.arange(a.size) for a in coarse],
                np.asarray(field.values, dtype=float),
            )
            index = [np.arange(f.size) / upsample for f in fine]
            values = interp(tuple(np.meshgrid(*index, indexing="ij")))
            X, Y, Z = np.meshgrid(*fine, indexing="ij")
            extra = set(data) - set("xyzc")
            if extra:
                raise ValueError(f"upsample does not support {sorted(extra)}")
        else:
            arrays = xr.broadcast(*data.values())
            dims = arrays[0].dims
            arrays = {
                k: np.asarray(v.transpose(*dims).values) for k, v in zip(data, arrays)
            }
            X, Y, Z = (arrays[k].astype(float) for k in "xyz")
            values = arrays["c"].astype(float)
            if "s" in arrays:
                size = arrays["s"]
        colors = np.zeros((*values.shape, 4))
        for group in split(values):
            mask = group["mask"]
            inside = values[mask]
            unit = np.clip(np.ma.filled(group["norm"](inside), 0.0), 0.0, 1.0)
            opts = group["opts"]
            alphas = opts.get("alpha", opacity)
            if alphas is None:
                alphas = (0.0, 0.9) if threshold is None else (0.05, 0.9)
            low, high = (alphas, alphas) if np.isscalar(alphas) else alphas
            if isinstance(group["norm"], TwoSlopeNorm):
                strength = np.abs(2 * unit - 1)
            elif threshold is not None:
                top = threshold[group["key"]]["range"][1]
                strength = 1 - unit if top is not None and top <= 0 else unit
            else:
                strength = unit
            factor = opts.get("opacity", scale)
            if not 0 <= factor <= 1:
                raise ValueError("opacity must be between 0 and 1")
            rgba_values = group["cmap"](unit)
            exponent = opts.get("gamma", gamma)
            rgba_values[:, 3] = factor * (low + (high - low) * strength**exponent)
            colors[mask] = rgba_values
            bars.append((scalar_mappable(group), group["key"]))
        visible = (colors[..., 3] > 0) & np.isfinite(X + Y + Z)
        if not visible.any():
            raise NothingToDraw("no visible points")
        if not np.isscalar(size):
            size = np.asarray(size)[visible]
        kwargs.setdefault("linewidths", 0)
        kwargs.setdefault("depthshade", False)
        artist = ax.scatter(
            X[visible], Y[visible], Z[visible], c=colors[visible], s=size, **kwargs
        )
        for key, coordinate in zip("xyz", (X, Y, Z)):
            lo, hi = np.nanmin(coordinate), np.nanmax(coordinate)
            getattr(ax, f"set_{key}lim")(lo, hi if hi > lo else lo + 1)
    else:
        arrays = xr.broadcast(*data.values())
        dims = arrays[0].dims
        arrays = {
            k: np.asarray(v.transpose(*dims).values) for k, v in zip(data, arrays)
        }

        if kind in ("surface", "wireframe"):
            X, Y, Z = (np.squeeze(arrays[k]) for k in "xyz")
            if Z.ndim != 2:
                raise ValueError(f"{kind} needs 2D data; use sel/isel")
            if kind == "wireframe":
                artist = ax.plot_wireframe(X, Y, Z, **kwargs)
            elif "c" in arrays:
                C = np.squeeze(arrays["c"]).astype(float)
                # Faces outside every group stay fully transparent.
                colors = np.zeros((*C.shape, 4))
                for group in split(C):
                    colors[group["mask"]] = rgba(group, C[group["mask"]])
                    bars.append((scalar_mappable(group), group["key"]))
                if threshold is not None:
                    kwargs.pop("alpha", None)  # already in colors
                kwargs.setdefault("rstride", 1)
                kwargs.setdefault("cstride", 1)
                artist = ax.plot_surface(
                    X, Y, Z, facecolors=colors, shade=False, **kwargs
                )
            else:
                artist = ax.plot_surface(
                    X, Y, Z, cmap=cmap, norm=make_norm(Z), **kwargs
                )
                mappable = artist
        else:
            good = np.ones(arrays["x"].size, dtype=bool)
            arrays = {k: v.ravel() for k, v in arrays.items()}
            if kind != "line":  # keep NaNs in lines so gaps remain
                for v in arrays.values():
                    good &= np.isfinite(v)
            p = {k: v[good] for k, v in arrays.items()}
            if p["x"].size == 0:
                raise NothingToDraw("no points left after masking")
            x, y, z = p["x"], p["y"], p["z"]

            if kind == "scatter":
                # No depth fading, so colors match the colorbar.
                kwargs.setdefault("depthshade", False)
                if "s" in p:
                    kwargs["s"] = p["s"]
                if "c" in p:
                    for group in split(p["c"]):
                        i = group["mask"]
                        opts = {**kwargs, **group["opts"]}
                        if "s" in p and "s" not in group["opts"]:
                            opts["s"] = p["s"][i]
                        drawn[group["key"]] = ax.scatter(
                            x[i],
                            y[i],
                            z[i],
                            c=p["c"][i],
                            cmap=group["cmap"],
                            norm=group["norm"],
                            **opts,
                        )
                        bars.append((drawn[group["key"]], group["key"]))
                else:
                    artist = ax.scatter(x, y, z, **kwargs)
            elif kind == "line":
                (artist,) = ax.plot(x, y, z, **kwargs)
            elif kind == "trisurf":
                # Height is z; "c" is not used. Triangulated in (x, y).
                artist = ax.plot_trisurf(
                    x, y, z, cmap=cmap, norm=make_norm(z), **kwargs
                )
                mappable = artist
            else:  # quiver
                u, v, w = p["u"], p["v"], p["w"]
                kwargs.setdefault("length", arrow_length(u, v, w, x, y, z))
                if "c" in p:
                    for group in split(p["c"]):
                        # One call per color bin: segment order inside a 3D
                        # quiver differs between Matplotlib versions.
                        unit = np.ma.filled(group["norm"](p["c"]), 0.0)
                        bins = np.clip((unit * 32).astype(int), 0, 31)
                        opts = {**kwargs, **group["opts"]}
                        artist = []
                        for b in np.unique(bins[group["mask"]]):
                            i = group["mask"] & (bins == b)
                            opts["color"] = group["cmap"]((b + 0.5) / 32)
                            artist.append(
                                ax.quiver(x[i], y[i], z[i], u[i], v[i], w[i], **opts)
                            )
                        drawn[group["key"]] = artist
                        bars.append((scalar_mappable(group), group["key"]))
                else:
                    artist = ax.quiver(x, y, z, u, v, w, **kwargs)

    # surface builds a single artist; the other grouped kinds fill drawn.
    if drawn:
        artist = drawn if threshold is not None else drawn[None]

    def label(key):
        attrs = get(mapping[key]).attrs
        text = attrs.get("long_name", mapping[key])
        units = attrs.get("units")
        return f"{text} ({units})" if units else text

    ax.set_xlabel(label("x"))
    ax.set_ylabel(label("y"))
    ax.set_zlabel(label("z"))
    if invert_z and not ax.zaxis_inverted():
        ax.invert_zaxis()
    ax.view_init(*view)
    if aspect is not None or zoom != 1:
        ax.set_box_aspect(aspect, zoom=zoom)
    if proj_type is not None:
        ax.set_proj_type(proj_type)
    if title:
        ax.set_title(title)
    uses_c = "c" in mapping and kind not in ("line", "wireframe", "trisurf")
    if not bars and mappable is not None:
        bars = [(mappable, None)]
    if colorbar:
        # Each new colorbar lands next to the axes, so add the highest interval
        # first to read low to high from left to right.
        if threshold is not None:

            def lower(item):
                lo = threshold[item[1]]["range"][0]
                return -np.inf if lo is None else lo

            bars.sort(key=lower, reverse=True)
        labelled = []
        for bar, key in bars:
            if threshold is not None:
                text = key
            elif uses_c:
                text = label("c")
            else:
                text = label("z") if kind in ("surface", "trisurf") else ""
            labelled.append((bar, text))
        # More than two bars beside each other would squeeze the 3D axes.
        if own_figure and len(labelled) > 2:
            fig.set_layout_engine("none")
            fig.set_size_inches(10, 6.5)
            ax.set_position((0.0, 0.02, 0.74, 0.9))
            colorbar_grid(fig, labelled)
        else:
            for bar, text in labelled:
                fig.colorbar(bar, ax=ax, shrink=0.6, pad=0.1, label=text)
    return fig, ax, artist
