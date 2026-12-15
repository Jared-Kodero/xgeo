"""3D Matplotlib plots from an xarray.DataArray."""

import itertools

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, LogNorm, Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d import Axes3D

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
    "particles",
)
THRESHOLD_KINDS = (
    "scatter",
    "surface",
    "contourf",
    "voxels",
    "quiver",
    "volume",
    "particles",
)
GROUP_COLOR_KEYS = ("cmap", "alpha", "vmin", "vmax", "center", "norm")
PRESSURE_UNITS = {
    "pa", "hpa", "kpa", "mb", "mbar", "millibar", "millibars",
    "pascal", "pascals", "hectopascal", "hectopascals", "bar", "atm",
}


class NothingToDraw(ValueError):
    """No value of the data falls where the plot would draw it."""


def make_norm(values, vmin=None, vmax=None, center=None):
    """Normalization of the finite values, symmetric about center if given."""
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


def axis_label(array, name):
    """Long name (or name) of a variable, with its units."""
    text = array.attrs.get("long_name", name)
    units = array.attrs.get("units")
    return f"{text} ({units})" if units else text


def get_variable(
    da: xr.DataArray | xr.Dataset, name: str | tuple[str, ...]
) -> xr.DataArray:
    """Variable, coordinate or dimension of da; a tuple of names is their magnitude."""
    if isinstance(name, tuple):
        parts = [get_variable(da, part) for part in name]
        return (sum(part**2 for part in parts) ** 0.5).assign_attrs(
            long_name=f"|({', '.join(name)})|", units=parts[0].attrs.get("units")
        )
    if isinstance(da, xr.DataArray):
        if name == da.name:
            return da
    elif name in da.data_vars:
        return da[name]
    if name in da.coords or name in da.dims:
        return da[name]
    raise KeyError(f"{name!r} is not a variable, coordinate or dimension of da")


def points_down(z: xr.DataArray) -> bool:
    """Whether z increases downward, by the CF "positive" attribute or pressure units."""
    positive = str(z.attrs.get("positive", "")).lower()
    if positive:
        return positive == "down"
    return str(z.attrs.get("units", "")).lower() in PRESSURE_UNITS


def infer_defaults(
    da: xr.DataArray | xr.Dataset, mapping: dict, options: dict
) -> dict:
    """Fill unset center, cmap and invert_z of plot3d options from the data.

    Color is centered at zero when "c" spans zero and no limits are set, with a
    diverging colormap.
    """
    options = dict(options)
    signed = (
        "c" in mapping
        and options.get("center") is None
        and options.get("norm") is None
        and options.get("threshold") is None
        and options.get("vmin") is None
        and options.get("vmax") is None
    )
    if signed:
        values = get_variable(da, mapping["c"]).values
        signed = np.nanmin(values) < 0 < np.nanmax(values)
    if signed:
        options["center"] = 0.0
    if options.get("cmap") is None:
        centered = options.get("center") is not None
        options["cmap"] = "coolwarm" if centered else "viridis"
    if options.get("invert_z") is None:
        options["invert_z"] = points_down(get_variable(da, mapping["z"]))
    return options


def shares_units(da: xr.DataArray | xr.Dataset, mapping: dict) -> bool:
    """Whether x, y and z have the same, known units."""
    units = {get_variable(da, mapping[k]).attrs.get("units") for k in "xyz"}
    return len(units) == 1 and None not in units


def set_box(ax: Axes3D, true_scale: bool, zoom: float) -> None:
    """Scale the box to the axis spans when true_scale, then apply zoom."""
    spans = [abs(np.diff(get())[0]) for get in (ax.get_xlim, ax.get_ylim, ax.get_zlim)]
    aspect = spans if true_scale and all(spans) else None
    if aspect is not None or zoom != 1:
        ax.set_box_aspect(aspect, zoom=zoom)


def merge_colorbar(parts: list) -> tuple[ScalarMappable, list]:
    """Join (lo, hi, cmap, norm) ranges into one colorbar; gaps stay blank."""
    lo = min(part[0] for part in parts)
    hi = max(part[1] for part in parts)
    values = lo + (hi - lo) * (np.arange(512) + 0.5) / 512
    colors = np.zeros((values.size, 4))
    for start, stop, cmap, norm in parts:
        inside = (values >= start) & (values <= stop)
        colors[inside] = cmap(norm(values[inside]))
    ticks = sorted({bound for part in parts for bound in part[:2]})
    return ScalarMappable(Normalize(lo, hi), ListedColormap(colors)), ticks


def interpolate_data(da, mapping, data, step):
    """Linearly resample the x, y, z dimensions of da.

    A step of None keeps that axis; step=None halves the finest spacing of each.
    """
    new = {}
    for key, size in zip("xyz", step or (None, None, None)):
        dim = mapping[key]
        if dim not in da.dims or da.sizes[dim] < 2 or (step and size is None):
            continue
        values = da[dim].values.astype(float)
        size = size or np.abs(np.diff(values)).min() / 2
        count = int(np.ceil(np.ptp(values) / size - 1e-6)) + 1
        new[dim] = np.linspace(values[0], values[-1], count)
    return {
        key: array.compute().interp({d: v for d, v in new.items() if d in array.dims})
        for key, array in data.items()
    }


def plot3d(
    da: xr.DataArray | xr.Dataset,
    mapping: dict,
    kind: str = "particles",
    *,
    cmap: str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    center: float | None = None,
    norm: Normalize | None = None,
    threshold: list[Threshold] | None = None,
    invert_z: bool | None = None,
    interpolate: bool = False,
    interp_step: tuple | None = None,
    colorbar: bool = True,
    ax: Axes3D | None = None,
    view: tuple = (25, -60),
    zoom: float = 1.0,
    interactive: bool = False,
    title: str | None = None,
    **kwargs,
):
    """Plot a DataArray and its coordinates in 3D.

    Parameters
    ----------
    da : xarray.DataArray or xarray.Dataset
        Subset or mask before calling (da.sel, da.isel, da.where). With a
        Dataset, mapping may name any of its variables, so each key can show
        a different one.
        Points that are NaN in any mapped array are dropped (scatter,
        trisurf, quiver); NaN "c" cells are left empty (voxels, contourf).
        da.where masks the data only, not the coordinates, so it has an
        effect only if da.name is in mapping.
    mapping : dict
        Names of da (da.name), its variables, coordinates or dimensions; a
        tuple of names, such as ("u", "v", "w"), maps their magnitude.
        Required: "x", "y", "z". Optional: "c" (color), "a" (opacity and
        particle density, volume and particles only; with "a", "c" sets only
        the color), "s" (marker size, scatter only; values are
        used directly as points**2), "u", "v", "w" (quiver; da itself or coordinates of da).
    kind : str
        One of KINDS, default "particles", which needs a 3D "c" or "a". "surface" and "wireframe" need 2D x, y, z.
        "contourf" stacks horizontal slices; "voxels" needs 1D x, y, z.
        Both require 1D x, y, z and a 3D "c".
        "volume" draws the grid points of "c" with an opacity that grows with
        the strength of each value. "particles" places random particles with the
        density of the interpolated strength, lit from above, for a cloud-like
        body. Strength is the normalized value, reversed for a threshold range
        that ends at or below zero, or the distance from "center"; with "a" it
        is the normalized "a" instead. Both need 3D "c" or "a" and accept:

        s : float
            Marker size in points**2. Default 8 (volume) or 3.2 (particles).
        alpha : (min, max) or float
            "volume": opacity of the weakest and strongest values, default
            (0.05, 0.9) with threshold, otherwise (0, 0.9). "particles": opacity
            of one particle, default 0.42.
        opacity, gamma : float
            Multiplier on alpha; exponent on the strength (above 1 makes weak
            values fainter). May also be set per Threshold.
        alim : (lo, hi)
            Range of "a" mapped to strength 0 to 1, default its data range;
            values below lo are not drawn.
        color : color
            Single color when "c" is not mapped, default black.
        density, shadow : float
            "particles" only: particles per domain volume at full strength, and
            extinction of the light (0 disables shading).
    cmap : str or Colormap, optional
        Default "coolwarm" when the color is centered, otherwise "viridis".
    center : float, optional
        Value at the colormap midpoint (diverging data). Default 0 when "c"
        spans zero, unless norm or threshold is given.
    vmin, vmax, norm : optional
        Fix these to share one color scale across panels.
    threshold : list of Threshold, optional
        Split points into ranges of their "c" value (required in mapping),
        each with its own name and style, on one shared colorbar; see
        :class:`~xgeo.viz.options.Threshold`. For THRESHOLD_KINDS only.
        Example::

            [Threshold("cold", hi=-1, cmap="Blues_r"),
             Threshold("neutral", lo=-1, hi=1, cmap="Greys", alpha=0.1),
             Threshold("warm", lo=1, cmap="Reds")]
    invert_z : bool, optional
        Whether z increases downward. By default True when z has
        positive="down" or pressure units (CF conventions), otherwise False.
    interpolate : bool
        Linearly interpolate the x, y, z dimensions before plotting, for data
        that is too sparse to show structure. It adds no information, and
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
        When x, y and z share units, the box is drawn to true scale.
    interactive : bool
        Switch to the widget backend (ipympl) in Jupyter to rotate with the
        mouse. Switching closes open figures, so it is ignored with "ax".
    **kwargs : passed to the Matplotlib plotting call.

    Returns
    -------
    fig, ax, artist (a list for "contourf" and for colored "quiver"; one
        collection for "volume" and "particles").
        With threshold, artist is a dict keyed by the names of the ranges drawn
        (except "surface", "volume" and "particles", which are one artist).
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")
    missing = {"x", "y", "z"} - set(mapping)
    if missing:
        raise KeyError(f"mapping lacks {sorted(missing)}")
    if kind == "quiver" and not {"u", "v", "w"} <= set(mapping):
        raise KeyError('quiver needs "u", "v", "w" in mapping')
    if kind in ("contourf", "voxels") and "c" not in mapping:
        raise KeyError(f'{kind} needs "c" in mapping')
    if kind in ("volume", "particles") and not {"c", "a"} & set(mapping):
        raise KeyError(f'{kind} needs "c" or "a" in mapping')
    if threshold is not None:
        if len({item.name for item in threshold}) != len(threshold):
            raise ValueError("threshold names must be unique")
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

        spans = sorted(bounds(opts) for opts in threshold.values())
        if not all(lo < hi for lo, hi in spans):
            raise ValueError("each threshold range needs lo < hi")
        if any(a[1] > b[0] for a, b in itertools.pairwise(spans)):
            raise ValueError("threshold ranges overlap")
        if kind == "surface":
            for opts in threshold.values():
                extra = set(opts) - set(GROUP_COLOR_KEYS) - {"range"}
                if extra:
                    raise ValueError(f"surface groups do not accept {sorted(extra)}")

    def get(name):
        return get_variable(da, name)

    inferred = infer_defaults(
        da,
        mapping,
        {
            "center": center,
            "vmin": vmin,
            "vmax": vmax,
            "norm": norm,
            "threshold": threshold,
            "cmap": cmap,
            "invert_z": invert_z,
        },
    )
    center, cmap, invert_z = (inferred[k] for k in ("center", "cmap", "invert_z"))

    data = {key: get(name).reset_coords(drop=True) for key, name in mapping.items()}
    if interpolate:
        data = interpolate_data(da, mapping, data, interp_step)

    if ax is None:
        interactive_backend(interactive)
        fig = plt.figure(figsize=(8, 6), layout="constrained")
        ax = fig.add_subplot(projection="3d")
    else:
        fig = ax.figure

    parts = []  # (lo, hi, cmap, norm) of each drawn range

    def split(values):
        """Color groups of values; a single group without threshold."""
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(values)
        if threshold is None:
            cnorm = norm or make_norm(values, vmin, vmax, center)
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
            own_limits = {"vmin", "vmax", "center"} & set(opts)
            gnorm = opts.pop("norm", None if own_limits else norm)
            low = opts.pop("vmin", vmin)
            high = opts.pop("vmax", vmax)
            mid = opts.pop("center", center)
            if gnorm is None:
                gnorm = make_norm(
                    inside,
                    a if low is None else low,
                    b if high is None else high,
                    mid,
                )
            gnorm.autoscale_None(inside)
            gcmap = plt.get_cmap(opts.pop("cmap", cmap))
            parts.append((a, b, gcmap, gnorm))
            groups.append(
                {
                    "key": key,
                    "mask": mask,
                    "cmap": gcmap,
                    "norm": gnorm,
                    "opts": opts,
                    "span": (a, b),
                }
            )
        if not groups:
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
                    X,
                    Y,
                    Z,
                    cmap=cmap,
                    norm=norm or make_norm(Z, vmin, vmax, center),
                    **kwargs,
                )
                mappable = artist
        elif kind in ("volume", "particles"):
            X, Y, Z = (arrays[k].astype(float) for k in "xyz")
            C = arrays["c"].astype(float) if "c" in arrays else None
            A = arrays["a"].astype(float) if "a" in arrays else None
            ax.set(
                xlim=(np.nanmin(X), np.nanmax(X)),
                ylim=(np.nanmin(Y), np.nanmax(Y)),
                zlim=(np.nanmin(Z), np.nanmax(Z)),
            )
            alphas = kwargs.pop("alpha", None)
            if alphas is None:
                alphas = (0.0, 0.9) if threshold is None else (0.05, 0.9)
                alphas = 0.42 if kind == "particles" else alphas
            gamma = kwargs.pop("gamma", 1.0)
            opacity = kwargs.pop("opacity", 1.0)
            size = kwargs.pop("s", 8 if kind == "volume" else 3.2)
            sampling = {k: kwargs.pop(k) for k in ("density", "shadow") if k in kwargs}
            alim = kwargs.pop("alim", (None, None))
            color = kwargs.pop("color", "k")
            colors = np.zeros((*X.shape, 4))
            weight = np.zeros(X.shape)
            if A is not None:
                anorm = make_norm(A, *alim)
                astrength = np.clip(np.nan_to_num(anorm(A).filled(0.0)), 0.0, 1.0)
            if C is None:
                groups = [
                    {
                        "key": None,
                        "mask": np.isfinite(A),
                        "cmap": ListedColormap([color]),
                        "norm": Normalize(0, 1),
                        "opts": {},
                    }
                ]
            else:
                groups = split(C)
            for group in groups:
                mask = group["mask"]
                opts = group["opts"]
                if C is None:
                    unit = np.zeros(mask.sum())
                else:
                    unit = np.ma.filled(group["norm"](C[mask]), 0.0)
                    unit = np.clip(unit, 0.0, 1.0)
                strength = unit
                if A is not None:
                    strength = astrength[mask]
                elif isinstance(group["norm"], TwoSlopeNorm):
                    strength = np.abs(2 * unit - 1)
                elif threshold is not None:
                    top = threshold[group["key"]]["range"][1]
                    if top is not None and top <= 0:  # strongest is most negative
                        strength = 1 - unit
                weight[mask] = strength ** opts.get("gamma", gamma)
                alpha = opts.get("alpha", alphas)
                if not np.isscalar(alpha):
                    alpha = alpha[0] + (alpha[1] - alpha[0]) * weight[mask]
                colors[mask] = group["cmap"](unit)
                colors[mask, 3] = opts.get("opacity", opacity) * alpha
                if C is not None:
                    bars.append((scalar_mappable(group), group["key"]))
            kwargs.setdefault("linewidths", 0)
            kwargs.setdefault("depthshade", False)
            if kind == "particles":
                X, Y, Z, colors = sample_particles(
                    X, Y, Z, colors, weight, invert_z=invert_z, **sampling
                )
            else:
                visible = (colors[..., 3] > 0) & np.isfinite(X + Y + Z)
                if "s" in arrays:
                    size = arrays["s"][visible]
                X, Y, Z, colors = (a[visible] for a in (X, Y, Z, colors))
            artist = ax.scatter(X, Y, Z, c=colors, s=size, **kwargs)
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
                    x,
                    y,
                    z,
                    cmap=cmap,
                    norm=norm or make_norm(z, vmin, vmax, center),
                    **kwargs,
                )
                mappable = artist
            else:  # quiver
                u, v, w = p["u"], p["v"], p["w"]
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
        return axis_label(get(mapping[key]), mapping[key])

    ax.set_xlabel(label("x"))
    ax.set_ylabel(label("y"))
    ax.set_zlabel(label("z"))
    if invert_z and not ax.zaxis_inverted():
        ax.invert_zaxis()
    ax.view_init(*view)
    set_box(ax, shares_units(da, mapping), zoom)
    if title:
        ax.set_title(title)
    uses_c = "c" in mapping and kind not in ("line", "wireframe", "trisurf")
    if not bars and mappable is not None:
        bars = [(mappable, None)]
    if colorbar and threshold is not None:
        bar, ticks = merge_colorbar(parts)
        fig.colorbar(
            bar,
            ax=ax,
            ticks=ticks,
            format="%.3g",
            shrink=0.6,
            pad=0.1,
            label=label("c"),
        )
    elif colorbar:
        for bar, _ in bars:
            if uses_c:
                text = label("c")
            else:
                text = label("z") if kind in ("surface", "trisurf") else ""
            fig.colorbar(bar, ax=ax, shrink=0.6, pad=0.1, label=text)
    return fig, ax, artist
