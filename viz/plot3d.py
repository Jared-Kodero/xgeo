"""3D Matplotlib plots from an xarray.DataArray."""

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import Normalize, TwoSlopeNorm
from mpl_toolkits.mplot3d import Axes3D

KINDS = (
    "scatter",
    "line",
    "trisurf",
    "surface",
    "wireframe",
    "contourf",
    "voxels",
    "quiver",
)
THRESHOLD_KINDS = ("scatter", "surface", "contourf", "voxels", "quiver")
GROUP_COLOR_KEYS = ("cmap", "alpha", "vmin", "vmax", "center", "norm")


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
    threshold: dict | None = None,
    invert_z: bool = False,
    colorbar: bool = True,
    ax: Axes3D | None = None,
    view: tuple = (25, -60),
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
    center : float, optional
        Value at the colormap midpoint (diverging data).
    vmin, vmax, norm : optional
        Fix these to share one color scale across panels.
    threshold : dict, optional
        Split points into groups by their "c" value (required in mapping).
        Keys are group names, used as colorbar labels. Values are dicts
        with a required "range": (lo, hi), meaning lo <= c < hi, with None
        for an open end; ranges must not overlap. Other entries are options
        for that group: "cmap", "alpha", "vmin", "vmax", "center", "norm", plus any
        argument of the plotting call (not for "surface"). Unset options
        fall back to the plot3d arguments; unset color limits fall back to
        the range, then to the group's data. Values outside every
        range are not drawn. Each group gets its own colorbar.
        For THRESHOLD_KINDS only. "contourf" takes "levels" per group.
        Example::

            {"cold": {"range": (None, -1), "cmap": "Blues_r"},
             "neutral": {"range": (-1, 1), "cmap": "Greys", "alpha": 0.1},
             "warm": {"range": (1, None), "cmap": "Reds"}}
    invert_z : bool
        True for pressure coordinates.
    ax : Axes3D, optional
    view : (elev, azim)
    **kwargs : passed to the Matplotlib plotting call.

    Returns
    -------
    fig, ax, artist (a list for "contourf" and for colored "quiver").
        With threshold, artist is a dict keyed by the names of the groups drawn
        (except "surface", which is one artist).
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
    if threshold is not None:
        if kind not in THRESHOLD_KINDS:
            raise ValueError(f"threshold is not supported for {kind}")
        if "c" not in mapping:
            raise KeyError('threshold needs "c" in mapping')
        if not threshold:
            raise ValueError("threshold is empty")
        if "levels" in kwargs:
            raise ValueError('with threshold, set "levels" per group')

        for name, opts in threshold.items():
            if "range" not in opts:
                raise KeyError(f'threshold group {name!r} lacks "range"')

        def bounds(opts):
            lo, hi = opts["range"]
            return (-np.inf if lo is None else lo, np.inf if hi is None else hi)

        spans = sorted(bounds(opts) for opts in threshold.values())
        if not all(lo < hi for lo, hi in spans):
            raise ValueError("each threshold range needs lo < hi")
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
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

    if ax is None:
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
            raise ValueError("no finite values to color")
        lo = values.min() if vmin is None else vmin
        hi = values.max() if vmax is None else vmax
        if center is None:
            return Normalize(lo, hi)
        half = max(abs(hi - center), abs(center - lo)) or 1.0
        return TwoSlopeNorm(center, center - half, center + half)

    def split(values):
        """Color groups of values; a single group without threshold."""
        values = np.asarray(values, dtype=float)
        finite = np.isfinite(values)
        if threshold is None:
            cnorm = make_norm(values)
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
                    norm=None,
                    vmin=a if low is None else low,
                    vmax=b if high is None else high,
                    center=mid,
                )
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
        if not groups:
            raise ValueError("no values fall in any threshold range")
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

        if kind == "contourf":
            levels = kwargs.pop("levels", None)
            kwargs.setdefault("alpha", 0.6)
            X, Y = np.meshgrid(x, y, indexing="ij")
            for group in groups:
                opts = {**kwargs, **group["opts"]}
                a, b = group["span"]
                if threshold is not None and a == b:
                    a, b = a - 0.5, b + 0.5
                glevels = opts.pop("levels", levels)
                if glevels is None:
                    glevels = np.linspace(a, b, 15)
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
            ax.set(
                xlim=(x.min(), x.max()),
                ylim=(y.min(), y.max()),
                zlim=(z.min(), z.max()),
            )
        else:

            def edges(a):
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
                raise ValueError("no points left after masking")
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
        for bar, key in bars:
            if threshold is not None:
                text = key
            elif uses_c:
                text = label("c")
            else:
                text = label("z") if kind in ("surface", "trisurf") else ""
            fig.colorbar(bar, ax=ax, shrink=0.6, pad=0.1, label=text)
    return fig, ax, artist
