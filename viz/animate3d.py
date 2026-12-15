"""MP4 animation of :func:`~xgeo.viz.plot3d.plot3d` frames."""

from dataclasses import replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.cm import ScalarMappable
from matplotlib.figure import Figure

from .animate import Animate, fmt_anim_title
from .options import Threshold
from .plot3d import (
    NothingToDraw,
    axis_label,
    get_variable,
    infer_defaults,
    make_norm,
    merge_colorbar,
    plot3d,
    set_box,
    shares_units,
)


def plot3d_animation_frame(
    path: Path,
    data: xr.DataArray,
    title: dict,
    dpi: int,
    azimuth: float,
    bar: dict | None,
    axes: dict,
    figsize: tuple,
    options: dict,
) -> None:
    """Render one frame to a PNG file."""
    fig = Figure(figsize=figsize, layout="constrained")
    ax = fig.add_subplot(projection="3d")
    elev, azim, *roll = options["view"]
    view = (elev, azim + azimuth, *roll)
    try:
        plot3d(data, ax=ax, colorbar=False, **{**options, "view": view})
    except NothingToDraw:  # a quiet time step keeps its frame, with empty axes
        ax.view_init(*view)
    ax.set(**axes)
    set_box(ax, shares_units(data, options["mapping"]), options.get("zoom", 1))
    ax.set_title(**title)
    if bar:
        fig.colorbar(ax=ax, shrink=0.6, pad=0.1, **bar)
    fig.savefig(path, dpi=dpi)


class Animate3D(Animate):
    """:class:`Animate` with :func:`plot3d` frames; see :func:`animate3d`."""

    frame_function = staticmethod(plot3d_animation_frame)
    video_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2, format=yuv420p"  # no stretching

    def _frame_tasks(self, directory: Path) -> list[tuple]:
        options = dict(self.options)
        spin, bar, axes, figsize = (
            options.pop(key) for key in ("spin", "bar", "axes", "figsize")
        )
        total = len(self.indices)
        return [
            (
                directory / f"{number:06d}.png",
                self.data.isel({self.dim: index}),
                fmt_anim_title(
                    self.title,
                    self.dim,
                    number,
                    self.data[self.dim][index].values,
                    total,
                    self.frame_id,
                ),
                self.dpi,
                spin * number / total,
                bar,
                axes,
                figsize,
                options,
            )
            for number, index in enumerate(self.indices)
        ]


def fix_norm(item: Threshold, values: np.ndarray, options: dict) -> Threshold:
    """Give a range one norm for all frames, chosen as plot3d would."""
    own = (item.vmin, item.vmax, item.center) != (None, None, None)
    norm = item.norm or (None if own else options.get("norm"))
    if norm is None:
        lows = (item.vmin, options.get("vmin"), item.lo, values.min())
        highs = (item.vmax, options.get("vmax"), item.hi, values.max())
        low = next(v for v in lows if v is not None)
        high = next(v for v in highs if v is not None)
        center = options.get("center") if item.center is None else item.center
        norm = make_norm(values, low, max(low, high), center)
    norm.autoscale_None(values)
    return replace(item, norm=norm, vmin=None, vmax=None, center=None)


def animate3d(
    da: xr.DataArray | xr.Dataset,
    mapping: dict,
    kind: str = "particles",
    *,
    dim: str = "time",
    spin: float = 0.0,
    view: tuple = (25, -60),
    figsize: tuple | None = None,
    dpi: int = 150,
    fps: int = 4,
    **kwargs,
) -> Animate3D:
    """Animate :func:`plot3d` over a dimension of da.

    Parameters
    ----------
    da, mapping, kind
        As in :func:`plot3d`. Select the data before calling, except ``dim``.
    dim : str
        Animation dimension. To only turn the camera, add one:
        ``animate3d(da.expand_dims(frame=range(36)), ..., dim="frame", spin=360)``.
    spin : float
        Total change in azimuth over the animation, in degrees.
    view, figsize, dpi, fps
        Camera of the first frame and output settings.
    **kwargs
        ``title``, ``indices``, ``outfile``, ``parallel``, ``frame_id`` and
        ``display_inline`` as in :func:`animate`; the rest go to :func:`plot3d`
        (not ``ax``, ``colorbar`` or ``interactive``).

    Notes
    -----
    Color and axis limits are computed from the whole of ``da``. A time step
    with nothing to draw gives a frame with empty axes. Needs ``ffmpeg``.
    """

    def get(name):
        return get_variable(da, name)

    kwargs = infer_defaults(da, mapping, kwargs)

    # One set of axis limits and color scales for the whole animation.
    axes = {}
    for key in "xyz":
        array = get(mapping[key])
        limits = (np.nanmin(array.values), np.nanmax(array.values))
        flip = key == "z" and kwargs["invert_z"]
        axes[f"{key}lim"] = limits[::-1] if flip else limits
        axes[f"{key}label"] = axis_label(array, mapping[key])

    if "a" in mapping:
        values = get(mapping["a"]).values
        kwargs.setdefault("alim", (np.nanmin(values), np.nanmax(values)))

    bar = None
    threshold = kwargs.get("threshold")
    if "c" in mapping and kind not in ("line", "wireframe", "trisurf"):
        array = get(mapping["c"])
        values = array.values[np.isfinite(array.values)]
        label = axis_label(array, mapping["c"])
        items = threshold or [Threshold(label)]
        items = [fix_norm(item, values, kwargs) for item in items]
        cmap = kwargs["cmap"]
        if threshold:
            kwargs["threshold"] = items
            parts = [
                (
                    values.min() if t.lo is None else t.lo,
                    values.max() if t.hi is None else t.hi,
                    plt.get_cmap(t.cmap or cmap),
                    t.norm,
                )
                for t in items
            ]
            mappable, ticks = merge_colorbar([p for p in parts if p[0] <= p[1]])
            bar = {"mappable": mappable, "ticks": ticks, "format": "%.3g"}
        else:
            kwargs["norm"] = items[0].norm
            bar = {"mappable": ScalarMappable(items[0].norm, cmap)}
        bar["label"] = label

    return Animate3D(
        da,
        dim,
        dpi=dpi,
        fps=fps,
        mapping=mapping,
        kind=kind,
        view=view,
        spin=spin,
        bar=bar,
        axes=axes,
        figsize=figsize or (8, 6),
        **kwargs,
    )
