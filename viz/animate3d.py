"""MP4 animation of :func:`~xgeo.viz.plot3d.plot3d` frames."""

from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import xarray as xr
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.figure import Figure

from ..core.climtools import tmp
from .animate import Animate, fmt_anim_title
from .plot3d import NothingToDraw, arrow_length, colorbar_grid, plot3d


def plot3d_animation_frame(frame_number, directory, data, spec):
    """Render one frame to a numbered PNG file."""
    # A bare Figure: no pyplot state and no backend switching.
    fig = Figure(figsize=spec["figsize"])
    ax = fig.add_axes((0.0, 0.02, 0.76, 0.9), projection="3d")
    mapping, kwargs = spec["mapping"], spec["kwargs"]
    view = list(spec["view"])
    view[1] += spec["azimuths"][frame_number]

    try:
        plot3d(
            data,
            mapping,
            spec["kind"],
            ax=ax,
            view=tuple(view),
            colorbar=False,
            **kwargs,
        )
    except NothingToDraw:  # a quiet time step keeps its frame, with empty axes
        ax.view_init(*view)
        if kwargs.get("aspect") is not None or kwargs.get("zoom", 1) != 1:
            ax.set_box_aspect(kwargs.get("aspect"), zoom=kwargs.get("zoom", 1))
        if kwargs.get("proj_type") is not None:
            ax.set_proj_type(kwargs["proj_type"])
        if kwargs.get("invert_z", True):
            ax.invert_zaxis()

    ax.set(**spec["axes"])
    ax.set_title(**spec["titles"][frame_number])
    # Colorbars are placed at fixed positions so that the panel never moves.
    colorbar_grid(
        fig,
        [(ScalarMappable(norm=n, cmap=c), text) for n, c, text in spec["bars"]],
    )
    fig.savefig(directory / f"{frame_number:06d}.png", dpi=spec["dpi"])


class Animate3D(Animate):
    """Render :func:`plot3d` frames and encode an MP4; see :func:`animate3d`."""

    frame_function = staticmethod(plot3d_animation_frame)
    video_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2, format=yuv420p"  # no stretching

    def __init__(
        self,
        da: xr.DataArray,
        mapping: dict,
        kind: str = "volume",
        *,
        dim: str | None = "time",
        frames: int | None = None,
        spin: float = 0.0,
        view: tuple = (25, -60),
        title: str | None = None,
        figsize: tuple = (9, 6.5),
        dpi: int = 150,
        fps: int = 4,
        indices=None,
        outfile: str | Path | None = None,
        parallel: bool = True,
        frame_id: bool = False,
        display_inline: bool = True,
        **kwargs,
    ) -> None:
        if {"ax", "colorbar", "interactive"} & set(kwargs):
            raise TypeError("animate3d does not accept ax, colorbar or interactive")
        if dim is None:
            if frames is None:
                raise ValueError("with dim=None, set the number of frames")
            count = frames
        else:
            if dim not in da.dims:
                raise ValueError(f"{dim!r} is not a dimension of da")
            if frames is not None:
                raise ValueError("frames is used only with dim=None")
            if dim in da.coords:
                da = da.sortby(dim)
            count = da.sizes[dim]
        self.indices = list(range(count) if indices is None else indices)
        self.dim, self.data = dim, da
        self.dpi, self.fps, self.parallel = dpi, fps, parallel
        self.display_inline = display_inline
        self.user_outfile = outfile is not None
        self.outfile = Path(
            outfile or tmp / "animations" / f"{datetime.now():%Y%m%dT%H%M%S}-3d.mp4"
        )
        self.outfile.parent.mkdir(parents=True, exist_ok=True)

        def get(name):
            return da if name == da.name else da[name]

        def label(name):
            attrs = get(name).attrs
            text = attrs.get("long_name", name)
            return f"{text} ({attrs['units']})" if attrs.get("units") else text

        # One set of axis limits for the whole animation.
        axes = {}
        for key in "xyz":
            values = np.asarray(get(mapping[key]).values, dtype=float)
            lo, hi = np.nanmin(values), np.nanmax(values)
            if lo == hi:
                lo, hi = lo - 0.5, hi + 0.5
            if key == "z" and kwargs.get("invert_z", True):
                lo, hi = hi, lo
            axes[f"{key}lim"] = (lo, hi)
            axes[f"{key}label"] = label(mapping[key])

        # One color scale for the whole animation.
        bars = []
        threshold = kwargs.get("threshold")
        uses_color = "c" in mapping and kind not in ("line", "wireframe", "trisurf")
        if uses_color:
            values = np.asarray(get(mapping["c"]).values, dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size == 0:
                raise ValueError("no finite values to color")
            common = {k: kwargs.get(k) for k in ("vmin", "vmax", "center", "norm")}
            cmap = kwargs.get("cmap", "viridis")

            def scale(item, lo, hi, finite=finite):
                """Color limits and norm of one range, fixed over all frames."""
                norm = item.get("norm", common["norm"])
                if norm is not None:
                    norm.autoscale_None(finite)
                    return {}, norm
                low = item.get("vmin", common["vmin"])
                high = item.get("vmax", common["vmax"])
                middle = item.get("center", common["center"])
                low = (finite.min() if lo is None else lo) if low is None else low
                high = (finite.max() if hi is None else hi) if high is None else high
                if low >= high:
                    low, high = low - 0.5, low + 0.5
                limits = {"vmin": low, "vmax": high}
                if middle is None:
                    return limits, Normalize(low, high)
                half = max(abs(high - middle), abs(middle - low)) or 1.0
                return limits, Normalize(middle - half, middle + half)

            if threshold is None:
                limits, norm = scale({}, None, None)
                kwargs.update(limits)
                bars.append((norm, cmap, label(mapping["c"])))
                if kind == "isosurface":
                    kwargs.setdefault("levels", (finite.min() + finite.max()) / 2)
            else:
                fixed = []
                for item in threshold:
                    # plot3d colors isosurfaces against the whole field
                    bounds = (item.lo, item.hi)
                    if kind == "isosurface":
                        bounds = (None, None)
                    if item.c is None:
                        limits, norm = scale(item.options(), *bounds)
                    else:
                        own = np.asarray(get(item.c).values, dtype=float)
                        own = own[np.isfinite(own)]
                        limits, norm = scale(item.options(), *bounds, finite=own)
                    fixed.append(replace(item, **limits))
                    bars.append((norm, item.cmap or cmap, item.name))
                kwargs["threshold"] = fixed

        # Arrows keep one scale across the animation.
        if kind == "quiver":
            fields = (get(mapping[k]).values for k in "uvwxyz")
            kwargs.setdefault("length", arrow_length(*fields))

        azimuths = spin * np.arange(len(self.indices)) / max(len(self.indices), 1)
        titles = []
        for number, index in enumerate(self.indices):
            if dim is None:
                titles.append({"label": title or ""})
            else:
                value = da[dim][index].values
                titles.append(
                    fmt_anim_title(
                        title or "", dim, number, value, len(self.indices), frame_id
                    )
                )
        self.spec = {
            "mapping": mapping,
            "kind": kind,
            "kwargs": kwargs,
            "view": view,
            "azimuths": azimuths,
            "axes": axes,
            "titles": titles,
            "bars": bars,
            "figsize": figsize,
            "dpi": dpi,
        }
        self.run()

    def _frame_tasks(self, directory: Path) -> list[tuple]:
        return [
            (
                number,
                directory,
                self.data if self.dim is None else self.data.isel({self.dim: index}),
                self.spec,
            )
            for number, index in enumerate(self.indices)
        ]


def animate3d(da: xr.DataArray, mapping: dict, kind: str = "volume", **kwargs):
    """Animate :func:`plot3d` over a dimension, a rotating camera, or both.

    Parameters
    ----------
    da, mapping, kind
        As in :func:`plot3d`. Select the data before calling, except ``dim``.
    dim : str or None, default "time"
        Animation dimension. ``None`` animates only the camera and needs
        ``frames``.
    spin : float
        Total change in azimuth over the animation, in degrees. Default 0.
    view : (elev, azim) or (elev, azim, roll)
        Camera of the first frame.
    frames : int, optional
        Number of frames when ``dim`` is None.
    title, figsize, dpi, fps, indices, outfile, parallel, frame_id, display_inline
        Output settings, as in :func:`animate`. Parallel rendering in a script
        needs an ``if __name__ == "__main__":`` guard.
    **kwargs
        Other :func:`plot3d` arguments (threshold, invert_z, opacity, s, ...),
        except ax, colorbar and interactive.

    Notes
    -----
    Color limits and axis limits are computed from the whole of ``da``. A time
    step with nothing to draw gives a frame with empty axes. ``ffmpeg`` must be
    installed.

    Returns
    -------
    Animate3D
        ``outfile`` is the path of the MP4.
    """
    return Animate3D(da, mapping, kind, **kwargs)
