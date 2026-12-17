"""MP4 animation of a sequence of :class:`GeoPlot` frames."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import dask
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from dask.diagnostics import ProgressBar
from matplotlib.colors import (
    Colormap,
    Normalize,
)

from ..core.climtools import nproc, tmp
from .geoplot import geoplot
from .options import ColorbarStyle, ContourLabels, Hillshade, MapFeatures, MapTicks
from .overlays import Significance, VectorField
from .theme import get_options, set_options

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any, Literal

    from matplotlib.colors import Colormap

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from typing import Any

    from matplotlib.colors import Colormap, Normalize


def fmt_anim_title(
    title: str | Mapping[str, Any],
    dim: str,
    frame_number: int,
    frame_value: Any,
    total_frames: int,
    frame_id: bool,
) -> dict:
    """Format an animation title.

    ``title`` is either a string prefix or a mapping holding the prefix under
    ``"label"`` and keyword arguments for ``set_title`` or ``suptitle``, which
    override the defaults (``loc="left"``, ``fontfamily="monospace"``).
    """
    options = {} if isinstance(title, str) else dict(title)
    title = title if isinstance(title, str) else options.pop("label", "")
    if np.issubdtype(np.asarray(frame_value).dtype, np.datetime64):
        frame_value = pd.to_datetime(frame_value).strftime("%Y-%m-%d %H:%M")

    # 1. Determine the labels before the colon
    idx_label = "index"
    dim_label = str(dim)
    max_label_width = max(len(idx_label), len(dim_label))
    frame_title = f"{dim_label:<{max_label_width}}: {frame_value}"

    if frame_id:
        max_id = max(total_frames - 1, 0)
        id_width = len(str(max_id))
        index_padded = f"{frame_number:0{id_width}d}"

        frame_title = f"{idx_label:<{max_label_width}}: {index_padded}\n{frame_title}"

    if title:
        frame_title = f"{title}\n{frame_title}"

    return {
        "label": frame_title,
        "loc": "left",
        "fontfamily": "monospace",
        **options,
    }


def plot_animation_frame(
    frame_number: int,
    frame_value: Any,
    dim: str,
    title: str | Mapping[str, Any],
    dpi: int,
    session_tmp_dir: Path,
    data: xr.DataArray,
    vectors: VectorField | None,
    significance: Significance | None,
    frame_id: bool,
    total_frames: int,
    options: Mapping[str, Any],
    map_options: Mapping[str, Any],
) -> None:
    """Render one animation frame to a numbered PNG file."""
    fmt_title = fmt_anim_title(
        title, dim, frame_number, frame_value, total_frames, frame_id
    )
    # Frames render in worker processes that do not inherit set_options.
    with set_options(**map_options):
        plot = geoplot(
            data,
            title=fmt_title,
            vectors=vectors,
            significance=significance,
            **options,
        )
    filename = session_tmp_dir / f"{frame_number:06d}.png"
    plot.figure.savefig(filename, dpi=dpi, bbox_inches="tight")
    plot.figure.clear()
    plt.close(plot.figure)


def encode_video(
    frames: Path,
    outfile: Path,
    count: int,
    fps: int,
    video_filter: str,
    display_inline: bool,
) -> Path:
    """Encode the first count numbered PNGs in frames as an MP4."""
    outfile.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-framerate",
            str(fps),
            "-i",
            f"{frames}/%06d.png",
            "-frames:v",
            str(count),
            "-vf",
            video_filter,
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "16",
            "-profile:v",
            "high",
            "-tune",
            "animation",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(outfile),
        ],
        check=True,
        capture_output=True,
    )
    if display_inline and "ipykernel" in sys.modules:
        from IPython.display import Video, display

        display(
            Video(
                str(outfile),
                embed=True,
                html_attributes="controls autoplay loop",
                width=800,
                height=600,
            )
        )
    return outfile


class Animate:
    """Render a sequence of :class:`GeoPlot` frames and encode an MP4.

    Create it with :func:`animate`, which documents every argument. Each frame
    is drawn by :func:`geoplot` with ``options``, the scalar field and the
    ``vectors`` and ``significance`` layers indexed along ``dim``.

    Attributes
    ----------
    data : xarray.DataArray
        Scalar field sorted along the animation dimension.
    vectors, significance : Layer or None
        Layers sorted along the animation dimension.
    indices : list of int
        Frame indices.
    outfile : pathlib.Path
        Output MP4 path.
    """

    def __init__(
        self,
        da: xr.DataArray,
        dim: str = "time",
        *,
        title: str | Mapping[str, Any] | None = None,
        significance: Significance | xr.DataArray | None = None,
        vectors: VectorField | tuple[xr.DataArray, xr.DataArray] | None = None,
        indices: Sequence[int] | np.ndarray | None = None,
        outfile: str | Path | None = None,
        dpi: int = 300,
        fps: int = 1,
        parallel: bool = True,
        frame_id: bool = False,
        display_inline: bool = True,
        **options: Any,
    ) -> None:
        vectors = VectorField.coerce(vectors)
        significance = Significance.coerce(significance)
        self.dim = dim
        self.data = da.sortby(dim)
        self.vectors = vectors
        if vectors is not None:
            u, v = vectors.u.sortby(dim), vectors.v.sortby(dim)
            self.vectors = replace(vectors, u=u, v=v)
            if vectors.cmap is not None:
                # Arrows colored by magnitude keep one scale across the animation.
                self.vectors = replace(
                    self.vectors,
                    vmin=0.0 if vectors.vmin is None else vectors.vmin,
                    vmax=(
                        float(np.hypot(u, v).max())
                        if vectors.vmax is None
                        else vectors.vmax
                    ),
                )
        self.significance = significance
        if significance is not None:
            self.significance = replace(
                significance, pvalues=significance.pvalues.sortby(dim)
            )
        self.fps = fps
        self.parallel = parallel
        self.display_inline = display_inline
        if indices is None:
            self.indices = list(range(self.data.sizes[dim]))
        else:
            self.indices = [int(index) for index in indices]
        if outfile is None:
            self.outfile = (
                tmp
                / "animations"
                / f"{datetime.now().astimezone().strftime('%Y%m%dT%H%M%S')}.mp4"
            )
            self.user_outfile = False
        else:
            self.outfile = Path(outfile)
            self.user_outfile = True
        self.outfile.parent.mkdir(parents=True, exist_ok=True)
        self.dpi = dpi
        self.title = title or ""
        self.frame_id = frame_id
        #: Per-frame ``geoplot`` arguments; the field, layers and title are set per frame.
        self.options = options
        #: Snapshot of set_options, restored in each frame's worker process.
        self.map_options = get_options()
        self.run()

    #: Function that renders one frame and the ffmpeg filter applied to the frames.
    frame_function = staticmethod(plot_animation_frame)
    video_filter = "scale=1920:1080, pad=iw+mod(iw\\,2):ih+mod(ih\\,2), format=yuv420p"

    def _frame_tasks(self, directory: Path) -> list[tuple]:
        """Return the arguments of ``frame_function`` for every frame."""
        return [
            (
                frame_number,
                self.data[self.dim][index].values,
                self.dim,
                self.title,
                self.dpi,
                directory,
                self.data.isel({self.dim: index}),
                None
                if self.vectors is None
                else self.vectors.isel(**{self.dim: index}),
                None
                if self.significance is None
                else self.significance.isel(**{self.dim: index}),
                self.frame_id,
                len(self.indices),
                self.options,
                self.map_options,
            )
            for frame_number, index in enumerate(self.indices)
        ]

    def run(self) -> Path:
        """Render all frames and encode the animation.

        Returns
        -------
        pathlib.Path
            Encoded MP4 path.
        """
        with tempfile.TemporaryDirectory(prefix="geoplot-frames-") as tmp:
            tasks = self._frame_tasks(Path(tmp))
            workers = max(1, min(len(tasks), max(1, nproc // 2)))
            with ProgressBar():
                dask.compute(
                    *(dask.delayed(self.frame_function)(*task) for task in tasks),
                    scheduler="processes"
                    if self.parallel and len(tasks) > 1
                    else "synchronous",
                    num_workers=workers,
                )

            encode_video(
                Path(tmp),
                self.outfile,
                len(tasks),
                self.fps,
                self.video_filter,
                self.display_inline,
            )
        if self.user_outfile:
            print(f"Animation saved to: {self.outfile}")
        return self.outfile

    def __repr__(self) -> str:
        """Return a compact representation of animation state."""
        return (
            f"Animate(dim={self.dim!r}, frames={len(self.indices)}, "
            f"fps={self.fps}, outfile={str(self.outfile)!r})"
        )


def animate(
    da: xr.DataArray,
    dim: str = "time",
    *,
    x: str | None = None,
    y: str | None = None,
    col: str | None = None,
    row: str | None = None,
    col_wrap: int | None = None,
    figsize: tuple[float, float] | None = None,
    sharex: bool = True,
    sharey: bool = True,
    method: Literal[
        "default", "pcolormesh", "contourf", "contour", "imshow", "scatter"
    ] = "default",
    projection: Literal[
        "PlateCarree",
        "Mercator",
        "Robinson",
        "Mollweide",
        "Orthographic",
        "LambertConformal",
        "AlbersEqualArea",
        "Stereographic",
        "NorthPolarStereo",
        "SouthPolarStereo",
    ]
    | None = None,
    cmap: str | Colormap | None = None,
    norm: Normalize | None = None,
    vmin: float,
    vmax: float,
    units: str | None = None,
    levels: int | Sequence[float] | np.ndarray | None = None,
    extend: Literal["neither", "both", "min", "max"] | None = None,
    robust: bool = False,
    symmetrical: bool = False,
    zero_white: bool = False,
    rasterized: bool = False,
    title: str | Mapping[str, Any] | None = None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    colorbar_orientation: Literal["vertical", "horizontal"] | None = None,
    colorbar_style: ColorbarStyle | None = None,
    features: MapFeatures | None = None,
    map_ticks: bool | MapTicks | None = None,
    cbar_ticks: bool | None = None,
    significance: Significance | xr.DataArray | None = None,
    vectors: VectorField | tuple[xr.DataArray, xr.DataArray] | None = None,
    clabel: bool | ContourLabels = False,
    hillshade: bool | Hillshade = False,
    cyclic: bool = False,
    indices: Sequence[int] | np.ndarray | None = None,
    outfile: str | Path | None = None,
    dpi: int = 300,
    fps: int = 1,
    parallel: bool = True,
    frame_id: bool = True,
    display_inline: bool = True,
    **kwargs: Any,
) -> Animate:
    """Create and execute a fully typed :class:`Animate` workflow.

    Parameters
    ----------
    da : xarray.DataArray
        Scalar field containing ``dim``.
    dim : str, default "time"
        Animation dimension.
    x, y, col, row, col_wrap, figsize : optional
        Per-frame layout configuration.
    sharex, sharey : bool, default True
        Share horizontal and vertical axis limits across facet panels in each
        frame. Ignored for non-faceted plots.
    method : {"default", "pcolormesh", "contourf", "contour", "imshow", "scatter"}
        Per-frame scalar plot type.
    projection : {"PlateCarree", "Mercator", "Robinson", "Mollweide", "Orthographic", "LambertConformal", "AlbersEqualArea", "Stereographic", "NorthPolarStereo", "SouthPolarStereo"}, optional
        Per-frame display projection.
    vmin, vmax : float
        Color limits, shared by every frame. Required.
    cmap, norm, units, levels, extend : optional
        Per-frame scalar styling.
    robust, rasterized : bool, default False
        Per-frame scalar rendering options.
    symmetrical : bool, default False
        Use symmetrical color limits around zero where supported.
    zero_white : bool, default False
        Centre a band on zero and colour it white on divergent scales.
    title : str or dict, optional
        Frame-title prefix. A dict holds the prefix under ``label`` and keyword
        arguments for :meth:`matplotlib.axes.Axes.set_title` or
        :meth:`matplotlib.figure.Figure.suptitle`, which override the defaults
        (``loc="left"``, ``fontfamily="monospace"``).
    colorbar : bool, default True
        Add a base colorbar for scalar plots other than line contours.
        Line contours use inline contour labels instead.
    colorbar_label : str, optional
        Explicit base colorbar label.
    colorbar_orientation : {"vertical", "horizontal"}, optional
        Base colorbar orientation. Vertical when omitted.
    colorbar_style : ColorbarStyle, optional
        Colorbar styling and layout; see :class:`ColorbarStyle` for all fields.
        ``powerlimits`` also sets the scientific-notation threshold of the quiver
        key unless overridden in ``vectors``.
    features : MapFeatures, optional
        Map features, extent and grid outline; see :class:`MapFeatures` for all
        fields.
    map_ticks : bool, MapTicks or None, default None
        Inherit the theme's geographic ticks; ``False`` disables them.
    cbar_ticks : bool, optional
        Show colorbar tick marks. ``None`` inherits the theme, which hides them
        for ``default`` and ``ncl``.
    significance : Significance or DataArray, optional
        Pointwise p-values (``pvalues``) drawn as significance markers or
        hatching. ``pvalues`` must contain the animation dimension and is
        selected per frame. Styling fields are documented on
        :class:`Significance`.
    vectors : VectorField or (u, v) tuple, optional
        Vector components ``u`` and ``v`` drawn as a quiver layer. Both must contain the animation dimension and are selected per frame.
        Arrow styling fields are documented on :class:`VectorField`. With
        ``cmap`` set, the default magnitude limits span the whole animation.
    clabel : bool or ContourLabels, default False
        Label line contours. Line contours are always labelled.
        Label fields are documented on :class:`ContourLabels`.
    hillshade : bool or Hillshade, default False
        Draw grayscale relief beneath the field in each frame. ``True`` uses the
        :class:`Hillshade` defaults: azimuth 315, altitude 45, vertical
        exaggeration 1 and physical cell spacing for degree and metre grids.
        The field uses alpha 0.65 unless an explicit ``alpha`` is supplied.
        Shading is computed per facet and animation frame.
    cyclic : bool, default False
        Append a cyclic horizontal point.
    indices : sequence of int, optional
        Frame indices.
    outfile : str or pathlib.Path, optional
        Output MP4 path.
    dpi : int, default 300
        Frame-resolution in dots per inch.
    fps : int, default 1
        Frames per second.
    parallel : bool, default True
        Render frames using Dask processes.
    frame_id : bool, default True
        If True, add the frame identifier to the title.
    display_inline : bool, default True
        Display the MP4 in Jupyter.
    **kwargs
        Additional per-frame plotting arguments.

    Returns
    -------
    Animate
        Animation container holding output state.

    See Also
    --------
    set_options : Standing map theme, features, colorbar and rc defaults.
    """
    kwargs0 = locals()
    kwargs1 = kwargs0.pop("kwargs")
    return Animate(**kwargs0, **kwargs1)
