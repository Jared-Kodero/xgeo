"""MP4 animation of :func:`~xgeo.viz.plot3d.plot3d` frames."""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import dask
import xarray as xr
from dask.diagnostics import ProgressBar

from ..core.climtools import nproc
from .animate import encode_video, fmt_anim_title
from .plot3d import plot3d


def animate3d(
    data: xr.DataArray | xr.Dataset,
    mapping: dict[str, str],
    outfile: str | Path,
    *,
    dim: str = "time",
    view: tuple[float, float] = (27, -62),
    spin: float = 0.0,
    fps: int = 4,
    title: str = "",
    parallel: bool = True,
    display_inline: bool = True,
    **kwargs: Any,
) -> Path:
    """Animate :func:`plot3d` over a dimension and save it as an MP4.

    Parameters
    ----------
    data, mapping
        As in :func:`plot3d`, with the extra dimension ``dim``.
    outfile : str or Path
        Output MP4. Needs ``ffmpeg``.
    dim : str
        Dimension to animate over.
    view : (float, float)
        Camera elevation and azimuth of the first frame, in degrees.
    spin : float
        Total change in azimuth over the animation, in degrees.
    fps : int
        Frames per second.
    title : str
        Printed above the value of ``dim`` on every frame.
    parallel : bool
        Render frames in parallel processes.
    display_inline : bool
        Show the video when running in Jupyter.
    **kwargs
        Passed to :func:`plot3d`.

    Returns
    -------
    pathlib.Path
        The saved MP4.
    """
    total = data.sizes[dim]
    with TemporaryDirectory() as directory:
        frames = Path(directory)
        tasks = [
            dask.delayed(plot3d)(
                data.isel({dim: n}),
                mapping,
                frames / f"{n:06d}.png",
                view=(view[0], view[1] + spin * n / total),
                title=fmt_anim_title(title, dim, n, data[dim][n].values, total, False)[
                    "label"
                ],
                display_inline=False,
                **kwargs,
            )
            for n in range(total)
        ]
        with ProgressBar():
            dask.compute(
                *tasks,
                scheduler="processes" if parallel and total > 1 else "synchronous",
                num_workers=max(1, min(total, nproc // 2)),
            )
        return encode_video(
            frames,
            Path(outfile),
            total,
            fps,
            "pad=ceil(iw/2)*2:ceil(ih/2)*2, format=yuv420p",
            display_inline,
        )
