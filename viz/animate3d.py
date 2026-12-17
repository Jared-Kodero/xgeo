"""MP4 animation of :func:`~xgeo.viz.plot3d.plot3d` frames."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import dask
import numpy as np
import xarray as xr
from dask.diagnostics import ProgressBar

from ..core.climtools import nproc
from .animate import encode_video, fmt_anim_title
from .overlays import VectorField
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
    quiver: VectorField | tuple[xr.DataArray, xr.DataArray] | None = None,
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
    quiver : VectorField or (u, v) tuple, optional
        As in :func:`plot3d`, with u and v containing ``dim``. Unless ``vmax``
        is set, the magnitude limit spans the whole animation.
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
    vectors = VectorField.coerce(quiver)
    if vectors is not None and vectors.vmax is None:
        vectors = replace(vectors, vmax=float(np.hypot(vectors.u, vectors.v).max()))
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
                quiver=None if vectors is None else vectors.isel(**{dim: n}),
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
            "scale='min(3840,iw)':-2, format=yuv420p",
            display_inline,
        )
