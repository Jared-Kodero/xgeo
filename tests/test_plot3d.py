import os
import shutil
import sys

import matplotlib.image as mpimg
import numpy as np
import pytest
import xarray as xr
import xgeo as xg
from xgeo.viz.plot3d import transfer_function

pytest.importorskip("pyvista")
needs_display = pytest.mark.skipif(
    sys.platform == "linux" and "DISPLAY" not in os.environ,
    reason="needs a display; run under xvfb-run -a",
)

MAPPING = {"x": "lon", "y": "lat", "z": "level", "c": "w", "u": "u", "v": "v"}
STYLE = {
    "threshold": [
        xg.plot.Threshold("ascent", hi=-1.0, cmap="Reds_r"),
        xg.plot.Threshold("descent", lo=0.7, cmap="Blues", opacity=0.55),
    ],
    "clim": (-6, 3),
    "size": (600, 460),
}


def test_transfer_function() -> None:
    _, opacity = transfer_function(STYLE["threshold"], STYLE["clim"])
    values = np.linspace(*STYLE["clim"], 256)
    assert (opacity[(values > -1) & (values < 0.7)] == 0).all()
    assert opacity[0] == 255


@needs_display
def test_volume(era5: xr.Dataset, tmp_path) -> None:
    xg.plot.plot3d(era5.isel(time=2), MAPPING, tmp_path / "w.png", **STYLE)
    assert mpimg.imread(tmp_path / "w.png").shape[:2] == (460, 600)


@needs_display
def test_wind_changes_image(era5: xr.Dataset, tmp_path) -> None:
    data = era5.isel(time=2)
    xg.plot.plot3d(data, MAPPING, tmp_path / "w.png", **STYLE)
    xg.plot.plot3d(
        data,
        MAPPING,
        tmp_path / "uv.png",
        wind_levels=(850, 250),
        wind_stride=6,
        **STYLE,
    )
    assert not np.array_equal(
        mpimg.imread(tmp_path / "w.png"), mpimg.imread(tmp_path / "uv.png")
    )


@needs_display
def test_view_changes_image(era5: xr.Dataset, tmp_path) -> None:
    data = era5.isel(time=2)
    xg.plot.plot3d(data, MAPPING, tmp_path / "a.png", view=(25, -60), **STYLE)
    xg.plot.plot3d(data, MAPPING, tmp_path / "b.png", view=(60, -120), **STYLE)
    assert not np.array_equal(
        mpimg.imread(tmp_path / "a.png"), mpimg.imread(tmp_path / "b.png")
    )


@needs_display
def test_non_geographic(tmp_path) -> None:
    axis = np.linspace(0, 200, 40)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    da = xr.DataArray(
        np.exp(-((x - 100) ** 2 + (y - 100) ** 2 + (z - 100) ** 2) / 2500),
        coords={"x": axis, "y": axis, "z": axis},
        name="intensity",
    )
    xg.plot.plot3d(
        da,
        {"x": "x", "y": "y", "z": "z", "c": "intensity"},
        tmp_path / "blob.png",
        threshold=[xg.plot.Threshold("signal", lo=0.2, cmap="magma_r")],
        clim=(0, 1),
        geographic=False,
        size=(600, 460),
    )
    assert mpimg.imread(tmp_path / "blob.png")[..., :3].std() > 0.01


@needs_display
@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_animate3d_writes_only_video(era5: xr.Dataset, tmp_path) -> None:
    out = xg.plot.animate3d(
        era5,
        MAPPING,
        tmp_path / "w.mp4",
        spin=60,
        display_inline=False,
        **STYLE,
    )
    assert out.stat().st_size > 1000
    assert list(tmp_path.iterdir()) == [out]
