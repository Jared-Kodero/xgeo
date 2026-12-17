"""Run with: python tests/test_plot3d.py"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.image as mpimg
import numpy as np
import xarray as xr
import xgeo as xg
from era5 import load
from xgeo.viz.plot3d import transfer_function

MAPPING = {"x": "lon", "y": "lat", "z": "level", "c": "w", "u": "u", "v": "v"}
STYLE = {
    "threshold": [
        xg.plot.Threshold("ascent", hi=-1.0, cmap="Reds_r"),
        xg.plot.Threshold("descent", lo=0.7, cmap="Blues", opacity=0.55),
    ],
    "clim": (-6, 3),
}


def main() -> None:
    _, opacity = transfer_function(STYLE["threshold"], STYLE["clim"])
    values = np.linspace(*STYLE["clim"], 256)
    assert (opacity[(values > -1) & (values < 0.7)] == 0).all()
    assert opacity[0] == 255
    print("PASS transfer_function")

    for alpha in (0.0, 0.4):
        _, opacity = transfer_function(
            [xg.plot.Threshold("a", hi=-1.0, opacity=alpha), STYLE["threshold"][1]],
            STYLE["clim"],
        )
        assert np.isclose(opacity[0], 255 * alpha)
        assert np.isclose(opacity[-1], 255 * 0.55)
    print("PASS threshold opacity")

    ds = load()
    data = ds.isel(time=2)
    with TemporaryDirectory() as directory:
        tmp = Path(directory)

        base = mpimg.imread(xg.plot.plot3d(data, MAPPING, tmp / "w.png", **STYLE))
        assert base.shape[:2] == (1150, 1500)
        print("PASS plot3d volume")

        wind = xg.plot.plot3d(
            data,
            MAPPING,
            tmp / "uv.png",
            wind_levels=(850, 250),
            wind_stride=6,
            **STYLE,
        )
        assert not np.array_equal(base, mpimg.imread(wind))
        xg.plot.plot3d(
            data,
            MAPPING,
            "storm.png",
            wind_levels=(850, 250),
            wind_stride=6,
            dpi=1200,
            **STYLE,
        )
        print("PASS plot3d wind")

        a = xg.plot.plot3d(data, MAPPING, tmp / "a.png", view=(25, -60), **STYLE)
        b = xg.plot.plot3d(data, MAPPING, tmp / "b.png", view=(60, -120), **STYLE)
        assert not np.array_equal(mpimg.imread(a), mpimg.imread(b))
        print("PASS plot3d view")

        axis = np.linspace(0, 200, 40)
        x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
        blob = xr.DataArray(
            np.exp(-((x - 100) ** 2 + (y - 100) ** 2 + (z - 100) ** 2) / 2500),
            coords={"x": axis, "y": axis, "z": axis},
            name="intensity",
        )
        out = xg.plot.plot3d(
            blob,
            {"x": "x", "y": "y", "z": "z", "c": "intensity"},
            tmp / "blob.png",
            threshold=[xg.plot.Threshold("signal", lo=0.2, cmap="magma_r")],
            clim=(0, 1),
            geographic=False,
            size=(600, 460),
        )
        assert mpimg.imread(out)[..., :3].std() > 0.01
        print("PASS plot3d non-geographic")

        video = tmp / "animation"
        video.mkdir()
        out = xg.plot.animate3d(
            ds,
            MAPPING,
            video / "w.mp4",
            view=(27, -62),
            dpi=1200,
            display_inline=False,
            **STYLE,
        )
        assert out.stat().st_size > 1000
        assert list(video.iterdir()) == [out]
        shutil.copy(out, "storm.mp4")
        print("PASS animate3d")


if __name__ == "__main__":
    main()
