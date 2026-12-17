"""Run with: python tests/test_plot3d.py"""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import xgeo as xg
from era5 import load
from matplotlib.colors import Normalize
from xgeo.viz.plot3d import (
    axis_label,
    magnitude_label,
    scalar_bar_format,
    transfer_function,
)

MAPPING = {"x": "lon", "y": "lat", "z": "level", "c": "w"}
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

    clim = STYLE["clim"]
    inside = values <= -1
    reds = plt.get_cmap("Reds_r")
    _, default_opacity = transfer_function(
        [xg.plot.Threshold("a", hi=-1.0, cmap="Reds_r")], clim
    )
    for options, unit in (
        ({}, (values + 6) / 5),
        ({"vmin": -3}, (values + 3) / 2),
        ({"vmax": -2}, (values + 6) / 4),
        ({"center": -5}, np.interp(values, [-6, -5, -1], [0, 0.5, 1])),
        ({"norm": Normalize(-4, -2)}, (values + 4) / 2),
    ):
        cmap, opacity = transfer_function(
            [xg.plot.Threshold("a", hi=-1.0, cmap="Reds_r", **options)], clim
        )
        assert np.allclose(cmap.colors[inside], reds(unit[inside]), atol=0.02), options
        assert np.array_equal(opacity, default_opacity), options
    print("PASS threshold vmin, vmax, center, norm")

    assert scalar_bar_format((-6e-5, 3e-5), 5)[::2] == (1e5, " [×10⁻⁵]")
    assert scalar_bar_format((9e4, 1.02e5), 5)[2] == " [×10⁵]"
    assert scalar_bar_format((0, 1), 5) == (1, "{:.2f}", "")
    assert scalar_bar_format((0, 60), 4) == (1, "{:.0f}", "")
    print("PASS scalar bar format")

    ds = load()
    assert axis_label(ds.w, "w") == "omega (Pa/s)"
    assert axis_label(ds.w, "w", "hPa/h") == "omega (hPa/h)"
    assert magnitude_label(ds.u, ds.v) == "wind magnitude (m s⁻¹)"
    assert magnitude_label(ds.u, ds.v, "knots") == "wind magnitude (knots)"
    print("PASS labels and units")

    data = ds.isel(time=2)
    levels = ds.sel(level=[850, 250])
    with TemporaryDirectory() as directory:
        tmp = Path(directory)

        base = mpimg.imread(xg.plot.plot3d(data, MAPPING, tmp / "w.png", **STYLE))
        assert base.shape[:2] == (1150, 1500)
        print("PASS plot3d volume")

        uv = levels.isel(time=2)
        quiver = xg.plot.VectorField(uv.u, uv.v, subsample=6)
        wind = xg.plot.plot3d(data, MAPPING, tmp / "uv.png", quiver=quiver, **STYLE)
        assert not np.array_equal(base, mpimg.imread(wind))
        xg.plot.plot3d(
            data,
            MAPPING,
            "storm.png",
            quiver=quiver,
            dpi=1200,
            **STYLE,
        )
        print("PASS plot3d quiver")

        east = data.assign_coords(lon=data.lon % 360)
        east_uv = uv.assign_coords(lon=uv.lon % 360)
        shifted = xg.plot.plot3d(
            east,
            MAPPING,
            tmp / "360.png",
            quiver=xg.plot.VectorField(east_uv.u, east_uv.v, subsample=6),
            **STYLE,
        )
        assert np.abs(mpimg.imread(wind) - mpimg.imread(shifted)).mean() < 1e-3
        print("PASS plot3d 0-360 longitude")

        bare = xg.plot.MapFeatures(coastlines=False, states=False)
        plain = xg.plot.plot3d(data, MAPPING, tmp / "bare.png", features=bare, **STYLE)
        red = xg.plot.MapFeatures(coastline_color="red", coastline_linewidth=3)
        styled = xg.plot.plot3d(data, MAPPING, tmp / "red.png", features=red, **STYLE)
        assert not np.array_equal(base, mpimg.imread(plain))
        assert not np.array_equal(base, mpimg.imread(styled))
        print("PASS plot3d map features")

        coords = {
            "level": [200, 1000],
            "lat": np.linspace(-48, -33, 16),
            "lon": np.linspace(165, 190, 26),
        }
        empty = xr.DataArray(np.zeros((2, 16, 26)), coords=coords, name="w")
        coast, none = (
            mpimg.imread(
                xg.plot.plot3d(
                    empty, MAPPING, tmp / "dateline.png", features=option, **STYLE
                )
            )
            for option in (None, bare)
        )
        assert not np.array_equal(coast, none)
        print("PASS plot3d dateline")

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
            quiver=xg.plot.VectorField(levels.u, levels.v, subsample=6),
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
