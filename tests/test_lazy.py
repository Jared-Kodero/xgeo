"""Run with: python tests/test_lazy.py"""

import sys

import xgeo as xg

HEAVY = ("cartopy", "skimage")


def main() -> None:
    loaded = [name for name in (*HEAVY, "xgeo.viz.plot") if name in sys.modules]
    assert not loaded, loaded
    print("PASS import xgeo is lazy")

    import matplotlib as mpl

    assert {"cmo.thermal", "rocket"} <= set(mpl.colormaps)
    print("PASS colormaps registered at import")

    assert callable(xg.plot.geoplot)
    assert "xgeo.viz.plot" in sys.modules
    print("PASS plot loads on first use")

    for name in xg.__all__:
        getattr(xg, name)
    print("PASS public names resolve")


if __name__ == "__main__":
    main()
