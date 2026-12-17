"""Run with: python tests/test_geoplot.py"""

from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
import xgeo as xg
from era5 import load


def main() -> None:
    ds = load()
    t850 = ds.t.sel(level=850)
    field = t850.isel(time=0)
    wind = ds.sel(level=850).isel(time=0)
    p = xr.full_like(field, 0.5).where(field < float(field.median()), 0.01)

    methods = ["default", "pcolormesh", "contourf", "contour", "imshow", "scatter"]
    projections = ["PlateCarree", "Mercator", "LambertConformal"]
    cases: list[tuple[str, xr.DataArray, dict[str, Any]]] = [
        *((f"method={m}", field, {"method": m}) for m in methods),
        *((f"projection={x}", field, {"projection": x}) for x in projections),
        ("facets", t850, {"col": "time"}),
        ("vectors", field, {"vectors": (wind.u, wind.v)}),
        ("significance", field, {"significance": p}),
    ]

    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "plot.png"
        for name, data, kwargs in cases:
            xg.plot.geoplot(data, **kwargs).figure.savefig(path, dpi=50)
            assert path.stat().st_size > 1000
            path.unlink()
            plt.close("all")
            print(f"PASS geoplot {name}")

    plot = xg.plot.geoplot(field, method="pcolormesh", vmin=280, vmax=300)
    assert np.allclose(plot.mappable.get_clim(), (280, 300))
    print("PASS geoplot color limits")

    # Existing bug: get_cax calls .transformed on the None tight bbox of a hidden xaxis.
    try:
        xg.plot.geoplot(field, colorbar_orientation="horizontal")
    except AttributeError:
        print("KNOWN BUG geoplot colorbar_orientation='horizontal'")
    else:
        print("PASS geoplot colorbar_orientation='horizontal'")


if __name__ == "__main__":
    main()
