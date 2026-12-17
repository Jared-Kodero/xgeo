"""Run with: python tests/test_style.py"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import xgeo as xg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from xgeo.viz import cmaps


def main() -> None:
    for orientation in ("vertical", "horizontal"):
        fig, ax = plt.subplots()
        image = ax.imshow(np.arange(12).reshape(3, 4))
        bar = xg.plot.colorbar(image, ax=ax, orientation=orientation, label="x")
        assert bar.orientation == orientation
        plt.close(fig)
        print(f"PASS colorbar {orientation}")

    assert callable(xg.plot.resolve_cmap_params)
    print("PASS resolve_cmap_params")

    assert len(cmaps.available(show=False)) > 0
    print("PASS cmaps.available")

    cmap = cmaps.new(["#000000", "#ffffff"], N=16)
    assert ScalarMappable(Normalize(0, 1), cmap).to_rgba(1.0)[:3] == (1.0, 1.0, 1.0)
    print("PASS cmaps.new")

    before = xg.plot.get_options()
    with xg.plot.set_options():
        pass
    assert xg.plot.get_options() == before
    print("PASS set_options")


if __name__ == "__main__":
    main()
