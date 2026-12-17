import matplotlib.pyplot as plt
import numpy as np
import pytest
import xgeo as xg
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from xgeo.viz import cmaps


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_colorbar(orientation: str) -> None:
    fig, ax = plt.subplots()
    image = ax.imshow(np.arange(12).reshape(3, 4))
    bar = xg.plot.colorbar(image, ax=ax, orientation=orientation, label="x")
    assert bar.orientation == orientation


def test_resolve_cmap_params_is_exported() -> None:
    assert callable(xg.plot.resolve_cmap_params)


def test_custom_cmaps_are_listed() -> None:
    assert len(cmaps.available(show=False)) > 0


def test_new_cmap() -> None:
    cmap = cmaps.new(["#000000", "#ffffff"], N=16)
    assert ScalarMappable(Normalize(0, 1), cmap).to_rgba(1.0)[:3] == (1.0, 1.0, 1.0)


def test_options_context() -> None:
    before = xg.plot.get_options()
    with xg.plot.set_options():
        pass
    assert xg.plot.get_options() == before
