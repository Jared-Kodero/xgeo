"""Random particle rendering of a 3D field, for cloud-like plots."""

import numpy as np
from scipy.ndimage import map_coordinates

MAX_PARTICLES = 600_000


def sample_particles(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    colors: np.ndarray,
    weight: np.ndarray,
    *,
    invert_z: bool = True,
    density: float = 8e6,
    shadow: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Scatter particles with the density of the gridded weight.

    X, Y, Z (coordinates), weight (0 to 1) and colors (RGBA) are given on one 3D
    grid, which may be stretched or curvilinear. Returns the x, y, z and RGBA of
    the particles, darkened by the material above them. density is the particle
    count of a full domain at weight 1.
    """
    rng = np.random.default_rng(0)
    rise = [np.nanmean(g) for g in np.gradient(Z)]
    axis = int(np.argmax(np.abs(rise)))  # the vertical array axis
    top_last = (rise[axis] > 0) != invert_z  # index increases up the screen

    # Material above each node, as a fraction of the domain height.
    height = np.abs(np.gradient(Z, axis=axis)) / (np.nanmax(Z) - np.nanmin(Z))
    layer = np.nan_to_num(weight * height)
    ordered = np.flip(layer, axis) if top_last else layer
    above = np.cumsum(ordered, axis) - ordered
    if top_last:
        above = np.flip(above, axis)
    light = 0.45 + 0.55 * np.exp(-12 * shadow * above)

    # Volume of the cell around each node; boundary cells are half cells.
    jacobian = np.stack([np.stack(np.gradient(c), -1) for c in (X, Y, Z)], -2)
    volume = np.abs(np.linalg.det(jacobian))
    for k in range(volume.ndim):
        volume[(slice(None),) * k + (0,)] /= 2
        volume[(slice(None),) * k + (-1,)] /= 2
    expected = np.nan_to_num(density * weight * volume / np.nansum(volume))
    expected *= min(1.0, MAX_PARTICLES / max(expected.sum(), 1.0))
    nodes = np.repeat(np.arange(weight.size), rng.poisson(expected).ravel())
    index = np.array(np.unravel_index(nodes, weight.shape), dtype=float)
    # Jitter each particle within the grid cell centred on its node.
    index += rng.uniform(-0.5, 0.5, index.shape)
    end = np.array(weight.shape)[:, None] - 1
    index = end - np.abs(end - np.abs(index))  # reflect at the boundaries

    rgba = colors.reshape(-1, 4)[nodes]
    rgba[:, :3] *= light.ravel()[nodes, None]
    x, y, z = (map_coordinates(c, index, order=1) for c in (X, Y, Z))
    return x, y, z, rgba
