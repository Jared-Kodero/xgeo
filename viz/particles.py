"""Self-shadowed particle sampling of 3D fields, for cloud-like rendering."""

import numpy as np
from scipy.ndimage import map_coordinates, maximum_filter

__all__ = ["sample_particles"]


def _edges(centers):
    mid = (centers[1:] + centers[:-1]) / 2
    return np.concatenate(([centers[0]], mid, [centers[-1]]))


def sample_particles(
    axes,
    layers,
    *,
    invert_z=True,
    density=8e6,
    max_particles=600_000,
    shadow=0.8,
    light=(-0.7, -0.5, 0.5),
    ambient=0.45,
    seed=0,
):
    """Scatter particles through a 3D field and shade them.

    Particles are placed at random inside grid cells in proportion to the
    strength of the field, so no grid pattern shows. Each is darkened by the
    material between it and the light. No structure is added to the data.

    Parameters
    ----------
    axes : sequence of three 1D monotonic coordinate arrays (x, y, z)
    layers : list of (values, strength_function, color_function, opacity)
        values is an (nx, ny, nz) array, which may differ between layers.
        strength_function maps values to [0, 1], zero where nothing is drawn.
    density : float
        Particles per whole domain volume at full strength.
    shadow : float
        Extinction toward the light; 0 disables shading.
    light : (x, y, z)
        Direction toward the light, z pointing up on screen.

    Returns
    -------
    positions : (N, 3) array in data coordinates
    colors : (N, 3) array, shaded
    opacity : (N,) array, the layer opacity of each particle
    """
    rng = np.random.default_rng(seed)
    axes = [np.asarray(a, dtype=float) for a in axes]
    shape = np.array(layers[0][0].shape)
    lo = np.array([a.min() for a in axes])
    span = np.array([np.ptp(a) or 1.0 for a in axes])
    # Positions in the unit box as seen on screen.
    unit = [(a - l) / s for a, l, s in zip(axes, lo, span)]
    if invert_z:
        unit[2] = 1 - unit[2]
    widths = [np.abs(np.diff(_edges(u))) for u in unit]
    volume = widths[0][:, None, None] * widths[1][None, :, None] * widths[2][None, None]

    strengths = [np.nan_to_num(f(values)) for values, f, _, _ in layers]
    # A layer drawn faintly also casts a faint shadow.
    total = np.clip(sum(s * layer[3] for s, layer in zip(strengths, layers)), 0, 1)
    positions, colors, opacities = [], [], []
    for (values, strength, color, opacity), grid in zip(layers, strengths):
        # The neighborhood maximum lets particles fill the edges of a feature.
        peak = maximum_filter(grid, size=3, mode="nearest")
        expected = (density * peak * volume).ravel()
        expected *= min(1.0, 4 * max_particles / max(expected.sum(), 1))
        counts = np.floor(expected + rng.random(expected.size)).astype(int)
        cells = np.repeat(np.arange(expected.size), counts)
        if cells.size == 0:
            continue
        index = np.array(np.unravel_index(cells, tuple(shape)), dtype=float)
        index += rng.random(index.shape) - 0.5
        index = np.clip(index, 0, shape[:, None] - 1)
        found = map_coordinates(np.nan_to_num(values), index, order=1)
        keep = rng.random(cells.size) * peak.ravel()[cells] < strength(found)
        index, found = index[:, keep], found[keep]
        positions.append(index)
        colors.append(np.asarray(color(found))[:, :3])
        opacities.append(np.full(found.size, opacity))
    if not positions or not sum(p.shape[1] for p in positions):
        return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)
    index = np.concatenate(positions, axis=1)
    colors = np.concatenate(colors)
    opacities = np.concatenate(opacities)
    if index.shape[1] > max_particles:
        pick = rng.choice(index.shape[1], max_particles, replace=False)
        index, colors, opacities = index[:, pick], colors[pick], opacities[pick]

    grid_index = [np.arange(n, dtype=float) for n in shape]
    start = np.array([np.interp(i, g, u) for i, g, u in zip(index, grid_index, unit)])
    if shadow:
        direction = np.asarray(light, dtype=float)
        direction /= np.linalg.norm(direction)
        step = 0.025
        depth = np.zeros(index.shape[1])
        for k in range(1, 29):
            point = start + direction[:, None] * step * k
            inside = np.all((point >= 0) & (point <= 1), axis=0)
            sample = []
            for p, g, u in zip(point, grid_index, unit):
                order = slice(None, None, -1) if u[0] > u[-1] else slice(None)
                sample.append(np.interp(p, u[order], g[order]))
            depth += inside * map_coordinates(total, np.array(sample), order=1)
        brightness = ambient + (1 - ambient) * np.exp(-shadow * depth * step * 12)
        colors = colors * brightness[:, None]

    data = np.column_stack(
        [np.interp(i, g, a) for i, g, a in zip(index, grid_index, axes)]
    )
    return data, np.clip(colors, 0, 1), opacities
