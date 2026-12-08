"""Centimetre grid geometry and the compatibility boundary for legacy actions."""

from itertools import permutations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

ORDERS = {i: np.array(p) for i, p in enumerate(permutations(range(3)))}
MIN_SUPPORT = 0.8


def grid_size(metres, bin_size):
    cells = np.asarray(metres, dtype=float) / bin_size
    rounded = np.rint(cells)
    if not np.allclose(cells, rounded, rtol=0, atol=1e-5) or np.any(rounded <= 0):
        raise ValueError("Dimensions must be positive whole grid cells")
    return rounded.astype(int)


def heights(pallet):
    return np.max((pallet > 0) * np.arange(1, pallet.shape[2] + 1), axis=2)


def landing_height(pallet, x, y, dx, dy):
    layers = np.flatnonzero(np.any(pallet[x : x + dx, y : y + dy] > 0, axis=(0, 1)))
    return int(layers[-1]) + 1 if layers.size else 0


def placements(heightmap, size, limit, min_support=MIN_SUPPORT):
    """Return feasible x, y, z arrays in scan order, including overhangs."""
    dx, dy, dz = size
    if dx > heightmap.shape[0] or dy > heightmap.shape[1] or dz > limit:
        return np.empty((3, 0), dtype=int)
    view = sliding_window_view(heightmap, (dx, dy))
    z = view.max(axis=(2, 3))
    supported = (view == z[..., None, None]).mean(axis=(2, 3)) >= min_support
    x, y = np.nonzero(supported & (z + dz <= limit))
    return x, y, z[x, y]


def place_action(values, n, width, depth):
    """Normalize four indices, five integers or the archived logits layout."""
    a = np.asarray(values)
    sizes = (n, 6, width, depth)
    if a.shape == (sum(sizes),) and a.dtype.kind in "iuf" and np.isfinite(a).all():
        a = np.array([v.argmax() for v in np.split(a, np.cumsum(sizes)[:-1])])
    if a.shape == (5,) and a[0] == 0:
        a = a[1:]
    if a.shape != (4,) or a.dtype.kind not in "iu" or (a < 0).any() or (a >= sizes).any():
        raise ValueError("Invalid PLACE indices or logits")
    return np.array([0, *a], dtype=np.int32)


def encode_choice_to_action_logits(N, X, Y, box_i, rot_i, x_i, y_i, low=-10.0, high=10.0):
    indices = place_action((box_i, rot_i, x_i, y_i), N, X, Y)[1:]
    result = np.full(N + 6 + X + Y, low, dtype=np.float32)
    result[indices + np.array([0, N, N + 6, N + 6 + X])] = high
    return result
