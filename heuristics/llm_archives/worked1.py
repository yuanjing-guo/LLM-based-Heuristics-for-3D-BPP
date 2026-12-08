"""Adapted from final_version_for_unpacking@d13f9cf, with episode-local state."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from heuristics.base import BaseHeuristic
from heuristics.feasibility import NoFeasiblePlacement


class Worked1(BaseHeuristic):
    """Replace soft bases with hard arrivals, then prefer supported floor placements."""

    name = "destacking_on"
    mixed = True
    allow_removal = True

    def __init__(self):
        super().__init__()
        self.reset()

    def reset(self):
        self.rehandled = set()
        self.pending = None

    def _remove(self, obs, index, pending=None):
        # Pallet indices shift after each removal. Limit rehandling by persistent ID.
        self.rehandled.add(int(obs["pallet_ids"][index]))
        self.pending = pending
        return np.array([1, index, 0, 0, 0], np.int32)

    def _candidates(self, obs, hard):
        density = obs["pallet_obs_density"]
        heights = np.max((density > 0) * np.arange(1, self.H + 1), axis=2)
        for slot in np.flatnonzero(obs["front_ids"] >= 0):
            size = self.props_to_size_bins(self.get_slot_props(obs, slot))
            seen = set()
            for rotation in range(6):
                dx, dy, dz = dims = tuple(self.rotate_size_bins(size, rotation))
                if dims in seen or dx > self.X or dy > self.Y:
                    continue
                seen.add(dims)
                windows = sliding_window_view(heights, (dx, dy))
                z = windows.max(axis=(-2, -1))
                support = (windows == z[..., None, None]).mean(axis=(-2, -1))
                valid = (z + dz <= self.H) & (support >= self.feasibility.min_support_ratio)
                # Search one representative per priority in the original slot/rotation order.
                layers = [(0, z == 0)] if hard[slot] else [(1, z == 0)]
                layers.append((2, z > 0))
                if self.pending is not None and hard[slot]:
                    px, py, _, pw, pd, _ = self.pending
                    xx, yy = np.ogrid[:z.shape[0], :z.shape[1]]
                    overlap = (xx < px + pw) & (xx + dx > px) & (yy < py + pd) & (yy + dy > py)
                    layers.insert(0, (-1, (z == 0) & overlap))
                for priority, layer in layers:
                    choices = np.flatnonzero(valid & layer)
                    if choices.size:
                        x, y = np.unravel_index(choices[0], z.shape)
                        yield priority, slot, rotation, x, y

    def __call__(self, obs):
        hard = obs["buffer_physics"][::2] <= 0.5
        available = [i for i in np.flatnonzero(obs["removable_mask"])
                     if self.allow_removal and int(obs["pallet_ids"][i]) not in self.rehandled]
        if available and self.pending is None and np.any(hard & (obs["front_ids"] >= 0)):
            footprints = obs["pallet_footprints"][:int(obs["pallet_count"])]
            for i, fp in enumerate(footprints):
                x, y, z, dx, dy, _ = fp
                if z or obs["pallet_obs_softness"][x, y, 0] <= 0.5:
                    continue
                if i in available:
                    return self._remove(obs, i, fp.copy())
                for j in available:
                    a, b, h, w, d, _ = footprints[j]
                    if h and a < x + dx and a + w > x and b < y + dy and b + d > y:
                        return self._remove(obs, j)
        choice = min(self._candidates(obs, hard), default=None)
        self.pending = None
        if choice is not None:
            return np.array([0, *choice[1:]], np.int32)
        if available:
            return self._remove(obs, available[0])
        raise NoFeasiblePlacement


class Worked1PlaceOnly(Worked1):
    """Ablation with identical candidate ranking and no removal actions."""

    name = "destacking_off"
    allow_removal = False
