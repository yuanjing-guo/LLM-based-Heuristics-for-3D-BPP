"""Largest feasible box in its original orientation, then lowest layer."""

import numpy as np

from heuristics.base import BaseHeuristic
from heuristics.feasibility import NoFeasiblePlacement


class LargestVolumeLowestZ(BaseHeuristic):
    name = "largest_volume_lowest_z"

    def __call__(self, obs):
        best = None
        for slot, rot, dims, x, y, z in self.candidates(obs):
            if rot:
                continue
            i = np.argmin(z * (self.X + self.Y) + x + y)
            key = (-np.prod(dims), slot, x[i], y[i])
            if best is None or key < best:
                best = key
        if best is None:
            raise NoFeasiblePlacement
        _, slot, x, y = best
        return self.encode_action_logits(slot, 0, x, y)
