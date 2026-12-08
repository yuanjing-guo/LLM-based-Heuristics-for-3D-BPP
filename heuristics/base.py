# heuristics/base.py
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from envs.geometry import (
    ORDERS,
    encode_choice_to_action_logits,
    grid_size,
    heights,
    placements,
)
from helpers.task_config import TaskConfig
from heuristics.feasibility import FeasibilityChecker


@dataclass(frozen=True)
class GeometrySpec:
    """Static geometry of the environment, derived from TaskConfig."""

    N: int  # visible buffer slots
    X: int  # pallet bins in x
    Y: int  # pallet bins in y
    H: int  # max pallet height in bins
    bin_size: float  # meters per bin
    n_properties: int  # properties per slot (e.g., 4: sx,sy,sz,density)


class BaseHeuristic:
    """Shared slot decoding, geometry and action encoding for packing policies."""

    name = "base"

    def __init__(self):

        N = int(TaskConfig.buffer_size)
        bin_size = float(TaskConfig.bin_size)

        X, Y = grid_size(TaskConfig.pallet.size[:2], bin_size)
        H = int(TaskConfig.pallet.max_pallet_height)
        n_properties = int(TaskConfig.box.n_properties)

        self.geom = GeometrySpec(N=N, X=X, Y=Y, H=H, bin_size=bin_size, n_properties=n_properties)

        # Feasibility checker: owns *all* hard constraints
        self.feasibility = FeasibilityChecker(X=X, Y=Y, H=H)

    # Optional episode hook

    def reset(self):
        """Override if heuristic is stateful."""
        return None

    # Convenience properties

    @property
    def N(self) -> int:
        return self.geom.N

    @property
    def X(self) -> int:
        return self.geom.X

    @property
    def Y(self) -> int:
        return self.geom.Y

    @property
    def H(self) -> int:
        return self.geom.H

    @property
    def bin_size(self) -> float:
        return self.geom.bin_size

    @property
    def n_properties(self) -> int:
        return self.geom.n_properties

    def action_dim(self) -> int:
        """Length of action logits vector expected by env."""
        return int(self.N + 6 + self.X + self.Y)

    # Buffer parsing utilities

    def get_slot_props(self, obs: dict, slot_i: int) -> np.ndarray:
        """
        Return one slot's properties array (length = n_properties).
        Env pads empty slots with zeros.
        """
        buf = obs["buffer"]
        s = slot_i * self.n_properties
        e = s + self.n_properties
        return np.asarray(buf[s:e], dtype=np.float32)

    def slot_is_empty(self, obs: dict, slot_i: int, eps: float = 1e-6) -> bool:
        """Heuristic-side check for padded empty slot."""
        props = self.get_slot_props(obs, slot_i)
        return bool(np.all(np.abs(props) < eps))

    # Size conversion utilities

    def props_to_size_bins(self, props: np.ndarray) -> np.ndarray:
        return grid_size(np.asarray(props[:3], dtype=float) / 50, self.bin_size)

    def slot_physics(self, obs, slot):
        if not 0 <= slot < self.N:
            raise IndexError("Invalid buffer slot")
        return tuple(obs["buffer_physics"].reshape(self.N, 2)[slot])

    def candidates(self, obs):
        """Yield each distinct orientation once, preserving slot and rotation order."""
        top = heights(obs["pallet_obs_density"])
        cache = {}
        for slot in range(self.N):
            if self.slot_is_empty(obs, slot):
                continue
            size = self.props_to_size_bins(self.get_slot_props(obs, slot))
            seen = set()
            for rotation in ORDERS:
                dims = tuple(self.rotate_size_bins(size, rotation))
                if dims in seen:
                    continue
                seen.add(dims)
                if dims not in cache:
                    cache[dims] = placements(top, dims, self.H, self.feasibility.min_support_ratio)
                x, y, z = cache[dims]
                if x.size:
                    yield slot, rotation, dims, x, y, z

    def rotate_size_bins(self, size_bins: np.ndarray, rot_id: int) -> np.ndarray:
        """
        Apply rot_id permutation to (dx,dy,dz).
        Example:
          size = [dx,dy,dz]
          rot_id=1 -> order=[0,2,1] -> [dx,dz,dy]
        """
        rid = rot_id
        return np.asarray(size_bins[ORDERS[rid]], dtype=int)

    # Action encoding utilities

    def encode_action_logits(
        self,
        box_slot: int,
        rot_id: int,
        x: int,
        y: int,
        low: float = -10.0,
        high: float = 10.0,
    ) -> np.ndarray:
        return encode_choice_to_action_logits(
            self.N, self.X, self.Y, box_slot, rot_id, x, y, low, high
        )

    def __call__(self, obs: dict) -> np.ndarray:
        raise NotImplementedError
