"""Auditable interpretations of the presentation prompts, separate from raw generations."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from envs.contact import HARD_THRESHOLD
from heuristics.base import BaseHeuristic
from heuristics.feasibility import NoFeasiblePlacement, full_hard_support
from heuristics.rigid_policies import Initial, Ranked


class InitialSoft(Initial):
    name = "before_training_soft_v2"


class Simple(Ranked):
    name = "worker_guidance_simple_soft_v2"

    def score(self, obs, top, dims, x, y, z):
        dx, dy, dz = dims
        edge = np.minimum.reduce([x, y, self.X - x - dx, self.Y - y - dy])
        below = np.zeros(len(x))
        if "pallet_obs_softness" in obs and "buffer_physics" in obs:
            layers = sliding_window_view(obs["pallet_obs_softness"], (dx, dy), axis=(0, 1))
            elevated = z > 0
            below[elevated] = layers[x[elevated], y[elevated], z[elevated] - 1].mean(axis=(1, 2))
        # Above the maximum occupied layer all voxels inside the new box are empty.
        return 0.1 * z + 0.05 * below + 0.01 * (dx * dy * dz) - 0.005 * edge


class Specific(BaseHeuristic):
    """Hard bases first, then soft boxes on hard supports, then ordinary first fit."""

    name = "worker_guidance_specific_soft_v2"

    def __call__(self, obs):
        fallback = upper = None
        for slot, rot, (dx, dy, dz), x, y, z in self.candidates(obs):
            if fallback is None:
                fallback = (slot, rot, x[0], y[0])
            label, _ = self.slot_physics(obs, slot)
            if 0 < label <= HARD_THRESHOLD:
                floor = np.flatnonzero(z == 0)
                if floor.size:
                    i = floor[0]
                    return self.encode_action_logits(slot, rot, x[i], y[i])
            elif label > HARD_THRESHOLD and upper is None:
                for i in np.flatnonzero(z > 0):
                    if full_hard_support(obs, x[i], y[i], z[i], dx, dy):
                        upper = (slot, rot, x[i], y[i])
                        break
        if fallback is None:
            raise NoFeasiblePlacement
        return self.encode_action_logits(*(upper or fallback))


class ExpertSoft(BaseHeuristic):
    """Strict horizontal, hard-supported, low-layer policy from slide 36."""

    name = "expert_guidance_soft_v2"

    def __call__(self, obs):
        footprints = obs["pallet_footprints"][: int(obs["pallet_count"])]
        used = {(x, y, dx, dy) for x, y, _, dx, dy, _ in footprints}
        best = None
        for slot, rot, (dx, dy, dz), x, y, z in self.candidates(obs):
            if dz > min(dx, dy):
                continue
            label, _ = self.slot_physics(obs, slot)
            if label <= 0:
                raise ValueError("Expert soft policy requires contact observations")
            for i in np.argsort(z, kind="stable"):
                key = (z[i], x[i], y[i], slot, rot)
                if best is not None and key >= best:
                    break
                if z[i] == 0:
                    if label > HARD_THRESHOLD:
                        continue
                elif (x[i], y[i], dx, dy) in used or not full_hard_support(
                    obs, x[i], y[i], z[i], dx, dy
                ):
                    continue
                best = key
                break
        if best is None:
            raise NoFeasiblePlacement
        _, x, y, slot, rot = best
        return self.encode_action_logits(slot, rot, x, y)


SOFT = (InitialSoft, Simple, Specific, ExpertSoft)
