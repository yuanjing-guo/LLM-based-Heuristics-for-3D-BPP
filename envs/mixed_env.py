"""PLACE and vertical REMOVE share the same committed pallet state."""

import numpy as np
from gymnasium import spaces

from env import BoxPlanningEnvWrapper
from envs.scheduler import CandidateScheduler
from heuristics.feasibility import RemovalFeasibilityChecker


class MixedBoxPlanningEnvWrapper(BoxPlanningEnvWrapper):
    def __init__(self, *, allow_removal=True, cooldown=5, **kwargs):
        self.allow_removal = allow_removal
        self.cooldown = cooldown
        super().__init__(**kwargs)
        if allow_removal:
            high = self.action_space.high.copy()
            high[:2] = [1, max(self.N_visible_boxes, self.env.total_box_number) - 1]
            self.action_space = spaces.Box(np.zeros_like(high), high, dtype=np.int32)

    def reset(self, *, seed=None, options=None):
        self.scheduler = CandidateScheduler(self.cooldown)
        self.removals = 0
        result = super().reset(seed=seed, options=options)
        self.staging_lanes = {bid: i for i, bid in enumerate(self.env.unplaced_box_ids)}
        return result

    def _invalid(self, message):
        return (
            self._observe(),
            0.0,
            True,
            False,
            {"termination_reason": "invalid_action", "error": message},
        )

    def step(self, action):
        a = np.asarray(action)
        if (
            a.shape != (5,)
            or a.dtype.kind not in "iu"
            or np.any(a < 0)
            or np.any(a > self.action_space.high)
        ):
            return self._invalid("Expected five integers within action bounds")
        op, index, rot, x, y = map(int, a)
        env = self.env
        if op == 1:
            if (
                rot
                or x
                or y
                or not self.allow_removal
                or index >= len(env.footprints)
                or not (
                    env.mesh_mask[index]
                    if env.flex is not None
                    else RemovalFeasibilityChecker.is_top_removable(
                        env.obs["pallet_obs_density"], env.footprints[index]
                    )
                )
            ):
                return self._invalid("Unavailable or occluded removal target")
            return self._remove(index)
        _, reward, done, info = env.step(a)
        if "footprint" in info:
            self.scheduler.advance(env.unplaced_box_ids, self.N_visible_boxes)
            env.update_obs_buffer()
        return self._observe(), reward, done, False, info

    def _remove(self, index):
        env = self.env
        env.step_counter += 1
        bid = env.boxes_on_pallet_id.pop(index)
        del env.boxes_on_pallet_target_pose[bid]
        x, y, z, dx, dy, dz = env.footprints.pop(index)
        if env.flex is None:
            for key in ("pallet_obs_density", "pallet_obs_softness"):
                env.obs[key][x : x + dx, y : y + dy, z : z + dz] = 0
            env.park_box(bid, self.staging_lanes[bid])
        self.removals += 1
        self.scheduler.advance(env.unplaced_box_ids, self.N_visible_boxes, bid)
        env.update_obs_buffer()
        if env.flex is not None:
            unstable = not env.flex.settle(remove=bid)
            if env.flex.failure != "simulation_error":
                env.sync_mesh()
            else:
                env.mesh_mask = np.delete(env.mesh_mask, index)
        else:
            unstable = not env.settle()
        reward, info = env.reward_func(2 if unstable else 0)
        info.update(removed_box_id=int(bid), removed_index=index, action_kind="remove")
        env.save_frame()
        return self._observe(), reward, unstable, False, info
