"""Gymnasium PLACE / REMOVE actions over the shared placement simulator."""
import numpy as np
from gymnasium import spaces

from env import BoxPlanningEnvWrapper, encode_choice_to_action_logits
from envs.scheduler import CandidateScheduler
from heuristics.feasibility import RemovalFeasibilityChecker


class MixedBoxPlanningEnvWrapper(BoxPlanningEnvWrapper):
    """Use pallet indices for actions and persistent body IDs for tracking."""

    def __init__(self, *, allow_removal=True, cooldown=5, **kwargs):
        self.allow_removal = allow_removal
        self.cooldown = cooldown
        super().__init__(**kwargs)
        n = self.N_visible_boxes
        total = self.env.total_box_number
        x, y = map(int, self.pallet_size_discrete)
        self.action_space = spaces.Box(
            low=np.zeros(5, dtype=np.int32),
            high=np.array([1, max(n, total) - 1, 5, x - 1, y - 1], dtype=np.int32),
            dtype=np.int32,
        )
        self.observation_space = spaces.Dict({
            **self.observation_space.spaces,
            "front_ids": spaces.Box(-1, max(self.env.boxes_ids), (n,), np.int32),
            "pallet_ids": spaces.Box(-1, max(self.env.boxes_ids), (total,), np.int32),
            "pallet_count": spaces.Discrete(total + 1),
            "pallet_footprints": spaces.Box(0, max(x, y, self.env.max_pallet_height),
                                            (total, 6), np.int32),
            "removable_mask": spaces.MultiBinary(total),
        })

    def reset(self, *, seed=None, options=None):
        _, info = super().reset(seed=seed, options=options)
        self.scheduler = CandidateScheduler(self.cooldown)
        self.footprints = []
        self.removals = 0
        return self._observe(), info

    def _observe(self):
        env = self.env
        total = env.total_box_number
        n = self.N_visible_boxes
        count = len(self.footprints)
        obs = env.obs
        front = np.full(n, -1, np.int32)
        ids = np.full(total, -1, np.int32)
        boxes = np.zeros((total, 6), np.int32)
        mask = np.zeros(total, np.int8)
        front[:min(n, len(env.unplaced_box_ids))] = env.unplaced_box_ids[:n]
        ids[:count] = env.boxes_on_pallet_id
        if count:
            boxes[:count] = self.footprints
            if self.allow_removal:
                mask[:count] = RemovalFeasibilityChecker.compute_removable_mask(
                    obs["pallet_obs_density"], self.footprints)
        obs.update(front_ids=front, pallet_ids=ids, pallet_count=np.int64(count),
                   pallet_footprints=boxes, removable_mask=mask)
        return obs

    def _invalid(self, message):
        return self.env.obs, 0.0, True, False, {"termination_reason": "invalid_action", "error": message}

    def step(self, action):
        a = np.asarray(action)
        if (a.shape != (5,) or a.dtype.kind not in "iu" or np.any(a < 0)
                or np.any(a > self.action_space.high)):
            return self._invalid("Expected five integers within action bounds")
        op, index, rot, x, y = map(int, a)
        env = self.env
        if op == 1:
            if (rot or x or y or not self.allow_removal or index >= len(self.footprints)
                    or not RemovalFeasibilityChecker.is_top_removable(
                        env.obs["pallet_obs_density"], self.footprints[index])):
                return self._invalid("Unavailable or occluded removal target")
            return self._remove(index)
        if index >= min(self.N_visible_boxes, len(env.unplaced_box_ids)):
            return self._invalid("Empty or invalid buffer slot")
        logits = encode_choice_to_action_logits(self.N_visible_boxes, *self.pallet_size_discrete,
                                                index, rot, x, y)
        _, reward, done, truncated, info = super().step(logits)
        if "footprint" in info:
            self.footprints.append(info["footprint"])
            self.scheduler.advance(env.unplaced_box_ids, self.N_visible_boxes)
            env.update_obs_buffer()
        return self._observe(), reward, done, truncated, info

    def _remove(self, index):
        env = self.env
        env.step_counter += 1
        box_id = env.boxes_on_pallet_id.pop(index)
        del env.boxes_on_pallet_target_pose[box_id]
        x, y, z, dx, dy, dz = self.footprints.pop(index)
        for key in ("pallet_obs_density", "pallet_obs_softness"):
            env.obs[key][x:x + dx, y:y + dy, z:z + dz] = 0
        # Stage each object in a distinct lane outside the work area until re-entry.
        pos = np.array([2.0 + 0.2 * env.boxes_ids.index(box_id), 0.0, 0.8])
        env.place_box(env.id_to_box_obj[box_id], pos, np.array([0., 0., 0., 1.]))
        self.removals += 1
        self.scheduler.advance(env.unplaced_box_ids, self.N_visible_boxes, box_id)
        env.update_obs_buffer()
        for _ in range(40):
            env.sim_forward(1)
            if not env.check_stable():
                break
        unstable = not env.check_stable()
        reward, info = env.reward_func(2 if unstable else 0)
        info.update(removed_box_id=int(box_id), removed_index=index)
        env.save_frame()
        return self._observe(), reward, unstable, False, info
