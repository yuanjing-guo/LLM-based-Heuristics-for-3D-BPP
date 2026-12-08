"""Reproduce the archived scoring rules with explicit candidate exhaustion."""

import numpy as np

from envs.geometry import heights
from heuristics.base import BaseHeuristic
from heuristics.feasibility import NoFeasiblePlacement


class Initial(BaseHeuristic):
    name = "before_training_v2"

    def __call__(self, obs):
        for slot, rotation, _, x, y, _ in self.candidates(obs):
            return self.encode_action_logits(slot, rotation, x[0], y[0])
        raise NoFeasiblePlacement


class Ranked(BaseHeuristic):
    """Stable tie breaking follows slot, rotation, x, then y."""

    def __call__(self, obs):
        best = None
        best_score = -np.inf
        top = heights(obs["pallet_obs_density"])
        for slot, rotation, dims, x, y, z in self.candidates(obs):
            scores = self.score(obs, top, dims, x, y, z)
            i = np.argmax(scores)
            if scores[i] > best_score:
                best_score = scores[i]
                best = (slot, rotation, x[i], y[i])
        if best is None:
            raise NoFeasiblePlacement
        return self.encode_action_logits(*best)


class Worker(Ranked):
    name = "worker_guidance_v2"

    def score(self, obs, top, dims, x, y, z):
        return np.full_like(x, np.prod(dims))


class Expert(Ranked):
    name = "expert_guidance_v2"
    revision = 1

    def score(self, obs, top, dims, x, y, z):
        dx, dy, dz = dims
        value = dx * dy / (self.X * self.Y) - z / self.H
        if self.revision == 1:
            return value
        limit = min(dx, dy) if self.revision == 2 else 3
        gaps = np.zeros_like(value)
        for width in (x, self.X - x - dx, y, self.Y - y - dy):
            scale = limit if self.revision == 2 else 1
            gaps += np.where((width > 0) & (width < limit), 0.1 * (limit - width) / scale, 0)
        value -= gaps
        if self.revision == 3:
            # Integral images count occupied neighbours in the one-cell perimeter.
            def ring_sum(field):
                prefix = np.pad(field.cumsum(0).cumsum(1), ((1, 0), (1, 0)))

                def rect(a, b, c, d):
                    return prefix[c, d] - prefix[a, d] - prefix[c, b] + prefix[a, b]

                return rect(
                    np.maximum(x - 1, 0),
                    np.maximum(y - 1, 0),
                    np.minimum(x + dx + 1, self.X),
                    np.minimum(y + dy + 1, self.Y),
                ) - rect(x, y, x + dx, y + dy)

            count = ring_sum(top > 0)
            mean = ring_sum(top) / np.maximum(count, 1)
            value -= np.where((z > 0) & (count > 0), np.abs(z + dz - mean) / self.H * 0.3, 0)
        return value


class Expert2(Expert):
    name = "expert_guidance_2_v2"
    revision = 2


class Expert3(Expert):
    name = "expert_guidance_3_v2"
    revision = 3


RIGID = (Initial, Worker, Expert, Expert2, Expert3)
