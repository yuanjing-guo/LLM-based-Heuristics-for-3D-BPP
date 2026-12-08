"""Prefer the lowest available layer, then the corner nearest the origin."""

from heuristics.rigid_policies import Ranked


class FloorBuilding(Ranked):
    name = "floor_building"

    def score(self, obs, top, dims, x, y, z):
        return -(z * (self.X + self.Y) + x + y)
