# heuristics/feasibility.py
import numpy as np

from envs.contact import HARD_THRESHOLD
from envs.geometry import MIN_SUPPORT, landing_height


class NoFeasiblePlacement(Exception):
    """The policy exhausted its legal candidates for the current observation."""


class RemovalFeasibilityChecker:
    """A vertical lift must clear every voxel above the entire box."""

    @staticmethod
    def is_top_removable(density, footprint):
        x, y, z, dx, dy, dz = map(int, footprint)
        width, depth, height = density.shape
        if (
            min(x, y, z) < 0
            or min(dx, dy, dz) <= 0
            or x + dx > width
            or y + dy > depth
            or z + dz > height
        ):
            return False
        return not np.any(density[x : x + dx, y : y + dy, z + dz :] > 0)

    @classmethod
    def compute_removable_mask(cls, density, footprints):
        return np.array([cls.is_top_removable(density, fp) for fp in footprints], dtype=np.int8)


class FeasibilityChecker:
    """
    Centralized hard-constraint checker for placements.

    Conventions:
      - pallet_obs shape: (X, Y, H)
      - x,y are footprint start indices (lower-left/start corner in discrete grid)
      - dx,dy,dz are box sizes in bins after rotation
      - z is computed placement height index (bin level)
      - Placement occupies [x:x+dx, y:y+dy, z:z+dz)
    """

    def __init__(self, X: int, Y: int, H: int, min_support_ratio: float = MIN_SUPPORT):
        self.X = int(X)
        self.Y = int(Y)
        self.H = int(H)
        self.min_support_ratio = float(min_support_ratio)

    def is_within_pallet(self, x: int, y: int, dx: int, dy: int) -> bool:
        """
        HARD constraint:
        Box footprint must be fully inside pallet.

        Correct condition (important!):
          x + dx <= X  and  y + dy <= Y

        Because slicing in Python uses half-open interval [x, x+dx),
        the largest valid x is X-dx (inclusive).
        """
        x = int(x)
        y = int(y)
        dx = int(dx)
        dy = int(dy)

        if dx <= 0 or dy <= 0:
            return False

        return (x >= 0) and (y >= 0) and (x + dx <= self.X) and (y + dy <= self.Y)

    def surface_landing(self, surface, x, y, dx, dy, pitch):
        """Use continuous height for release and the same quantized support as the policy."""
        patch = surface[x : x + dx, y : y + dy]
        level = np.rint(patch / pitch)
        if np.mean(level == level.max()) < self.min_support_ratio:
            raise ValueError("Insufficient deformed support")
        return float(patch.max())

    def height_ok(self, z: int, dz: int) -> bool:
        """
        HARD constraint:
        Box height must not exceed pallet height.
        """
        z = int(z)
        dz = int(dz)
        if dz <= 0:
            return False
        return (z >= 0) and (z + dz <= self.H)

    def supported(self, pallet_obs: np.ndarray, x: int, y: int, dx: int, dy: int, z: int) -> bool:
        """
        Support/stability proxy.

        - If z == 0: on the ground -> always supported.
        - Else: check how much of the footprint is supported by the layer below (z-1).

        min_support_ratio is a hard threshold here:
          support_ratio >= min_support_ratio  => OK
        """
        z = int(z)
        if z == 0:
            return True

        # must have something below, otherwise invalid
        if z - 1 < 0:
            return False

        # NOTE: caller must ensure within pallet, otherwise slicing can be wrong
        support_area = pallet_obs[x : x + dx, y : y + dy, z - 1]

        if support_area.size == 0:
            return False

        support_ratio = float(np.mean(support_area > 0))
        return support_ratio >= self.min_support_ratio

    def is_feasible(
        self, pallet_obs: np.ndarray, x: int, y: int, dx: int, dy: int, dz: int, z: int
    ) -> bool:
        """
        Final feasibility = intersection of all HARD constraints
        + support proxy.

        This function is the *single source of truth* for:
          - boundary constraints
          - height constraint
          - support constraint
        """
        return (
            self.is_within_pallet(x, y, dx, dy)
            and self.height_ok(z, dz)
            and z == landing_height(pallet_obs, x, y, dx, dy)
            and self.supported(pallet_obs, x, y, dx, dy, z)
        )


def full_hard_support(obs, x, y, z, dx, dy):
    if z <= 0:
        return False
    area = np.s_[x : x + dx, y : y + dy, z - 1]
    labels = obs["pallet_obs_softness"][area]
    return bool(
        np.all(obs["pallet_obs_density"][area] > 0)
        and np.all((labels > 0) & (labels <= HARD_THRESHOLD))
    )
