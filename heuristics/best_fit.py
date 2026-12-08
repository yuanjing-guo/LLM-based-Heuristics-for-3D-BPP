# heuristics/best_fit.py
import numpy as np

from heuristics.feasibility import NoFeasiblePlacement
from heuristics.first_fit import FirstFit


class BestFit(FirstFit):
    """
    Best-Fit 3D packing heuristic (top-loading).

    Identical candidate space to First-Fit (heightmap-based flat rectangles).
    Only differs in placement selection via a physics-aware Best-Fit score.
    """

    name = "best_fit"

    def __init__(self):
        super().__init__()

        # scoring weights (tuned for palletization + physics)
        self.w_footprint = 1.0  # absolute footprint usage
        self.w_platform = 0.3  # prefer larger platforms
        self.w_height = -0.5  # penalize higher placement
        self.w_shape = -0.05  # mild regularization

    def __call__(self, obs: dict) -> np.ndarray:
        pallet = obs["pallet_obs_density"]
        Kb = self.N  # visible items

        candidates = self.extract_candidates(pallet)

        best_score = None
        best_action = None

        for z, x, y, dx_max, dy_max in candidates:
            for slot in range(Kb):
                if self.slot_is_empty(obs, slot):
                    continue

                props = self.get_slot_props(obs, slot)
                size_bins = self.props_to_size_bins(props)

                for rot_id in range(6):
                    dx, dy, dz = self.rotate_size_bins(size_bins, rot_id)

                    if dx > dx_max or dy > dy_max:
                        continue

                    if not self.feasibility.is_feasible(
                        pallet_obs=pallet,
                        x=x,
                        y=y,
                        dx=dx,
                        dy=dy,
                        dz=dz,
                        z=z,
                    ):
                        continue

                    # Physics-aware Best-Fit score
                    footprint = dx * dy  # absolute area used
                    platform = dx_max * dy_max  # size of supporting surface
                    height = z  # placement height
                    shape = abs(dx - dy)  # mild regularization

                    score = (
                        self.w_footprint * footprint
                        + self.w_platform * platform
                        + self.w_height * height
                        + self.w_shape * shape
                    )

                    if best_score is None or score > best_score:
                        best_score = score
                        best_action = self.encode_action_logits(
                            box_slot=slot,
                            rot_id=rot_id,
                            x=x,
                            y=y,
                        )

        if best_action is not None:
            return best_action

        raise NoFeasiblePlacement
