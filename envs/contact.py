"""Contact compliance for rigid bodies. Softness is a dimensionless task label."""

import numpy as np

PROTOCOL = "pallet-v2"
HARD_THRESHOLD = 0.5
SETTLE_STEPS = 80
MAX_DISPLACEMENT = 0.01
MAX_TILT_RAD = np.deg2rad(10.0)


def contact_parameters(mode, softness):
    # Positive solref is (time constant, damping ratio). Keep damping critical.
    if mode == "rigid":
        return dict(solref=[0.010, 1.0], solimp=[0.99, 0.99, 0.001])
    if mode != "soft" or not np.isfinite(softness) or softness <= 0:
        raise ValueError("Expected rigid or soft mode and a positive softness")
    return dict(solref=[0.010 + 0.025 * softness, 1.0], solimp=[0.9, 0.95, 0.001])


def stable_poses(positions, quats_wxyz, targets_xyzw):
    displacement = np.linalg.norm(positions - targets_xyzw[:, :3], axis=1)
    # Opposite quaternion signs describe the same orientation.
    dots = np.abs(np.sum(quats_wxyz * targets_xyzw[:, [6, 3, 4, 5]], axis=1))
    return bool(
        np.all(displacement <= MAX_DISPLACEMENT) and np.all(dots >= np.cos(MAX_TILT_RAD / 2))
    )
