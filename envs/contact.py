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


FLEX_PROTOCOL = "pallet-flex-v1"
FLEX_DT = 0.00025
FLEX_GRID = 3
FLEX_RADIUS = 0.0001
FLEX_DURATION = 0.16
FLEX_CONTACT = {"solref": [0.002, 1.0], "solimp": [0.99, 0.99, 0.001]}


def flex_failure(rest, points, limits, elements):
    """Measure shortening along material columns independently of rigid motion."""
    if not np.isfinite(points).all():
        return "simulation_error", None
    tets = points[:, elements]
    edges = tets[:, :, 1:] - tets[:, :, :1]
    if np.any(np.linalg.det(edges) <= 0):
        return "simulation_error", None
    n = round(points.shape[1] ** (1 / 3))
    columns = points.reshape(len(points), -1, n, 3)
    lengths = np.linalg.norm(columns[:, :, -1] - columns[:, :, 0], axis=2)
    height = rest[:, n - 1, 2] - rest[:, 0, 2]
    strain = np.maximum(0, 1 - lengths.min(axis=1) / height)
    if np.any(strain >= limits):
        return "compression_failure", strain
    # Fit the rotation to all vertices. Vertical settling is handled by strain.
    center = points.mean(axis=1)
    target = rest.mean(axis=1)
    cross = (rest - target[:, None]).transpose(0, 2, 1) @ (points - center[:, None])
    u, _, vt = np.linalg.svd(cross)
    cosine = (np.trace(u @ vt, axis1=1, axis2=2) - 1) / 2
    if np.any(np.linalg.norm((center - target)[:, :2], axis=1) > MAX_DISPLACEMENT) or np.any(
        cosine < np.cos(MAX_TILT_RAD)
    ):
        return "unstable", strain
    return None, strain
