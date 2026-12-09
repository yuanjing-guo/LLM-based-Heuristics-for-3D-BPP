"""Controlled compression tests use identical size, friction and release geometry."""

import numpy as np
import pytest

from core.context import task_scope, validate_task
from env import BoxPlanningEnvWrapper
from envs.contact import FLEX_RADIUS, flex_failure
from envs.deformable import FlexScene, Solid
from helpers.task_config import TaskConfig


def cube(z, *, density=500, young=60000, offset=0, limit=0.12):
    cfg = dict(TaskConfig.box.type_dict[1], density=density, young=young, critical_strain=limit)
    return Solid(np.array([0.05 + offset, 0.05, z + 0.03]), np.full(3, 0.06), cfg)


def stack(young=60000, load=5000, offset=0, grid=3, dt=0.00025):
    scene = FlexScene(TaskConfig.pallet.size, grid=grid, dt=dt)
    assert scene.settle(add=(1, cube(0, young=young)))
    z = scene.vertices[0, :, 2].max() + FLEX_RADIUS
    assert scene.settle(add=(2, cube(z, density=load, young=180000, offset=offset)))
    assert scene.model.nflex == 2 and scene.model.nflexelem == 12 * (grid - 1) ** 3
    assert scene.model.body_mass.sum() == pytest.approx((500 + load) * 0.06**3)
    return scene


def test_material_and_load_change_physical_shortening():
    soft = stack()
    hard = stack(young=180000)
    light = stack(load=500)
    assert soft.strains[1] > hard.strains[1] > light.strains[1] > 0
    assert soft.peak_strain > hard.peak_strain > light.peak_strain
    assert np.ptp(soft.vertices[0, :, 2]) < np.ptp(hard.vertices[0, :, 2])


def test_off_center_load_and_accumulated_load():
    centered, offset = stack(), stack(offset=0.01)
    assert np.ptp(offset.vertices[0, 2::3, 2]) > np.ptp(centered.vertices[0, 2::3, 2]) + 0.001
    two = stack(load=500)
    previous = two.strains[1]
    z = two.vertices[1, :, 2].max() + FLEX_RADIUS
    assert two.settle(add=(3, cube(z, density=2000, young=180000)))
    assert two.strains[1] > previous
    assert two.strains[1] > two.strains[2]


def test_parameter_refinement_preserves_peak_response():
    coarse = stack()
    half_dt = stack(dt=0.000125)
    refined = stack(grid=4, dt=0.000125)
    assert abs(coarse.peak_strain - half_dt.peak_strain) < 0.01
    assert abs(half_dt.peak_strain - refined.peak_strain) < 0.01


def test_overload_does_not_commit_candidate():
    with task_scope(
        {
            "buffer_size": 2,
            "boxes": [
                {"type": 1, "count": 1, "critical_strain": 0.05},
                {"type": 1, "count": 1, "density": 5000, "young": 180000},
            ],
        }
    ):
        wrapper = BoxPlanningEnvWrapper(physics_mode="deformable")
        try:
            obs, _ = wrapper.reset(seed=17)
            slot = int(np.argmin(obs["buffer"].reshape(-1, 4)[:, 3]))
            before, _, done, _, _ = wrapper.step([0, slot, 0, 0, 0])
            assert not done
            after, reward, done, _, info = wrapper.step([0, 0, 0, 0, 0])
            assert done and info["termination_reason"] == "compression_failure"
            assert info["failure_box"] == before["pallet_ids"][0]
            assert info["peak_strain"] >= 0.05 and reward == pytest.approx(216 / 12500)
            mesh = wrapper.env.flex.replay_mesh()
            assert mesh["solver_valid"] and len(mesh["solver_ids"]) == 2
            assert len(set(wrapper.env.voxel_owner.ravel()) - {-1}) == 1
            assert after["pallet_count"] == 1
            np.testing.assert_array_equal(before["pallet_obs_density"], after["pallet_obs_density"])
            np.testing.assert_array_equal(before["surface_height_m"], after["surface_height_m"])
        finally:
            wrapper.close()


def test_shape_rotation_translation_and_inversion_are_distinct():
    scene = FlexScene(TaskConfig.pallet.size)
    assert scene.settle(add=(1, cube(0)))
    rest = scene.rest

    def failure(points):
        return flex_failure(rest, points, scene.limits, scene.elements)[0]

    assert failure(rest + [0, 0, -0.015]) is None
    assert failure(rest + [0.015, 0, 0]) == "unstable"
    center = rest.mean(axis=1)
    assert failure((rest - center) @ np.diag([1, 1, 0.8]) + center) == "compression_failure"
    assert failure((rest - center) @ np.diag([1, 1, -1]) + center) == "simulation_error"
    assert failure((rest - center) @ np.diag([-1, -1, 1]) + center) == "unstable"
    assert failure(rest * np.nan) == "simulation_error"


@pytest.mark.parametrize(
    "key,value",
    [
        ("young", 0),
        ("poisson", 0.5),
        ("damping", -1),
        ("critical_strain", 1),
    ],
)
def test_bad_material_is_rejected(key, value):
    with pytest.raises(ValueError):
        validate_task({"boxes": [{"type": 1, key: value}]})


def test_reloading_after_release_exceeds_default_limit_only_for_soft_base():
    for young in (60000, 180000):
        scene = stack(young=young)
        loaded = scene.strains[1]
        assert scene.settle(remove=2)
        assert scene.strains[1] < loaded
        z = scene.vertices[0, :, 2].max() + FLEX_RADIUS
        accepted = scene.settle(add=(3, cube(z, density=9000, young=180000)))
        if young == 60000:
            assert not accepted and scene.failure == "compression_failure"
            assert scene.failure_box == 1 and scene.strains[1] >= 0.12
        else:
            assert accepted and scene.strains[1] < 0.12
