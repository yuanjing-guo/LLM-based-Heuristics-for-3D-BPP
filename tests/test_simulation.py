"""Real MuJoCo checks for contact response, object isolation and the action contract."""

from contextlib import contextmanager

import numpy as np
import pytest
import robosuite.utils.transform_utils as T

from core.context import task_scope
from env import BoxPlanningEnvWrapper, quat_xyzw_from_order
from envs.contact import stable_poses
from envs.geometry import (
    ORDERS,
    encode_choice_to_action_logits,
    grid_size,
    place_action,
)


@contextmanager
def scene(mode="soft", **box):
    with task_scope({"boxes": [{"type": 1, "count": 2, **box}]}):
        wrapper = BoxPlanningEnvWrapper(physics_mode=mode)
        try:
            yield wrapper
        finally:
            wrapper.close()


def test_contact_response_mass_and_fixed_reference():
    sinks = []
    for mode, label in [("rigid", 0.9), ("soft", 0.2), ("soft", 0.9)]:
        with scene(mode, softness=label) as wrapper:
            obs, _ = wrapper.reset(seed=17)
            env = wrapper.env
            model, data = env.sim.model, env.sim.data
            bid, other = env.unplaced_box_ids
            before = data.body_xpos[other].copy()
            base = model.body_name2id(env.pallet.root_body)
            assert model.body_jntnum[base] == 0
            assert model.body_mass[bid] == pytest.approx(0.108)
            first, _, done, _, info = wrapper.step([0, 0, 0, 0, 0])
            assert not done and info["box_weight_kg"] == pytest.approx(0.108)
            np.testing.assert_allclose(data.body_xpos[other], before, atol=1e-8)
            assert not obs["pallet_obs_density"].any()
            assert wrapper.observation_space.contains(first)
            assert wrapper.action_space.contains(np.zeros(5, np.int32))
            _, reward, done, _, info = wrapper.step([0, 0, 0, 0, 0])
            assert done and info["termination_reason"] == 3
            assert reward == pytest.approx(432 / 12500)
            np.testing.assert_allclose(data.body_xpos[base], env.pallet_position, atol=1e-7)
            sinks.append(env.boxes_on_pallet_target_pose[bid][2] - data.body_xpos[bid, 2])
    assert 0 < sinks[0] < sinks[1] < sinks[2] < 0.01


def test_bad_action_does_not_change_state():
    with scene() as wrapper:
        obs, _ = wrapper.reset(seed=3)
        for action in (
            [0, 0, 0, 24, 0],
            [1, 0, 0, 0, 0],
            [0, -1, 0, 0, 0],
            [0, 0, 0, 0, 0.5],
            [np.nan] * 57,
        ):
            after, _, done, _, info = wrapper.step(action)
            assert done and info["termination_reason"] == "invalid_action"
            for key, value in obs.items():
                np.testing.assert_array_equal(value, after[key])
        wrapper.step([0, 0, 0, 0, 0])
        after, _, _, _, info = wrapper.step([0, 0, 0, 5, 0])
        assert info["termination_reason"] == "invalid_action"
        assert after["pallet_count"] == 1


def test_real_perturbation_does_not_commit_next_box():
    with scene() as wrapper:
        wrapper.reset(seed=3)
        wrapper.step([0, 0, 0, 0, 0])
        env = wrapper.env
        bid = env.boxes_on_pallet_id[0]
        pose = env.get_box_pose(bid)
        env.place_box(env.id_to_box_obj[bid], pose[:3] + [0.02, 0, 0], pose[3:])
        after, reward, done, _, info = wrapper.step([0, 0, 0, 10, 0])
        assert done and info["termination_reason"] == 2
        assert after["pallet_count"] == 1 and reward == pytest.approx(216 / 12500)


def test_quaternion_sign_and_orientation_deviation():
    target = np.array([[0, 0, 0, 0, 0, 0, 1.0]])
    assert stable_poses(target[:, :3], np.array([[-1.0, 0, 0, 0]]), target)
    assert not stable_poses(target[:, :3], np.array([[0.0, 1, 0, 0]]), target)


@pytest.mark.parametrize("rot", range(6))
def test_grid_rotation_and_action_roundtrip(rot):
    size = grid_size([0.05, 0.06, 0.07], 0.01)
    matrix = np.abs(T.quat2mat(quat_xyzw_from_order(rot)))
    np.testing.assert_allclose(matrix @ size, size[ORDERS[rot]], atol=1e-5)
    logits = encode_choice_to_action_logits(5, 25, 25, 4, rot, 3, 7)
    assert place_action(logits, 5, 25, 25).tolist() == [0, 4, rot, 3, 7]
    with pytest.raises(ValueError):
        grid_size([0.055, 0.06, 0.07], 0.01)


def test_aligned_rigid_boxes_and_idle_arm():
    import json
    from pathlib import Path

    from heuristics.rigid_policies import Worker

    with task_scope(json.loads(Path("configs/dataset2.json").read_text())):
        wrapper = BoxPlanningEnvWrapper(physics_mode="rigid")
        try:
            for seed in (478163327, 107420369):
                obs, _ = wrapper.reset(seed=seed)
                arm = wrapper.env.sim.data.qpos[:7].copy()
                policy = Worker()
                for _ in range(5):
                    obs, _, done, _, info = wrapper.step(policy(obs))
                    assert not done, info["termination_reason"]
                np.testing.assert_allclose(wrapper.env.sim.data.qpos[:7], arm, atol=1e-6)
        finally:
            wrapper.close()


def test_deformable_preserves_arrivals_and_observations():
    queues = []
    for mode in ("rigid", "soft", "deformable"):
        wrapper = BoxPlanningEnvWrapper(physics_mode=mode, expose_physics_obs=False)
        try:
            obs, _ = wrapper.reset(seed=17)
            arrivals = wrapper.env.unplaced_box_ids
            queues.append(np.stack([wrapper.env.id_to_properties[i] for i in arrivals]))
            assert wrapper.observation_space.contains(obs)
            assert not obs["buffer_physics"].any()
            assert ("surface_height_m" in obs) == (mode == "deformable")
        finally:
            wrapper.close()
    for queue in queues[1:]:
        np.testing.assert_array_equal(queue, queues[0])


def test_flex_rotations_preserve_grid_dimensions_and_material_axes():
    with scene("deformable", size=[0.025, 0.03, 0.035], young=180000) as wrapper:
        for rot in range(6):
            wrapper.reset(seed=17)
            obs, _, done, _, info = wrapper.step([0, 0, rot, 0, 0])
            assert not done
            dims = np.array([5, 6, 7])[ORDERS[rot]]
            np.testing.assert_array_equal(info["footprint"][3:], dims)
            pose = wrapper.env.get_box_pose(obs["pallet_ids"][0])
            np.testing.assert_allclose(pose[:3], dims * 0.005, atol=0.0002)
            assert abs(np.dot(pose[3:], quat_xyzw_from_order(rot))) > 0.999
            assert np.count_nonzero(obs["pallet_obs_density"]) == 5 * 6 * 7
