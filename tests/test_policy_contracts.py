"""Policy regressions for the presentation and the two D3 failure traces."""

import json
from pathlib import Path

import numpy as np
import pytest

from core.context import task_scope
from core.registry import BASELINES, RIGID, SOFT
from envs.geometry import landing_height, place_action
from heuristics.feasibility import NoFeasiblePlacement
from heuristics.llm_archives.worker_guidance_specific_soft import llm_policy as original
from heuristics.soft_policies import ExpertSoft, Specific


def observation(n=1):
    return dict(
        pallet_obs_density=np.zeros((25, 25, 20), np.float32),
        pallet_obs_softness=np.zeros((25, 25, 20), np.float32),
        buffer=np.tile(np.array([2.5, 2.5, 3.0, 5.0], np.float32), n),
        buffer_physics=np.tile(np.array([0.2, 1.0], np.float32), n),
        pallet_count=0,
        pallet_footprints=np.zeros((60, 6), int),
    )


@pytest.mark.parametrize("policy", [*BASELINES, *RIGID, *SOFT])
def test_exhaustion_is_never_an_origin_action(policy):
    obs = observation()
    obs["pallet_obs_density"].fill(1)
    with pytest.raises(NoFeasiblePlacement):
        policy()(obs)


@pytest.mark.parametrize("slot", range(5))
def test_hard_label_ignores_density_and_friction(slot):
    with task_scope(dict(buffer_size=5)):
        obs = observation(5)
        obs["buffer_physics"][::2] = 0.9
        obs["buffer_physics"][2 * slot] = 0.2
        obs["buffer"][4 * slot + 3] = 0.5
        for policy in (Specific(), ExpertSoft()):
            assert place_action(policy(obs), 5, 25, 25)[1] == slot


@pytest.mark.parametrize("seed", [717940639, 1566595627])
def test_d3_overhang_at_last_archived_action(seed):
    obs = observation()
    p = obs["pallet_obs_density"]
    p[:5, :20, :6] = 5
    p[:5, 20:, : 5 if seed == 1566595627 else 6] = 5
    p[5:10, :5, :6] = 5
    p[:5, :6, 6:18] = 0.5
    p[:6, 6:12, 6:12] = 0.5
    if seed == 1566595627:
        p[:6, 6:12, 12:18] = 0.5
        p[:5, 12:18, 6:18] = 0.5
        p[5:10, :6, 6:12] = 0.5
    policy = Specific()
    # The archived floor scan now uses the corrected shared guard as well.
    assert not p[5:10, 5:10, 0].any()
    assert not policy.feasibility.is_feasible(p, 5, 5, 5, 5, 6, 0)
    assert original(policy, obs) != (0, 0, 5, 5)
    assert landing_height(p, 5, 5, 5, 5) == (18 if seed == 1566595627 else 12)
    _, _, _, x, y = place_action(policy(obs), 1, 25, 25)
    assert landing_height(p, x, y, 5, 5) == 0


def test_expert_requires_complete_hard_support_and_new_footprint():
    obs = observation()
    obs["buffer_physics"][0] = 0.9
    obs["pallet_obs_density"][:5, :6, :5] = 1
    support = obs["pallet_obs_softness"][:5, :6, 4]
    support.fill(0.2)
    policy = ExpertSoft()
    assert place_action(policy(obs), 1, 25, 25).tolist() == [0, 0, 1, 0, 0]
    support[0, 0] = 0.9
    with pytest.raises(NoFeasiblePlacement):
        policy(obs)
    support.fill(0.2)
    obs["pallet_count"] = 1
    obs["pallet_footprints"][0] = [0, 0, 0, 5, 6, 5]
    with pytest.raises(NoFeasiblePlacement):
        policy(obs)


@pytest.mark.parametrize("dataset,count", [(1, 40), (2, 40), (3, 60)])
def test_presentation_materials(dataset, count):
    task = json.loads(Path(f"configs/dataset{dataset}.json").read_text())
    assert task["buffer_size"] == 5
    assert sum(b["count"] for b in task["boxes"]) == count
    with task_scope(task):
        from helpers.material import darkwood, lightwood
        from helpers.task_config import TaskConfig

        for cfg in TaskConfig.box.type_dict.values():
            assert cfg["material"] is (darkwood if cfg["softness"] <= 0.5 else lightwood)
