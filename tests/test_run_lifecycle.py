"""Test delayed generation, resource release and real simulator replay."""

from types import SimpleNamespace

import numpy as np
import pytest

from core import runner
from env import BoxPlanningEnvWrapper
from heuristics.first_fit import FirstFit
from heuristics.llm_based import llm_based_function as generation
from heuristics.llm_entry import LLMBasedHeuristic


def test_prompt_uses_current_episode_and_reuses_policy(monkeypatch):
    prompts = []

    def respond(url, key, model, prompt):
        prompts.append(prompt)
        return "def llm_policy(heur, obs):\n    return (0, 0, 0, 0)"

    monkeypatch.setenv("LLM_API_KEY", "offline-test")
    monkeypatch.setattr(generation, "call_llm", respond)
    policy = LLMBasedHeuristic()
    assert not prompts
    context = dict(
        seed=1,
        physics_mode="soft",
        expose_physics_obs=True,
        X=25,
        Y=25,
        H=20,
        n_properties=4,
        obs_schema={"buffer": {"shape": (4,)}},
    )
    policy.prepare(context)
    policy.prepare(dict(context, seed=2))
    assert len(prompts) == 1
    assert "physics_mode=soft" in prompts[0] and "Rank all legal placements" in prompts[0]
    assert "first feasible" not in prompts[0]
    assert policy({}).shape == (policy.action_dim(),)
    policy.regenerate("Prioritize lower placements.")
    assert "first feasible" not in prompts[1]
    assert prompts[1].count("Prioritize lower placements.") == 1
    assert "Previous version" in prompts[1]
    assert len(policy.policy_sha256) == 64
    policy.prepare(dict(context, physics_mode="rigid", expose_physics_obs=False))
    assert "physics_mode=rigid" in prompts[-1] and "Do not use buffer_physics" in prompts[-1]
    assert "Previous version" not in prompts[-1]


def test_failed_revision_cannot_be_saved_as_the_current_policy(monkeypatch):
    replies = iter(["def llm_policy(heur, obs):\n    return 0, 0, 0, 0", "def other(): pass"])
    monkeypatch.setenv("LLM_API_KEY", "offline-test")
    monkeypatch.setattr(generation, "call_llm", lambda *args: next(replies))
    policy = LLMBasedHeuristic()
    policy.prepare(
        dict(
            physics_mode="rigid",
            expose_physics_obs=True,
            X=25,
            Y=25,
            H=20,
            n_properties=4,
            obs_schema={},
        )
    )
    assert policy.get_current_code()
    policy.regenerate("Use lower layers.")
    assert policy.get_current_code() is None
    assert policy.actual_policy == "floor_building" and policy.fallback_reason
    assert policy.policy_sha256 is None


@pytest.mark.parametrize("failure", ["reset", "policy"])
def test_close_on_error(monkeypatch, failure):
    events = []

    def reset(seed):
        events.append("reset")
        if failure == "reset":
            raise ValueError("reset failed")
        return {}, {}

    class BrokenPolicy:
        name = "broken"

        def reset(self):
            events.append("policy reset")

        def __call__(self, obs):
            raise ValueError("policy failed")

    env = SimpleNamespace(reset=reset, close=lambda: events.append("closed"), step=None)
    monkeypatch.setattr(runner, "BoxPlanningEnvWrapper", lambda **kwargs: env)
    with pytest.raises(ValueError, match=failure):
        runner.run_episode_once(BrokenPolicy(), max_steps=1, seed=4)
    assert events == (
        ["reset", "closed"] if failure == "reset" else ["reset", "policy reset", "closed"]
    )


@pytest.mark.parametrize("mode", ["rigid", "soft"])
def test_mujoco_seed_replay(mode):
    env = BoxPlanningEnvWrapper(physics_mode=mode)
    try:
        obs, _ = env.reset(seed=17)
        ids = env.env.unplaced_box_ids.copy()
        qpos = env.env.sim.data.qpos.copy()
        env.step(FirstFit()(obs))
        env.reset(seed=18)
        assert not np.array_equal(qpos, env.env.sim.data.qpos)
        env.reset(seed=17)
        assert ids == env.env.unplaced_box_ids
        np.testing.assert_array_equal(qpos, env.env.sim.data.qpos)
        assert not env.env.boxes_on_pallet_id
        assert not env.env.obs["pallet_obs_density"].any()
    finally:
        env.close()

    single = runner.run_episode(
        FirstFit(), max_steps=2, seed=17, soft=mode == "soft", save_video=False
    )
    batch = runner.run_episode_once(FirstFit(), max_steps=2, seed=17, physics_mode=mode)
    assert batch.scored and batch.util == single
    assert batch.n_boxes > 0


def test_policy_exhaustion_differs_from_full_pallet():
    from core.context import task_scope
    from heuristics.soft_policies import ExpertSoft

    with task_scope({"boxes": [{"type": 1, "count": 1, "softness": 0.9}]}):
        row = runner.run_episode_once(ExpertSoft(), 2, 7, physics_mode="soft")
        assert row.term == "policy_exhausted" and row.steps == 0
        assert row.n_boxes == 0 and row.util == 0 and row.scored


def test_live_exhaustion_and_archived_origin_are_distinct(monkeypatch):
    from heuristics.feasibility import NoFeasiblePlacement

    monkeypatch.setenv("LLM_API_KEY", "offline-test")
    monkeypatch.setattr(
        generation, "call_llm", lambda *args: "def llm_policy(heur, obs):\n    return None"
    )
    policy = LLMBasedHeuristic()
    policy.prepare(
        dict(
            physics_mode="soft",
            expose_physics_obs=True,
            X=25,
            Y=25,
            H=20,
            n_properties=4,
            obs_schema={},
        )
    )
    with pytest.raises(NoFeasiblePlacement):
        policy({})
