"""Cross-branch integration tests for simulation, batch replay and optional generation."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import evaluate
from core.context import collect_run_context, read_task, task_scope
from core.registry import build_registry, resolve_policy
from debug import storage
from envs.mixed_env import MixedBoxPlanningEnvWrapper
from envs.scheduler import CandidateScheduler
from helpers.task_config import TaskConfig
from heuristics.first_fit import FirstFit
from heuristics.llm_archives.worked1 import Worked1, Worked1PlaceOnly
from heuristics.llm_based import llm_based_function, llm_interface
from heuristics.llm_entry import MixedLLMHeuristic
from train_lora import encode_example


def test_cooldown_does_not_replace_visible_candidates():
    queue = CandidateScheduler(cooldown=2)
    arrivals = [10, 11, 12, 13]
    queue.advance(arrivals, 2, removed=20)
    assert arrivals == [10, 11, 12, 13]
    arrivals.pop(0)
    queue.advance(arrivals, 2)
    assert arrivals == [11, 12, 13]
    arrivals.pop(0)
    queue.advance(arrivals, 2)
    assert arrivals == [12, 20, 13]
    queue.advance(arrivals, 2, removed=30)
    arrivals.clear()
    queue.advance(arrivals, 2)
    assert arrivals == [30] and not queue.pending


def test_task_overrides_and_external_policy(tmp_path):
    base = TaskConfig.box.type_dict
    config = tmp_path / "task.json"
    config.write_text('{"buffer_size":5,"boxes":[{"type":2,"count":3}]}')
    args = SimpleNamespace(task=config, buffer_size=None)
    with task_scope(read_task(args)):
        assert FirstFit().N == 5
        assert TaskConfig.box.n_type == 1
        assert TaskConfig.box.type_dict[1]["count"] == 3
        assert TaskConfig.box.type_dict[1]["size"] == base[2]["size"]
    assert TaskConfig.box.type_dict is base
    assert resolve_policy("heuristics.first_fit:FirstFit", {}) is FirstFit
    config.write_text('{"boxes":[{"type":1,"count":-1}]}')
    with pytest.raises(ValueError):
        read_task(args)


def test_removal_indices_occlusion_identity_and_reset():
    with task_scope({"buffer_size": 1, "boxes": [{"type": 1, "count": 5}]}):
        env = MixedBoxPlanningEnvWrapper(cooldown=1)
        try:
            obs, _ = env.reset(seed=17)
            assert env.observation_space.contains(obs)
            assert "allow_removal" in collect_run_context(env)["action_schema"]
            for x in (0, 0, 10):
                obs, _, done, _, info = env.step((0, 0, 0, x, 0))
                assert not done, info["termination_reason"]
                assert env.observation_space.contains(obs)
            assert obs["removable_mask"].tolist() == [0, 1, 1, 0, 0]
            before = list(env.env.boxes_on_pallet_id)
            before_density = obs["pallet_obs_density"].copy()
            for action in [
                (1, 0, 0, 0, 0),
                (1, 3, 0, 0, 0),
                (1, 2, 1, 0, 0),
                (0, 1, 0, 0, 0),
                (1.0, 1, 0, 0, 0),
                (2, 0, 0, 0, 0),
            ]:
                assert env.step(action)[-1]["termination_reason"] == "invalid_action"
                assert env.env.boxes_on_pallet_id == before
                np.testing.assert_array_equal(env.env.obs["pallet_obs_density"], before_density)
            action = np.array([1, 1, 0, 0, 0], np.int32)
            assert env.action_space.contains(action)
            obs, _, done, _, info = env.step(action)
            assert not done and info["removed_box_id"] == before[1]
            assert list(obs["pallet_ids"][:2]) == [before[0], before[2]]
            assert obs["removable_mask"][0] and env.removals == 1
            assert not obs["pallet_obs_density"][:6, :6, 6:].any()
            assert not obs["pallet_obs_softness"][:6, :6, 6:].any()
            assert obs["front_ids"][0] != before[1]
            obs, *_ = env.step([0, 0, 0, 0, 10])
            assert obs["front_ids"][0] == before[1]
            obs, _ = env.reset(seed=17)
            assert not obs["pallet_count"] and not env.removals and not env.scheduler.pending
        finally:
            env.close()


def test_policy_state_and_paired_decision():
    obs = dict(
        pallet_obs_density=np.zeros((25, 25, 20)),
        pallet_obs_softness=np.zeros((25, 25, 20)),
        buffer=np.array([3, 3, 3, 0.5]),
        buffer_physics=np.array([0.2, 1.0]),
        front_ids=np.array([0]),
        pallet_ids=np.array([8]),
        removable_mask=np.array([1]),
        pallet_count=1,
        pallet_footprints=np.array([[0, 0, 0, 6, 6, 6]]),
    )
    obs["pallet_obs_density"][:6, :6, :6] = 0.5
    obs["pallet_obs_softness"][:6, :6, :6] = 1.8
    enabled, disabled = Worked1(), Worked1PlaceOnly()
    assert enabled(obs).tolist() == [1, 0, 0, 0, 0]
    assert disabled(obs)[0] == 0
    assert enabled.rehandled == {8} and not Worked1().rehandled
    enabled.reset()
    assert not enabled.rehandled and enabled.pending is None
    assert build_registry()["destacking_off"] is Worked1PlaceOnly


def test_resume_preserves_pairs_and_rejects_mismatch(tmp_path):
    args = [
        "--heuristics",
        "destacking_off,destacking_on",
        "--rounds",
        "2",
        "--seed",
        "42",
        "--soft",
        "--max_steps",
        "3",
        "--report_dir",
        str(tmp_path),
    ]
    evaluate.main(args)
    path = next(tmp_path.glob("*.jsonl"))
    reference = path.read_text().splitlines(keepends=True)
    assert len(reference) == 4
    path.write_text("".join(reference[:2]) + '{"partial":')
    evaluate.main(args + ["--workers", "2", "--resume", str(path)])
    assert path.read_text().splitlines(keepends=True) == reference
    with pytest.raises(SystemExit, match="mismatch"):
        evaluate.main(args + ["--buffer_size", "5", "--resume", str(path)])
    assert path.read_text().splitlines(keepends=True) == reference


def test_local_generation_archive_and_state(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_API_URL", "http://localhost:11434/api/generate")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    code = (
        "def llm_policy(heur, obs):\n"
        "    heur.state['n'] = heur.state.get('n', 0) + 1\n"
        "    return (0, 0, 0, 0, heur.state['n'])"
    )
    prompts = []

    def respond(url, key, model, prompt):
        prompts.append(prompt)
        return code

    monkeypatch.setattr(llm_based_function, "call_llm", respond)
    policy = MixedLLMHeuristic()
    policy.prepare(
        dict(
            physics_mode="soft",
            expose_physics_obs=True,
            X=25,
            Y=25,
            H=20,
            n_properties=4,
            obs_schema={},
            action_schema={"allow_removal": True, "cooldown": 5},
        )
    )
    assert "REMOVE" in prompts[0] and policy({}).tolist() == [0, 0, 0, 0, 1]
    monkeypatch.setattr(storage, "archive_dir", lambda: str(tmp_path))
    path = storage.write_archive("sample", policy.get_current_code(), {"mixed": True})
    spec = importlib.util.spec_from_file_location("sample", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    saved = module.ArchivedHeuristic()
    assert saved.mixed and saved({})[-1] == 1 and saved({})[-1] == 2
    saved.reset()
    assert saved({})[-1] == 1


def test_ollama_does_not_forward_cloud_credentials(monkeypatch):
    from io import BytesIO

    def request(req, timeout):
        assert not req.has_header("Authorization")
        assert json.loads(req.data)["stream"] is False
        return BytesIO(b'{"response":"ok"}')

    monkeypatch.setattr(llm_interface, "urlopen", request)
    assert (
        llm_interface.call_llm("http://localhost:11434/api/generate", "cloud-key", "q", "test")
        == "ok"
    )


def test_lora_sample_masking():
    tokenizer = SimpleNamespace(
        apply_chat_template=lambda *a, **k: [5, 6],
        encode=lambda *a, **k: [7],
        eos_token_id=8,
    )
    rows = Path("data/lora_sft/train.jsonl").read_text().splitlines()
    assert rows
    for line in rows:
        row = json.loads(line)
        llm_based_function._extract_code(row["output"])
        assert encode_example(tokenizer, row)["labels"] == [-100, -100, 7, 8]


def test_online_summary_tracks_failures_without_bias():
    stats = evaluate.Summary()
    for seed, value in enumerate([0.25, 0.5, 0.75]):
        stats.add(evaluate.EpisodeResult(seed, "a", "a", value, 4, 4, "cutoff"))
    stats.add(evaluate.EpisodeResult(3, "a", "b", 1.0, 8, 8, "success", fallback_reason="offline"))
    assert (stats.scored, stats.total, stats.fallbacks) == (3, 4, 1)
    assert stats.means["util"] == 0.5
    assert stats.m2["util"] / stats.scored == pytest.approx(np.var([0.25, 0.5, 0.75]))


def test_live_policies_cannot_fork_or_resume(tmp_path):
    with pytest.raises(SystemExit, match="Archive live code"):
        evaluate.main(
            [
                "--heuristics",
                "llm_mixed",
                "--workers",
                "2",
                "--seeds",
                "17",
                "--report_dir",
                str(tmp_path),
            ]
        )
    assert not list(tmp_path.iterdir())


def test_resume_rejects_duplicate_rows():
    from dataclasses import asdict
    from io import StringIO

    row = evaluate.EpisodeResult(17, "a", "a", 0.1, 1, 1, "cutoff")
    line = json.dumps(dict(asdict(row), round=1, experiment_id="x", scored=True)) + "\n"
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate.read_completed(StringIO(line * 2), "x", [17], {"a": evaluate.Summary()})


def test_scheduler_rejects_duplicate_reentry_and_conserves_ids():
    queue = CandidateScheduler(cooldown=2)
    arrivals = [4, 5]
    queue.advance(arrivals, 1, removed=6)
    with pytest.raises(ValueError):
        queue.advance(arrivals, 1, removed=6)
    for expected in [4, 5, 6]:
        assert arrivals.pop(0) == expected
        queue.advance(arrivals, 1)
    assert not arrivals and not queue.pending


def test_deformable_unload_rebounds_and_reset_removes_strain():
    task = {
        "buffer_size": 3,
        "boxes": [
            {"type": 1, "count": 2},
            {"type": 1, "count": 1, "density": 5000, "young": 180000},
        ],
    }
    with task_scope(task):
        env = MixedBoxPlanningEnvWrapper(physics_mode="deformable")
        try:
            obs, _ = env.reset(seed=17)
            first = int(np.argmin(obs["buffer"].reshape(-1, 4)[:, 3]))
            obs, _, done, _, _ = env.step((0, first, 0, 0, 0))
            assert not done
            initial = obs["surface_height_m"].max()
            upper = int(np.argmax(obs["buffer"].reshape(-1, 4)[:, 3]))
            obs, _, done, _, info = env.step((0, upper, 0, 0, 0))
            assert not done and info["landing_height_m"] == pytest.approx(initial)
            assert initial < 0.06
            assert obs["removable_mask"].tolist() == [0, 1, 0]
            base = int(obs["pallet_ids"][0])
            assert env.step((1, 0, 0, 0, 0))[-1]["termination_reason"] == "invalid_action"
            loaded = info["box_strains"][base]
            obs, _, done, _, info = env.step((1, 1, 0, 0, 0))
            assert not done and info["box_strains"][base] < loaded / 2
            assert obs["pallet_count"] == 1 and obs["removable_mask"][0]
            obs, *_ = env.step((1, 0, 0, 0, 0))
            assert not obs["surface_height_m"].any() and not obs["pallet_obs_density"].any()
            obs, _ = env.reset(seed=17)
            assert env.env.flex.peak_strain == 0 and not env.env.flex.solids
        finally:
            env.close()


def test_ranked_fem_policy_rehandles_same_box(tmp_path):
    from heuristics.llm_entry import RankedExpression
    from evaluate import score_frozen
    from heuristics.llm_based.refinement import query_replay

    # With one visible candidate the released box re-enters after pending arrivals.
    expr = "(1-remove)*(20*floor+edge)+remove*(100-200*rehandled)"
    name = RankedExpression(expr, study=True, removal=True).name
    job = dict(
        task={"buffer_size": 1, "boxes": [{"type": 1, "count": 3}]},
        seed=17,
        policy=name,
        expression=expr,
        mode="deformable",
        dataset="tiny",
        study=True,
        removal=True,
        replay=str(tmp_path),
        max_steps=24,
    )
    row = score_frozen(job)
    assert row["scored"] and row["term"] == "success", row
    events = json.loads((tmp_path / "steps.json").read_text())[1:]
    removed = {r["box"] for r in events if r["action"][0] == 1}
    assert removed and removed.issubset({r["box"] for r in events if r["action"][0] == 0})
    for i, r in enumerate(events):
        if r["action"][0] == 1:
            assert any(n["box"] == r["box"] and n["action"][0] == 0 for n in events[i + 1 :])
    result = query_replay({"tiny": tmp_path}, dict(episode="tiny", step=1, field="fields"))
    assert result["voxel_owner"] == [25, 25, 20] and "strain" in result
