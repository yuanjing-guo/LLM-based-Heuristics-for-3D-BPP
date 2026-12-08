"""Regression tests for the comparison protocol and episode accounting."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

import evaluate
from core import registry, runner
from heuristics.first_fit import FirstFit
from heuristics.llm_entry import LLMBasedHeuristic


class OneBoxEnv:
    """One stable placement occupies 1/8 of the bin, even without terminal reward."""

    reason = 0
    truncated = False

    def __init__(self, **options):
        self.env = SimpleNamespace(
            obs={},
            boxes_on_pallet_id=[],
            pallet_size_discrete=(2, 2),
            max_pallet_height=2,
            N_visible_boxes=1,
            bin_size=0.01,
            n_properties=4,
            n_physics_properties=2,
            physics_mode=options["physics_mode"],
            expose_physics_obs=options["expose_physics_obs"],
        )
        self.closed = False

    def reset(self, seed):
        self.env.obs = {"pallet_obs_density": np.zeros((2, 2, 2)), "buffer": np.ones(4)}
        return self.env.obs, {}

    def step(self, action):
        self.env.obs["pallet_obs_density"][0, 0, 0] = 1
        self.env.boxes_on_pallet_id.append(1)
        return (
            self.env.obs,
            0.0,
            self.reason in (2, 3, 5),
            self.truncated,
            {
                "termination_reason": np.int64(self.reason),
            },
        )

    def close(self):
        self.closed = True


@pytest.fixture
def one_box(monkeypatch):
    monkeypatch.setattr(runner, "BoxPlanningEnvWrapper", OneBoxEnv)
    monkeypatch.setattr(FirstFit, "__call__", lambda self, obs: None)
    return FirstFit()


@pytest.mark.parametrize(
    "reason, truncated, expected",
    [
        (0, False, "cutoff"),
        (0, True, "truncated"),
        (2, False, "unstable"),
        (3, False, "success"),
        (4, False, "invalid_slot"),
        (5, False, "height_oob"),
    ],
)
def test_episode_accounting(monkeypatch, one_box, reason, truncated, expected):
    monkeypatch.setattr(OneBoxEnv, "reason", reason)
    monkeypatch.setattr(OneBoxEnv, "truncated", truncated)
    limit = 1 if expected == "cutoff" else 3
    result = runner.run_episode_once(one_box, max_steps=limit, seed=13)
    assert (result.term, result.steps, result.n_boxes) == (expected, 1, 1)
    assert result.scored == (expected not in ("invalid_slot", "height_oob"))
    assert (
        result.util
        == runner.run_episode(one_box, max_steps=limit, seed=13, save_video=False)
        == 0.125
    )


def test_all_selects_offline_policies_and_legacy_names(monkeypatch):
    available = registry.build_registry()
    for mode in ("soft", "rigid"):
        policies = evaluate.select_policies("all", mode, available)
        assert set(registry.BASELINES) <= set(policies)
        assert LLMBasedHeuristic not in policies
        assert ("before_training_soft_v2" in {p.name for p in policies}) == (mode == "soft")
    assert available["expert_guidance2"] is available["expert_guidance_2"]
    with pytest.raises(ValueError, match="only once"):
        evaluate.select_policies("expert_guidance2,expert_guidance_2", "rigid", available)
    monkeypatch.setattr(registry, "discover_llm_archives", lambda: {"first_fit": FirstFit})
    with pytest.raises(ValueError, match="Duplicate"):
        registry.build_registry()


def test_replay_pairs_seeds_and_excludes_fallback(monkeypatch, one_box, tmp_path):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.setattr("heuristics.floor_building.FloorBuilding.__call__", lambda self, obs: None)
    with pytest.raises(SystemExit, match="Incomplete evaluation"):
        evaluate.main(
            [
                "--heuristics",
                "first_fit,llm_based",
                "--seeds",
                "9",
                "2",
                "--max_steps",
                "1",
                "--report_dir",
                str(tmp_path),
            ]
        )
    records = next(tmp_path.glob("*.jsonl")).read_text().splitlines()
    rows = [json.loads(line) for line in records]
    assert [row["seed"] for row in rows] == [9, 9, 2, 2]
    assert [row["scored"] for row in rows] == [True, False, True, False]
    for row in rows[1::2]:
        assert row["requested_policy"] == "llm_based"
        assert row["actual_policy"] == "floor_building"
        assert row["fallback_reason"] == "missing_api_key"
    report = next(tmp_path.glob("*.txt")).read_text()
    assert "[first_fit] scored=2/2" in report
    assert "[llm_based] scored=0/2\n  util: n/a" in report


def test_error_cannot_be_scored_as_partial_progress(monkeypatch, one_box):
    def fail(self, obs):
        raise RuntimeError("policy crashed")

    monkeypatch.setattr(FirstFit, "__call__", fail)
    result = evaluate.evaluate_episode(one_box, 8, max_steps=5)
    assert result.error == "RuntimeError: policy crashed"
    assert result.util is None and not result.scored


@pytest.mark.parametrize(
    "args",
    [
        ["--rounds", "0"],
        ["--seeds", "-1"],
        ["--seeds", "4", "4"],
        ["--rounds", "1", "--seeds", "2"],
    ],
)
def test_invalid_experiment_args(args):
    with pytest.raises(SystemExit):
        evaluate.parse_args(args)


def test_effective_task_and_serial_parallel_agree(tmp_path):
    args = [
        "--task",
        "configs/dataset1.json",
        "--heuristics",
        "before_training_soft_v2",
        "--soft",
        "--seeds",
        "11",
        "19",
        "--max_steps",
        "3",
    ]
    batches = []
    for workers in (1, 2):
        folder = tmp_path / str(workers)
        evaluate.main(args + ["--workers", str(workers), "--report_dir", str(folder)])
        rows = [json.loads(line) for line in next(folder.glob("*.jsonl")).read_text().splitlines()]
        assert rows[0]["protocol"] == "pallet-v2"
        assert rows[0]["task"]["buffer_size"] == 5
        assert rows[0]["timestep"] > 0 and rows[0]["settle_steps"] > 0
        batches.append(rows)
    assert batches[0] == batches[1]


def test_deformable_checkpoint_and_mode_isolation(tmp_path):
    args = [
        "--task",
        "configs/dataset3.json",
        "--heuristics",
        "first_fit",
        "--seeds",
        "17",
        "23",
        "--max_steps",
        "2",
        "--report_dir",
        str(tmp_path),
    ]
    with pytest.raises(SystemExit):
        evaluate.parse_args(args + ["--soft", "--deformable"])
    evaluate.main(args + ["--deformable", "--workers", "2"])
    log = next(tmp_path.glob("*.jsonl"))
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 2
    for row in rows:
        assert row["protocol"] == "pallet-flex-v1" and row["physics_mode"] == "deformable"
        assert row["scored"] and 0 < row["peak_strain"] < 1
        assert row["task"]["boxes"][0]["young"] == 60000
    log.write_text(log.read_text().splitlines(keepends=True)[0])
    evaluate.main(args + ["--deformable", "--resume", str(log)])
    assert [json.loads(line) for line in log.read_text().splitlines()] == rows
    with pytest.raises(SystemExit, match="Resume mismatch"):
        evaluate.main(args + ["--soft", "--resume", str(log)])


def test_compression_is_scored_but_solver_errors_are_not():
    for term, scored in [("compression_failure", True), ("simulation_error", False)]:
        row = runner.EpisodeResult(1, "test", "test", 0.1, 1, 2, term)
        assert row.scored == scored
