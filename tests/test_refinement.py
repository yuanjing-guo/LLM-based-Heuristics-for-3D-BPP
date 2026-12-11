"""Offline checks for generated ranking policies, paid-call reuse and paired evaluation."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from core.context import task_scope
from evaluate import score_frozen
from heuristics.llm_based import refinement as ref
from heuristics.llm_based.validation import evaluate_score, parse_score
from heuristics.llm_entry import RankedExpression
from optimize import split_seeds


def config():
    return json.loads(Path("configs/refinement.json").read_text())


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os')",
        "np.load(mass)",
        "mass / 0",
        "mass ** 10",
        "abs.__globals__",
        "mass[1]",
        "1e309 + volume",
        "open(mass)",
        "1",
        "mass+" * 130 + "mass",
    ],
)
def test_expression_never_executes_python(expr):
    with pytest.raises((ValueError, SyntaxError)):
        parse_score(expr)


def test_expression_and_replay():
    root, digest = parse_score("max(0, volume-2*weak)")
    assert digest == parse_score("max(0,volume - 2 * weak)")[1]
    result = evaluate_score(root, {"volume": np.array([0.5, 0.1]), "weak": np.array([0.2, 0.3])})
    np.testing.assert_allclose(result, [0.1, 0])


def test_generation_budget_and_resume(monkeypatch, tmp_path):
    cfg = dict(config(), initial=1, max_requests=1)

    def generate(key, model, prompt):
        assert key == "mock-only" and model == "gpt-6-astra"
        return {
            "response_id": "r1",
            "model": model,
            "usage": {"total_tokens": 12},
            "candidate": {"score": "volume-z", "hypothesis": "Prefer large low boxes."},
        }

    monkeypatch.setattr(ref, "official_response", generate)
    first = ref.generate_batch(tmp_path, cfg, "mock-only", 0, [], set())
    monkeypatch.setattr(ref, "official_response", lambda *a: pytest.fail("Repeated API call"))
    assert first == ref.generate_batch(tmp_path, cfg, "", 0, [], set())
    assert "mock-only" not in next(tmp_path.glob("request*json")).read_text()
    with pytest.raises(RuntimeError, match="budget"):
        ref.request_candidate(tmp_path, "", cfg, "other", "")


def test_development_and_test_split():
    cfg = config()
    assert len(set(split_seeds(cfg))) == 100
    with pytest.raises(ValueError):
        split_seeds(dict(cfg, development=split_seeds(cfg)[:1]))


def test_frozen_episode_has_diagnostics_and_no_fallback(tmp_path):
    with task_scope({"boxes": [{"type": 1, "count": 1}]}):
        candidate = RankedExpression("volume-z")
    job = {
        "policy": candidate.name,
        "expression": "volume-z",
        "mode": "deformable",
        "task": {"boxes": [{"type": 1, "count": 1}]},
        "dataset": "dataset1",
        "seed": 13,
    }
    with ThreadPoolExecutor(1) as pool:
        rows = ref.evaluate_grid(tmp_path, pool, [job])
        assert rows == ref.evaluate_grid(tmp_path, pool, [job])
    row = rows[0]
    assert row["scored"] and not row["fallback_reason"] and row["term"] == "success"
    assert row["last_actions"][0]["mass_kg"] == pytest.approx(0.108)
    with pytest.raises(ValueError):
        score_frozen(dict(job, expression="mass"))


def test_missing_trial_or_mixed_digest_cannot_win():
    cfg = dict(config(), development=[1], tasks=["configs/dataset1.json"])
    c = {"policy": "p", "sha256": "d"}
    with pytest.raises(ValueError, match="Incomplete"):
        ref.summarize(c, [], cfg)
    with pytest.raises(ValueError, match="Unscored"):
        ref.summarize(
            c,
            [
                {
                    "seed": 1,
                    "dataset": "dataset1",
                    "requested_policy": "p",
                    "scored": True,
                    "physics_mode": "deformable",
                    "policy_sha256": "other",
                }
            ],
            cfg,
        )


def test_deterministic_feedback():
    a = {"policy": "p", "tasks": {"x": 1, "a": 2}}
    b = json.loads(json.dumps(a, sort_keys=True))
    assert ref.feedback_for(a, [a]) == ref.feedback_for(b, [b])


def test_study_round_trip_and_final_split(tmp_path, monkeypatch):
    from xml.etree import ElementTree

    from optimize import run

    cfg = dict(
        config(),
        initial=1,
        children=1,
        rounds=1,
        elite=1,
        development=[19],
        test_count=2,
        tasks=["configs/dataset1.json"],
        baselines=["before_training_soft_v2"],
    )
    calls = []

    def fake(key, model, prompt):
        calls.append(prompt)
        return {
            "response_id": str(len(calls)),
            "model": model,
            "usage": {"total_tokens": 10},
            "candidate": {
                "score": "volume" if len(calls) == 1 else "volume-z",
                "hypothesis": "test",
            },
        }

    def grid(folder, pool, jobs):
        rows = []
        for j in jobs:
            name = j["policy"]
            digest = parse_score(j["expression"])[1] if j["expression"] else None
            rows.append(
                {
                    "requested_policy": name,
                    "actual_policy": name,
                    "scored": True,
                    "dataset": j["dataset"],
                    "seed": j["seed"],
                    "physics_mode": j["mode"],
                    "peak_strain": 0.05,
                    "policy_sha256": digest,
                    "term": "success",
                    "util": 0.6 if j["expression"] == "volume-z" else 0.4,
                    "n_boxes": 10,
                    "last_actions": [],
                    "episode_seconds": 1.0,
                }
            )
        return rows

    monkeypatch.setattr(ref, "official_response", fake)
    monkeypatch.setattr("optimize.evaluate_grid", grid)
    run(tmp_path, cfg, 1, True, "private")
    assert len(calls) == 2 and "worst_term" in calls[1]
    assert json.loads((tmp_path / "winner.json").read_text())["expression"] == "volume-z"
    assert len((tmp_path / "episodes.jsonl").read_text().splitlines()) == 8
    for name in ["termination.svg", "utilization.svg"]:
        ElementTree.parse(tmp_path / name)
    run(tmp_path, cfg, 1, True, "")
    assert len(calls) == 2
    with pytest.raises(ValueError, match="definition changed"):
        run(tmp_path, dict(cfg, development=[11]), 1, False, "")


def test_official_endpoint_uses_no_storage_and_rejects_substitution(monkeypatch):
    import io

    from heuristics.llm_based import llm_interface as api

    class Fake:
        def open(self, request, timeout):
            assert request.full_url == "https://api.openai.com/v1/responses"
            assert json.loads(request.data)["store"] is False
            return io.BytesIO(b'{"model":"other","status":"completed"}')

    monkeypatch.setattr(api, "build_opener", lambda *a: Fake())
    with pytest.raises(ValueError, match="unexpected model"):
        api.official_response("mock", "gpt-6-astra", "design")


def test_study_fields_are_opt_in():
    from heuristics.llm_based.validation import parse_score

    parse_score("remove*strain-rehandled", study=True)
    with pytest.raises(ValueError):
        parse_score("remove*strain-rehandled")


def test_factorial_end_to_end_and_resume(tmp_path, monkeypatch):
    from pathlib import Path
    import json
    from optimize import factorial
    from heuristics.llm_based import refinement

    task = tmp_path / "small.json"
    task.write_text(json.dumps({"buffer_size": 2, "boxes": [{"type": 1, "count": 3}]}))
    cfg = json.loads(Path("configs/refinement_2x2.json").read_text())
    cfg.update(
        tasks=[str(task)],
        development=[7],
        test_count=2,
        initial=1,
        elite=1,
        rounds=1,
        children=1,
        query_rounds=1,
        max_steps=12,
    )
    calls = []

    def fixture_response(key, model, prompt, schema=None, max_output=100):
        calls.append(prompt)
        if schema:
            candidate = {
                "queries": [
                    {"episode": "small/7", "field": "steps", "step": 0, "start": [], "size": []}
                ]
            }
        else:
            candidate = {
                "score": "20*floor+edge"
                if "Removal enabled." not in prompt
                else "(1-remove)*(20*floor+edge)+remove*(100-200*rehandled)",
                "hypothesis": "Prefer floor support.",
            }
        return {"response_id": "fixture", "usage": {"total_tokens": 25}, "candidate": candidate}

    monkeypatch.setattr(refinement, "official_response", fixture_response)
    folder = tmp_path / "study"
    factorial(folder, cfg, 2, True, "fixture")
    assert len(calls) == 10
    assert sum("Development snapshot responses:" in prompt for prompt in calls) == 2
    assert all((folder / arm / "replay").exists() == full for arm, (_, full) in cfg["arms"].items())
    result = json.loads((folder / "completed.json").read_text())
    assert len(result["complete_seeds"]) == 2
    assert result["arms"]["A"]["mean_removals"] == 0 < result["arms"]["D"]["mean_removals"]
    factorial(folder, cfg, 2, True, "")
    assert len(calls) == 10


def test_fixed_placement_generation_and_paired_evaluation(tmp_path, monkeypatch):
    from optimize import factorial
    from heuristics.llm_based import refinement
    from heuristics.llm_based.validation import STUDY_FEATURES

    cfg = json.loads(Path("configs/refinement_fixed_b.json").read_text())
    task = tmp_path / "small.json"
    task.write_text(json.dumps({"buffer_size": 2, "boxes": [{"type": 1, "count": 3}]}))
    cfg.update(
        tasks=[str(task)], development=[7], test_count=2, initial=1, elite=1, rounds=0, max_steps=8
    )
    calls = []

    def fixture(key, model, prompt, **kwargs):
        calls.append(prompt)
        return {
            "response_id": "fixture",
            "usage": {"total_tokens": 25},
            "candidate": {"score": "100-200*rehandled", "hypothesis": "Remove once."},
        }

    monkeypatch.setattr(refinement, "official_response", fixture)
    folder = tmp_path / "study"
    factorial(folder, cfg, 2, True, "fixture")
    assert len(calls) == 1 and "Return R alone" in calls[0]
    winners = json.loads((folder / "winner.json").read_text())
    assert winners["B"] == cfg["fixed_placement"]
    place = parse_score(winners["B"]["expression"], study=True)[0]
    mixed = parse_score(winners["D"]["expression"], study=True)[0]
    rng = np.random.default_rng(42)
    features = {k: rng.uniform(size=120) for k in STUDY_FEATURES}
    features["remove"] = 0
    np.testing.assert_array_equal(evaluate_score(place, features), evaluate_score(mixed, features))
    features["remove"] = 1
    np.testing.assert_allclose(evaluate_score(mixed, features), 100 - 200 * features["rehandled"])
    assert set(json.loads((folder / "completed.json").read_text())["effects"]) == {"D-B"}
    factorial(folder, cfg, 2, True, "")
    assert len(calls) == 1
