"""Guard the held-out comparison protocol and seed-level inference."""

import csv
import json
import random

import numpy as np
import pytest

from analysis import benchmark as bench


def test_frozen_grid():
    assert bench.SEEDS == random.Random(20261208).sample(range(2**31), 100)
    pilot = random.Random(42).sample(range(2**31), 7)
    assert not set(pilot).intersection(bench.SEEDS)
    assert sum(map(len, bench.POLICIES.values())) * 3 * len(bench.SEEDS) == 4200


def example():
    return [
        dict(
            suite="online",
            dataset=1,
            policy=policy,
            seed=seed,
            util=0.25,
            n_boxes=4,
            steps=4,
            removals=0,
            term="no_placement",
            episode_seconds=0.5,
        )
        for policy in bench.POLICIES["online"]
        for seed in [11, 17]
    ]


def check(rows):
    return bench.checked_rows(
        rows, seeds=[11, 17], policies={"online": bench.POLICIES["online"]}, datasets=(1,)
    )


def test_order_independent_of_completion():
    rows = example()
    assert check(reversed(rows)) == rows


@pytest.mark.parametrize(
    "issue", ["missing", "duplicate", "foreign", "nan", "wrong_action", "no_time"]
)
def test_bad_grid(issue):
    rows = example()
    if issue == "missing":
        rows.pop()
    elif issue == "duplicate":
        rows.append(rows[0])
    elif issue == "foreign":
        rows[0]["seed"] = 42
    elif issue == "nan":
        rows[0]["util"] = float("nan")
    elif issue == "wrong_action":
        rows[0]["removals"] = 1
    else:
        rows[0]["episode_seconds"] = 0
    with pytest.raises(ValueError):
        check(rows)


def test_same_seed_is_one_unit_across_tasks():
    rows = example()
    rows[-1]["util"] += 0.25
    groups = bench.group(rows + [dict(row, dataset=2, util=0.25) for row in rows])
    key = ("online", "destacking_on", "destacking_off")
    assert bench.paired(groups, *key, datasets=(1, 2)).tolist() == [0, 12.5]
    groups["online", "destacking_off", 2].reverse()
    with pytest.raises(ValueError, match="seed order"):
        bench.paired(groups, *key, datasets=(1, 2))


def test_bootstrap_sign_flip_and_holm():
    assert bench.interval(np.full(20, 2.0)).tolist() == [2.0, 2.0]
    assert bench.sign_flip_p(np.zeros(20)) == 1
    assert bench.sign_flip_p(np.ones(100)) == pytest.approx(1 / 50001)
    assert bench.holm([0.03, 0.01, 0.04]).tolist() == pytest.approx([0.06, 0.03, 0.06])


def test_sensitivity_only_changes_high_softness():
    for d in (1, 2, 3):
        task = bench.expected_task("online", d)
        assert task["buffer_size"] == 1
        for box in task["boxes"]:
            if box["softness"] == 0.9:
                box["softness"] = 1.8
        assert task == bench.expected_task("sensitivity", d)


def test_reject_fallback_before_aggregation(tmp_path):
    folder = tmp_path / "online-d1-p0"
    folder.mkdir()
    record = dict(
        task=bench.expected_task("online", 1),
        physics_mode="soft",
        expose_physics_obs=True,
        max_steps=200,
        save_video=False,
        seed=11,
        scored=True,
        requested_policy="destacking_on",
        actual_policy="floor_building",
    )
    (folder / "test.jsonl").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unscored"):
        list(bench.from_artifacts(tmp_path))


def test_published_grid_matches_the_manifest():
    with bench.CSV.open(newline="") as stream:
        rows = bench.checked_rows(csv.DictReader(stream))
    assert len(rows) == 4200
    groups = bench.group(rows)
    assert len(groups) == 42
    for contrast in bench.CONTRASTS:
        assert len(bench.paired(groups, *contrast)) == 100


def test_refuse_mixed_simulator_versions(tmp_path):
    folder = tmp_path / "online-d1-p0"
    folder.mkdir()
    raw = dict(
        task=bench.expected_task("online", 1),
        physics_mode="soft",
        expose_physics_obs=True,
        max_steps=200,
        save_video=False,
        seed=11,
        scored=True,
        requested_policy="destacking_on",
        actual_policy="destacking_on",
        fallback_reason=None,
        error=None,
        protocol="legacy",
    )
    (folder / "test.jsonl").write_text(json.dumps(raw))
    with pytest.raises(ValueError, match="version"):
        list(bench.from_artifacts(tmp_path))
