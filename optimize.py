"""Refine Astra ranking algorithms on development queues and evaluate a frozen winner."""

import argparse
import getpass
import hashlib
import json
import multiprocessing as mp
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from debug.storage import save_record
from heuristics.llm_based.refinement import (
    evaluate_grid,
    generate_batch,
    jobs_for,
    paired_report,
    summarize,
)


def split_seeds(cfg):
    dev = cfg["development"]
    test = random.Random(cfg["test_seed"]).sample(range(2**31), cfg["test_count"])
    if len(set(dev)) != len(dev) or not dev or not test or set(dev).intersection(test):
        raise ValueError("Development and test seeds must be unique and disjoint")
    return test


def fingerprint(cfg):
    files = [
        Path(p)
        for p in [
            *cfg["tasks"],
            "optimize.py",
            "env.py",
            "evaluate.py",
            "debug/storage.py",
            "requirements.txt",
            "analysis/benchmark.py",
        ]
    ]
    for folder in ("envs", "core", "helpers", "heuristics", "heuristics/llm_based"):
        files.extend(sorted(Path(folder).glob("*.py")))
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def run(folder, cfg, workers, final, key):
    test = split_seeds(cfg)
    if cfg["model"] != "gpt-6-astra" or not 1 <= cfg["max_requests"] <= 30:
        raise ValueError("Unexpected model or excessive request budget")
    if not 1 <= cfg["initial"] <= 5 or not 1 <= cfg["elite"] <= cfg["initial"]:
        raise ValueError("Invalid initial population or elite count")
    if cfg["rounds"] < 0 or cfg["children"] < 1:
        raise ValueError("Invalid search dimensions")
    if cfg["initial"] + cfg["rounds"] * cfg["children"] > cfg["max_requests"]:
        raise ValueError("Search exceeds request budget")
    manifest = {"config": cfg, "source": fingerprint(cfg), "test": test}
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Study definition changed. Use a fresh directory.")
    save_record(path, manifest)
    seen, history, leaders = set(), [], []
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        for generation in range(cfg["rounds"] + 1):
            batch = generate_batch(folder, cfg, key, generation, leaders, seen)
            jobs = jobs_for(cfg, batch, cfg["development"], ["deformable"])
            rows = evaluate_grid(folder / "development", pool, jobs)
            history.extend(summarize(c, rows, cfg) for c in batch)
            leaders = sorted(history, key=lambda c: (-c["mean_util"], c["sha256"]))[: cfg["elite"]]
            save_record(
                folder / f"generation-{generation:02d}.json",
                {"history": history, "leaders": leaders},
            )
            print(
                "Generation",
                generation,
                "best",
                leaders[0]["policy"],
                leaders[0]["mean_util"],
                flush=True,
            )
        winner = leaders[0]
        frozen = folder / "winner.json"
        if frozen.exists() and json.loads(frozen.read_text()) != winner:
            raise ValueError("Frozen winner mismatch")
        save_record(frozen, winner)
        if final:
            candidates = [winner] + [{"policy": name} for name in cfg["baselines"]]
            jobs = jobs_for(cfg, candidates, test, ["deformable", "soft"])
            rows = evaluate_grid(folder / "heldout", pool, jobs)
            if any(not row["scored"] for row in rows):
                raise ValueError("Inspect unscored test episodes. Never optimize on test data.")
            paired_report(folder, rows, cfg, winner["policy"], test)
            save_record(
                folder / "completed.json",
                {"test_trials": len(rows), "winner": winner["policy"]},
            )


def factorial(folder, cfg, workers, final, key):
    from statistics import mean
    from collections import Counter
    from heuristics.llm_based.refinement import study_candidate
    from analysis.benchmark import interval
    import numpy as np

    test = split_seeds(cfg)
    if cfg["model"] != "gpt-6-astra":
        raise ValueError("Unexpected model")
    manifest = {"config": cfg, "source": fingerprint(cfg), "test": test}
    path = folder / "manifest.json"
    if path.exists() and json.loads(path.read_text()) != manifest:
        raise ValueError("Study definition changed")
    save_record(path, manifest)

    joint = cfg.get("study") == "joint_adaptation"
    residual = joint or cfg.get("study") == "residual_removal"

    def trials(candidates, seeds, arm, development):
        removal, full = cfg["arms"][arm]
        for j in jobs_for(cfg, candidates, seeds, ["deformable"]):
            enabled = j["residual"] is not None if residual else removal
            j.update(study=True, removal=enabled, max_steps=cfg["max_steps"])
            if development and (full or residual):
                j["replay"] = str(
                    folder / arm / "replay" / j["policy"] / j["dataset"] / str(j["seed"])
                )
            yield j

    fixed = cfg.get("fixed_placement")
    if residual or cfg.get("study") == "fixed_b_removal":
        from heuristics.llm_based.validation import parse_score

        if not fixed or cfg["arms"] != {"B": [False, False], "D": [True, True]}:
            raise ValueError("Fixed-placement study requires the B/D comparison")
        _, digest = parse_score(fixed["expression"], study=True)
        if digest != fixed["sha256"] or fixed["policy"] != "astra_" + digest[:12]:
            raise ValueError("Frozen placement digest mismatch")

    baseline = None
    winners = {}
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn")) as pool:
        arms = ("B", "D") if residual else cfg["arms"]
        for arm in arms:
            removal, full = cfg["arms"][arm]
            sub = folder / arm
            if fixed and not removal:
                winners[arm] = fixed
                if residual:
                    rows = evaluate_grid(
                        sub / "development", pool, trials([fixed], cfg["development"], arm, True)
                    )
                    winners[arm] = summarize(fixed, rows, cfg)
                    baseline = [
                        [r["dataset"], r["seed"], r["util"], r["term"]] for r in rows
                    ]
                save_record(sub / "winner.json", winners[arm])
                continue
            history, leaders = [], []
            for g in range(cfg["rounds"] + 1):
                batch = [
                    study_candidate(
                        sub,
                        cfg,
                        key,
                        g,
                        i,
                        leaders[i % len(leaders)] if leaders else None,
                        leaders,
                        removal,
                        full,
                        baseline=baseline,
                    )
                    for i in range(cfg["children"] if g else cfg["initial"])
                ]
                # Identical submitted formulas consume a slot but share deterministic evaluations.
                unique = list({c["policy"]: c for c in batch}.values())
                rows = evaluate_grid(
                    sub / "development",
                    pool,
                    trials(unique, cfg["development"], arm, True),
                )
                for c in unique:
                    subset = [r for r in rows if r["requested_policy"] == c["policy"]]
                    if any(r["term"] == "exception" for r in subset):
                        raise RuntimeError(
                            next(r["error"] for r in subset if r["term"] == "exception")
                        )
                    if any(not r["scored"] for r in subset):
                        # Record the observed failure. A candidate cannot benefit from missing trials.
                        for r in subset:
                            if not r["scored"]:
                                r.update(
                                    scored=True,
                                    util=0.0,
                                    peak_strain=r["peak_strain"] or 0.0,
                                )
                    candidate = summarize(c, subset, cfg)
                    if residual:
                        by_queue = {(r["dataset"], r["seed"]): r for r in subset}
                        paired = []
                        for base in baseline:
                            dataset, seed, util, _ = base
                            row = by_queue[dataset, seed]
                            delta = round(100 * (row["util"] - util), 6)
                            pair = [*base, delta, row["removals"], row["term"]]
                            if joint:
                                pair.extend([
                                    row["first_deviation"], row["first_place_change"],
                                    row["first_proactive_removal"], row["proactive_removals"],
                                ])
                            paired.append(pair)
                        candidate["paired"] = paired
                        candidate["gain_pp"] = 100 * (
                            candidate["mean_util"] - winners["B"]["mean_util"]
                        )
                    history.append(candidate)
                leaders = sorted(
                    {c["policy"]: c for c in history}.values(),
                    key=lambda c: (-c["mean_util"], c["sha256"]),
                )[: cfg["elite"]]
                save_record(
                    sub / f"generation-{g:02d}.json",
                    {"history": history, "leaders": leaders},
                )
                print(f"{arm} generation {g}: {leaders[0]['mean_util']:.4f}", flush=True)
            # Keep exploring removal rules even when B beats every early generation.
            winner = leaders[0]
            if residual and winner["mean_util"] <= winners["B"]["mean_util"]:
                winner = winners["B"]
            winners[arm] = winner
            save_record(sub / "winner.json", winner)
        save_record(folder / "winner.json", winners)
        if not final:
            return
        study_rows = {}
        for arm, w in winners.items():
            study_rows[arm] = evaluate_grid(
                folder / arm / "heldout", pool, trials([w], test, arm, False)
            )
        good = sorted(
            set(test) - {r["seed"] for rows in study_rows.values() for r in rows if not r["scored"]}
        )
        if len(good) < 2:
            raise ValueError("Insufficient complete paired seeds")
        values, stats = {}, {}
        for arm, rows in study_rows.items():
            values[arm] = np.asarray(
                [mean(r["util"] for r in rows if r["seed"] == seed) for seed in good]
            )
            matched = [r for r in rows if r["seed"] in good]
            stats[arm] = {
                "util": float(values[arm].mean()),
                "terminations": dict(Counter(r["term"] for r in rows)),
                "mean_removals": mean(r["removals"] for r in matched),
                "mean_actions": mean(r["steps"] for r in matched),
            }
            if joint:
                stats[arm]["proactive_episodes"] = sum(
                    r.get("proactive_removals", 0) > 0 for r in matched
                )
                stats[arm]["placement_changed_episodes"] = sum(
                    r.get("first_place_change") is not None for r in matched
                )
        contrasts = (
            [("D-B", "D", "B")]
            if fixed
            else [("B-A", "B", "A"), ("C-A", "C", "A"), ("D-C", "D", "C"), ("D-B", "D", "B")]
        )
        effects = {k: values[a] - values[b] for k, a, b in contrasts}
        if not fixed:
            effects["interaction"] = effects["D-C"] - effects["B-A"]
        save_record(
            folder / "completed.json",
            {
                "complete_seeds": good,
                **({"retained_baseline": "residual" not in winners["D"]} if residual else {}),
                "arms": stats,
                "effects": {
                    k: {
                        "difference_pp": float(100 * v.mean()),
                        "bootstrap_95_pp": list(interval(100 * v)),
                    }
                    for k, v in effects.items()
                },
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/refinement.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--final", action="store_true", help="Run held-out comparison after freezing."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        key = os.environ.pop("OPENAI_API_KEY", "")
        os.environ.pop("LLM_API_KEY", None)
        if not key and not (args.output / "winner.json").exists():
            key = getpass.getpass("OpenAI API key (hidden): ")
        cfg = json.loads(args.config.read_text())
        studies = {"feedback_removal_2x2", "fixed_b_removal", "residual_removal", "joint_adaptation"}
        study = factorial if cfg.get("study") in studies else run
        study(args.output, cfg, args.workers, args.final, key)


if __name__ == "__main__":
    main()
