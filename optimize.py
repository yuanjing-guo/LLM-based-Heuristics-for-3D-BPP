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
                folder / "completed.json", {"test_trials": len(rows), "winner": winner["policy"]}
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
        run(args.output, json.loads(args.config.read_text()), args.workers, args.final, key)


if __name__ == "__main__":
    main()
