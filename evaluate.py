"""Run paired simulations. Resume a stopped batch by repeating its arguments with --resume FILE.jsonl."""

import argparse
import hashlib
import inspect
import json
import multiprocessing as mp
import random
import secrets
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict, fields
from datetime import datetime
from multiprocessing.util import Finalize
from pathlib import Path
from time import perf_counter

from core.context import (
    add_physics_args,
    add_task_args,
    physics_mode,
    protocol_settings,
    read_task,
    task_scope,
)
from core.registry import benchmark_names, build_registry, resolve_policy
from core.runner import EpisodeResult, make_env, run_episode_once, seed_policy
from heuristics.llm_entry import LLMBasedHeuristic


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Example: python evaluate.py --heuristics destacking_off,destacking_on --soft "
            "--rounds 1000 --seed 42 --workers 4. Use --heuristics my_module:MyPolicy "
            "for a trusted importable BaseHeuristic class."
        ),
    )
    parser.add_argument("--heuristics", default="all", help="Comma-separated names or all.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rounds", type=int, help="Draw this many independent episode seeds.")
    group.add_argument("--seeds", type=int, nargs="+", help="Replay explicit seeds in order.")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument(
        "--record_time",
        action="store_true",
        help="Record episode wall time excluding model construction.",
    )
    parser.add_argument("--report_dir", type=Path, default=Path("report"))
    parser.add_argument("--no_physics_obs", action="store_true", help="Zero extra contact fields.")
    parser.add_argument("--workers", type=int, default=1, help="Independent simulator processes.")
    parser.add_argument("--seed", type=int, help="Reproducible root seed for --rounds.")
    parser.add_argument(
        "--resume", type=Path, help="Append missing trials to a matching JSONL run."
    )
    add_physics_args(parser)
    add_task_args(parser)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.seed is not None and (args.seed < 0 or args.seeds is not None):
        parser.error("Use a nonnegative --seed with --rounds only")
    if args.max_steps <= 0 or (args.rounds is not None and args.rounds <= 0):
        parser.error("--rounds and --max_steps must be positive")
    if args.seeds is not None and any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be nonnegative")
    if args.seeds is not None and len(set(args.seeds)) != len(args.seeds):
        parser.error("Provide distinct seeds for paired trials")
    if args.seeds is None:
        if args.seed is None and args.resume:
            with args.resume.open(encoding="utf-8") as stream:
                first = stream.readline()
            if first.strip():
                args.seed = json.loads(first)["root_seed"]
        if args.seed is None:
            args.seed = secrets.randbits(63)
        args.seeds = random.Random(args.seed).sample(range(2**31), args.rounds)
    return args


def select_policies(spec, mode, registry):
    names = (
        benchmark_names(mode)
        if spec.strip().lower() == "all"
        else [name.strip() for name in spec.split(",")]
    )
    policies = [resolve_policy(name, registry) for name in names]
    if len({policy.name for policy in policies}) != len(policies):
        raise ValueError("Each policy may appear only once, including aliases.")
    return policies


def evaluate_episode(policy, seed, **options):
    try:
        return run_episode_once(policy, seed=seed, **options)
    except Exception as exc:
        # Keep execution errors visible, without turning partial progress into a score.
        term = "boundary_oob" if "[OutOfBounds]" in str(exc) else "exception"
        return EpisodeResult(
            seed=seed,
            requested_policy=policy.name,
            actual_policy=getattr(policy, "actual_policy", policy.name),
            util=None,
            n_boxes=None,
            steps=None,
            term=term,
            fallback_reason=getattr(policy, "fallback_reason", None),
            error=f"{type(exc).__name__}: {exc}",
            policy_sha256=getattr(policy, "policy_sha256", None),
        )


def score_frozen(job):
    """Run one independent trial in a credential-free spawned process."""
    from heuristics.llm_entry import RankedExpression

    with task_scope(job["task"]):
        seed_policy(job["seed"])
        policy = (
            RankedExpression(
                job["expression"],
                study=job.get("study", False),
                removal=job.get("removal", False),
                residual=job.get("residual"),
                max_steps=job.get("max_steps", 200),
            )
            if job["expression"]
            else resolve_policy(job["policy"], build_registry(include_archives=False))()
        )
        if job["policy"] != policy.name:
            raise ValueError("Frozen policy digest mismatch")
        start = perf_counter()
        trace = deque(maxlen=3)
        from heuristics.llm_based.refinement import EpisodeReplay

        replay = EpisodeReplay(job["replay"]) if job.get("replay") else None
        row = evaluate_episode(
            policy,
            job["seed"],
            physics_mode=job["mode"],
            max_steps=job.get("max_steps", 200),
            trace=trace,
            replay=replay,
        )
        if replay:
            replay.finish()
        diagnostics = {}
        if getattr(policy, "delta", None) is not None:
            diagnostics = {
                "first_deviation": policy.first_deviation,
                "first_place_change": policy.first_place_change,
                "first_proactive_removal": policy.first_proactive_removal,
                "proactive_removals": policy.proactive_removals,
            }
        return {
            **asdict(row),
            **diagnostics,
            "scored": row.scored,
            "dataset": job["dataset"],
            "physics_mode": job["mode"],
            "last_actions": list(trace),
            "episode_seconds": round(perf_counter() - start, 5),
        }


class Summary:
    """Online population moments keep memory independent of the number of results."""

    def __init__(self):
        self.total = self.scored = self.fallbacks = 0
        self.terms = Counter()
        self.means = dict.fromkeys(("util", "n_boxes", "removals"), 0.0)
        self.m2 = dict.fromkeys(self.means, 0.0)

    def add(self, row):
        self.total += 1
        self.terms[row.term] += 1
        self.fallbacks += row.fallback_reason is not None
        if row.scored:
            self.scored += 1
            for key, old in self.means.items():
                value = getattr(row, key)
                self.means[key] += (value - old) / self.scored
                self.m2[key] += (value - old) * (value - self.means[key])

    def write(self, stream, name):
        print(f"\n[{name}] scored={self.scored}/{self.total}", file=stream)
        for key, avg in self.means.items():
            summary = (
                f"mean={avg:.6f}  var={self.m2[key] / self.scored:.6f}" if self.scored else "n/a"
            )
            print(f"  {key}: {summary}", file=stream)
        print(f"  term_counts: {dict(self.terms)}", file=stream)
        print(f"  fallbacks: {self.fallbacks}", file=stream)


class EpisodeWorker:
    """Reuse headless MuJoCo models in one process. Keep policy state local to a trial."""

    def __init__(self, task, options):
        self.options = options
        self.resources = ExitStack()
        self.resources.enter_context(task_scope(task))
        self.envs = {}
        self.generated = {}

    def run(self, job):
        index, seed, cls = job
        seed_policy(seed)
        if issubclass(cls, LLMBasedHeuristic):
            if cls not in self.generated:
                self.generated[cls] = cls()
            policy = self.generated[cls]
        else:
            policy = cls()
        env = None
        if not self.options["save_video"]:
            key = (
                getattr(policy, "mixed", False),
                getattr(policy, "allow_removal", True),
            )
            if key not in self.envs:
                env = make_env(
                    policy,
                    self.options["physics_mode"],
                    self.options["expose_physics_obs"],
                )
                self.resources.callback(env.close)
                self.envs[key] = env
            env = self.envs[key]
        start = perf_counter()
        result = evaluate_episode(policy, seed, environment=env, **self.options)
        return index, result, perf_counter() - start


def _init_worker(task, options):
    global _worker
    _worker = EpisodeWorker(task, options)
    Finalize(None, _worker.resources.close, exitpriority=10)


def _run_job(job):
    return _worker.run(job)


def rollouts(jobs, workers, task, options):
    if workers == 1:
        worker = EpisodeWorker(task, options)
        with worker.resources:
            for job in jobs:
                yield worker.run(job)
        return
    # Spawn avoids sharing native MuJoCo/GL state. Bound queued work independently of run size.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=mp.get_context("spawn"),
        initializer=_init_worker,
        initargs=(task, options),
    ) as pool:
        pending = deque()
        for job in jobs:
            pending.append(pool.submit(_run_job, job))
            if len(pending) >= 2 * workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def experiment_id(classes, args, task, options):
    """Reject resumes after changes to the task, selected policies or simulator."""
    digest = hashlib.sha256(
        json.dumps(
            [
                args.seeds,
                args.seed,
                task,
                options,
                [(c.__module__, c.__qualname__) for c in classes],
            ],
            sort_keys=True,
        ).encode()
    )
    root = Path(__file__).resolve().parent
    sources = [
        root / name
        for name in (
            "env.py",
            "envs/mixed_env.py",
            "envs/scheduler.py",
            "helpers/task_config.py",
            "helpers/controller.json",
            "heuristics/base.py",
            "heuristics/feasibility.py",
            "core/context.py",
            "core/runner.py",
            "evaluate.py",
            "requirements.txt",
        )
    ]
    sources.extend(sorted((root / "envs").glob("*.py")))
    sources.extend(sorted((root / "heuristics").glob("*.py")))
    sources.extend([root / "helpers/material.py", root / "core/registry.py"])
    for path in dict.fromkeys(sources + [Path(inspect.getfile(cls)) for cls in classes]):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def read_completed(stream, run_id, seeds, results):
    """Only an unterminated final line can be discarded after interruption."""
    names = [f.name for f in fields(EpisodeResult)]
    policy_index = {name: i for i, name in enumerate(results)}
    completed = bytearray(len(seeds) * len(results))
    seen = 0
    while True:
        start = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith("\n"):
            if not seen:
                raise ValueError("No complete checkpoint record found")
            stream.seek(start)
            stream.truncate()
            break
        record = json.loads(line)
        if record.get("experiment_id") != run_id:
            raise ValueError(
                "Resume mismatch: check policies, seeds, task, settings and source files"
            )
        row = EpisodeResult(**{key: record[key] for key in names})
        index = record["round"]
        if (
            row.requested_policy not in results
            or type(index) is not int
            or not 1 <= index <= len(seeds)
            or row.seed != seeds[index - 1]
            or row.scored != record["scored"]
        ):
            raise ValueError("Invalid checkpoint record")
        key = (index - 1) * len(results) + policy_index[row.requested_policy]
        if completed[key]:
            raise ValueError("Duplicate checkpoint record")
        completed[key] = 1
        seen += 1
        results[row.requested_policy].add(row)
    return completed


def main(argv=None):
    try:
        args = parse_args(argv)
        task = read_task(args)
        mode = physics_mode(args)
        classes = select_policies(args.heuristics, mode, build_registry())
        if any(issubclass(cls, LLMBasedHeuristic) for cls in classes) and (
            args.workers > 1 or args.resume
        ):
            raise ValueError(
                "Archive live code before parallel evaluation or resume to keep one policy"
            )
        if args.resume and (args.resume.suffix != ".jsonl" or not args.resume.is_file()):
            raise ValueError("--resume requires an existing JSONL file")
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc

    options = dict(
        max_steps=args.max_steps,
        physics_mode=mode,
        expose_physics_obs=not args.no_physics_obs,
        save_video=args.save_video,
    )
    with task_scope(task):
        protocol = protocol_settings(mode)
    run_id = experiment_id(
        classes, args, task, {**options, **protocol, "record_time": args.record_time}
    )
    results = {cls.name: Summary() for cls in classes}
    records_path = args.resume or args.report_dir / datetime.now().strftime(
        "eval__%Y-%m-%d_%H-%M-%S-%f.jsonl"
    )
    records_path.parent.mkdir(parents=True, exist_ok=True)
    print(
        f"[Run] records={records_path} root_seed={args.seed} workers={args.workers}",
        flush=True,
    )
    with records_path.open("r+" if args.resume else "x+", encoding="utf-8") as records:
        try:
            completed = read_completed(records, run_id, args.seeds, results)
        except (ValueError, KeyError, TypeError) as exc:
            raise SystemExit(f"Cannot resume: {exc}") from exc
        jobs = (
            (i + 1, seed, cls)
            for i, seed in enumerate(args.seeds)
            for j, cls in enumerate(classes)
            if not completed[i * len(classes) + j]
        )
        metadata = {
            **options,
            **protocol,
            "experiment_id": run_id,
            "task": task,
            "root_seed": args.seed,
        }
        total = len(completed)
        for count, (index, row, seconds) in enumerate(
            rollouts(jobs, args.workers, task, options), sum(completed) + 1
        ):
            record = {**metadata, **asdict(row), "round": index, "scored": row.scored}
            if args.record_time:
                record["episode_seconds"] = round(seconds, 6)
            print(json.dumps(record, allow_nan=False), file=records, flush=True)
            results[row.requested_policy].add(row)
            if count % 100 == 0:
                print(f"[Progress] {count}/{total} episodes", flush=True)

    with records_path.with_suffix(".txt").open("w", encoding="utf-8") as report:
        print(f"Policies: {', '.join(results)}\nSettings: {metadata}", file=report)
        for name, summary in results.items():
            summary.write(report, name)
            print(f"[{name}] scored={summary.scored}/{summary.total}")
    if any(s.scored != s.total for s in results.values()):
        raise SystemExit("Incomplete evaluation. Check unscored episodes in the report.")


if __name__ == "__main__":
    main()
