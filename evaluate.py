"""Compare packing policies on paired episode seeds."""
import argparse
import json
import secrets
from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from statistics import mean, pvariance

from core.registry import benchmark_names, build_registry
from core.runner import EpisodeResult, run_episode_once


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heuristics", default="all", help="Comma-separated names or all.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rounds", type=int, help="Draw this many independent episode seeds.")
    group.add_argument("--seeds", type=int, nargs="+", help="Replay explicit seeds in order.")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--save_video", action="store_true")
    parser.add_argument("--report_dir", type=Path, default=Path("report"))
    parser.add_argument("--soft", action="store_true", help="Use soft contacts.")
    parser.add_argument("--no_physics_obs", action="store_true", help="Zero extra contact fields.")
    args = parser.parse_args(argv)
    if args.max_steps <= 0 or (args.rounds is not None and args.rounds <= 0):
        parser.error("--rounds and --max_steps must be positive")
    if args.seeds is not None and any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be nonnegative")
    if args.seeds is None:
        args.seeds = [secrets.randbelow(2**31 - 1) for _ in range(args.rounds)]
    return args


def select_policies(spec, mode, registry):
    names = (benchmark_names(mode) if spec.strip().lower() == "all"
             else [name.strip() for name in spec.split(",")])
    unknown = [name for name in names if name not in registry]
    if unknown:
        raise ValueError(f"Unknown heuristics {unknown}. Available: {sorted(registry)}")
    policies = [registry[name] for name in names]
    if len(set(policies)) != len(policies):
        raise ValueError("Each policy may appear only once, including aliases.")
    return policies


def evaluate_episode(policy, seed, **options):
    try:
        return run_episode_once(policy, seed=seed, **options)
    except Exception as exc:
        # Keep execution errors visible, without turning partial progress into a score.
        term = "boundary_oob" if "[OutOfBounds]" in str(exc) else "exception"
        return EpisodeResult(
            seed=seed, requested_policy=policy.name, actual_policy=getattr(policy, "actual_policy", policy.name),
            util=None, n_boxes=None, steps=None, term=term,
            fallback_reason=getattr(policy, "fallback_reason", None),
            error=f"{type(exc).__name__}: {exc}", policy_sha256=getattr(policy, "policy_sha256", None),
        )


def write_summary(stream, name, rows):
    scored = [row for row in rows if row.scored]
    print(f"\n[{name}] scored={len(scored)}/{len(rows)}", file=stream)
    for field in ("util", "n_boxes"):
        values = [getattr(row, field) for row in scored]
        summary = f"mean={mean(values):.6f}  var={pvariance(values):.6f}" if values else "n/a"
        print(f"  {field}: {summary}", file=stream)
    print(f"  term_counts: {dict(Counter(row.term for row in rows))}", file=stream)
    print(f"  fallbacks: {sum(row.fallback_reason is not None for row in rows)}", file=stream)


def main(argv=None):
    args = parse_args(argv)
    mode = "soft" if args.soft else "rigid"
    registry = build_registry()
    try:
        classes = select_policies(args.heuristics, mode, registry)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    # A live policy is generated once and evaluated on every seed in this batch.
    policies = [cls() for cls in classes]
    results = {policy.name: [] for policy in policies}
    options = dict(max_steps=args.max_steps, physics_mode=mode,
                   expose_physics_obs=not args.no_physics_obs, save_video=args.save_video)
    args.report_dir.mkdir(parents=True, exist_ok=True)
    base = args.report_dir / datetime.now().strftime("eval__%Y-%m-%d_%H-%M-%S-%f")
    with base.with_suffix(".txt").open("x", encoding="utf-8") as report, \
            base.with_suffix(".jsonl").open("x", encoding="utf-8") as records:
        print(f"Policies: {', '.join(results)}\nSeeds: {args.seeds}\nSettings: {options}", file=report)
        for index, seed in enumerate(args.seeds, 1):
            print(f"\n--- Round {index}/{len(args.seeds)} | seed={seed} ---", file=report)
            for policy in policies:
                row = evaluate_episode(policy, seed, **options)
                results[policy.name].append(row)
                record = {**options, **asdict(row), "round": index, "scored": row.scored}
                print(json.dumps(record, allow_nan=False), file=records, flush=True)
                print(f"{policy.name} actual={row.actual_policy} util={row.util} n_boxes={row.n_boxes} "
                      f"term={row.term} scored={row.scored} fallback={row.fallback_reason} "
                      f"error={row.error}", file=report, flush=True)
        for name, rows in results.items():
            write_summary(report, name, rows)

    print(f"[Done] Reports: {base}.txt and {base}.jsonl")
    if any(not row.scored for rows in results.values() for row in rows):
        raise SystemExit("Incomplete evaluation. Check unscored episodes in the report.")


if __name__ == "__main__":
    main()
