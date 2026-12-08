"""Run one packing episode or start the interactive policy editor."""

import argparse

from core.context import (
    add_physics_args,
    add_task_args,
    physics_mode,
    read_task,
    task_scope,
)
from core.registry import BUILTINS, build_registry, public_names, resolve_policy
from core.runner import format_run_banner, run_episode, seed_policy


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--heuristic", help="Registered name or trusted module:Class.")
    mode.add_argument(
        "--list",
        action="store_true",
        help="List current policies. Historical names remain runnable explicitly.",
    )
    mode.add_argument("--debug", action="store_true", help="Start interactive policy editing.")
    parser.add_argument("--debug_start", help="Initial policy name, or 0 for live generation.")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--no_physics_obs", action="store_true", help="Zero the extra contact fields."
    )
    parser.add_argument("--no_video", action="store_true")
    add_physics_args(parser)
    add_task_args(parser)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.max_steps <= 0:
        parser.error("seed must be nonnegative and max_steps must be positive")
    if args.debug and not args.debug_start:
        parser.error("--debug requires --debug_start")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        task = read_task(args)
    except (OSError, ValueError) as exc:
        raise SystemExit(str(exc)) from exc
    if not args.list:
        print(
            f"[Task] visible={task['buffer_size']} boxes={sum(b['count'] for b in task['boxes'])}"
        )
    with task_scope(task):
        _run(args)


def _run(args):
    registry = build_registry()
    if args.list:
        print(f"{'POLICY':34} ACTIONS")
        for name in public_names(registry):
            cls = registry[name]
            mixed = getattr(cls, "mixed", False) and getattr(cls, "allow_removal", True)
            print(f"{name:34} {'PLACE + REMOVE' if mixed else 'PLACE'}")
        return
    seed_policy(args.seed)
    if args.debug:
        from debug.cli import run_debug_loop

        run_debug_loop(args, registry, BUILTINS)
        return

    try:
        policy = resolve_policy(args.heuristic, registry)()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    print(
        format_run_banner(
            policy.name,
            args.seed,
            args.max_steps,
            args.soft,
            args.no_physics_obs,
            args.no_video,
            mode=physics_mode(args),
        )
    )
    util = run_episode(
        policy,
        max_steps=args.max_steps,
        seed=args.seed,
        save_video=not args.no_video,
        mode=physics_mode(args),
        expose_physics_obs=not args.no_physics_obs,
    )
    print(f"[Result] util={util:.6f}")


if __name__ == "__main__":
    main()
