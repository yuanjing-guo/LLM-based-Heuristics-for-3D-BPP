"""Run one packing episode or start the interactive policy editor."""
import argparse

from core.registry import BUILTINS, build_registry
from core.runner import format_run_banner, run_episode


def parse_args(all_heuristics):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--heuristic", choices=all_heuristics)
    mode.add_argument("--debug", action="store_true", help="Start interactive policy editing.")
    parser.add_argument("--debug_start", help="Initial policy name, or 0 for live generation.")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--soft", action="store_true", help="Use soft contacts.")
    parser.add_argument("--no_physics_obs", action="store_true", help="Zero the extra contact fields.")
    parser.add_argument("--no_video", action="store_true")
    args = parser.parse_args()
    if args.seed < 0 or args.max_steps <= 0:
        parser.error("seed must be nonnegative and max_steps must be positive")
    if args.debug and not args.debug_start:
        parser.error("--debug requires --debug_start")
    return args


def main():
    registry = build_registry()
    args = parse_args(sorted(registry))
    if args.debug:
        from debug.cli import run_debug_loop

        run_debug_loop(args, registry, BUILTINS)
        return

    policy = registry[args.heuristic]()
    print(format_run_banner(policy.name, args.seed, args.max_steps, args.soft,
                            args.no_physics_obs, args.no_video))
    util = run_episode(
        policy, max_steps=args.max_steps, seed=args.seed, save_video=not args.no_video,
        soft=args.soft, expose_physics_obs=not args.no_physics_obs,
    )
    print(f"[Result] util={util:.6f}")


if __name__ == "__main__":
    main()
