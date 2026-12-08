"""Run the interactive palletization demo with archived policies by default."""
import argparse

from core.context import add_task_args
from demo.cli import run_demo_loop


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--soft", action="store_true", help="Use soft contacts.")
    parser.add_argument("--no_physics_obs", action="store_true", help="Zero extra contact fields.")
    parser.add_argument("--no_video", action="store_true", help="Disable video recording.")
    add_task_args(parser)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.max_steps <= 0:
        parser.error("seed must be nonnegative and max_steps must be positive")
    return args


if __name__ == "__main__":
    run_demo_loop(parse_args())
