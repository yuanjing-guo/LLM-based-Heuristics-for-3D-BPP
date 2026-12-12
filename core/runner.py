"""Shared execution and scoring for CLI, debug sessions and batch evaluation."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from core.context import TERMINATION_REASONS, PolicyStop, collect_run_context
from env import BoxPlanningEnvWrapper, compute_utilization_volume
from envs.mixed_env import MixedBoxPlanningEnvWrapper
from heuristics.base import BaseHeuristic
from heuristics.feasibility import NoFeasiblePlacement


@dataclass(frozen=True)
class EpisodeResult:
    seed: int
    requested_policy: str
    actual_policy: str
    util: float | None
    n_boxes: int | None
    steps: int | None
    term: str
    fallback_reason: str | None = None
    error: str | None = None
    policy_sha256: str | None = None
    video: str | None = None
    removals: int = 0
    peak_strain: float | None = None
    failure_box: int | None = None

    @property
    def scored(self):
        return (
            self.error is None
            and self.fallback_reason is None
            and self.requested_policy == self.actual_policy
            and self.term
            in {
                "success",
                "compression_failure",
                "unstable",
                "policy_exhausted",
                "policy_stop",
                "cutoff",
                "truncated",
                "no_placement",
            }
        )


def seed_policy(seed):
    """Cover the global RNGs used by legacy and external Python policies."""
    random.seed(seed)
    np.random.seed(seed % 2**32)


def make_env(heuristic, physics_mode, expose_physics_obs, path=None):
    options = dict(
        save_video_path=path,
        physics_mode=physics_mode,
        expose_physics_obs=expose_physics_obs,
    )
    if getattr(heuristic, "mixed", False):
        return MixedBoxPlanningEnvWrapper(
            allow_removal=getattr(heuristic, "allow_removal", True), **options
        )
    return BoxPlanningEnvWrapper(**options)


def run_episode_once(
    heuristic,
    max_steps: int,
    seed: int,
    save_video: bool = False,
    physics_mode: str = "rigid",
    expose_physics_obs: bool = True,
    video_dir: str = "video",
    *,
    environment=None,
    verbose=False,
    trace=None,
    replay=None,
) -> EpisodeResult:
    """A supplied headless environment is reset here and closed by its owner."""
    if max_steps <= 0 or seed < 0:
        raise ValueError("max_steps must be positive and seed must be nonnegative")
    path = None
    if save_video:
        if environment is not None:
            raise ValueError("Video requires a fresh episode environment")
        path = str(Path(video_dir) / f"{heuristic.name}__{physics_mode}__seed{seed}.mp4")
    env = (
        environment
        if environment is not None
        else make_env(heuristic, physics_mode, expose_physics_obs, path)
    )
    try:
        obs, _ = env.reset(seed=seed)
        if hasattr(env, "env"):
            env.env.trace_enabled = trace is not None
            env.env.verbose = verbose
            env.env.record_transitions = False
        # Simulator construction can also consume global random numbers.
        seed_policy(seed)
        if hasattr(heuristic, "prepare"):
            heuristic.prepare(collect_run_context(env, seed=seed, max_steps=max_steps))
        if hasattr(heuristic, "reset"):
            heuristic.reset()

        if replay:
            replay.start(env.env, obs)
        term = "cutoff"
        error = None
        for step in range(1, max_steps + 1):
            try:
                if getattr(heuristic, "study_features", False):
                    obs["voxel_owner"] = getattr(
                        env.env,
                        "voxel_owner",
                        np.full_like(obs["pallet_obs_density"], -1, dtype=int),
                    )
                    obs["strain_ratio"] = {
                        bid: value / env.env.materials[bid]["critical_strain"]
                        for bid, value in env.env.flex.strains.items()
                    }
                action = heuristic(obs)
            except PolicyStop:
                term = "policy_stop"
                step -= 1
                break
            except NoFeasiblePlacement:
                # Distinguish an exhausted search rule from a physically full action space.
                term = "no_placement"
                if isinstance(heuristic, BaseHeuristic) and (
                    next(heuristic.candidates(obs), None) is not None
                    or np.any(obs.get("removable_mask", False))
                ):
                    term = "policy_exhausted"
                step -= 1
                break
            obs, _, terminated, truncated, info = env.step(action)
            if replay:
                replay.append(env.env, obs, action, info)
            if trace is not None and "trace" in info:
                trace.append(info["trace"])
            reason = info.get("termination_reason")
            # An invalid slot leaves the state unchanged, so retrying can loop forever.
            if terminated or reason in (4, "invalid_slot", "invalid_action"):
                term = TERMINATION_REASONS.get(
                    reason, str(reason) if reason is not None else "unknown"
                )
                if term in ("invalid_action", "simulation_error"):
                    error = info.get("error", term)
                break
            if truncated:
                term = "truncated"
                break

        # Use the same committed occupancy for normal, failed and time-limited rollouts.
        metrics = compute_utilization_volume(env.env.obs["pallet_obs_density"])
        flex = getattr(env.env, "flex", None)
        return EpisodeResult(
            seed=seed,
            requested_policy=heuristic.name,
            actual_policy=getattr(heuristic, "actual_policy", heuristic.name),
            util=metrics["util"],
            n_boxes=len(env.env.boxes_on_pallet_id),
            steps=step,
            term=term,
            fallback_reason=getattr(heuristic, "fallback_reason", None),
            policy_sha256=getattr(heuristic, "policy_sha256", None),
            video=getattr(env.env, "video_path", None),
            error=error,
            removals=getattr(env, "removals", 0),
            peak_strain=flex.peak_strain if flex else None,
            failure_box=flex.failure_box if flex else None,
        )
    finally:
        if environment is None:
            env.close()


def run_episode(
    heuristic,
    max_steps=200,
    seed=0,
    save_video=True,
    soft=False,
    expose_physics_obs=True,
    video_dir="video",
    mode=None,
) -> float:
    """Keep the scalar return value used by the interactive debug loop."""
    result = run_episode_once(
        heuristic,
        max_steps,
        seed,
        save_video,
        mode or ("soft" if soft else "rigid"),
        expose_physics_obs,
        video_dir,
        verbose=True,
    )
    print(
        f"[Episode] requested={result.requested_policy} actual={result.actual_policy} "
        f"term={result.term} steps={result.steps} n_boxes={result.n_boxes} "
        f"removals={result.removals} fallback={result.fallback_reason or 'none'}"
    )
    if result.peak_strain is not None:
        print(f"[FEM] peak_strain={result.peak_strain:.5f} failure_box={result.failure_box}")
    if result.error:
        raise ValueError(result.error)
    return result.util


def format_run_banner(heuristic_name, seed, max_steps, soft, no_physics_obs, no_video, mode=None):
    return (
        f"[Run] Heuristic={heuristic_name} | seed={seed} | max_steps={max_steps} "
        f"| physics_mode={mode or ('soft' if soft else 'rigid')} "
        f"| physics_obs={'off' if no_physics_obs else 'on'} | video={'off' if no_video else 'on'}"
    )
