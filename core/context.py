"""Describe the current episode directly from the initialized simulator."""
from typing import Optional


TERMINATION_REASONS = {
    0: "continue", 2: "unstable", 3: "success", 4: "invalid_slot", 5: "height_oob",
}


def collect_run_context(env_wrapper, *, seed: Optional[int] = None,
                        max_steps: Optional[int] = None) -> dict:
    env = env_wrapper.env
    x, y = map(int, env.pallet_size_discrete[:2])
    return {
        "seed": seed,
        "max_steps": max_steps,
        "physics_mode": env.physics_mode,
        "expose_physics_obs": env.expose_physics_obs,
        "X": x,
        "Y": y,
        "H": int(env.max_pallet_height),
        "N_visible_boxes": int(env.N_visible_boxes),
        "bin_size": float(env.bin_size),
        "n_properties": int(env.n_properties),
        "n_physics_properties": int(env.n_physics_properties),
        "rotations": 6,
        "action_schema": {
            "return_tuple": "(box_slot, rot_id, x, y)",
            "constraints": [
                "The full footprint must fit inside the pallet.",
                "Height overflow ends the episode.",
            ],
        },
        "termination_reasons": TERMINATION_REASONS.copy(),
        "obs_schema": {
            key: {"shape": tuple(value.shape), "dtype": str(value.dtype)}
            for key, value in env.obs.items()
        },
    }
