"""Describe the current episode directly from the initialized simulator."""

import json
import math
from contextlib import contextmanager
from pathlib import Path
from threading import RLock

from robosuite import macros

from envs.contact import (
    FLEX_CONTACT,
    FLEX_DT,
    FLEX_DURATION,
    FLEX_GRID,
    FLEX_PROTOCOL,
    FLEX_RADIUS,
    MAX_DISPLACEMENT,
    MAX_TILT_RAD,
    PROTOCOL,
    SETTLE_STEPS,
    contact_parameters,
)
from envs.geometry import MIN_SUPPORT
from helpers.task_config import TaskConfig

_TASK_LOCK = RLock()
_TEMPLATES = TaskConfig.box.type_dict
_DEFAULT_BUFFER = TaskConfig.buffer_size


def protocol_settings(mode):
    flex = mode == "deformable"
    return dict(
        protocol=FLEX_PROTOCOL if flex else PROTOCOL,
        bin_size=TaskConfig.bin_size,
        pallet_size=TaskConfig.pallet.size,
        height_bins=TaskConfig.pallet.max_pallet_height,
        timestep=FLEX_DT if flex else macros.SIMULATION_TIMESTEP,
        settle_steps=round(FLEX_DURATION / FLEX_DT) if flex else SETTLE_STEPS,
        max_displacement=MAX_DISPLACEMENT,
        max_rotation_rad=float(MAX_TILT_RAD),
        min_support=MIN_SUPPORT,
        contact={
            **FLEX_CONTACT,
            "grid": FLEX_GRID,
            "radius": FLEX_RADIUS,
            "check_interval_s": 0.001,
            "solver": "CG",
            "iterations": 25,
        }
        if flex
        else [contact_parameters(mode, b["softness"]) for b in TaskConfig.box.type_dict.values()],
    )


class PolicyStop(Exception):
    """The policy declined all available removals after exhausting placements."""


TERMINATION_REASONS = {
    0: "continue",
    2: "unstable",
    3: "success",
    4: "invalid_slot",
    5: "height_oob",
}


def collect_run_context(
    env_wrapper, *, seed: int | None = None, max_steps: int | None = None
) -> dict:
    env = env_wrapper.env
    x, y = map(int, env.pallet_size_discrete[:2])
    context = {
        "protocol": FLEX_PROTOCOL if env.physics_mode == "deformable" else PROTOCOL,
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
                "Reject height overflow. Signal candidate exhaustion explicitly.",
            ],
        },
        "termination_reasons": TERMINATION_REASONS.copy(),
        "obs_schema": {
            key: {"shape": tuple(value.shape), "dtype": str(value.dtype)}
            for key, value in env.obs.items()
        },
    }
    if env.physics_mode == "deformable":
        context["termination_reasons"].update(
            {k: k for k in ("compression_failure", "simulation_error")}
        )
    if hasattr(env_wrapper, "allow_removal"):
        context["action_schema"] = {
            "return_tuple": "(op, index, rot_id, x, y)",
            "allow_removal": env_wrapper.allow_removal,
            "cooldown": env_wrapper.cooldown,
        }
    return context


def physics_mode(args):
    if getattr(args, "deformable", False):
        return "deformable"
    return "soft" if args.soft else "rigid"


def add_physics_args(parser):
    physics = parser.add_mutually_exclusive_group()
    physics.add_argument("--soft", action="store_true", help="Use compliant rigid contacts.")
    physics.add_argument("--deformable", action="store_true", help="Use tetrahedral FEM solids.")


def add_task_args(parser):
    parser.add_argument(
        "--buffer_size", type=int, help="Visible candidates (1 online, 5 semi-online)."
    )
    parser.add_argument(
        "--task",
        type=Path,
        help=(
            'JSON overrides, e.g. {"buffer_size":5,"boxes":[{"type":1,"count":20},'
            '{"type":2,"size":[0.04,0.03,0.03]}]}. Sizes are half-extents in metres. '
            "Each listed type inherits its material and other unspecified properties."
        ),
    )


def _positive(value, field, integer=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value <= 0
        or (integer and type(value) is not int)
    ):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def read_task(args):
    config = json.loads(args.task.read_text(encoding="utf-8")) if args.task else {}
    return validate_task(config, args.buffer_size)


def validate_task(config, buffer_size=None):
    if not isinstance(config, dict) or set(config) - {"buffer_size", "boxes"}:
        raise ValueError("A task may define buffer_size and boxes")
    config = dict(config)
    if buffer_size is not None:
        config["buffer_size"] = buffer_size
    _positive(config.get("buffer_size", _DEFAULT_BUFFER), "buffer_size", True)
    if "boxes" in config:
        if not isinstance(config["boxes"], list) or not config["boxes"]:
            raise ValueError("boxes must be a nonempty list")
        for box in config["boxes"]:
            if (
                not isinstance(box, dict)
                or type(box.get("type")) is not int
                or box["type"] not in _TEMPLATES
                or set(box)
                - {
                    "type",
                    "count",
                    "density",
                    "softness",
                    "size",
                    "friction",
                    "young",
                    "poisson",
                    "damping",
                    "critical_strain",
                }
            ):
                raise ValueError(f"Invalid box type or fields: {box!r}")
            for key, value in box.items():
                if key in ("size", "friction"):
                    if not isinstance(value, list) or len(value) != 3:
                        raise ValueError(f"{key} requires three numbers")
                    for v in value:
                        _positive(v, key)
                        if key == "size" and not math.isclose(
                            2 * v / TaskConfig.bin_size, round(2 * v / TaskConfig.bin_size)
                        ):
                            raise ValueError("Full box dimensions must be whole grid cells")
                elif key in ("poisson", "damping"):
                    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                        raise ValueError(f"Invalid {key}")
                    if key == "poisson" and value >= 0.5:
                        raise ValueError("Poisson ratio must be in [0, 0.5)")
                else:
                    _positive(value, key, key in ("type", "count"))
                    if key == "critical_strain" and value >= 1:
                        raise ValueError("Critical strain must be in (0, 1)")
    boxes = []
    for spec in config.get("boxes", [{"type": k} for k in _TEMPLATES]):
        template = _TEMPLATES[spec["type"]]
        values = {k: v for k, v in template.items() if k != "material"}
        values.update(spec)
        for key in ("size", "friction"):
            values[key] = list(values[key])
        boxes.append(values)
    return dict(buffer_size=config.get("buffer_size", _DEFAULT_BUFFER), boxes=boxes)


@contextmanager
def task_scope(config):
    """Scope the legacy class-based configuration to a single experiment per process."""
    with _TASK_LOCK, _apply_task(validate_task(config)):
        yield


@contextmanager
def _apply_task(config):
    base = TaskConfig.box.type_dict
    old_buffer = TaskConfig.buffer_size
    try:
        TaskConfig.buffer_size = config.get("buffer_size", old_buffer)
        if "boxes" in config:
            types = {}
            for i, box in enumerate(config["boxes"], 1):
                overrides = {
                    k: tuple(v) if isinstance(v, list) else v for k, v in box.items() if k != "type"
                }
                types[i] = {**_TEMPLATES[box["type"]], **overrides}
            TaskConfig.box.type_dict = types
            TaskConfig.box.n_type = len(types)
        yield
    finally:
        TaskConfig.buffer_size = old_buffer
        TaskConfig.box.type_dict = base
        TaskConfig.box.n_type = len(base)
