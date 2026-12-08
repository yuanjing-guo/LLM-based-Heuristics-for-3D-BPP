"""Build a policy prompt from the current environment and check the response format."""

import ast

from heuristics.llm_based.llm_interface import call_llm


def _extract_code(text: str) -> str:
    """Check the function interface. This is not a sandbox for untrusted code."""
    code = text.strip()
    if "```" in code:
        code = code.split("```", 2)[1].strip()
        if code.splitlines() and code.splitlines()[0].lower() in {"python", "py"}:
            code = code.partition("\n")[2].strip()
    tree = ast.parse(code)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError("Expected one policy function")
    func = tree.body[0]
    args = func.args
    if (
        func.name != "llm_policy"
        or [arg.arg for arg in args.args] != ["heur", "obs"]
        or args.posonlyargs
        or args.kwonlyargs
        or args.defaults
        or args.vararg
        or args.kwarg
        or func.decorator_list
        or func.returns
        or any(arg.annotation for arg in args.args)
    ):
        raise ValueError("Expected def llm_policy(heur, obs)")
    if any(isinstance(node, (ast.Import, ast.ImportFrom, ast.ClassDef)) for node in ast.walk(tree)):
        raise ValueError("Policy must not define classes or import modules")
    return code


def build_prompt(
    previous_code: str | None,
    feedback: str | None,
    feedback_history: list | None,
    run_context: dict,
) -> str:
    ctx = run_context
    allow_contact = ctx["physics_mode"] in ("soft", "deformable") and ctx["expose_physics_obs"]
    contact_rule = (
        "Use heur.slot_physics(obs, slot_i) for (softness, friction). Hard labels are in (0, 0.5]. Never classify from density. Use pallet_obs_softness on occupied cells."
        if allow_contact
        else "Do not use buffer_physics or pallet_obs_softness."
    )
    if ctx["physics_mode"] == "deformable":
        contact_rule += (
            " Tetrahedral solids compress under load. surface_height_m is the current top "
            "surface in metres. Use the updated voxel grid for legal moves. Excessive "
            "column compression terminates the rollout."
        )
    schema = ctx.get("action_schema", {})
    protocol = "Return integer (box_slot, rot_id, x, y)."
    if "allow_removal" in schema:
        protocol = f"""Return exactly five integers. PLACE = (0, slot, rot_id, x, y).
REMOVE = (1, index, 0, 0, 0) only for an index < int(obs['pallet_count'])
with obs['removable_mask'][index] == 1. Pallet indices shift after removal.
Use obs['pallet_ids'] and obs['front_ids'] for persistent IDs (-1 means empty).
Footprints have columns x, y, z, dx, dy, dz. Removed boxes return after a
{schema["cooldown"]}-step cooldown when a slot opens. Use heur.state (dict reset
per episode) to avoid removal loops. Prefer a hard base below soft boxes."""
    prompt = f"""Design an online top-loading 3D packing heuristic.
Maximize the fraction of the pallet volume occupied by stable boxes.
physics_mode={ctx["physics_mode"]}
expose_physics_obs={ctx["expose_physics_obs"]}
Pallet bins: {ctx["X"]} x {ctx["Y"]} x {ctx["H"]}. Slot width: {ctx["n_properties"]}.
Observation schema: {ctx["obs_schema"]}
{contact_rule}

Return only def llm_policy(heur, obs) with its Python body. No imports or classes.
NumPy is available as np. {protocol}
Use explicit array reductions, never implicit array truth values.
For slot_i in range(obs['buffer'].size // heur.n_properties):
- Skip heur.slot_is_empty(obs, slot_i).
- props = heur.get_slot_props(obs, slot_i) contains half-sizes in cm and density / 1000.
- size_bins = heur.props_to_size_bins(props). Skip empty or nonpositive sizes.
- For rot_id in range(6), get dx, dy, dz = heur.rotate_size_bins(size_bins, rot_id).
- Scan x in range(heur.X - dx + 1) and y in range(heur.Y - dy + 1).
- Require heur.feasibility.is_within_pallet(x, y, dx, dy).
- Compute placement height exactly as follows:
    pallet = obs['pallet_obs_density']
    occupied = np.any(pallet[x:x+dx, y:y+dy, :] > 0, axis=(0, 1))
    z = int(np.flatnonzero(occupied)[-1] + 1) if np.any(occupied) else 0
- Require z + dz <= heur.H and heur.feasibility.is_feasible(pallet, x, y, dx, dy, dz, z).
If no feasible action exists, return None. The origin is a real action, never an exhaustion signal.
"""
    if not previous_code and not feedback and not feedback_history:
        return prompt + "Scan in deterministic order and return the first feasible action.\n"

    if previous_code:
        prompt += f"\nPrevious version:\n{previous_code}\n"
    if feedback_history:
        prompt += "\nEarlier feedback:\n" + "\n".join(feedback_history) + "\n"
    return (
        prompt + f"\nCurrent feedback:\n{feedback or ''}\n"
        "Revise the strategy as requested. You may rank feasible placements. "
        "Preserve the action interface and feasibility rules.\n"
    )


def generate_heuristic(
    api_url: str,
    api_key: str,
    model: str,
    previous_code: str | None,
    feedback: str | None,
    feedback_history: list,
    *,
    run_context: dict,
) -> str | None:
    prompt = build_prompt(previous_code, feedback, feedback_history, run_context)
    content = call_llm(api_url, api_key, model, prompt)
    return _extract_code(content) if content else None
