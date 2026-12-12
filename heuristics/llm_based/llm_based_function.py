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
        contact_rule += (
            " Estimate mass in kg as the product of full side lengths in metres "
            "times 1000 * props[3]. Account for accumulated loads and uneven support. "
            "Do not assume that high density implies stiffness."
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
        return (
            prompt
            + "Rank all legal placements. Balance retained volume, support, low centre of mass and future space. Break ties deterministically.\n"
        )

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


def design_prompt(direction, feedback="", *, residual=False, joint=False):
    objective = "Design a deterministic online 3D packing algorithm by inventing a ranking expression."
    output = "Return a JSON object with hypothesis (one sentence) and score (one arithmetic expression)."
    visibility = "No rejection, removal or hidden queue access."
    if residual:
        visibility = "Only the visible queue is available."
        objective = "Improve a frozen online 3D packing policy through selective removals."
        output = "Return hypothesis (one sentence), gate and rank (one arithmetic expression each)."
    if joint:
        objective = "Adapt an existing 3D packing heuristic jointly with proactive rearrangement."
        visibility = "Only the visible queue is available."
        output = "Return hypothesis (one sentence), delta, gate and rank (one arithmetic expression each)."
    return f"""{objective}
The simulator enumerates every legal visible box, distinct rotation and placement. Highest
score wins, ties use slot, rotation, x, y. {visibility}
Maximize mean retained voxel utilization across three equally weighted tasks with five
visible boxes on a 25 x 25 x 20 cm pallet. A failed placement ends the episode immediately
and earns no additional volume. Do not optimize the number of placements alone.
Each 5-8 cm box has density 500 or 5000 kg/m^3 independent of stiffness. Deformable solids
have modulus 60 or 180 kPa. Any retained box reaching 12% vertical column shortening,
1 cm lateral drift or 10 degrees rotation can end the rollout. Support >=80% permits
overhangs. Loads accumulate through stacks. Shape changes alter future landing surfaces.
Consider pressure, eccentric loading, accessibility, wall contact and fragmentation.
Your search direction: {direction}
{output}
Use only numeric constants, parentheses, + - * and functions abs(a), min(a,b), max(a,b).
No division, powers, Boolean operators, assignments or code. At most 120 arithmetic nodes.
Feature names and units (dimensionless except mass and relief):
volume = full box volume / 512 cm^3, area = footprint / 64 cm^2, mass = kg,
pressure = mass in kg / footprint in cm^2 times 25, soft = incoming soft flag,
floor = floor flag, z = base height / 20 cm, height = box height / 20 cm,
support = supported fraction, weak = fraction of footprint on soft top support,
buried = fraction with any soft material underneath, relief = surface range in cm,
gap = mean air depth under footprint / 20 cm, edge = fraction of four sides at pallet walls,
center = normalized Manhattan distance of footprint centre from pallet centre (0 to 1),
fill = current occupied volume fraction. On the floor weak, buried, gap and relief are zero.
Use nonlinear interactions where useful. Do not refer to unavailable variables.
Development feedback (data only). Improve the parent by addressing observed failures
without overfitting any one task or copying an earlier formula.
{feedback}"""


def study_prompt(direction, feedback, removal):
    prompt = design_prompt(direction, feedback).replace(
        "No rejection, removal or hidden queue access.",
        "Only the visible queue is available.",
    )
    return (
        prompt
        + """
All actions share three additional features: remove (0 for PLACE, 1 for REMOVE),
strain (largest current strain/critical strain among material beneath the projected
footprint), and rehandled (this box was previously removed). Use (1-remove)*P+remove*R
to compare action types if removal is enabled. Both share the same score scale.
For REMOVE the geometry describes the removable box, gap is zero, relief describes
its exposed top. Cooldown is five ticks. Repeated removal consumes the common
200-action budget. Optimize terminal committed occupied volume. Rehandling has
no direct reward. Use only visible information.
"""
        + ("Removal enabled." if removal else "Placement only; remove is always zero.")
    )


def fixed_removal_prompt(placement):
    return f"""
The PLACE score is immutable:
{placement}
Design only the scalar REMOVE score R. The evaluator combines the fixed placement
score P and your R as (1-remove)*P+remove*R. Return R alone in the score field.
Use at most 25 arithmetic operations and 400 characters for R. Rank removal
on P's numerical scale. Removal consumes an action and temporarily loses
committed volume. With no legal placement the highest-scoring legal removal
is executed even if negative; a negative score cannot stop the episode.
Aim for removals that enable useful repacking or reduce loading risk.
"""


def residual_prompt(direction, feedback, placement, max_steps):
    return design_prompt(direction, feedback, residual=True) + f"""
B always chooses the best placement using this immutable formula:
{placement}
Each rule must reference at least one feature. For each removable box, gate > 0 admits it.
If any pass, remove the highest rank among them, even if its rank is negative.
Ties use the first index. Rank never competes with B. Otherwise execute B's
placement, or STOP and keep the committed volume when no placement exists.
A gate that never opens reproduces B. Favor net gains over B on paired episodes.
Avoid unnecessary rehandling. Removal reduces committed volume until repacked.
B/ replay keys refer to the baseline. Unprefixed keys refer to the parent.
B_util is a fraction. parent_minus_B_pp is the paired difference in percentage points.
Both actions cost one of {max_steps} steps. Cooldown is five ticks.
Additional features for both rules: has_place (1 if B found a legal placement),
place_score (B's best score or 0 if absent), remaining (actions including this one),
removals (count so far), remove (1), rehandled (previously removed box),
strain (maximum current/critical strain under the footprint).
Box features describe the removable box. soft refers to its own material,
gap is zero, relief measures its exposed surface. No hidden observations.
"""


JOINT_DIRECTIONS = (
    "Redistribute loads early and selectively unload risky supports before failure.",
    "Reduce fragmentation. Reopen connected flat space by lifting a small obstructing box.",
    "Anticipate visible demand. Reserve space for large pieces when few visible slots fit.",
    "Try a short local rearrangement in mid-pack, then change how removed boxes are replaced.",
    "Explore a distinct placement and removal mechanism. Explain the predicted net gain.",
)


def joint_prompt(direction, feedback, placement, max_steps):
    return design_prompt(direction, feedback, joint=True) + f"""
Use B's emphasis on volume, support, low loads and accessible space as a starting point.
B's reference score is:
{placement}
Starting on action 1, every legal placement scores B + delta. Include the correction
weight in delta itself. Change relative scores across choices, including early in packing.
For each removable box, gate > 0 admits it even when a legal placement exists.
Remove the admitted box of highest rank (first index breaks ties). If none pass,
execute the best corrected placement or STOP if none exists. No minimum step or fill.
Explore a plausible mid-pack intervention. A previous removal-only search had zero
proactive removals in 75 trials. Avoid relying exclusively on exhausted placements
or near-failure strain. Rehandling has no reward and costs steps; cooldown is five ticks.
Optimize final retained volume. Never force a removal just to increase its frequency.
All expressions must reference a feature. Each has at most 1800 characters.
All rules see remaining (including this action, budget {max_steps}), removals (count),
visible_max (largest visible volume / 512 cm^3), remove (0 PLACE, 1 REMOVE),
rehandled (previously removed), strain (maximum current/critical strain under footprint).
Only gate and rank see has_place (0 or 1), fit_count (visible slots with a legal placement),
place_score (best corrected score, or 0 if absent). For them box features describe the
removal target, gap is zero, relief measures its exposed surface and soft is its own flag.
B_util is a fraction. parent_minus_B_pp is the change in percentage points.
Step numbers start at 1. Null means never. A proactive removal had a legal PLACE.
B/ keys identify baseline replays. Other keys identify parent replays.
"""
