"""Generate and freeze reproducible ranking algorithms using development feedback only."""

import json
import time
from urllib.error import HTTPError, URLError

from debug.storage import save_record
from heuristics.llm_based.llm_based_function import design_prompt
from heuristics.llm_based.llm_interface import official_response

DIRECTIONS = (
    "Preserve future flat loading space while accounting for load paths.",
    "Minimize eccentric loading and excess pressure on soft columns.",
    "Build compact layers and protect vulnerable support at high fill.",
    "Exploit large pieces early without burying compressible boxes.",
    "Invent an alternative stage-dependent ranking, explicitly trading risk for volume.",
)


def request_candidate(folder, key, cfg, direction, feedback):
    prompt = design_prompt(direction, feedback)
    number = (
        max(
            (int(p.stem.split("-")[-1]) for p in folder.glob("request-*.json")),
            default=0,
        )
        + 1
    )
    if number > cfg["max_requests"]:
        raise RuntimeError("Request budget exhausted")
    path = folder / f"request-{number:02d}.json"
    record = {"prompt": prompt, "requested_model": cfg["model"], "status": "pending"}
    save_record(path, record)
    try:
        answer = official_response(key, cfg["model"], prompt)
    except HTTPError as exc:
        record.update(status="http_error", http_status=exc.code)
        save_record(path, record)
        if exc.code in (408, 429, 500, 502, 503, 504):
            raise ConnectionError(f"Temporary HTTP {exc.code}") from None
        raise RuntimeError(f"OpenAI HTTP {exc.code}") from None
    except (TimeoutError, URLError, ConnectionError, ValueError, KeyError) as exc:
        record.update(status="request_error", reason=type(exc).__name__)
        save_record(path, record)
        if not key:
            raise RuntimeError("Missing OPENAI_API_KEY") from None
        raise ConnectionError("Response unavailable") from None
    record.update(answer, status="received")
    save_record(path, record)
    return path, record


def candidate_from(record):
    from heuristics.llm_based.validation import parse_score

    expression = record["candidate"]["score"]
    _, digest = parse_score(expression)
    return {
        "policy": "astra_" + digest[:12],
        "expression": expression,
        "sha256": digest,
        "hypothesis": record["candidate"]["hypothesis"],
        "response_id": record["response_id"],
    }


def jobs_for(cfg, candidates, seeds, modes):
    from pathlib import Path

    for dataset in reversed(cfg["tasks"]):
        task = json.loads(Path(dataset).read_text())
        for seed in seeds:
            for candidate in candidates:
                for mode in modes:
                    yield {
                        "dataset": Path(dataset).stem,
                        "task": task,
                        "mode": mode,
                        "seed": seed,
                        "policy": candidate["policy"],
                        "expression": candidate.get("expression"),
                        "residual": candidate.get("residual"),
                    }


def evaluate_grid(folder, pool, jobs):
    from concurrent.futures import as_completed

    from evaluate import score_frozen

    pending = {}
    rows = []
    for job in jobs:
        path = folder / job["mode"] / job["dataset"] / job["policy"] / f"{job['seed']}.json"
        if path.exists():
            cached = json.loads(path.read_text())
            if (
                cached["dataset"],
                cached["physics_mode"],
                cached["requested_policy"],
                cached["seed"],
            ) != (job["dataset"], job["mode"], job["policy"], job["seed"]):
                raise ValueError("Mismatched cached episode")
            rows.append(cached)
        else:
            pending[pool.submit(score_frozen, job)] = path
    for future in as_completed(pending):
        row = future.result()
        save_record(pending[future], row)
        rows.append(row)
        if len(rows) % 10 == 0:
            print(f"{folder.name}: {len(rows)} trials recorded", flush=True)
    return sorted(
        rows,
        key=lambda row: (
            row["requested_policy"],
            row["dataset"],
            row["seed"],
            row["physics_mode"],
        ),
    )


def summarize(candidate, rows, cfg):
    from collections import Counter
    from pathlib import Path
    from statistics import mean

    runs = [r for r in rows if r["requested_policy"] == candidate["policy"]]
    expected = {(Path(task).stem, seed) for task in cfg["tasks"] for seed in cfg["development"]}
    if len(runs) != len(expected) or {(r["dataset"], r["seed"]) for r in runs} != expected:
        raise ValueError("Incomplete development grid")
    if any(
        not r["scored"]
        or r["physics_mode"] != "deformable"
        or r["policy_sha256"] != candidate["sha256"]
        for r in runs
    ):
        raise ValueError("Unscored or mismatched trial. Inspect the checkpoint before resuming.")
    tasks = {}
    for dataset in sorted({r["dataset"] for r in runs}):
        subset = [r for r in runs if r["dataset"] == dataset]
        worst = min(subset, key=lambda r: (r["util"], r["seed"]))
        tasks[dataset] = {
            "mean_util": round(mean(r["util"] for r in subset), 5),
            "terms": dict(Counter(r["term"] for r in subset)),
            "mean_peak": round(mean(r["peak_strain"] for r in subset), 5),
            "worst_util": worst["util"],
            "worst_term": worst["term"],
            "last_actions": worst["last_actions"],
        }
    return {**candidate, "mean_util": mean(r["util"] for r in runs), "tasks": tasks}


def feedback_for(parent, leaders):
    return json.dumps(
        {
            "parent": parent,
            "other_elites": [
                {"score": c["expression"], "mean_util": c["mean_util"]}
                for c in leaders
                if c["policy"] != parent["policy"]
            ],
            "instructions": "Actions are [slot, rotation, x, y, z] in grid units. Each task gives the worst trial's last actions. Contrast these cases and revise the formula structurally. Preserve good behavior on all tasks. Repeated expressions are rejected.",
        },
        separators=(",", ":"),
        sort_keys=True,
    )


def generate_batch(folder, cfg, key, generation, leaders, seen):
    """Reuse successful calls after interruption. Never repeat a paid call for a saved slot."""
    count = cfg["children"] if generation else cfg["initial"]
    batch = []
    for index in range(count):
        parent = leaders[index % len(leaders)] if leaders else None
        feedback = feedback_for(parent, leaders) if parent else ""
        direction = DIRECTIONS[(generation + index) % len(DIRECTIONS)]
        retries = 0
        while True:
            prompt = design_prompt(direction, feedback)
            existing = None
            for path in sorted(folder.glob("request-*.json")):
                record = json.loads(path.read_text())
                if (
                    record["prompt"] == prompt
                    and record["status"] == "received"
                    and record["requested_model"] == cfg["model"]
                ):
                    existing = record
                    break
            if existing is None:
                try:
                    path, record = request_candidate(folder, key, cfg, direction, feedback)
                except ConnectionError:
                    if retries >= 2:
                        raise
                    retries += 1
                    time.sleep(10 * retries)
                    continue
            else:
                record = existing
            try:
                candidate = candidate_from(record)
                if candidate["sha256"] in seen:
                    raise ValueError("Duplicate expression")
            except (
                ValueError,
                TypeError,
                SyntaxError,
                KeyError,
                OverflowError,
                FloatingPointError,
            ) as exc:
                record.update(status="rejected", reason=type(exc).__name__)
                save_record(path, record)
                continue
            seen.add(candidate["sha256"])
            candidate.update(generation=generation, parent=parent["policy"] if parent else None)
            batch.append(candidate)
            break
    return batch


def paired_report(folder, rows, cfg, winner, seeds):
    """Use one independent unit per seed, averaging task differences before testing."""
    import csv
    from collections import Counter
    from pathlib import Path

    import numpy as np

    from analysis.benchmark import holm, interval, sign_flip_p

    policies = [winner, *cfg["baselines"]]
    tasks = [Path(p).stem for p in cfg["tasks"]]
    modes = ["deformable", "soft"]
    index = {(r["physics_mode"], r["dataset"], r["requested_policy"], r["seed"]): r for r in rows}
    if len(index) != len(rows) or len(index) != len(modes) * len(tasks) * len(policies) * len(
        seeds
    ):
        raise ValueError("Incomplete or duplicated held-out grid")
    if any(not r["scored"] or r["actual_policy"] != r["requested_policy"] for r in rows):
        raise ValueError("Rejected test trial")

    def write(name, table):
        with (folder / name).open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)

    with (folder / "episodes.jsonl").open("w") as stream:
        for r in rows:
            print(json.dumps(r, allow_nan=False), file=stream)
    write(
        "episodes.csv",
        [{k: v for k, v in r.items() if k != "last_actions"} for r in rows],
    )
    summary, effects, values = [], [], {}
    for mode in modes:
        for policy in policies:
            matrices = []
            for task in tasks:
                trials = [index[mode, task, policy, s] for s in seeds]
                util = np.array([r["util"] for r in trials])
                matrices.append(util)
                lo, hi = interval(util)
                terms = Counter(r["term"] for r in trials)
                summary.append(
                    {
                        "mode": mode,
                        "policy": policy,
                        "task": task,
                        "n": len(trials),
                        "util": util.mean(),
                        "lo": lo,
                        "hi": hi,
                        "mean_boxes": np.mean([r["n_boxes"] for r in trials]),
                        "seconds": np.mean([r["episode_seconds"] for r in trials]),
                        "mean_peak": np.mean([r["peak_strain"] for r in trials])
                        if mode == "deformable"
                        else None,
                        **{
                            k: terms[k] / len(trials)
                            for k in (
                                "compression_failure",
                                "unstable",
                                "no_placement",
                                "policy_exhausted",
                                "success",
                                "cutoff",
                                "truncated",
                            )
                        },
                    }
                )
            values[mode, policy] = np.mean(matrices, axis=0)
    contrasts = [((m, winner), (m, p)) for m in modes for p in policies[1:]]
    contrasts.extend([(("deformable", p), ("soft", p)) for p in policies])
    for a, b in contrasts:
        delta = values[a] - values[b]
        lo, hi = interval(delta)
        sd = delta.std(ddof=1) if len(delta) > 1 else 0
        effects.append(
            {
                "left": "/".join(a),
                "right": "/".join(b),
                "difference_pp": 100 * delta.mean(),
                "lo_pp": 100 * lo,
                "hi_pp": 100 * hi,
                "paired_dz": delta.mean() / sd if sd else None,
                "p": sign_flip_p(delta),
            }
        )
    for effect, adjusted in zip(effects, holm([e["p"] for e in effects])):
        effect["p_holm"] = adjusted
    write("summary.csv", summary)
    write("contrasts.csv", effects)
    draw_results(folder, summary, policies, tasks)


def draw_results(folder, summary, policies, tasks):
    """Render confidence intervals and termination frequencies without a plotting dependency."""
    from html import escape

    labels = {
        "before_training_soft_v2": "Initial LLM",
        "worker_guidance_simple_soft_v2": "Worker simple",
        "worker_guidance_specific_soft_v2": "Worker specific",
        "expert_guidance_soft_v2": "Expert",
        policies[0]: "Astra winner",
    }
    colors = {"deformable": "#02776c", "soft": "#5166aa"}
    reasons = {
        "compression_failure": "#cd5638",
        "unstable": "#e7aa3e",
        "policy_exhausted": "#775ba4",
        "no_placement": "#337e9b",
        "success": "#148261",
        "cutoff": "#adb3ba",
        "truncated": "#424854",
    }
    for failure, title in [
        (False, "Retained volume and 95% bootstrap intervals"),
        (True, "Episode termination by cause"),
    ]:
        svg = [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="620" viewBox="0 0 1250 620">',
            '<rect width="100%" height="100%" fill="white"/><g font-family="sans-serif" fill="#163448">',
            f'<text x="28" y="42" font-size="26" font-weight="bold">{title}</text>',
        ]
        x = 28
        for label, color in (reasons if failure else colors).items():
            svg.append(
                f'<rect x="{x}" y="66" width="13" height="13" fill="{color}"/><text x="{x + 20}" y="78" font-size="14">{label.replace("_", " ")}</text>'
            )
            x += len(label) * 8 + 44
        for j, task in enumerate(tasks):
            origin = 235 + j * 330
            svg.append(
                f'<text x="{origin}" y="118" font-size="18" font-weight="bold">{escape(task)}</text>'
            )
            for percent in (0, 25, 50, 75, 100):
                px = origin + 2.9 * percent
                svg.append(
                    f'<path d="M{px} 153v403" stroke="#e0e6ea"/><text x="{px}" y="146" font-size="12" text-anchor="middle">{percent}%</text>'
                )
        for r in summary:
            x = 235 + 330 * tasks.index(r["task"])
            y = 177 + 83 * policies.index(r["policy"]) + 28 * (r["mode"] == "soft")
            if x == 235:
                label = escape(labels.get(r["policy"], r["policy"]))
                svg.append(
                    f'<text x="26" y="{y + 5}" font-size="15">{label}</text><text x="155" y="{y + 5}" font-size="12">{r["mode"]}</text>'
                )
            if failure:
                for reason, color in reasons.items():
                    width = r[reason] * 290
                    svg.append(
                        f'<rect x="{x}" y="{y - 9}" width="{width}" height="18" fill="{color}"/>'
                    )
                    x += width
            else:
                px = x + 290 * r["util"]
                color = colors[r["mode"]]
                svg.append(
                    f'<path d="M{x + 290 * r["lo"]} {y}H{x + 290 * r["hi"]}" stroke="{color}" stroke-width="3"/><circle cx="{px}" cy="{y}" r="5" fill="{color}"/><text x="{px + 16}" y="{y + 5}" font-size="14">{100 * r["util"]:.1f}</text>'
                )
        svg.append(
            f'<text x="26" y="598" font-size="14">Paired seeds per task: {summary[0]["n"]}. Soft uses compliant rigid contacts. Deformable uses elastic solids.</text></g></svg>'
        )
        (folder / ("termination.svg" if failure else "utilization.svg")).write_text("".join(svg))


class EpisodeReplay:
    """Store committed observations and solver output at reset and after every action."""

    def __init__(self, path):
        from pathlib import Path

        self.path = Path(path)
        self.index = []
        self.previous = None

    def start(self, env, obs):
        import numpy as np

        self.path.mkdir(parents=True, exist_ok=True)
        save_record(
            self.path / "materials.json",
            {
                int(k): {
                    key: np.asarray(v[key]).tolist()
                    for key in (
                        "density",
                        "softness",
                        "young",
                        "poisson",
                        "damping",
                        "critical_strain",
                        "size",
                        "friction",
                    )
                }
                for k, v in env.materials.items()
            },
        )
        self.append(env, obs, None, {})

    def append(self, env, obs, action, info):
        import numpy as np

        fields = {k: v for k, v in obs.items() if isinstance(v, np.ndarray)}
        fields.update(env.flex.replay_mesh())
        fields["voxel_owner"] = getattr(
            env, "voxel_owner", np.full_like(obs["pallet_obs_density"], -1, dtype=int)
        )
        step = len(self.index)
        target = self.path / f"{step}.npz"
        with target.with_suffix(".tmp").open("wb") as stream:
            np.savez_compressed(stream, **fields)
        target.with_suffix(".tmp").replace(target)
        record = {
            "step": step,
            "action": list(map(int, action)) if action is not None else None,
            "failure": info.get("termination_reason"),
            "failure_box": info.get("failure_box"),
            "box": None,
            "solver_valid": bool(fields["solver_valid"]),
        }
        if action is not None:
            op, index = map(int, action[:2])
            record["box"] = int(self.previous["pallet_ids" if op else "front_ids"][index])
        self.previous = {k: obs[k].copy() for k in ("front_ids", "pallet_ids")}
        self.index.append(record)

    def finish(self):
        save_record(self.path / "steps.json", self.index)


def query_replay(catalog, request):
    """Read bounded slices from an enumerated parent development episode."""
    from pathlib import Path
    import numpy as np

    import math

    episode = request["episode"]
    if episode not in catalog:
        raise ValueError("Unknown development episode")
    path = Path(catalog[episode])
    steps = json.loads((path / "steps.json").read_text())
    field, step = request["field"], int(request["step"])
    if field == "steps":
        return steps[max(0, step) : max(0, step) + 12]
    if field == "materials":
        return json.loads((path / "materials.json").read_text())
    if not 0 <= step < len(steps):
        raise ValueError("Unknown step")
    with np.load(path / f"{step}.npz", allow_pickle=False) as data:
        if field == "box":
            if len(request["start"]) != 1:
                raise ValueError("Use start=[box_id] for box lookup")
            bid = request["start"][0]
            where = np.argwhere(data["voxel_owner"] == bid)
            solver = np.flatnonzero(data["solver_ids"] == bid)
            return {
                "id": bid,
                "occupied_voxels": len(where),
                "bounds_xyz": [where.min(0).tolist(), where.max(0).tolist()] if len(where) else [],
                "material": json.loads((path / "materials.json").read_text()).get(str(bid)),
                "strain": float(data["strain"][solver[0]])
                if len(solver) and "strain" in data.files
                else None,
            }
        if field == "fields":
            return {k: list(data[k].shape) for k in data.files}
        if field not in data.files:
            raise ValueError("Unknown field")
        arr = data[field]
        start, size = request["start"], request["size"]
        if (
            len(start) != arr.ndim
            or len(size) != arr.ndim
            or any(x < 0 or n < 1 or x + n > dim for x, n, dim in zip(start, size, arr.shape))
            or math.prod(size) > 160
        ):
            raise ValueError("Slice must fit the field and contain at most 160 values")
        return arr[tuple(slice(x, x + n) for x, n in zip(start, size))].tolist()


def residual_feedback(baseline, parent, leaders):
    data = {
        "columns": ["dataset", "seed", "B_util", "B_term"],
        "episodes": baseline,
    }
    if parent:
        data["columns"] += ["parent_minus_B_pp", "removals", "term"]
        if "delta" in parent["residual"]:
            data["columns"] += [
                "first_deviation", "first_place_change", "first_proactive_removal", "proactive_removals"
            ]
        data["episodes"] = parent["paired"]
        data["parent"] = parent["residual"]
        data["other_elites"] = [
            [c["mean_util"], c["residual"]] for c in leaders if c["policy"] != parent["policy"]
        ]
    return json.dumps(data, separators=(",", ":"), sort_keys=True)


def study_candidate(
    folder, cfg, key, generation, index, parent, leaders, removal, full, baseline=None
):
    from pathlib import Path
    from heuristics.llm_based.llm_based_function import residual_prompt, study_prompt
    from heuristics.llm_based.validation import parse_joint, parse_residual, parse_score

    direction = DIRECTIONS[(generation + index) % len(DIRECTIONS)]
    fixed = cfg.get("fixed_placement")
    joint = cfg.get("study") == "joint_adaptation"
    if joint:
        from heuristics.llm_based.llm_based_function import JOINT_DIRECTIONS, joint_prompt

        direction = JOINT_DIRECTIONS[(generation + index) % len(JOINT_DIRECTIONS)]
        feedback = residual_feedback(baseline, parent, leaders)
        prompt = joint_prompt(direction, feedback, fixed["expression"], cfg["max_steps"])
    elif baseline is not None:
        feedback = residual_feedback(baseline, parent, leaders)
        prompt = residual_prompt(direction, feedback, fixed["expression"], cfg["max_steps"])
    else:
        feedback = feedback_for(parent, leaders) if parent else ""
        prompt = study_prompt(direction, feedback, removal)
        if fixed:
            from heuristics.llm_based.llm_based_function import fixed_removal_prompt

            prompt += fixed_removal_prompt(fixed["expression"])
    slot = folder / "requests" / f"g{generation}-p{index}"

    def request(label, brief, schema=None, limit=3500):
        path = slot / f"{label}.json"
        if path.exists():
            record = json.loads(path.read_text())
            if record["prompt"] != brief:
                raise ValueError("Request checkpoint mismatch")
            return record["candidate"]
        used = sum(
            json.loads(f.read_text())["usage"]["total_tokens"]
            for f in (folder / "requests").glob("*/*.json")
        )
        if used + len(brief.encode()) + limit + 1000 > cfg["max_tokens_per_arm"]:
            raise ValueError("Arm token budget reached")
        for attempt in range(3):
            try:
                answer = official_response(key, cfg["model"], brief, schema=schema, max_output=limit)
                break
            except (URLError, TimeoutError, ConnectionError) as exc:
                if not joint or attempt == 2:
                    raise
                if isinstance(exc, HTTPError) and exc.code not in {429, 500, 502, 503, 504}:
                    raise
                time.sleep(5 * (attempt + 1))
        save_record(path, {**answer, "prompt": brief})
        return answer["candidate"]

    if full and parent:
        catalog = {}
        for task in cfg["tasks"]:
            for seed in cfg["development"]:
                episode = f"{Path(task).stem}/{seed}"
                catalog[episode] = folder / "replay" / parent["policy"] / episode
                if baseline is not None:
                    catalog["B/" + episode] = folder.parent / "B" / "replay" / fixed["policy"] / episode
        prompt += "\nAvailable parent development episodes (step 0 is reset): " + json.dumps(
            {k: len(json.loads((p / "steps.json").read_text())) - 1 for k, p in catalog.items()}
        )
        integer_list = {"type": "array", "items": {"type": "integer"}}
        props = {
            "episode": {"type": "string"},
            "step": {"type": "integer"},
            "field": {"type": "string"},
            "start": integer_list,
            "size": integer_list,
        }
        schema = {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "maxItems": 4,
                    "items": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                        "additionalProperties": False,
                    },
                }
            },
            "additionalProperties": False,
            "required": ["queries"],
        }
        for turn in range(cfg["query_rounds"]):
            brief = (
                prompt
                + """
Inspect parent episodes before writing a formula. Request up to four slices, or zero to finish.
For a box lookup request field box with start=[box_id] and size=[].
Fields: steps (step starts a 12-action window), materials, fields, voxel_owner,
pallet_obs_density, pallet_obs_softness (XYZ), surface_height_m (XY), strain and solver_ids
(aligned vectors), vertices (box,node,xyz), rest, elements, solver_valid. For indexed
arrays use matching start and size vectors; at most 160 elements. Other fields take [].
Step k shows committed state after action k and separate solver response, even on failure."""
            )
            if joint:
                brief += "\nFor material details use box lookups. Keep requests focused."
            queries = request(f"query-{turn}", brief, schema, 2000)["queries"]
            if not queries:
                break
            results = []
            for q in queries:
                try:
                    value = query_replay(catalog, q)
                    if joint and q["field"] == "materials":
                        # Repeated material records can consume the entire feedback budget.
                        groups = {}
                        for bid, material in value.items():
                            signature = json.dumps(material, sort_keys=True)
                            groups.setdefault(signature, []).append(bid)
                        value = [
                            {"box_ids": ids, "material": json.loads(signature)}
                            for signature, ids in groups.items()
                        ]
                except (ValueError, KeyError, TypeError) as exc:
                    value = {"error": str(exc)}
                results.append({"query": q, "result": value})
            prompt += "\nDevelopment snapshot responses: " + json.dumps(
                results, sort_keys=True, separators=(",", ":")
            )
    if baseline is not None:
        names = ("delta", "gate", "rank") if joint else ("gate", "rank")
        fields = {name: {"type": "string"} for name in ("hypothesis", *names)}
        schema = {
            "type": "object",
            "properties": fields,
            "required": list(fields),
            "additionalProperties": False,
        }
        parser = parse_joint if joint else parse_residual
        for attempt in range(3):
            label = "formula" if attempt == 0 else f"formula-retry-{attempt}"
            reply = request(label, prompt, schema)
            rules = {name: reply[name] for name in names}
            try:
                digest = parser(fixed["sha256"], rules)[-1]
                break
            except (SyntaxError, ValueError, ArithmeticError, TypeError) as exc:
                if not joint or attempt == 2:
                    raise
                # Preserve rejected replies and charge them against the same budget on resume.
                prompt += (
                    f"\nPrevious rules failed validation ({exc}). Correct all three expressions. "
                    + json.dumps(rules, sort_keys=True)
                )
        return {
            "policy": "astra_" + digest[:12],
            "sha256": digest,
            "expression": fixed["expression"],
            "placement_sha256": fixed["sha256"],
            "residual": rules,
            "hypothesis": reply["hypothesis"],
            "generation": generation,
            "parent": parent["policy"] if parent else fixed["policy"],
        }
    reply = request("formula", prompt)
    expression = reply["score"]
    if fixed:
        parse_score(expression, study=True)
        expression = f"(1-remove)*({fixed['expression']})+remove*({expression})"
    _, digest = parse_score(expression, study=True)
    return {
        "policy": "astra_" + digest[:12],
        "sha256": digest,
        "expression": expression,
        **(
            {"removal_expression": reply["score"], "placement_sha256": fixed["sha256"]}
            if fixed
            else {}
        ),
        "hypothesis": reply["hypothesis"],
        "generation": generation,
        "parent": parent["policy"] if parent else None,
    }
