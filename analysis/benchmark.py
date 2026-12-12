"""Audit the held-out rollout grid and reproduce its paired statistical summaries."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = json.loads((ROOT / "configs/benchmark_seeds.json").read_text())
CSV = ROOT / "report/benchmark.csv"
POLICIES = {
    "rigid": (
        "best_fit",
        "before_training",
        "worker_guidance",
        "expert_guidance",
        "expert_guidance_2",
        "expert_guidance_3",
    ),
    "soft": (
        "before_training_soft",
        "worker_guidance_simple_soft",
        "worker_guidance_specific_soft",
        "expert_guidance_soft",
    ),
    "online": ("destacking_off", "destacking_on"),
    "sensitivity": ("destacking_off", "destacking_on"),
}
CURRENT = {
    suite: tuple(p + "_v2" if suite in ("rigid", "soft") and p != "best_fit" else p for p in names)
    for suite, names in POLICIES.items()
}
OUTPUT = ROOT / "results" / "pallet-v2"
CONTRASTS = [
    ("rigid", "expert_guidance_2", "best_fit"),
    ("rigid", "expert_guidance_2", "before_training"),
    ("soft", "worker_guidance_simple_soft", "before_training_soft"),
    ("online", "destacking_on", "destacking_off"),
    ("sensitivity", "destacking_on", "destacking_off"),
]
FIELDS = (
    "suite",
    "dataset",
    "policy",
    "seed",
    "util",
    "n_boxes",
    "steps",
    "removals",
    "term",
    "episode_seconds",
)
TERMS = {
    "unstable",
    "success",
    "height_oob",
    "no_placement",
    "policy_exhausted",
    "policy_stop",
    "cutoff",
    "truncated",
}


def expected_task(suite, dataset):
    task = json.loads((ROOT / f"configs/dataset{dataset}.json").read_text())
    if suite in ("online", "sensitivity"):
        task["buffer_size"] = 1
    if suite == "sensitivity":
        for box in task["boxes"]:
            if box["softness"] == 0.9:
                box["softness"] = 1.8
    return task


def from_artifacts(folder):
    """Read extracted Actions artifacts, one named directory per seed batch."""
    for path in sorted(folder.glob("*-d?-p*/*.jsonl")):
        suite, dataset, _ = path.parent.name.split("-")
        dataset = int(dataset[1:])
        task = expected_task(suite, dataset)
        for line in path.read_text().splitlines():
            raw = json.loads(line)
            if (
                raw["task"] != task
                or raw["physics_mode"] != ("rigid" if suite == "rigid" else "soft")
                or not raw["expose_physics_obs"]
                or raw["max_steps"] != 200
                or raw["save_video"]
            ):
                raise ValueError(f"Unexpected protocol in {path}")
            if (
                not raw["scored"]
                or raw["requested_policy"] != raw["actual_policy"]
                or raw["error"] is not None
                or raw["fallback_reason"] is not None
            ):
                raise ValueError(f"Unscored episode in {path} at seed {raw['seed']}")
            if raw.get("protocol") != "pallet-v2" or raw["requested_policy"] not in CURRENT[suite]:
                raise ValueError(f"Unexpected experiment version in {path}")
            yield {
                "suite": suite,
                "dataset": dataset,
                "policy": raw["requested_policy"],
                **{key: raw[key] for key in FIELDS[3:]},
            }


def checked_rows(rows, seeds=SEEDS, policies=POLICIES, datasets=(1, 2, 3)):
    """Validate first, then order by the seed manifest, independent of job completion."""
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Expected distinct seeds")
    expected = [
        (s, d, p, k)
        for s, names in policies.items()
        for d in datasets
        for p in names
        for k in seeds
    ]
    valid = set(expected)
    index = {}
    for raw in rows:
        row = dict(raw)
        for key in ("dataset", "seed", "n_boxes", "steps", "removals"):
            row[key] = int(row[key])
        row["util"] = float(row["util"])
        row["episode_seconds"] = float(row["episode_seconds"])
        key = tuple(row[k] for k in FIELDS[:4])
        if key not in valid:
            raise ValueError(f"Unexpected trial {key}")
        if key in index:
            raise ValueError(f"Duplicate trial {key}")
        if not (
            0 <= row["util"] <= 1
            and 0 <= row["removals"] <= row["steps"] <= 200
            and 0 <= row["n_boxes"] <= row["steps"]
            and row["term"] in TERMS
            and math.isfinite(row["episode_seconds"])
            and row["episode_seconds"] > 0
        ):
            raise ValueError(f"Invalid record {key}")
        if row["removals"] and row["policy"] != "destacking_on":
            raise ValueError(f"Unexpected removal {key}")
        index[key] = row
    if len(index) != len(expected):
        raise ValueError(f"Missing {len(expected) - len(index)} trials")
    return [index[key] for key in expected]


def group(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["suite"], row["policy"], row["dataset"]].append(row)
    return groups


def values(rows, field="util"):
    return np.array([r[field] for r in rows], dtype=float)


def paired(groups, suite, left, right, datasets=(1, 2, 3)):
    """Keep the repeated uses of one seed together across the three fixed tasks."""
    deltas = []
    order = None
    for dataset in datasets:
        a, b = groups[suite, left, dataset], groups[suite, right, dataset]
        seeds = [r["seed"] for r in a]
        if not seeds or seeds != [r["seed"] for r in b] or (order is not None and seeds != order):
            raise ValueError("Inconsistent seed order")
        order = seeds
        deltas.append(100 * (values(a) - values(b)))
    return np.mean(deltas, axis=0)


def interval(x):
    """Percentile interval from 20,000 seed-level bootstrap resamples."""
    rng = np.random.default_rng(20261208)
    means = [rng.choice(x, size=(1000, len(x))).mean(axis=1) for _ in range(20)]
    return np.quantile(np.concatenate(means), [0.025, 0.975])


def sign_flip_p(x):
    """Two-sided Monte Carlo test under exchangeability of paired signs."""
    rng = np.random.default_rng(20261209)
    observed = abs(x.mean())
    count = 0
    for _ in range(50):
        signs = 2 * rng.integers(0, 2, size=(1000, len(x)), dtype=np.int8) - 1
        count += np.count_nonzero(abs((x * signs).mean(axis=1)) >= observed - 1e-12)
    return (count + 1) / 50001


def holm(p):
    order = np.argsort(p)
    result = np.empty(len(p))
    adjusted = np.asarray(p)[order] * np.arange(len(p), 0, -1)
    result[order] = np.minimum(1, np.maximum.accumulate(adjusted))
    return result


def tables(groups, policies=POLICIES):
    keys = {k: dict(zip(POLICIES[k], names)) for k, names in policies.items()}
    contrasts = [(s, keys[s][a], keys[s][b]) for s, a, b in CONTRASTS]
    deltas = [paired(groups, *c) for c in contrasts]
    tests = [sign_flip_p(d) for d in deltas]
    lines = [
        "| Suite | Candidate − reference | Mean Δ (pp) | 95% CI | Raw p | Holm p |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for (suite, a, b), d, p, corrected in zip(contrasts, deltas, tests, holm(tests)):
        lo, hi = interval(d)
        lines.append(
            f"| {suite} | `{a}` − `{b}` | {d.mean():+.2f} | "
            f"[{lo:+.2f}, {hi:+.2f}] | {p:.5f} | {corrected:.5f} |"
        )
    lines += [
        "",
        "### Results by task",
        "",
        "| Suite | Task | Policy | Util. mean ± SD (%) | Boxes | Unstable (%) | Removals | Median s |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (suite, policy, dataset), rows in groups.items():
        x = 100 * values(rows)
        unstable = 100 * np.mean([r["term"] == "unstable" for r in rows])
        lines.append(
            f"| {suite} | D{dataset} | `{policy}` | {x.mean():.2f} ± {x.std(ddof=1):.2f} | "
            f"{values(rows, 'n_boxes').mean():.2f} | {unstable:.0f} | "
            f"{values(rows, 'removals').mean():.2f} | {np.median(values(rows, 'episode_seconds')):.3f} |"
        )
    lines += [
        "",
        "### Online comparisons by task",
        "",
        "| Suite | Task | Δ (pp) | 95% CI | Median Δ | Wins / ties / losses | Mean steps off → on |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for suite, left, right in contrasts[-2:]:
        for d in (1, 2, 3):
            x = paired(groups, suite, left, right, (d,))
            lo, hi = interval(x)
            steps = [values(groups[suite, p, d], "steps").mean() for p in (right, left)]
            lines.append(
                f"| {suite} | D{d} | {x.mean():+.2f} | [{lo:+.2f}, {hi:+.2f}] | "
                f"{np.median(x):+.2f} | {(x > 0).sum()} / {(x == 0).sum()} / {(x < 0).sum()} | "
                f"{steps[0]:.1f} → {steps[1]:.1f} |"
            )
    return "\n".join(lines)


def figures(groups, policies=POLICIES, output=ROOT / "assets"):
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "svg.fonttype": "none",
            "svg.hashsalt": "palletization",
            "text.color": "#162D42",
            "xtick.color": "#46596C",
            "ytick.color": "#162D42",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    navy, blue, teal, amber = "#162D42", "#2763AE", "#02776D", "#B65224"

    def finish(fig, filename):
        path = output / filename
        fig.savefig(path, metadata={"Date": None}, facecolor="white")
        path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))
        plt.close(fig)

    names = {
        "rigid": ["Best Fit", "Initial LLM", "Worker", "Expert 1", "Expert 2", "Expert 3"],
        "soft": ["Initial LLM", "Worker · simple", "Worker · specific", "Expert"],
    }
    fig = plt.figure(figsize=(12, 7.4))
    fig.text(0.035, 0.936, "Pallet utilization by policy", size=22, weight="bold")
    fig.text(
        0.035,
        0.886,
        "Mean occupied volume (%)   /   100 arrival sequences per task   /   95% bootstrap intervals",
        size=12,
        color="#46596C",
    )
    for title, suite, bottom, height, color in (
        ("Rigid contact", "rigid", 0.493, 0.305, blue),
        ("Soft contact", "soft", 0.135, 0.215, teal),
    ):
        fig.text(0.035, bottom + height + 0.02, title, size=13, weight="bold", color=color)
        for d in (1, 2, 3):
            ax = fig.add_axes([0.198 + (d - 1) * 0.265, bottom, 0.241, height])
            if suite == "rigid":
                ax.set_title(
                    f"D{d}  ·  {40 if d < 3 else 60} boxes", fontsize=12, weight="bold", pad=10
                )
            if policies == CURRENT:
                ax.set_xlim(0, 110)
                ax.set_xticks([0, 25, 50, 75, 100])
            elif suite == "rigid":
                ax.set_xlim(54, 84)
                ax.set_xticks([55, 60, 65, 70, 75, 80])
            else:
                ax.set_xlim(10, 87)
                ax.set_xticks([15, 30, 45, 60, 75])
            ax.set_yticks(range(len(names[suite])), names[suite] if d == 1 else [])
            ax.set_ylim(len(names[suite]) - 0.5, -0.5)
            ax.tick_params(labelsize=10, pad=5)
            ax.grid(axis="x", color="#E1E9F0", lw=0.9)
            for i, policy in enumerate(policies[suite]):
                x = 100 * values(groups[suite, policy, d])
                lo, hi = interval(x)
                ax.plot([lo, hi], [i, i], lw=1.6, marker="|", ms=7, color=color)
                ax.plot(x.mean(), i, "o", ms=5, color=color)
                ax.text(
                    hi + (1 if suite == "rigid" else 2.5),
                    i,
                    f"{x.mean():.1f}",
                    va="center",
                    color=navy,
                    fontsize=10,
                )
    fig.text(
        0.035,
        0.037,
        "Five visible candidates. Each policy sees the same initial queue per task and seed.",
        fontsize=10,
        color="#46596C",
    )
    finish(fig, "benchmark.svg")

    fig = plt.figure(figsize=(12, 5.65))
    fig.text(0.035, 0.916, "What changes when removal is allowed?", fontsize=21, weight="bold")
    fig.text(
        0.035,
        0.849,
        "Online soft contact   /   100 paired seeds per row   /   95% bootstrap intervals",
        size=12,
        color="#46596C",
    )
    left = fig.add_axes([0.19, 0.192, 0.425, 0.55])
    right = fig.add_axes([0.704, 0.192, 0.247, 0.55])
    labels, effects, costs = [], [], []
    for suite, x, y in CONTRASTS[-2:]:
        for d in (1, 2, 3):
            labels.append(f"D{d}   ·   {0.9 if suite == 'online' else 1.8} / 0.2")
            delta = paired(groups, suite, x, y, (d,))
            effects.append((delta.mean(), *interval(delta)))
            costs.append(values(groups[suite, x, d], "removals").mean())
    bound = max(1, math.ceil(np.abs(effects).max() * 1.55))
    left.set_xlim(-bound, bound)
    right.set_xlim(0, max(1, max(costs) * 1.25))
    for ax, title in (
        (left, "Utilization change (percentage points)"),
        (right, "Mean removals per episode"),
    ):
        ax.set_title(title, fontsize=12, loc="left", weight="bold", pad=12)
        ax.set_ylim(5.5, -0.5)
        ax.set_yticks(range(6), labels if ax is left else [])
        ax.tick_params(labelsize=10, pad=8)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="x", color="#E1E9F0")
        ax.set_axisbelow(True)
        ax.axhline(2.5, color="#BAC9D5", lw=1.1)
    left.axvline(0, color=navy, lw=1.1)
    for i, ((m, lo, hi), cost) in enumerate(zip(effects, costs)):
        color = teal if i < 3 else amber
        left.plot([lo, hi], [i, i], lw=3, color=color, solid_capstyle="round")
        left.plot(m, i, "o", color=color, ms=9, mec="white", mew=1)
        left.text(hi + 0.04 * bound, i, f"{m:+.2f}", va="center", fontsize=10, weight="bold")
        right.barh(i, cost, height=0.42, color=color)
        right.text(cost + 0.03 * max(costs), i, f"{cost:.1f}", va="center", size=10)
    fig.text(
        0.035,
        0.058,
        "Rows show task and softness pair. Positive change favors removal. Rehandling time is excluded from utilization.",
        size=10,
        color="#46596C",
    )
    finish(fig, "destacking.svg")


def replay(folder):
    """Combine the three recorded MuJoCo streams at one frame per action."""
    import subprocess

    (path,) = folder.rglob("*.jsonl")
    records = [json.loads(line) for line in path.read_text().splitlines()]
    names = ["best_fit", "destacking_off", "destacking_on"]
    if [r["requested_policy"] for r in records] != names or any(
        r.get("protocol") != "pallet-v2"
        or r["seed"] != SEEDS[0]
        or not r["scored"]
        or r["physics_mode"] != "soft"
        or r["task"] != expected_task("online", 2)
        for r in records
    ):
        raise ValueError("Expected the first online D2 replay with all three policies")
    titles = ["Best Fit", "Placement only", "Placement + removal"]
    colors = ["3164A3", "6150A3", "008375"]
    fonts = "/usr/share/fonts/truetype/dejavu/DejaVuSans"
    inputs, filters = [], []
    last = max(r["steps"] for r in records)
    for i, row in enumerate(records):
        (clip,) = folder.rglob(Path(row["video"]).name)
        inputs += ["-i", str(clip)]
        count = row["steps"]
        frames = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=nb_frames",
                "-of",
                "csv=p=0",
                str(clip),
            ]
        )
        if int(frames) != count:
            raise ValueError("Each recorded action must correspond to one frame")
        status = "unstable" if row["term"] == "unstable" else f"{row['removals']} removals"
        detail = f"{row['n_boxes']} boxes   /   {row['util']:.2%}   /   {status}"
        filters.append(
            f"[{i}:v]crop=288:224:712:296,scale=360:280:flags=lanczos,setsar=1,"
            "pad=368:390:4:56:color=0xF5F7FA,"
            f"drawbox=x=4:y=0:w=360:h=5:c=0x{colors[i]}:t=fill,"
            f"drawtext=fontfile={fonts}-Bold.ttf:text='{titles[i]}':fontcolor=0x152D44:"
            "x=(w-text_w)/2:y=18:fontsize=23,"
            f"drawtext=fontfile={fonts}.ttf:text='Action %{{n}} / {count}':start_number=1:"
            f"x=(w-text_w)/2:y=354:fontsize=18:fontcolor=0x41586B:enable='lt(n,{count - 1})',"
            f"drawtext=fontfile={fonts}-Bold.ttf:text='{detail}':expansion=none:"
            f"x=(w-text_w)/2:y=355:fontsize=16:fontcolor=0x{colors[i]}:enable='gte(n,{count - 1})',"
            f"tpad=stop_mode=clone:stop={last - count + 12},setpts=N/(6*TB)[p{i}]"
        )
    filters += [
        "[p0][p1][p2]hstack=inputs=3,fps=6,split[frames][colors]",
        "[colors]palettegen=stats_mode=full[palette]",
        "[frames][palette]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle",
    ]
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            *inputs,
            "-filter_complex",
            ";".join(filters),
            "-loop",
            "0",
            str(OUTPUT / "comparison.gif"),
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts", type=Path, help="Rebuild the CSV from extracted seed batches."
    )
    parser.add_argument(
        "--figures", action="store_true", help="Regenerate the two SVG figures with Matplotlib."
    )
    parser.add_argument(
        "--replay", type=Path, help="Build the GIF from the replay-d2 artifact using FFmpeg."
    )
    args = parser.parse_args()
    if args.artifacts or args.replay:
        OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.replay:
        replay(args.replay)
        if not args.artifacts and not args.figures:
            return
    if args.artifacts:
        rows = checked_rows(from_artifacts(args.artifacts), policies=CURRENT)
        with (OUTPUT / "benchmark.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    else:
        with CSV.open(newline="") as stream:
            rows = checked_rows(csv.DictReader(stream))
    groups = group(rows)
    policies = CURRENT if args.artifacts else POLICIES
    print(tables(groups, policies))
    if args.figures:
        figures(groups, policies, OUTPUT if args.artifacts else ROOT / "assets")


if __name__ == "__main__":
    main()
