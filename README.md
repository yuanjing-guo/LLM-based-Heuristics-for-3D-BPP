# Human-in-the-loop heuristics for robotic palletization

[![Evaluation tests](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/tests.yml/badge.svg)](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/tests.yml)
[![Docker simulation](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/docker.yml/badge.svg)](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/docker.yml)

Evaluate human-guided packing heuristics on a fixed pallet in MuJoCo and robosuite. The simulator places rigid or deformable boxes at grid targets, steps the dynamics and scores retained voxel occupancy. Online policies can remove exposed boxes and return them to the queue.

[Presentation](slides/LLM-based-Heuristics-for-3D-BPP.pptx) · [Simulation](env.py) · [Policy API](heuristics/base.py) · [Experiment records](report/README.md)

**Protocol `pallet-v2`** separates corrected [soft](heuristics/soft_policies.py) and [rigid](heuristics/rigid_policies.py) policies from [original generations](heuristics/llm_archives/). The [4,200 historical episodes](report/benchmark.md) and [replay](assets/comparison.gif) belong to [880f827](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/tree/880f827). Use that revision for historical reproduction.

## Run offline

From the repository root, build the shared CPU image with Docker Compose v2 or newer. Archived policies need no model weights or API key. Mesa and Xvfb render video without a GPU.

```bash
docker compose build
docker compose up -d --wait web
docker compose run --rm simulation
docker compose run --rm benchmark
```

- Open [the local demo](http://127.0.0.1:8000) to switch contact models, change the visible buffer and replay episodes. Stop it with `docker compose down`.
- `simulation` records one episode under `video/`. The demo writes to `video_demo/`. `benchmark` compares removal off/on for seven paired seeds on D1 with one visible box. The CLI accepts all three presentation tasks.
- For native Python 3.10, install `requirements.txt` or `requirements-demo.txt` in a fresh environment. On headless Linux use `PYNPUT_BACKEND=dummy MUJOCO_GL=glx xvfb-run -a python run.py --list`. See [CI](.github/workflows/tests.yml) for system packages.

## Deformable solids · `pallet-flex-v1`

```bash
docker compose run --rm simulation python run.py --deformable --task configs/dataset1.json --heuristic worker_guidance_specific_soft_v2 --seed 17
docker compose run --rm benchmark python evaluate.py --deformable --task configs/dataset1.json --heuristics before_training_soft_v2,expert_guidance_soft_v2 --seeds 17 23 --workers 2 --report_dir results/flex
```

- The [FEM backend](envs/deformable.py) uses MuJoCo 3.1.4 `mujoco.elasticity.solid` with 27 nodes and 48 tetrahedra per box. It restores retained displacements and velocities after each placement or removal. Each action integrates up to 160 ms at 0.25 ms per step, checking every 1 ms.
- The task specifies `young` (60,000 or 180,000 Pa), `poisson` (0.2), `damping` (0.0004) and `critical_strain` (0.12). These are synthetic elastic solids. The softness label is policy metadata. No cardboard calibration, plastic damage, buckling or fracture is implied.
- `surface_height_m` samples the deformed boundary at 1 cm cell centres. Its maximum under the footprint sets release height. The 80% support rule and score use reprojected voxels. `pallet_footprints` keeps the placement history. Vertical removal uses mesh clearance.
- `peak_strain` measures the largest fractional shortening between opposite ends of an initially vertical node column. Crossing the per-box limit gives `compression_failure` and `failure_box`. Lateral drift over 1 cm or fitted rotation over 10° gives `unstable`. Failed placements retain the previous score. Inverted elements and numerical warnings give an unscored `simulation_error`.
- [Controlled tests](tests/test_deformable.py) compare loads, offsets, stiffness, mesh and time step. Run `python -m pytest -q tests/test_deformable.py tests/test_destacking.py`. Use the CLI for FEM. The web demo retains the two presentation modes.

## Presentation protocol

| Experiment | Visible | Seeds per task | Policies |
|---|---:|---:|---|
| Rigid | 5 | 5 | Best Fit, initial, worker, three expert revisions |
| Soft | 5 | 5 | Initial, simple worker, specific worker, strict expert |
| Online soft | 1 | 7 | Matched placement ranking with removal off/on |

- [D1](configs/dataset1.json), [D2](configs/dataset2.json) and [D3](configs/dataset3.json) contain 40, 40 and 60 boxes. The 25 × 25 × 20 grid uses 1 cm cells. D1 requests 112% of capacity.
- A placement needs at least 80% support at the highest footprint layer. The expert requires a horizontal orientation, hard floor boxes, complete hard support above the floor and no repeated footprint. Dark boxes have softness ≤ 0.5.
- [Contact model](envs/contact.py) uses a 10 ms rigid time constant. Soft mode uses (10 + 25 × softness) ms, with damping ratio 1. This models contact compliance in rigid bodies. The task labels have no measured material calibration.
- After each action, every retained pose must stay within 1 cm and 10° of its target for 80 steps of 2 ms. Occupancy counts committed grid cells. A failed placement adds no volume.
- `no_placement` means no geometric placement or permitted removal remains. `policy_exhausted` means a policy stopped despite available actions. Both score retained volume. Invalid actions, execution errors and model fallbacks are excluded and fail the batch.
- Removal requires vertical clearance. The same ID returns after five ticks when a slot opens. The scheduler skips idle ticks at the end of the stream. Robot trajectories and handling time are outside this model.

## Run a paired experiment

```bash
docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset3.json --soft \
  --heuristics before_training_soft_v2,worker_guidance_simple_soft_v2,worker_guidance_specific_soft_v2,expert_guidance_soft_v2 \
  --rounds 5 --seed 42 --workers 2 --max_steps 200 --report_dir results/soft
```

- For a larger run, change to `--rounds 1000 --workers 8`. Four policies give 4,000 episodes. For exact replay, replace `--rounds 5 --seed 42` with `--seeds 478163327 107420369`.
- Each batch writes one JSONL checkpoint and a text summary. To resume, repeat the command with `--resume results/soft/<actual-file>.jsonl`. Keep the code, task, policies, seeds and physics settings fixed.
- [Evaluation tests](.github/workflows/tests.yml) includes the presentation matrix and sensitivity check on manual dispatch. The separate [100-seed workflow](.github/workflows/benchmark.yml) validates paired records and writes current figures and CSV under `results/pallet-v2/`.
- Run `python -m pytest -q tests` with pytest installed. The [CI setup](.github/workflows/tests.yml) covers optional browser playback.

## Bring a task or policy

1. Copy a [task](configs/dataset1.json) and change counts or physical properties. Sizes are **half-extents in metres**. Full dimensions must align with the 1 cm grid. The CLI overrides the JSON buffer size.
2. Implement [BaseHeuristic](heuristics/base.py) in a trusted, importable module with a unique `name`. Start from [First Fit](heuristics/first_fit.py). Use int32 `[0, slot, rotation, x, y]` for PLACE and `[1, pallet_index, 0, 0, 0]` for [REMOVE](envs/mixed_env.py) with `mixed = True`. Four placement indices and archived logits remain supported. Raise `NoFeasiblePlacement` on exhaustion. Generated functions return `None` instead.
3. Pass the class directly. Compose mounts the checkout, so edits to Python and JSON need no image rebuild.

```bash
docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset2.json --heuristics heuristics.first_fit:FirstFit,expert_guidance_v2 \
  --seeds 11 19 --workers 2
```

## Astra refinement

```bash
python optimize.py --workers 8 --output results/astra --final
```

- Supply `OPENAI_API_KEY` to the parent process or enter it at the hidden prompt. The optimizer calls the official Responses endpoint with `gpt-6-astra` and `store=false`. A fresh run makes paid requests. The [configuration](configs/refinement.json) caps attempts at 30.
- Astra designs arithmetic ranking expressions over legal placements. The [interpreter](heuristics/llm_based/validation.py) accepts bounded arithmetic, min, max and abs. It cannot execute generated Python. The optimizer never substitutes a fallback policy.
- Five initial scores compete on 15 paired FEM episodes each. Each of five rounds revises the top three using per-task failures and the last three placements of the worst trial. Select by mean retained utilization over 300 development episodes, resolving ties by expression digest.
- `--final` freezes the winner before comparing it with four baselines across 100 disjoint seeds, three tasks and two physics modes (3,000 trials). Omit the flag for development only. Repeat the command with the same output directory to resume.
- The output includes request usage, hypotheses, expressions, lineage, per-trial checkpoints, CSV summaries, paired sign-flip tests with Holm correction and SVG plots. Paired contrasts average tasks within seed. Never select algorithms using held-out results.

## Live generation and training

- Set `LLM_API_URL`, `LLM_MODEL` and, when needed, `LLM_API_KEY` in the host environment. Use a container-reachable chat completion endpoint or Ollama's `/api/generate`. Recreate the web service to load changed variables.
- Run `docker compose run --rm simulation python run.py --debug --debug_start 0 --soft` for interactive feedback. Generated Python executes in the process. Use trusted providers and isolate sensitive files. Archive the policy before parallel evaluation or resume.
- [LoRA training](train_lora.py) and [adapter merging](merge_lora.py) use a separate CUDA environment with [optional dependencies](requirements-lora.txt). They are outside the CPU benchmark.

## Contributions

**Yuanjing Guo** adapted the simulation platform and built the interface between packing heuristics and the environment. The [simulator](env.py) and [policy interface](heuristics/base.py) show how candidate placements become physics-tested actions.

Haoyu and Qiaomu developed the handcrafted policy collection and LLM generation platform. Rokaia conducted comparative evaluation. The team integrated the framework and iteratively refined policies together. See slide 42 of the [team presentation](slides/LLM-based-Heuristics-for-3D-BPP.pptx).

### Removal and physics feedback experiment

Run the four FEM arms with the same development queues and held-out seeds:

```bash
python optimize.py --config configs/refinement_2x2.json --output results/factorial --workers 16 --final
```

A/B place boxes. C/D can also remove top-accessible boxes. B/D can inspect parent
development episodes by step, box or voxel region during formula generation.
All arms share live strain features and a 200-action limit. Each arm evaluates
20 candidates on 15 queues and freezes its winner before testing on 300 queues.
Unscored development episodes contribute zero to selection and retain their raw
error status on disk. Held-out contrasts use complete paired seeds. Report
retained volume, terminations, removals and actions alongside each contrast.
An interrupted run resumes using the same output directory and source version.
