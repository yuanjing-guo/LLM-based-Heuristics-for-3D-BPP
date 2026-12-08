# Human-in-the-loop heuristics for robotic palletization

[![Evaluation tests](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/tests.yml/badge.svg)](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/tests.yml)
[![Docker simulation](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/docker.yml/badge.svg)](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/docker.yml)

**Can a packing policy recover from a poor early placement when it sees only the next box?** This project tests that question in MuJoCo. A second experiment compares Best Fit with archived LLM policies revised through human feedback.

[Benchmark report](report/benchmark.md) · [4,200 episodes](report/benchmark.csv) · [Team presentation](slides/LLM-based-Heuristics-for-3D-BPP.pptx) · [Pilot and logs](report/README.md)

![Synchronized MuJoCo replay of Best Fit, placement only and placement with removal](assets/comparison.gif)

*D2, soft contact, one visible box, seed 717940639. Each frame represents one decision. Both archived policies retained 30 boxes. Allowing removal took 64 actions instead of 30. Best Fit stopped after an unstable placement. This replay is separate from the benchmark.*

## Run offline

From the repository root, build the shared CPU image with Docker Compose v2 or newer. Archived policies need no model weights or API key. Mesa and Xvfb render video without a GPU.

```bash
docker compose build
docker compose up -d --wait web
docker compose run --rm simulation
docker compose run --rm benchmark
```

- Open [the local demo](http://127.0.0.1:8000) to switch contact models, change the visible buffer and replay episodes. Stop it with `docker compose down`.
- `simulation` records one episode under `video/`. The demo writes to `video_demo/`. `benchmark` compares removal off/on for seven paired seeds on the simulator defaults. Use an explicit task below for the presentation datasets.
- For native Python 3.10, install `requirements.txt` or `requirements-demo.txt` in a fresh environment. On headless Linux use `PYNPUT_BACKEND=dummy MUJOCO_GL=glx xvfb-run -a python run.py --list`. See [CI](.github/workflows/tests.yml) for system packages.

## What changes between policies?

| Experiment | Visible boxes | Comparison |
| --- | ---: | --- |
| Rigid contact | 5 | Best Fit, initial generated policy, worker guidance and three expert revisions |
| Soft contact | 5 | Initial policy, two worker prompts and expert guidance |
| Online soft contact | 1 | Identical candidate ranking with removal disabled or enabled |

A human reviews simulated failures and revises the generation prompt. The [archived policies](heuristics/llm_archives/) run locally on each observation. The [online policy](heuristics/llm_archives/worked1.py) can remove an exposed box to free a supporting position. Removed boxes return to the queue after a cooldown.

## Results on 100 held-out seeds

- **Rigid contact.** The second expert revision averaged **69.70%** utilization versus **66.12%** for Best Fit. The paired difference was **+3.58 percentage points** (95% CI +2.88 to +4.31).
- **Soft contact.** Simple worker guidance improved mean utilization from **59.11% to 64.16%** and reduced unstable endings from 80 to 46 in 300 episodes per policy.
- **Online removal.** Mean utilization rose by **1.65 percentage points** (95% CI +0.45 to +2.88). Mean action count rose from 29.42 to 69.59. The experiment measures occupancy and rehandling, with no physical robot timing.

![Mean utilization by dataset and policy with 95% bootstrap intervals](assets/benchmark.svg)

[Paired comparisons, removal costs and statistical tests](report/benchmark.md) · [Rerun all 34 batches](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/benchmark.yml)

## Run a paired experiment

```bash
docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset1.json --buffer_size 1 --soft \
  --heuristics destacking_off,destacking_on \
  --rounds 7 --seed 42 --workers 2 --max_steps 200 --report_dir results/online
```

- For a larger run, change to `--rounds 1000 --workers 8`. Two policies give 2,000 episodes. For exact replay, replace `--rounds 7 --seed 42` with `--seeds 478163327 107420369`.
- Each batch writes one JSONL checkpoint and a text summary. To resume, repeat the command with `--resume results/online/<actual-file>.jsonl`. Keep the code, task, policies, seeds and physics settings fixed.
- The [analysis guide](report/benchmark.md#reproduce) covers CSV validation, plotting and replay. The [pilot archive](report/README.md) preserves the original 234 exploratory outcomes.

## Bring a task or policy

1. Copy a [task](configs/dataset1.json) and change counts or physical properties. Sizes are **half-extents in metres**. Full dimensions must align with the 1 cm grid. The CLI overrides the JSON buffer size.
2. Implement [BaseHeuristic](heuristics/base.py) in a trusted, importable module with a unique `name`. Start from [First Fit](heuristics/first_fit.py). Return `(slot, rotation, x, y)` for placement or use the [mixed environment](envs/mixed_env.py) for removal.
3. Pass the class directly. Compose mounts the checkout, so edits to Python and JSON need no image rebuild.

```bash
docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset2.json --heuristics heuristics.first_fit:FirstFit,expert_guidance \
  --seeds 11 19 --workers 2
```

## Live generation and training

- Set `LLM_API_URL`, `LLM_MODEL` and, when needed, `LLM_API_KEY` in the host environment. Use a container-reachable chat completion endpoint or Ollama's `/api/generate`. Recreate the web service to load changed variables.
- Run `docker compose run --rm simulation python run.py --debug --debug_start 0 --soft` for interactive feedback. Generated Python executes in the process. Use trusted providers and isolate sensitive files. Archive the policy before parallel evaluation or resume.
- [LoRA training](train_lora.py) and [adapter merging](merge_lora.py) use a separate CUDA environment with [optional dependencies](requirements-lora.txt). They are outside the CPU benchmark.

## Contributions

**Yuanjing Guo** adapted the simulation platform and built the interface between packing heuristics and the environment. The [simulator](env.py) and [policy interface](heuristics/base.py) show how candidate placements become physics-tested actions.

Haoyu and Qiaomu developed the handcrafted policy collection and LLM generation platform. Rokaia conducted comparative evaluation. The team integrated the framework and iteratively refined policies together. See slide 42 of the [team presentation](slides/LLM-based-Heuristics-for-3D-BPP.pptx).
