# Human feedback for online 3D bin packing

How does a packing heuristic change when a person asks an LLM to fill gaps or
keep the top surface flat? This project compares saved Python policies and
handcrafted baselines on the same sequences of boxes. MuJoCo checks stability
after each placement.

[Archived rollout](video_demo/llm_demo__rigid__seed0__2026-01-27_23-12-39.mp4) ·
[Policy archive](heuristics/llm_archives) · [Evaluation reports](report) ·
[Simulation](env.py)

## What changed with feedback?

The archived policies progress from [first feasible placement](heuristics/llm_archives/before_training.py)
to [low layers and footprint coverage](heuristics/llm_archives/expert_guidance.py),
[gap reduction](heuristics/llm_archives/expert_guidance_2.py) and
[surface smoothing](heuristics/llm_archives/expert_guidance_3.py).
Each row shows mean occupied volume over five paired arrival orders in an earlier rigid-contact experiment.

| Report | Initial | Low layers | Gap reduction | Smoothing |
| --- | ---: | ---: | ---: | ---: |
| [Data 1](report/DATA1-LLM-RIGIDeval__2026-02-09_18-02-13.txt) | 57.05% | 74.84% | 74.95% | 65.93% |
| [Data 2](report/DATA2-LLM-RIGIDeval__2026-02-09_18-05-22.txt) | 60.40% | 66.55% | 64.41% | 59.67% |
| [Data 3](report/DATA3-LLM-RIGIDeval__2026-02-09_17-06-47.txt) | 60.01% | 73.06% | 73.89% | 59.96% |

The smoothing revision scored below the preceding revision on all three sets.
On Data 3, it became unstable after 11 boxes on one seed and placed 50–56 on
the other four. These exploratory runs predate seeded initial poses. They
measure variation across arrival orders for fixed policies, with no estimate
of variation across independent LLM generations. See the [historical box configurations](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/blob/c0dca80875c3211e635a2ff085943835be8e388d/README.md#9-experimental-setup).

## Run offline

Use Python 3.10 in a clean environment from the repository root. On headless
Linux, install `libgl1` and set `MUJOCO_GL=glx` for runs without video.

```bash
python -m pip install numpy==1.24.3 scipy==1.10.1 numba==0.58.1 gymnasium==0.29.1 \
  imageio==2.34.1 robosuite==1.4.1 mujoco==3.1.4 opencv-python==4.9.0.80 pytest==8.3.5
python run.py --heuristic first_fit --seed 17 --no_video
python evaluate.py --heuristics first_fit,empty_maximal_space,before_training,expert_guidance --seeds 17 42 91
python evaluate.py --heuristics all --rounds 5 --soft
python -m pytest -q tests
```

- `--seeds` replays arrival orders and initial box poses under the [current configuration](helpers/task_config.py). Use `--rounds` to sample new seeds.
- `all` runs nine handcrafted baselines and the [mode-specific archive list](core/registry.py). Live generation and scratch policies require explicit selection.
- `--soft` changes contact parameters on rigid boxes. `--no_physics_obs` zeros the extra softness and friction fields. Density remains observable.
- For video, install `imageio-ffmpeg` and configure offscreen rendering. Omit `--no_video` for one run or use `--save_video` in a batch.

## Evaluation protocol

The default task has a 25 × 25 × 20 grid at 1 cm resolution and one visible
box. The policy chooses a buffer slot, one of six axis permutations and an
XY origin. The environment places the box directly at the highest occupied
level under its footprint. Robot grasping and motion planning are outside
this simulation.

A placement is committed if all placed box centers stay within 1 cm of their
targets for 40 simulation steps. Utilization is the number of committed
occupied voxels divided by the full grid volume. A failed placement adds no
volume. Step limits use the last committed state.

Each batch writes a text summary and one JSONL record per episode under
`report/`. Check `scored`, `term`, `actual_policy` and `fallback_reason` before
comparing means. Instability, height overflow and step limits are scored
outcomes. Errors, invalid slots and fallbacks remain in the records and cause
a nonzero exit. Summary variance uses the population denominator.

## Optional live revision

Set `LLM_API_KEY` for a trusted chat-completions provider. The default is
DeepSeek. Override `LLM_API_URL` and `LLM_MODEL` together for another provider.
Generated Python runs in the current process without sandboxing.

```bash
python run.py --debug --debug_start 0 --seed 17 --no_video
```

Use `eval` to generate and evaluate the initial policy, `gen <feedback>` to
revise it, then `eval` and `save <name>` to compare and archive the revision.
A batch with `--heuristics llm_based` reuses one generation across all seeds.
To replay the same code in a later batch, evaluate the saved archive by name.
