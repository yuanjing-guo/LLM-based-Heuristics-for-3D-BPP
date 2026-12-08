# Paired palletization benchmark

**4,200 scored episodes · 100 held-out seeds · 3 fixed tasks**

[Download the episode CSV](benchmark.csv) · [Analysis code](../analysis/benchmark.py) · [Run the workflow](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/workflows/benchmark.yml) · [Pilot results](README.md)

## Findings

| Setting | Reference | Candidate | Mean utilization change |
| --- | --- | --- | ---: |
| Rigid, 5 visible | Best Fit 66.12% | Expert revision 2 **69.70%** | +3.58 pp |
| Rigid, 5 visible | Initial LLM 62.91% | Expert revision 2 **69.70%** | +6.79 pp |
| Soft, 5 visible | Initial LLM 59.11% | Simple worker guidance **64.16%** | +5.06 pp |
| Soft, 1 visible | Placement only 57.04% | Removal enabled **58.69%** | +1.65 pp |
| Changed softness, 1 visible | Placement only 49.97% | Removal enabled **52.93%** | +2.96 pp |

**Feedback.** Under rigid contact the second expert revision led on D1 and D3, while the first expert revision led on D2. A third revision reduced the pooled mean to 66.68%. Under soft contact, the simple worker policy raised occupancy and reduced unstable endings from 80 to 46 per 300 episodes. The expert policy averaged 44.62% in that setting. These results compare specific archived programs. They do not isolate the causal effect of a prompt or of the person providing feedback.

![Utilization by dataset, contact model and policy](../assets/benchmark.svg)

**Online removal.** With the original softness settings, removal increased mean retained boxes from 29.24 to 30.04. Mean action count rose from 29.42 to 69.59, including 19.70 removals. Only D2's task-specific interval excluded zero. Under the sensitivity setting, instability rose from 148/300 to 180/300 even as mean utilization increased. Check the joint trade-off before using occupancy to select a policy.

![Mean paired change in utilization and number of removal actions](../assets/destacking.svg)

**Cost interpretation.** For a score of utilization in percentage points minus a penalty per removal, the observed pooled advantage at the original settings disappears at roughly **0.084 percentage points per removal** (1.65432 / 19.70). This is a break-even calculation. No physical handling cost or robot execution time was measured.

## Statistical results

Each cell in the task breakdown contains 100 episodes. There were 1,800 rigid, 1,200 soft, 600 online and 600 sensitivity episodes. All ran their requested policy without fallback. Termination counts were 2,704 height-limit violations, 761 episodes with no feasible placement and 735 unstable endings. None packed the full queue. The maximum was 200 actions per episode.

Differences are in percentage points (pp), computed before rounding. Each confidence interval (CI) refers to a paired mean difference. Per-policy error bars in the figure describe means. SD denotes the sample standard deviation across seeds.

| Suite | Candidate − reference | Mean Δ (pp) | 95% CI | Raw p | Holm p |
| --- | --- | ---: | ---: | ---: | ---: |
| rigid | `expert_guidance_2` − `best_fit` | +3.58 | [+2.88, +4.31] | 0.00002 | 0.00010 |
| rigid | `expert_guidance_2` − `before_training` | +6.79 | [+6.08, +7.54] | 0.00002 | 0.00010 |
| soft | `worker_guidance_simple_soft` − `before_training_soft` | +5.06 | [+3.21, +6.98] | 0.00002 | 0.00010 |
| online | `destacking_on` − `destacking_off` | +1.65 | [+0.45, +2.88] | 0.00938 | 0.00938 |
| sensitivity | `destacking_on` − `destacking_off` | +2.96 | [+1.20, +4.78] | 0.00154 | 0.00308 |

### Results by task

| Suite | Task | Policy | Util. mean ± SD (%) | Boxes | Unstable (%) | Removals | Median s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| rigid | D1 | `best_fit` | 69.44 ± 9.70 | 24.60 | 4 | 0.00 | 9.851 |
| rigid | D1 | `before_training` | 67.64 ± 8.36 | 24.42 | 2 | 0.00 | 2.085 |
| rigid | D1 | `worker_guidance` | 71.70 ± 6.57 | 24.43 | 3 | 0.00 | 7.459 |
| rigid | D1 | `expert_guidance` | 71.88 ± 6.68 | 25.31 | 1 | 0.00 | 6.611 |
| rigid | D1 | `expert_guidance_2` | 72.55 ± 6.38 | 25.85 | 1 | 0.00 | 10.071 |
| rigid | D1 | `expert_guidance_3` | 69.71 ± 6.60 | 24.91 | 5 | 0.00 | 30.596 |
| rigid | D2 | `best_fit` | 60.47 ± 7.10 | 27.00 | 3 | 0.00 | 11.666 |
| rigid | D2 | `before_training` | 59.81 ± 4.97 | 27.08 | 1 | 0.00 | 2.594 |
| rigid | D2 | `worker_guidance` | 61.51 ± 4.93 | 27.03 | 1 | 0.00 | 8.861 |
| rigid | D2 | `expert_guidance` | 62.05 ± 8.14 | 27.32 | 2 | 0.00 | 7.909 |
| rigid | D2 | `expert_guidance_2` | 61.72 ± 7.99 | 27.14 | 2 | 0.00 | 11.428 |
| rigid | D2 | `expert_guidance_3` | 60.71 ± 8.02 | 27.10 | 2 | 0.00 | 32.032 |
| rigid | D3 | `best_fit` | 68.45 ± 5.23 | 51.48 | 0 | 0.00 | 31.873 |
| rigid | D3 | `before_training` | 61.30 ± 3.76 | 46.11 | 7 | 0.00 | 7.953 |
| rigid | D3 | `worker_guidance` | 63.13 ± 3.80 | 46.73 | 10 | 0.00 | 22.607 |
| rigid | D3 | `expert_guidance` | 73.75 ± 2.09 | 55.20 | 0 | 0.00 | 26.017 |
| rigid | D3 | `expert_guidance_2` | 74.84 ± 1.63 | 56.03 | 0 | 0.00 | 35.237 |
| rigid | D3 | `expert_guidance_3` | 69.64 ± 4.30 | 52.86 | 1 | 0.00 | 99.224 |
| soft | D1 | `before_training_soft` | 66.14 ± 12.04 | 23.89 | 5 | 0.00 | 2.294 |
| soft | D1 | `worker_guidance_simple_soft` | 73.88 ± 4.78 | 25.17 | 3 | 0.00 | 9.021 |
| soft | D1 | `worker_guidance_specific_soft` | 70.06 ± 4.48 | 26.22 | 4 | 0.00 | 3.065 |
| soft | D1 | `expert_guidance_soft` | 42.55 ± 14.87 | 15.56 | 17 | 0.00 | 2.760 |
| soft | D2 | `before_training_soft` | 56.05 ± 11.77 | 25.41 | 17 | 0.00 | 2.280 |
| soft | D2 | `worker_guidance_simple_soft` | 59.61 ± 10.79 | 26.22 | 19 | 0.00 | 8.653 |
| soft | D2 | `worker_guidance_specific_soft` | 57.23 ± 5.53 | 26.52 | 3 | 0.00 | 2.962 |
| soft | D2 | `expert_guidance_soft` | 40.23 ± 9.59 | 18.27 | 26 | 0.00 | 2.949 |
| soft | D3 | `before_training_soft` | 55.14 ± 10.17 | 41.40 | 58 | 0.00 | 4.888 |
| soft | D3 | `worker_guidance_simple_soft` | 59.00 ± 12.35 | 43.29 | 24 | 0.00 | 14.143 |
| soft | D3 | `worker_guidance_specific_soft` | 21.66 ± 16.92 | 16.54 | 49 | 0.00 | 0.702 |
| soft | D3 | `expert_guidance_soft` | 51.09 ± 8.48 | 38.37 | 26 | 0.00 | 5.377 |
| online | D1 | `destacking_off` | 58.76 ± 8.01 | 21.18 | 2 | 0.00 | 1.551 |
| online | D1 | `destacking_on` | 60.06 ± 9.03 | 21.41 | 3 | 15.45 | 3.886 |
| online | D2 | `destacking_off` | 59.58 ± 7.04 | 26.93 | 6 | 0.00 | 1.861 |
| online | D2 | `destacking_on` | 61.33 ± 7.66 | 27.72 | 4 | 18.83 | 4.853 |
| online | D3 | `destacking_off` | 52.78 ± 12.53 | 39.60 | 48 | 0.00 | 4.845 |
| online | D3 | `destacking_on` | 54.70 ± 11.57 | 40.98 | 48 | 24.82 | 11.593 |
| sensitivity | D1 | `destacking_off` | 54.94 ± 10.54 | 19.71 | 24 | 0.00 | 1.102 |
| sensitivity | D1 | `destacking_on` | 57.56 ± 9.26 | 20.48 | 30 | 13.88 | 2.630 |
| sensitivity | D2 | `destacking_off` | 49.77 ± 13.17 | 22.45 | 50 | 0.00 | 1.984 |
| sensitivity | D2 | `destacking_on` | 51.13 ± 13.33 | 23.08 | 68 | 12.68 | 4.107 |
| sensitivity | D3 | `destacking_off` | 45.20 ± 13.54 | 33.90 | 74 | 0.00 | 4.249 |
| sensitivity | D3 | `destacking_on` | 50.09 ± 11.67 | 37.50 | 82 | 18.19 | 10.162 |

### Online comparisons by task

| Suite | Task | Δ (pp) | 95% CI | Median Δ | Wins / ties / losses | Mean steps off → on |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| online | D1 | +1.30 | [-0.61, +3.24] | +0.00 | 49 / 12 / 39 | 21.2 → 52.3 |
| online | D2 | +1.75 | [+0.66, +2.83] | +1.73 | 62 / 7 / 31 | 27.0 → 65.4 |
| online | D3 | +1.91 | [-1.08, +4.94] | +0.52 | 55 / 5 / 40 | 40.1 → 91.0 |
| sensitivity | D1 | +2.62 | [+0.16, +5.19] | +0.13 | 51 / 6 / 43 | 19.9 → 48.5 |
| sensitivity | D2 | +1.37 | [-1.97, +4.76] | +0.51 | 52 / 4 / 44 | 22.9 → 48.9 |
| sensitivity | D3 | +4.89 | [+1.87, +7.89] | +3.52 | 58 / 3 / 39 | 34.6 → 74.6 |

## Protocol and scope

The [simulation run](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/runs/48150303803) used commit [5ec9b21](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/commit/5ec9b21dba1e3bfe906f1ea285a6d0823ae9e992) on Ubuntu 24.04 GitHub runners with Python 3.10, MuJoCo 3.1.4 and robosuite 1.4.1. Four workers ran in each of 34 batches. The simulation, task files and policies match the [pilot](README.md). The evaluator additionally recorded time. The [video replay](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/runs/48150607500) is separate from the scored grid.

- **Sampling.** [100 seeds](../configs/benchmark_seeds.json) from `random.Random(20261208).sample(range(2**31), 100)` were frozen before execution. They do not overlap the 234 pilot episodes. Each policy within a task starts from the same shuffled queue for each seed. The three tasks are fixed box distributions. The experiment tests new arrival sequences on those tasks.
- **Policies.** The LLM policies are archived programs. The experiment measures those programs. Generation reliability is outside its scope. No inference or fine-tuning ran during the benchmark.
- **Scoring.** Utilization is the fraction of all pallet voxels occupied by committed boxes at termination. In a scored unstable episode, the last rejected placement adds no volume. Count instability separately. D1 requests 112% of capacity, D2 88.4% and D3 80.08%, so compare policies within task.
- **Contact.** The [three configurations](../configs/) use 0.9 and 0.2 as softness values. The sensitivity run changes 0.9 to 1.8 on D1–D3, keeping other settings fixed. The value is visible to the policy and affects the soft-contact solver.
- **Timing.** Seconds measure elapsed wall time from episode evaluation through reset, policy execution, physics and scoring. Timers exclude worker startup, headless model construction and logging. Different hosts and concurrent workers limit timing comparisons. Action counts describe simulated decisions. Physical robot cycle times were not measured.
- **Inference.** For each comparison, subtract utilization on matched seeds and average the three task differences within seed. The pooled sample size is 100. Intervals are pointwise 95% percentile bootstrap intervals over 20,000 seed resamples. The two-sided sign-flip test uses 50,000 randomizations under paired sign exchangeability, with a plus-one correction. Holm adjustment covers the five pooled contrasts. Per-task intervals are descriptive. The pilot informed the comparisons, so this is not a preregistered study.

## Reproduce

For a fresh run, choose **Actions → Paired benchmark → Run workflow**. The [workflow](../.github/workflows/benchmark.yml) partitions the manifest by seed index. It uploads one JSONL and text summary per batch, a separate replay, and the combined CSV and graphics. The [source](../analysis/benchmark.py) checks for missing or duplicate records, invalid outcomes, setting mismatches and fallbacks before rebuilding the CSV.

To analyze the checked-in data, use Python 3.10 with NumPy and Matplotlib. The numerical summaries only need NumPy. Run from the repository root.

```bash
python analysis/benchmark.py
python analysis/benchmark.py --figures
```

To audit a new run, extract each batch under its artifact name, for example `results/rigid-d1-p0/`. The next command replaces the local benchmark CSV and figures. For the optional GIF, extract the replay separately and install FFmpeg with drawtext support and DejaVu Sans on Linux.

```bash
python analysis/benchmark.py --artifacts results --figures
python analysis/benchmark.py --replay results/replay-d2
```

To replay one paired online seed with the CPU image, run the following command after `docker compose build`.

```bash
docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset2.json --buffer_size 1 --soft --seeds 717940639 \
  --heuristics destacking_off,destacking_on --max_steps 200 --record_time
```
