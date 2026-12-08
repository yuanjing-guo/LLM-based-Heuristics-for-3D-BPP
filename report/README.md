# Experiment versions

**Current simulation · `pallet-v2`.** See the [presentation protocol](../README.md#presentation-protocol). The current implementation changes contact response, stationary staging, pose checks, admissible actions and exhaustion handling. Use the same protocol and seed set for paired comparisons.

## Historical archive · [880f827](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/tree/880f827)

All numbers and reproduction commands below refer to the historical checkout.

For the 100-seed evaluation, see the [held-out benchmark](benchmark.md) and [episode CSV](benchmark.csv). The 234 exploratory episodes below informed the choice of comparisons and are excluded from that benchmark.

8 December 2026 · [192 main episodes](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/runs/48136778370) · [42 sensitivity episodes](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/actions/runs/48137235919) · [Reproduce](#reproduce) · [Historical archive](#historical-archive)

All 234 episodes were scored with the requested policy and no fallback. A score measures the fraction of pallet voxels occupied by committed boxes at termination. No episode packed the entire queue. Terminal counts were 133 `height_oob`, 55 `no_placement`, 46 `unstable`.

The 25 × 25 × 20 grid holds 12,500 voxels. Total requested volumes are 112.00%, 88.40% and 80.08% of capacity for D1, D2 and D3. D1 cannot fit in full, even with perfect packing. Compare policies within each task.

## Online removal

With one visible box and soft contacts, both policies use the [same placement ranking](../heuristics/llm_archives/worked1.py). Only the removal-enabled policy can return exposed boxes to the arrival queue. Each row compares seven matched seeds. Δ is on minus off in percentage points. W/T/L counts wins, ties and losses for removal.

| Task | Softness pair | Off | On | Mean Δ | Median Δ | W/T/L | Mean removals | Unstable off → on |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 | 0.9 / 0.2 | 61.66% | 58.74% | -2.92 | -2.43 | 2/1/4 | 14.1 | 0 → 0 |
| D2 | 0.9 / 0.2 | 59.14% | 62.13% | +2.99 | +2.35 | 5/1/1 | 18.4 | 0 → 1 |
| D3 | 0.9 / 0.2 | 49.87% | 51.61% | +1.74 | -3.40 | 1/0/6 | 22.4 | 2 → 3 |
| D1 | 1.8 / 0.2 | 52.36% | 53.45% | +1.09 | 0.00 | 3/1/3 | 12.4 | 2 → 1 |
| D2 | 1.8 / 0.2 | 46.09% | 45.18% | -0.91 | -1.73 | 3/0/4 | 10.3 | 5 → 6 |
| D3 | 1.8 / 0.2 | 49.64% | 51.27% | +1.64 | -0.80 | 2/1/4 | 19.1 | 3 → 6 |

On D3 at 0.9, seed `599310825` improved from 20.944% to 60.976%. Removal lost on the other six seeds. On D2 it won five times, with an average of 18.4 removals per episode. Utilization assigns no penalty for rehandling, so these numbers alone cannot establish a throughput gain.

Changing the contact parameter reversed the mean effect on D1 and D2. The seven-seed comparison does not establish a general advantage for removal. These are exploratory results for the current implementation, distinct from the example on slide 40.

## Five visible boxes

Each cell gives **mean utilization / mean retained boxes / unstable episodes** across five seeds. The same seeds are used for each policy in a task.

| Contact | Archived or handcrafted policy | D1 | D2 | D3 |
| --- | --- | ---: | ---: | ---: |
| rigid | `best_fit` | 71.76% / 25.8 / 0 | 62.04% / 27.8 / 0 | 66.65% / 50.0 / 0 |
| rigid | `before_training` | 65.46% / 24.0 / 0 | 60.86% / 28.0 / 0 | 58.70% / 44.4 / 1 |
| rigid | `worker_guidance` | 72.92% / 24.6 / 0 | 64.86% / 28.8 / 0 | 63.09% / 46.2 / 0 |
| rigid | `expert_guidance` | 71.44% / 25.2 / 0 | 61.94% / 27.6 / 0 | 70.31% / 52.2 / 0 |
| rigid | `expert_guidance_2` | 72.95% / 25.8 / 0 | 62.28% / 27.8 / 0 | 74.21% / 55.0 / 0 |
| rigid | `expert_guidance_3` | 70.60% / 25.4 / 0 | 62.83% / 28.0 / 0 | 72.03% / 54.8 / 0 |
| soft | `before_training_soft` | 57.10% / 20.6 / 1 | 60.86% / 28.0 / 0 | 54.43% / 41.0 / 4 |
| soft | `worker_guidance_simple_soft` | 73.41% / 25.4 / 0 | 59.70% / 26.4 / 2 | 66.22% / 48.6 / 0 |
| soft | `worker_guidance_specific_soft` | 60.74% / 22.2 / 1 | 57.90% / 27.0 / 0 | 22.74% / 17.6 / 4 |
| soft | `expert_guidance_soft` | 39.60% / 14.8 / 1 | 36.73% / 16.8 / 1 | 45.32% / 34.2 / 2 |

In rigid contact, the second expert revision led on D1 and D3. Worker guidance led on D2. The third expert revision lost ground on D1 and D3, so additional iterations did not consistently improve the policy. With soft contacts, simple worker guidance averaged 66.44% over 15 episodes versus 57.46% for the initial policy. These comparisons describe fixed archived programs and do not estimate the success rate of generating a new program.

<details>
<summary>All 234 episode outcomes (CSV)</summary>

Seed order matches the protocol. Utilization is a fraction. The last column counts removal actions.

```csv
suite,dataset,policy,seed,util,n_boxes,term,steps,removals
rigid,1,best_fit,478163327,0.69504,25,height_oob,26,0
rigid,1,before_training,478163327,0.60608,23,height_oob,24,0
rigid,1,worker_guidance,478163327,0.736,26,height_oob,27,0
rigid,1,expert_guidance,478163327,0.672,24,height_oob,25,0
rigid,1,expert_guidance_2,478163327,0.672,24,height_oob,25,0
rigid,1,expert_guidance_3,478163327,0.64896,23,height_oob,24,0
rigid,1,best_fit,107420369,0.688,27,height_oob,28,0
rigid,1,before_training,107420369,0.67264,26,height_oob,27,0
rigid,1,worker_guidance,107420369,0.74944,26,height_oob,27,0
rigid,1,expert_guidance,107420369,0.6656,25,height_oob,26,0
rigid,1,expert_guidance_2,107420369,0.68928,25,height_oob,26,0
rigid,1,expert_guidance_3,107420369,0.68288,26,height_oob,27,0
rigid,1,best_fit,1181241943,0.736,26,height_oob,27,0
rigid,1,before_training,1181241943,0.736,26,height_oob,27,0
rigid,1,worker_guidance,1181241943,0.72576,23,height_oob,24,0
rigid,1,expert_guidance,1181241943,0.71872,25,height_oob,26,0
rigid,1,expert_guidance_2,1181241943,0.736,26,height_oob,27,0
rigid,1,expert_guidance_3,1181241943,0.71872,25,height_oob,26,0
rigid,1,best_fit,1051802512,0.71104,26,height_oob,27,0
rigid,1,before_training,1051802512,0.64384,24,height_oob,25,0
rigid,1,worker_guidance,1051802512,0.67712,23,height_oob,24,0
rigid,1,expert_guidance,1051802512,0.75776,27,height_oob,28,0
rigid,1,expert_guidance_2,1051802512,0.79232,29,height_oob,30,0
rigid,1,expert_guidance_3,1051802512,0.7456,28,height_oob,29,0
rigid,1,best_fit,958682846,0.75776,25,height_oob,26,0
rigid,1,before_training,958682846,0.6144,21,height_oob,22,0
rigid,1,worker_guidance,958682846,0.75776,25,height_oob,26,0
rigid,1,expert_guidance,958682846,0.75776,25,height_oob,26,0
rigid,1,expert_guidance_2,958682846,0.75776,25,height_oob,26,0
rigid,1,expert_guidance_3,958682846,0.73408,25,height_oob,26,0
rigid,2,best_fit,478163327,0.59528,27,height_oob,28,0
rigid,2,before_training,478163327,0.59224,28,height_oob,29,0
rigid,2,worker_guidance,478163327,0.67656,30,height_oob,31,0
rigid,2,expert_guidance,478163327,0.60864,28,height_oob,29,0
rigid,2,expert_guidance_2,478163327,0.60864,28,height_oob,29,0
rigid,2,expert_guidance_3,478163327,0.63608,29,height_oob,30,0
rigid,2,best_fit,107420369,0.58848,27,height_oob,28,0
rigid,2,before_training,107420369,0.63592,30,height_oob,31,0
rigid,2,worker_guidance,107420369,0.65624,30,height_oob,31,0
rigid,2,expert_guidance,107420369,0.62168,28,height_oob,29,0
rigid,2,expert_guidance_2,107420369,0.63896,29,height_oob,30,0
rigid,2,expert_guidance_3,107420369,0.63896,29,height_oob,30,0
rigid,2,best_fit,1181241943,0.63576,28,height_oob,29,0
rigid,2,before_training,1181241943,0.59528,27,height_oob,28,0
rigid,2,worker_guidance,1181241943,0.67944,30,height_oob,31,0
rigid,2,expert_guidance,1181241943,0.61848,27,height_oob,28,0
rigid,2,expert_guidance_2,1181241943,0.61848,27,height_oob,28,0
rigid,2,expert_guidance_3,1181241943,0.61848,27,height_oob,28,0
rigid,2,best_fit,1051802512,0.64416,29,height_oob,30,0
rigid,2,before_training,1051802512,0.61384,28,height_oob,29,0
rigid,2,worker_guidance,1051802512,0.6096,27,height_oob,28,0
rigid,2,expert_guidance,1051802512,0.62688,28,height_oob,29,0
rigid,2,expert_guidance_2,1051802512,0.62688,28,height_oob,29,0
rigid,2,expert_guidance_3,1051802512,0.62688,28,height_oob,29,0
rigid,2,best_fit,958682846,0.63856,28,height_oob,29,0
rigid,2,before_training,958682846,0.60592,27,height_oob,28,0
rigid,2,worker_guidance,958682846,0.62128,27,height_oob,28,0
rigid,2,expert_guidance,958682846,0.62128,27,height_oob,28,0
rigid,2,expert_guidance_2,958682846,0.62128,27,height_oob,28,0
rigid,2,expert_guidance_3,958682846,0.62128,27,height_oob,28,0
rigid,3,best_fit,478163327,0.6928,52,height_oob,53,0
rigid,3,before_training,478163327,0.4304,33,unstable,34,0
rigid,3,worker_guidance,478163327,0.6,44,height_oob,45,0
rigid,3,expert_guidance,478163327,0.6728,50,height_oob,51,0
rigid,3,expert_guidance_2,478163327,0.72,53,height_oob,54,0
rigid,3,expert_guidance_3,478163327,0.72304,55,height_oob,56,0
rigid,3,best_fit,107420369,0.7088,53,height_oob,54,0
rigid,3,before_training,107420369,0.644,48,height_oob,49,0
rigid,3,worker_guidance,107420369,0.6184,45,height_oob,46,0
rigid,3,expert_guidance,107420369,0.7464,55,height_oob,56,0
rigid,3,expert_guidance_2,107420369,0.7464,55,height_oob,56,0
rigid,3,expert_guidance_3,107420369,0.74472,56,height_oob,57,0
rigid,3,best_fit,1181241943,0.57744,43,height_oob,44,0
rigid,3,before_training,1181241943,0.59744,45,height_oob,46,0
rigid,3,worker_guidance,1181241943,0.65192,48,height_oob,49,0
rigid,3,expert_guidance,1181241943,0.67832,50,height_oob,51,0
rigid,3,expert_guidance_2,1181241943,0.73912,55,height_oob,56,0
rigid,3,expert_guidance_3,1181241943,0.73456,56,height_oob,57,0
rigid,3,best_fit,1051802512,0.68816,52,height_oob,53,0
rigid,3,before_training,1051802512,0.64216,48,height_oob,49,0
rigid,3,worker_guidance,1051802512,0.66072,48,height_oob,49,0
rigid,3,expert_guidance,1051802512,0.70984,53,height_oob,54,0
rigid,3,expert_guidance_2,1051802512,0.76352,57,height_oob,58,0
rigid,3,expert_guidance_3,1051802512,0.72256,55,height_oob,56,0
rigid,3,best_fit,958682846,0.66552,50,height_oob,51,0
rigid,3,before_training,958682846,0.6208,48,height_oob,49,0
rigid,3,worker_guidance,958682846,0.62352,46,height_oob,47,0
rigid,3,expert_guidance,958682846,0.70832,53,height_oob,54,0
rigid,3,expert_guidance_2,958682846,0.74152,55,height_oob,56,0
rigid,3,expert_guidance_3,958682846,0.67648,52,height_oob,53,0
soft,1,before_training_soft,478163327,0.18816,6,unstable,7,0
soft,1,worker_guidance_simple_soft,478163327,0.71232,26,height_oob,27,0
soft,1,worker_guidance_specific_soft,478163327,0.256,7,unstable,8,0
soft,1,expert_guidance_soft,478163327,0.08896,3,height_oob,4,0
soft,1,before_training_soft,107420369,0.67264,26,height_oob,27,0
soft,1,worker_guidance_simple_soft,107420369,0.73024,26,height_oob,27,0
soft,1,worker_guidance_specific_soft,107420369,0.71552,28,height_oob,29,0
soft,1,expert_guidance_soft,107420369,0.48768,19,height_oob,20,0
soft,1,before_training_soft,1181241943,0.736,26,height_oob,27,0
soft,1,worker_guidance_simple_soft,1181241943,0.76608,25,height_oob,26,0
soft,1,worker_guidance_specific_soft,1181241943,0.69184,25,height_oob,26,0
soft,1,expert_guidance_soft,1181241943,0.40384,15,height_oob,16,0
soft,1,before_training_soft,1051802512,0.64384,24,height_oob,25,0
soft,1,worker_guidance_simple_soft,1051802512,0.71744,25,height_oob,26,0
soft,1,worker_guidance_specific_soft,1051802512,0.7072,27,height_oob,28,0
soft,1,expert_guidance_soft,1051802512,0.48,19,height_oob,20,0
soft,1,before_training_soft,958682846,0.6144,21,height_oob,22,0
soft,1,worker_guidance_simple_soft,958682846,0.74432,25,height_oob,26,0
soft,1,worker_guidance_specific_soft,958682846,0.66624,24,height_oob,25,0
soft,1,expert_guidance_soft,958682846,0.51968,18,unstable,19,0
soft,2,before_training_soft,478163327,0.59224,28,height_oob,29,0
soft,2,worker_guidance_simple_soft,478163327,0.6664,30,height_oob,31,0
soft,2,worker_guidance_specific_soft,478163327,0.56872,27,height_oob,28,0
soft,2,expert_guidance_soft,478163327,0.06824,3,height_oob,4,0
soft,2,before_training_soft,107420369,0.63592,30,height_oob,31,0
soft,2,worker_guidance_simple_soft,107420369,0.60152,27,height_oob,28,0
soft,2,worker_guidance_specific_soft,107420369,0.5716,27,height_oob,28,0
soft,2,expert_guidance_soft,107420369,0.44576,21,height_oob,22,0
soft,2,before_training_soft,1181241943,0.59528,27,height_oob,28,0
soft,2,worker_guidance_simple_soft,1181241943,0.67944,30,height_oob,31,0
soft,2,worker_guidance_specific_soft,1181241943,0.58568,27,height_oob,28,0
soft,2,expert_guidance_soft,1181241943,0.40224,18,height_oob,19,0
soft,2,before_training_soft,1051802512,0.61384,28,height_oob,29,0
soft,2,worker_guidance_simple_soft,1051802512,0.50104,22,unstable,23,0
soft,2,worker_guidance_specific_soft,1051802512,0.5768,27,height_oob,28,0
soft,2,expert_guidance_soft,1051802512,0.47216,22,height_oob,23,0
soft,2,before_training_soft,958682846,0.60592,27,height_oob,28,0
soft,2,worker_guidance_simple_soft,958682846,0.5368,23,unstable,24,0
soft,2,worker_guidance_specific_soft,958682846,0.5924,27,height_oob,28,0
soft,2,expert_guidance_soft,958682846,0.44824,20,unstable,21,0
soft,3,before_training_soft,478163327,0.50952,38,unstable,39,0
soft,3,worker_guidance_simple_soft,478163327,0.6528,48,height_oob,49,0
soft,3,worker_guidance_specific_soft,478163327,0.39872,31,unstable,32,0
soft,3,expert_guidance_soft,478163327,0.28136,22,unstable,23,0
soft,3,before_training_soft,107420369,0.56832,42,unstable,43,0
soft,3,worker_guidance_simple_soft,107420369,0.6568,48,height_oob,49,0
soft,3,worker_guidance_specific_soft,107420369,0.13136,10,height_oob,11,0
soft,3,expert_guidance_soft,107420369,0.53904,40,height_oob,41,0
soft,3,before_training_soft,1181241943,0.59744,45,height_oob,46,0
soft,3,worker_guidance_simple_soft,1181241943,0.65632,48,height_oob,49,0
soft,3,worker_guidance_specific_soft,1181241943,0.40512,31,unstable,32,0
soft,3,expert_guidance_soft,1181241943,0.50776,38,height_oob,39,0
soft,3,before_training_soft,1051802512,0.50448,38,unstable,39,0
soft,3,worker_guidance_simple_soft,1051802512,0.69712,51,height_oob,52,0
soft,3,worker_guidance_specific_soft,1051802512,0.12648,10,unstable,11,0
soft,3,expert_guidance_soft,1051802512,0.54328,41,height_oob,42,0
soft,3,before_training_soft,958682846,0.5416,42,unstable,43,0
soft,3,worker_guidance_simple_soft,958682846,0.64792,48,height_oob,49,0
soft,3,worker_guidance_specific_soft,958682846,0.07528,6,unstable,7,0
soft,3,expert_guidance_soft,958682846,0.3944,30,unstable,31,0
online,1,destacking_off,478163327,0.66048,24,no_placement,24,0
online,1,destacking_on,478163327,0.54848,20,no_placement,48,14
online,1,destacking_off,107420369,0.57664,22,no_placement,22,0
online,1,destacking_on,107420369,0.55232,20,no_placement,50,15
online,1,destacking_off,1181241943,0.58816,20,no_placement,20,0
online,1,destacking_on,1181241943,0.69056,23,no_placement,55,16
online,1,destacking_off,1051802512,0.64384,24,no_placement,24,0
online,1,destacking_on,1051802512,0.66176,24,no_placement,50,13
online,1,destacking_off,958682846,0.6144,21,no_placement,21,0
online,1,destacking_on,958682846,0.6144,21,no_placement,51,15
online,1,destacking_off,599310825,0.65344,23,no_placement,23,0
online,1,destacking_on,599310825,0.50624,18,no_placement,46,14
online,1,destacking_off,440213415,0.5792,21,no_placement,21,0
online,1,destacking_on,440213415,0.53824,20,no_placement,44,12
online,2,destacking_off,478163327,0.61968,29,no_placement,29,0
online,2,destacking_on,478163327,0.54768,25,unstable,51,13
online,2,destacking_off,107420369,0.53128,25,no_placement,25,0
online,2,destacking_on,107420369,0.6908,32,no_placement,74,21
online,2,destacking_off,1181241943,0.56512,25,no_placement,25,0
online,2,destacking_on,1181241943,0.5824,26,no_placement,60,17
online,2,destacking_off,1051802512,0.57016,26,no_placement,26,0
online,2,destacking_on,1051802512,0.59368,27,no_placement,61,17
online,2,destacking_off,958682846,0.58864,26,no_placement,26,0
online,2,destacking_on,958682846,0.64232,29,no_placement,75,23
online,2,destacking_off,599310825,0.59528,27,no_placement,27,0
online,2,destacking_on,599310825,0.62272,28,no_placement,66,19
online,2,destacking_off,440213415,0.66976,30,no_placement,30,0
online,2,destacking_on,440213415,0.66976,30,no_placement,68,19
online,3,destacking_off,478163327,0.24496,19,unstable,20,0
online,3,destacking_on,478163327,0.23696,18,unstable,29,5
online,3,destacking_off,107420369,0.59472,44,no_placement,44,0
online,3,destacking_on,107420369,0.56072,41,no_placement,99,29
online,3,destacking_off,1181241943,0.59744,45,no_placement,45,0
online,3,destacking_on,1181241943,0.54704,41,no_placement,103,31
online,3,destacking_off,1051802512,0.63016,47,no_placement,47,0
online,3,destacking_on,1051802512,0.50448,38,unstable,69,15
online,3,destacking_off,958682846,0.58288,45,no_placement,45,0
online,3,destacking_on,958682846,0.54688,42,unstable,81,19
online,3,destacking_off,599310825,0.20944,16,unstable,17,0
online,3,destacking_on,599310825,0.60976,46,no_placement,112,33
online,3,destacking_off,440213415,0.63096,48,no_placement,48,0
online,3,destacking_on,440213415,0.60656,46,no_placement,96,25
sensitivity,1,destacking_off,478163327,0.2592,9,unstable,10,0
sensitivity,1,destacking_on,478163327,0.17792,6,unstable,11,2
sensitivity,1,destacking_off,107420369,0.57664,22,no_placement,22,0
sensitivity,1,destacking_on,107420369,0.55232,20,no_placement,50,15
sensitivity,1,destacking_off,1181241943,0.58816,20,no_placement,20,0
sensitivity,1,destacking_on,1181241943,0.69056,23,no_placement,55,16
sensitivity,1,destacking_off,1051802512,0.64384,24,no_placement,24,0
sensitivity,1,destacking_on,1051802512,0.66176,24,no_placement,50,13
sensitivity,1,destacking_off,958682846,0.6144,21,no_placement,21,0
sensitivity,1,destacking_on,958682846,0.6144,21,no_placement,51,15
sensitivity,1,destacking_off,599310825,0.40384,15,unstable,16,0
sensitivity,1,destacking_on,599310825,0.50624,18,no_placement,46,14
sensitivity,1,destacking_off,440213415,0.5792,21,no_placement,21,0
sensitivity,1,destacking_on,440213415,0.53824,20,no_placement,44,12
sensitivity,2,destacking_off,478163327,0.43624,20,unstable,21,0
sensitivity,2,destacking_on,478163327,0.5448,25,unstable,49,12
sensitivity,2,destacking_off,107420369,0.53128,25,no_placement,25,0
sensitivity,2,destacking_on,107420369,0.56408,25,unstable,68,21
sensitivity,2,destacking_off,1181241943,0.56512,25,no_placement,25,0
sensitivity,2,destacking_on,1181241943,0.47672,21,unstable,34,6
sensitivity,2,destacking_off,1051802512,0.5192,24,unstable,25,0
sensitivity,2,destacking_on,1051802512,0.59368,27,no_placement,61,17
sensitivity,2,destacking_off,958682846,0.39064,17,unstable,18,0
sensitivity,2,destacking_on,958682846,0.36712,16,unstable,29,6
sensitivity,2,destacking_off,599310825,0.2964,14,unstable,15,0
sensitivity,2,destacking_on,599310825,0.27912,13,unstable,26,6
sensitivity,2,destacking_off,440213415,0.4872,22,unstable,23,0
sensitivity,2,destacking_on,440213415,0.3368,15,unstable,24,4
sensitivity,3,destacking_off,478163327,0.24496,19,unstable,20,0
sensitivity,3,destacking_on,478163327,0.23696,18,unstable,29,5
sensitivity,3,destacking_off,107420369,0.59472,44,no_placement,44,0
sensitivity,3,destacking_on,107420369,0.53664,40,unstable,73,16
sensitivity,3,destacking_off,1181241943,0.59744,45,no_placement,45,0
sensitivity,3,destacking_on,1181241943,0.53416,40,unstable,97,28
sensitivity,3,destacking_off,1051802512,0.63016,47,no_placement,47,0
sensitivity,3,destacking_on,1051802512,0.50688,38,unstable,65,13
sensitivity,3,destacking_off,958682846,0.58288,45,no_placement,45,0
sensitivity,3,destacking_on,958682846,0.58288,45,no_placement,111,33
sensitivity,3,destacking_off,599310825,0.4468,34,unstable,35,0
sensitivity,3,destacking_on,599310825,0.62136,47,unstable,99,26
sensitivity,3,destacking_off,440213415,0.3776,28,unstable,29,0
sensitivity,3,destacking_on,440213415,0.57016,43,unstable,70,13
```

</details>

## Protocol

The [team slides](../slides/LLM-based-Heuristics-for-3D-BPP.pptx) describe the box families, five-round comparisons and seven-round online study (slides 18–20, 24, 30 and 40). The [pre-release task definitions](https://github.com/yuanjing-guo/LLM-based-Heuristics-for-3D-BPP/blob/02e73b27bd1f5f6cc1896d88873441212c14068c/README.md#9-experimental-setup) supply the exact sizes and properties. These runs use the current simulator with fresh, matched seeds. The historical reports do not identify every code revision or setting.

| Task | Counts by box class | Half-extents in mm, in class order |
| --- | --- | --- |
| [D1](../configs/dataset1.json) | 10 / 10 / 10 / 10 | 30×30×30, 40×30×30, 40×40×30, 40×40×40 |
| [D2](../configs/dataset2.json) | 10 / 10 / 10 / 10 | 30×30×30, 35×30×30, 35×35×30, 35×35×35 |
| [D3](../configs/dataset3.json) | 10 / 20 / 20 / 10 | 30×30×30, 25×30×30, 25×25×30, 25×25×25 |

- Each entry defines a separate box class. Repeated `type` values select the light or dark wood template in [task_scope](../core/context.py). The JSON explicitly sets half-extents in metres, counts, density (500 or 5,000 kg/m³), friction and softness.
- The main runs use softness values **0.9 / 0.2 / 0.2 / 0.9**. The sensitivity run changes only the two 0.9 values to 1.8. In soft mode this field affects MuJoCo contact parameters and is visible to the policy. Rigid contact uses fixed solver parameters.
- The initial queue is shuffled with the same seed across policies within each task. The first five seeds are 478163327, 107420369, 1181241943, 1051802512 and 958682846. Online runs add 599310825 and 440213415. The root seed is 42.
- All runs use Ubuntu 24.04 GitHub runners, Python 3.10, [pinned simulation dependencies](../requirements.txt), two worker processes per job, physics observations and a 200-action limit. No live model calls or training are involved.

## Reproduce

Run from the checkout root after `docker compose build`. Change `dataset1` to `dataset2` or `dataset3` for the other tasks. In GitHub Actions, choose **Evaluation tests → Run workflow** to run all four suites on all three tasks. Each job uploads the JSONL records and summary. Regular pushes run short task checks.

```bash
docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset1.json --rounds 5 --seed 42 --workers 2 \
  --heuristics best_fit,before_training,worker_guidance,expert_guidance,expert_guidance_2,expert_guidance_3

docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset1.json --soft --rounds 5 --seed 42 --workers 2 \
  --heuristics before_training_soft,worker_guidance_simple_soft,worker_guidance_specific_soft,expert_guidance_soft

docker compose run --rm benchmark python evaluate.py \
  --task configs/dataset1.json --soft --buffer_size 1 --rounds 7 --seed 42 --workers 2 \
  --heuristics destacking_off,destacking_on
```

For the sensitivity run, use `jq` on the host to pass the modified task without editing the dataset.

```bash
jq '(.boxes[] | select(.softness == 0.9) | .softness) = 1.8' configs/dataset1.json | \
  docker compose run --rm -T benchmark python evaluate.py --task /dev/stdin \
    --soft --buffer_size 1 --rounds 7 --seed 42 --workers 2 \
    --heuristics destacking_off,destacking_on
```

## Historical archive

All 55 original text files are unchanged. The table links 16 dataset-labelled reports. The two soft columns have different seeds and recording settings. The files do not establish that every physical parameter or policy revision was identical. Keep them separate from the new runs.

| Task | Handcrafted | Mixed rigid comparison | Rigid prompts | Soft prompts | Soft with video |
| --- | --- | --- | --- | --- | --- |
| D1 | [baselines](DATA1_handcrafted.txt) | [combined](DATA-1-ALL%20HEURISTICS-ST.txt) | [rigid](DATA1-LLM-RIGIDeval__2026-02-09_18-02-13.txt) | [soft](DATA1-LLM-SOFTeval__2026-02-09_17-59-02.txt) | [recorded](dataset1_soft.txt) |
| D2 | [baselines](DATA2_handcrafted.txt) | [combined](DATA2-ALLHEURISTICS-ST.txt) | [rigid](DATA2-LLM-RIGIDeval__2026-02-09_18-05-22.txt) | [soft](DATA2-LLM-SOFTeval__2026-02-09_18-08-43.txt) | [recorded](dataset2_soft.txt) |
| D3 | [group](DATA3_except_for_fist_fit.txt) · [First Fit](DATA3_first_fit_only.txt) | [combined](DATA3-ALL-HEURISTICS-STABLE.txt) | [rigid](DATA3-LLM-RIGIDeval__2026-02-09_17-06-47.txt) | [soft](DATA3-LLM-SOFTeval__2026-02-09_17-51-10.txt) | [recorded](dataset3_soft.txt) |

Two additional records cover an [expert soft test](expert_soft_test_record.txt) and a [single-seed console run](lucky_number.txt). Use the policy names inside each report when a filename is ambiguous.

<details>
<summary>37 timestamped development reports, grouped by date and contact model</summary>

| Date | Mode | Runs (time links to the log, × gives requested rounds) |
| --- | --- | --- |
| 2026-01-23 | unknown | [16:53:40](eval__2026-01-23_16-53-40.txt) ×20 · [17:12:02](eval__2026-01-23_17-12-02.txt) ×10 · [17:17:57](eval__2026-01-23_17-17-57.txt) ×10 |
| 2026-01-23 | soft | [21:18:31](eval__2026-01-23_21-18-31.txt) ×20 · [21:21:41](eval__2026-01-23_21-21-41.txt) ×1 · [21:26:45](eval__2026-01-23_21-26-45.txt) ×1 · [21:27:35](eval__2026-01-23_21-27-35.txt) ×1 · [21:28:03](eval__2026-01-23_21-28-03.txt) ×1 · [23:38:06](eval__2026-01-23_23-38-06.txt) ×1 |
| 2026-01-23 | rigid | [21:22:30](eval__2026-01-23_21-22-30.txt) ×1 · [21:23:24](eval__2026-01-23_21-23-24.txt) ×1 · [21:26:29](eval__2026-01-23_21-26-29.txt) ×1 |
| 2026-02-05 | rigid | [15:00:10](eval__2026-02-05_15-00-10.txt) ×10 · [15:02:19](eval__2026-02-05_15-02-19.txt) ×10 · [15:05:07](eval__2026-02-05_15-05-07.txt) ×10 · [15:10:09](eval__2026-02-05_15-10-09.txt) ×10 · [15:13:52](eval__2026-02-05_15-13-52.txt) ×10 · [15:16:22](eval__2026-02-05_15-16-22.txt) ×5 · [15:40:36](eval__2026-02-05_15-40-36.txt) ×5 · [15:42:17](eval__2026-02-05_15-42-17.txt) ×5 · [15:43:37](eval__2026-02-05_15-43-37.txt) ×5 |
| 2026-02-09 | rigid | [14:37:20](eval__2026-02-09_14-37-20.txt) ×5 · [14:57:15](eval__2026-02-09_14-57-15.txt) ×5 · [15:22:06](eval__2026-02-09_15-22-06.txt) ×1 · [15:25:59](eval__2026-02-09_15-25-59.txt) ×1 · [15:36:10](eval__2026-02-09_15-36-10.txt) ×1 · [15:38:00](eval__2026-02-09_15-38-00.txt) ×1 · [15:39:36](eval__2026-02-09_15-39-36.txt) ×1 · [15:42:27](eval__2026-02-09_15-42-27.txt) ×1 · [16:46:08](eval__2026-02-09_16-46-08.txt) ×5 · [16:51:25](eval__2026-02-09_16-51-25.txt) ×5 · [17:23:38](eval__2026-02-09_17-23-38.txt) ×5 · [17:31:00](eval__2026-02-09_17-31-00.txt) ×5 · [17:35:24](eval__2026-02-09_17-35-24.txt) ×5 · [17:41:51](eval__2026-02-09_17-41-51.txt) ×5 · [17:45:29](eval__2026-02-09_17-45-29.txt) ×5 |
| 2026-02-09 | soft | [17:48:00](eval__2026-02-09_17-48-00.txt) ×5 |

</details>
