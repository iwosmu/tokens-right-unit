# Result: mixed-context batches against matched batches (mixed-context, J2)

Analysed 2026-12-01 with the pre-registered script, unchanged:
`python scripts/mixed_context_summary.py --dir runs/mixed_context --job 6481198 6481199 6481200 6481201 6481202 6481204 --server-dirs runs/mixed_context runs/calib_tail` → `summary.txt`.

## Run

- Layout: single-GPU jobs on shared H100 nodes, one GPU-round each (PREANALYSIS.md deviation 1), harness with the keep-alive fix (deviation 2). Commit 9bef4ae; each job verified PREANALYSIS.md sha256 daa7a7a7a15e81489bb4ff8b5a5f1a1236782aa60605df220ae3fdc9b9a6c7be before it started a server.
- Account hpc-tkajdanowicz-1763478893, partition lem-gpu-short. All six jobs COMPLETED, exit 0, DONE markers present, no transport error.

| model | GPU-round | job | node | GPU | elapsed |
|---|---|---|---|---|---|
| 7B | r0.g2 | 6481199 | r14-12 | GPU-afaba829 | 0:44:03 |
| 7B | r0.g3 | 6481200 | r14-9 | GPU-2fb5fced | 0:44:10 |
| 7B | r1.g0 | 6481201 | r10-6 | GPU-7bc6bde1 | 0:43:59 |
| 7B | r1.g1 | 6481202 | r14-7 | GPU-01cd4b12 | 0:44:05 |
| 1.5B | r0.g1 | 6481198 | r14-9 | GPU-d27696f1 | (shard inside the 1.5B calibration job) |
| 1.5B | r1.g3 | 6481204 | r14-12 | GPU-0e75033c | (shard inside the 1.5B calibration job) |

- sacct charge: the four 7B jobs 2.94 GPU-h. The 1.5B shards ran inside jobs 6481198 and 6481204 (1.33 GPU-h together with the 1.5B calibration, counted under J1).
- Void by deviation 2 (old harness, commit cd3adac): files with job id 6481140. They enter nothing below.
- Design as registered: batch 8, 32, 64; mean context 8192 tokens; matched against 4096:12288 (3x) and 1024:15360 (15x); 1024 new tokens; 10 repetitions per GPU-round, conditions interleaved inside a repetition.
- Validity: 7B 40 of 40 repetitions valid in every cell, 1.5B 20 of 20 (cache fraction, exact token counts and full batch all pass; 0 invalid).

## Ratios, mixed / matched at the same mean context

Ratio of means; 95% interval from the paired bootstrap stratified by GPU-round (10,000 resamples, seed 20261201). rho_step = time per decode step, rho_P = board power, rho_E = energy per step.

### 7B (primary)

| B | spread | rho_step | rho_P | rho_E |
|---|---|---|---|---|
| 8 | 3x | 1.0045 [1.0034, 1.0052] | 0.9963 [0.9953, 0.9973] | 1.0008 [0.9994, 1.0020] |
| 8 | 15x | 1.0020 [1.0000, 1.0049] | 0.9982 [0.9956, 0.9999] | 1.0002 [0.9988, 1.0014] |
| 32 | 3x | 1.0156 [1.0146, 1.0166] | 0.9896 [0.9887, 0.9905] | 1.0051 [1.0040, 1.0061] |
| 32 | 15x | 1.0110 [1.0096, 1.0124] | 0.9938 [0.9926, 0.9949] | 1.0047 [1.0035, 1.0059] |
| 64 | 3x | 0.9992 [0.9982, 1.0002] | 1.0023 [1.0004, 1.0042] | 1.0015 [0.9998, 1.0032] |
| 64 | 15x | 0.9980 [0.9973, 0.9986] | 1.0029 [1.0015, 1.0042] | 1.0009 [0.9997, 1.0021] |

Matched reference: step 10.30, 15.68, 23.26 ms and power 405.7, 528.0, 607.3 W at batch 8, 32, 64.

**7B, step time: outcome 1, equivalent within 2%** at every batch size and both spreads (largest deviation +1.6%, interval end 1.0166).
**7B, power: outcome 1, equivalent within 2%** at every batch size and both spreads (largest deviation −1.0%, interval end 0.9887).

### 1.5B (secondary)

| B | spread | rho_step | rho_P | rho_E |
|---|---|---|---|---|
| 8 | 3x | 1.0040 [1.0012, 1.0093] | 0.9998 [0.9977, 1.0019] | 1.0038 [1.0004, 1.0086] |
| 8 | 15x | 1.0028 [1.0022, 1.0033] | 0.9997 [0.9981, 1.0013] | 1.0025 [1.0008, 1.0042] |
| 32 | 3x | 1.0084 [1.0071, 1.0098] | 0.9938 [0.9930, 0.9947] | 1.0022 [1.0007, 1.0037] |
| 32 | 15x | **1.0362 [1.0341, 1.0385]** | **0.9739 [0.9729, 0.9749]** | 1.0092 [1.0072, 1.0112] |
| 64 | 3x | **1.0232 [1.0207, 1.0252]** | 0.9818 [0.9802, 0.9835] | 1.0046 [1.0027, 1.0064] |
| 64 | 15x | 1.0182 [1.0156, 1.0205] | 0.9874 [0.9850, 0.9900] | 1.0054 [1.0033, 1.0077] |

Matched reference: step 4.05, 7.05, 10.91 ms and power 349.8, 489.0, 574.5 W at batch 8, 32, 64.

**1.5B, step time: outcome 2, different by more than 2%.** Batch 32 at the 15x spread steps 3.6% slower [3.4, 3.9]; batch 64 at the 3x spread 2.3% slower [2.1, 2.5]. Batch 64 at 15x is bounded at 2.1%; the other three cells are equivalent within 2%.
**1.5B, power: outcome 2, different by more than 2%.** Batch 32 at the 15x spread draws 2.6% less power [2.5, 2.7]. The other five cells are equivalent within 2%.
The two spreads fall in different outcomes at batch 32 (3x equivalent, 15x different) and both are stated, as registered.

## Checks

- The engine-side step ratio from the scheduler log agrees with the client-side ratio in every cell (largest difference 0.3 points: 1.5B batch 64, 3x, 1.0260 against 1.0232).
- The untrimmed-window power ratio agrees with the trimmed one within 0.3 points in every cell.
- The four 7B GPU-rounds agree: the per-round ratios differ by at most 0.7 points in step time and 0.8 in power.

## Predictions against the result

- The in-situ models predict 1.000 for both ratios in every cell. Measured deviations: 7B up to +1.6% (step) and −1.0% (power); 1.5B up to +3.6% and −2.6%.
- Mine: rho_step between 0.99 and 1.03: holds for the 7B and for five of six 1.5B cells (one is 1.036). rho_P between 0.99 and 1.01: holds for five of six 7B cells (one is 0.9896) and fails for three 1.5B cells (0.974 to 0.987). Outcome 1 for the 7B in both units (predicted at about 60% and 80%): occurred. Outcome 2 (predicted at about 10%): occurred for the 1.5B, the secondary model.

## Reading (description; no decision rule)

- Where step time rises, power falls by nearly the same fraction. Energy per step is within 0.6% of the matched batch in every 7B cell and within 1.2% in every 1.5B cell (largest interval end 1.0112). For energy accounting, mean-context pricing of a mixed batch is accurate to about 1% in both models.
- For latency, a mixed batch is at most 1.6% slower on the 7B and at most 3.6% slower on the 1.5B.
- The deviation is not monotone in the spread: on the 7B at batch 32 the 3x spread deviates more than the 15x spread, and on the 1.5B at batch 64 likewise. At batch 64 on the 7B the mixed batch is 0.1 to 0.2% faster. I have no mechanism for this pattern and did not look for one.

## What this changes for the paper

Sentence at main.tex l.558-563: "...so to first order a mixed batch steps like a matched batch at its mean context, and the crossing appeared where predicted. The power side of that approximation is unchecked."

- By the registered mapping, outcome 1 in both units on the 7B gives: "a mixed batch steps and draws power like a matched batch at its mean context, within 2% (measured at batch 8, 32 and 64, spreads up to 15x)". This holds for the 7B.
- For the 1.5B the sentence must state the measured excess: steps up to 3.6% slower and power up to 2.6% lower at batch 32 to 64, with energy per step within 1.2%.
- "The power side of that approximation is unchecked" is no longer true and should go.
