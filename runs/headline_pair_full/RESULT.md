# Result: headline pair on MATH-500 problems 50-499 (hl-pair)

Job 6170083, node r16-8 (4x H100), 2026-10-27 07:33:55-11:31:47 CET,
COMPLETED, exit 0, `DONE headline_pair_full rc=0`. Pre-registered in
`PREANALYSIS.md` (sha256 c6bb28b3, recorded by the job).

## Outcome

**R = E(64,1024) / E(1,2048) = 0.981, 95% CI [0.957, 1.009].**

The interval covers 1. By the decision rule this is **outcome 3:
unresolved**. The hardware does not show whether (64,1024) fits the
token pick's energy budget at the (1,2048) row.

## Data

- 450 problems (50-499) x 3 configs x 2 rounds = 2700 measurements.
  No missing cell, no duplicate, no error row. All 8 results files end
  with SHARD_DONE; the energy log has its footer.
- Every problem was measured on two physical GPUs (round 1 rotated
  blocks by two, checked by GPU UUID). All three configs of a problem
  ran on the same GPU within a round.

## Primary (pre-registered estimator)

`scripts/occ_b0_summary.py --dir runs/headline_pair_full --job 6170083
--preset hl3` (sha256 aff2cf3a, unchanged since ad236f0). Ratio of
per-problem means of E_window, both rounds pooled, 95% cluster bootstrap
over problems (2000 resamples).

| | R | 95% CI |
|---|---|---|
| pooled, n=450 | 0.981 | [0.957, 1.009] |
| round 0 | 0.974 | [0.945, 1.007] |
| round 1 | 0.989 | [0.959, 1.023] |

## Secondaries (not part of the decision rule)

Ratios of per-problem means, pooled, n=450 unless stated.

| quantity | value | 95% CI | predicted |
|---|---|---|---|
| R on all 500 problems (0-49 from job 5563637, 50-499 from this job) | 0.991 | [0.967, 1.017] | |
| R on problems 0-49 only (job 5563637, recomputed) | 1.090 | [0.997, 1.209] | matches PREANALYSIS |
| T(64,1024) / T(1,2048) | 0.754 | [0.735, 0.775] | 0.79-0.84 |
| E(32,1024) / E(1,2048) | 0.798 | [0.778, 0.821] | < 1 |
| E(64,1024) / E(32,1024) | 1.230 | [1.228, 1.232] | > 1 |

Paired median ratios (paper style), reported separately, pooled:
R 0.788 [0.786, 0.792]; T(64,1024)/T(1,2048) 0.604 [0.603, 0.605];
E(32,1024)/E(1,2048) 0.640 [0.638, 0.643]; E(64,1024)/E(32,1024)
1.231 [1.230, 1.232]. On all 500 problems: R 0.789 [0.787, 0.792].

Medians per config (n=900 each): wall 16.58 s (1,2048), 9.15 s
(32,1024), 9.94 s (64,1024); E_window 6.025, 3.841, 4.757 kJ.

## Against the prediction

The best guess was R ~ 1.05 with a CI half-width of about +/-0.035.
The point estimate is lower (0.981) and the interval is narrower
(about +/-0.026). Under the predicted R, outcome 1 had roughly 80%
probability; it did not occur. The two other energy ratios fall on the
predicted sides. T(64,1024)/T(1,2048) is below the predicted range.

## Anything odd

- Paired medians are far below the means (R: 0.788 vs 0.981) and their
  intervals are very narrow. This suggests a skewed per-problem ratio
  distribution, possibly many problems hitting the same length cap in
  both configs. Not yet examined; deferred until after the rebuttal.
- GPU clocks could not be locked (no root on WCSS); actual clocks are
  recorded in `gpu_state.6170083.txt` and the energy log, as in earlier
  runs.
- JIT kernels were built with module CUDA 12.8 instead of the July
  system CUDA 13 (see the 2026-10-27 addendum in PREANALYSIS.md).

## Cost

GPU-h from sacct elapsed x allocated GPUs: this job 15.86; failed jobs
6167479 0.05 and 6168811 0.17; probe 6170053 0.01; smoke test 6170061
0.03. Total for the task: 16.1 GPU-h (cap 30). One of three allowed
full-node submissions used.

## Files

Raw data is in `wcss:aaai27/repo/runs/headline_pair_full/` (`*.6170083.*`,
`summary.6170083.txt`, `secondary_all500.6170083.txt`). The copy back to
this machine is pending (WCSS login node unreachable at 12:06 CET).
