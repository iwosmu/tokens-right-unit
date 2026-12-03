# Pre-analysis: the b=0 expansion (occ-b0 / occ-b0-1p5b / costval16k)

Written and committed BEFORE any of the three jobs executed a measurement.
Predictions below are computed from artifacts that already exist (the 16k
accuracy matrix, the H100 calibration grid, the shell cost model) by
`scripts/b0_pair_predictions.py`; nothing in this file depends on the new
runs' data.

## What is being measured and why

Every reviewer pass — internal and external — made the same criticism: the
paper's directly-measured b=0 evidence is two pairs at n=15. This run widens
it to nine pairs (every pair the 16k shell-total frontier names) at n=50,
plus the 1.5B three-pair set at n=50, plus end-to-end cost validation of the
ten L≤16384 configs that job 5554099 never covered.

- `slurm/occ_b0_expand.slurm` — 7B, 4 pair-groups × 2 rotated rounds, n=50.
- `slurm/occ_b0_1p5b.slurm` — 1.5B, the three reported pairs, 2 rounds, n=50.
- `slurm/costval_16k.slurm` — 7B, `CONFIGS_16K`, n=15, protocol of 5554099.

## Analysis method, fixed in advance

Identical to the shipped `scripts/occ_validate_summary.py`: per problem,
wall-clock is the query window `t1 - t0`; window energy is the trapezoid
integral of this shard's own GPU (by UUID) over that window; marginal
subtracts the bracketing background-only baseline (at b=0: idle) power;
slot-share and dedicated coincide at b=0. Pair estimator: **paired by
problem, median over problems, 95% bootstrap CI over problems (2000
resamples)**, each round reported separately and pooled. Because the shell
model's ratio is a mean-profile quantity, the ratio of per-problem MEANS is
also reported next to it — the model comparison uses means, the paper's
headline style uses medians, and the two are never mixed in one sentence
(the Jul-27 audit incident was exactly a mean/median mix-up).

## Shell-model predictions (dedicated, b=0), computed 2026-07-27

`.venv/bin/python scripts/b0_pair_predictions.py`:

| frontier x | challenger y | T_y/T_x | E_y/E_x | acc x→y | group |
|---|---|---|---|---|---|
| (1,2048) | (32,1024) | 0.714 | 0.984 | .529→.693 | g1 |
| (1,8192) | (64,2048) | 0.862 | 1.305 | .815→.872 | g1 |
| (1,1024) | (32,512) | 0.603 | 0.841 | .251→.379 | g2 |
| (1,16384) | (8,4096) | 0.996 | 1.107 | .847→.885 | g2 |
| (1,4096) | (16,2048) | 0.927 | 1.140 | .721→.814 | g3 |
| (1,4096) | (64,1024) | 0.548 | 0.848 | .721→.733 | g3 |
| (4,16384) | (8,8192) | 0.900 | 0.943 | .925→.935 | g3 |
| (2,16384) | (4,8192) | 0.964 | 0.996 | .868→.912 | g4 |
| (2,16384) | (32,4096) | 0.927 | 1.193 | .868→.920 | g4 |

Known model biases that shape the quantitative expectation: measured
wall-clock error is 8.0% mean / 13.3% max per config (5554099); measured
energy is OVER-charged by the model, +27% mean / +50% max, and the
over-charge grows with width — so measured E ratios for wide-challenger
pairs should come out AT OR BELOW the predicted ratio (the n=15 run measured
(32,1024)/(1,2048) at 0.64 against the 0.98 prediction, consistent with this
bias). A measured ratio far ABOVE prediction is the surprising direction.

## Pre-registered outcomes

1. **Replication + divergence signature (good for the reframe).** The two
   energy-headline pairs replicate at n=50 (E-ratio CI below 1), and the
   divergence pairs — (1,8192)/(64,2048), (2,16384)/(32,4096), and more
   weakly (1,16384)/(8,4096) and (1,4096)/(16,2048) — show T-ratio < 1 with
   E-ratio > 1. Then the three-way split of token/seconds/Joules optima at
   b=0 is directly measured across the frontier, not modeled, and the paper
   says so.
2. **Headline replicates, divergence does not separate.** E-ratio CIs for
   the divergence pairs cover 1. The paper keeps the measured headline and
   reports the seconds/Joules distinction as model-derived with measured
   support only at the headline rows. No stronger claim.
3. **A headline pair fails to replicate at n=50** (E-ratio CI includes or
   exceeds 1). The n=15 result was noise-lucky; the paper's strongest
   directly-measured claim is retracted to whatever the n=50 interval
   supports, in both framings, and the failure is disclosed explicitly.
4. **The 16k cost validation fails** (wall-clock error on `CONFIGS_16K` far
   above the 13.3% max seen at L≤8192, or energy bias outside the
   documented envelope). Then Table 1's 16k rows rest on a model invalid at
   exactly the rows the Jul-25 regrid added; this is disclosed regardless of
   framing, and the 16k-dependent pairs above carry the same caveat.
5. **Third pair resolves** — (1,4096)/(16,2048) n=50 CI excludes 1 in either
   direction (model says 1.14, dearer). Whichever direction, it replaces the
   "unresolved at n=15" disclosure at 7B; the 1.5B job plays the same role
   at its scale.

Outcomes are not exclusive; each is reported on its own. No result from
these runs may be summarized with language stronger than the interval it
ships with.

---

## Outcome classification (appended 2026-07-27, after all three jobs)

Jobs 5563637 / 5563638 / 5563639 all COMPLETED (rc=0). Analysis:
`runs/occ_b0_expand/analysis_7b.log`, `analysis_1p5b.log`,
`runs/cost_validate/results.16k.5563638.jsonl` via
`scripts/costval_summary.py`. One deviation from the plan is disclosed
here: the pre-registered "ratio of per-problem means" was first
implemented as a ratio of per-problem *medians-of-rounds* (which for two
rounds returns the larger measurement and inflates skewed rows); it was
corrected to per-problem means / cluster bootstrap before any number
entered the paper, and both implementations are in git history.

- **Outcome 1 (replication): YES for the headline pairs.** 7B measured
  energy ratios 0.890 [0.811,0.987] and 0.646 [0.621,0.677]; 1.5B 0.864
  [0.799,0.946] and 0.700 [0.657,0.757]. All four below 1.
- **Outcome 2 (divergence pairs do not separate): YES — this is the
  operative outcome for the deep rows.** None of the pairs predicted
  Joules-dearer measured dearer (all CIs cover 1); measured ratios sit
  below predictions in 11/12 pairs. Per the pre-registration the paper
  claims the seconds/Joules distinction at model resolution on those
  rows. Unregistered but reported: at the headline row the distinction
  IS measured — (64,1024) misses the row's energy budget (1.090
  [0.997,1.209]) and costs +22.5% [+21.9,+23.0] over (32,1024).
- **Outcome 3 (headline fails): NO.**
- **Outcome 4 (16k validation fails): NO.** Wall 6.9% mean / 14.0% max
  (bias +6.8%, conservative); energy over-charge +20% mean / +40% max —
  inside the documented envelope.
- **Outcome 5 (third pair resolves): PARTIAL — resolves to parity.**
  0.97 [0.87,1.10] (7B), 1.01 [0.90,1.16] (1.5B); the 7B interval
  excludes the model's 1.14-dearer prediction. Reported as measured
  parity, not as a win in either direction.
