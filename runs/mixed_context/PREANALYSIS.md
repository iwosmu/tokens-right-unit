# Pre-analysis: mixed-context batches against matched batches (mixed-context, J2)

Written 2026-12-01, BEFORE any measurement. The job records this file's
sha256 before it starts a server (`code_sha256.<job>.txt`) and refuses to run
if it differs from the sha256 passed at submission.

## The question

The cost model prices a decode batch by its size and its mean context, and
its calibration grid holds only matched batches (every stream at the same
context). Reviewer stuC (Q3) asked about mixed-context batches. The posted
response says: "Matched-batch step time is linear in context (within 1% at 6
of 7 batch sizes) and attention cost adds per stream, so a mixed batch steps
like a matched one at its mean context; the error is that mean's gap to the
foreground's (power unchecked)." Neither half was measured directly: the
step-time claim is an inference from matched cells, and the power was not
checked. This run measures both.

## Design

- Same node allocation as the calibration tail (J1),
  `slurm/calib_tail_mixed.slurm`; harness `harness/mixed_context.py`; SGLang
  with the shipped calibration's server flags.
- Primary model DeepSeek-R1-Distill-Qwen-7B on four GPU-rounds (two GPUs in
  round 0, the other two in round 1). Secondary: the 1.5B, same design, on
  the 1.5B calibration shard after its cells (two GPU-rounds).
- Batch sizes B = 8, 32, 64 (64 is the configured CUDA-graph limit and the
  top of the paper's occupancy grid).
- Conditions, all with a mean prompt of 8192 tokens per stream:
  - matched: B prompts of exactly 8192 tokens;
  - mixed 3x: B/2 prompts of 4096 tokens and B/2 of 12288;
  - mixed 15x: B/2 prompts of 1024 tokens and B/2 of 15360.
  Prompts are token-exact (random words with a unique nonce first, tokenized
  client-side, cut to length, sent as `input_ids`). Every stream generates
  exactly 1024 tokens (`ignore_eos`, temperature 1.0), so the three
  conditions hold the same number of streams and the same resident KV
  tokens at every decode step.
- Per (B, condition, repetition): PRIME, the B prompts with 1 new token (the
  prefill happens here and the prompt KV stays in the radix cache); 1 s
  pause; MEASURE, the same B prompts with 1024 new tokens. The measured
  window holds decode only (cache hit fraction about 1).
- 10 repetitions per (B, condition) per GPU-round. Within a repetition the
  three conditions run in a seeded random order; 2 s guard between cells;
  one discarded warm-up cell per batch size.
- Power: NVML board power of the shard's own GPU by UUID at 20 Hz
  (`harness/gpu_power.py`), raw series kept; node-level energy log as a
  cross-check.
- A 1-GPU smoke job (B = 8, mean 2048 tokens, spread 1024:3072, 128 new
  tokens, 2 repetitions; output in `runs/mixed_context_smoke`) checks the
  pipeline. Its rows are never analysed. The summary script is debugged on
  its output and committed before the measurement job, which records its
  sha256.

## Estimands

Per repetition and condition: step_ms = measured wall-clock / 1024; P = mean
board power over the measured window minus its first 1.0 s (NVML averaging
lag); e = step_ms x P (energy per decode step).

For each model, batch size and spread (3x, 15x):

- rho_step = mean step_ms(mixed) / mean step_ms(matched),
- rho_P = mean P(mixed) / mean P(matched),
- rho_E = mean e(mixed) / mean e(matched),

means over all repetitions of all GPU-rounds, equal weight per repetition.

## Analysis, fixed in advance

`python scripts/mixed_context_summary.py --dir runs/mixed_context --job <job>`.

- 95% interval: paired, stratified bootstrap. Repetitions are resampled with
  replacement within each GPU-round (a repetition carries its three
  conditions together), 10,000 resamples, seed 20261201, percentile
  interval.
- Reported next to the pooled value: the ratio per GPU-round and its range;
  the engine-side step ratio (scheduler `gen throughput` on decode lines at
  `#running-req` = B inside the measured windows); the untrimmed-window
  power ratio.
- Validity, fixed now: a repetition is used only if, for all three
  conditions, the cache hit fraction is at least 0.99, every stream
  generated 1024 tokens, the prompt token counts are exact, and the peak
  running-request count equals B. Invalid repetitions are counted and
  reported; none is dropped for its value. Warm-up cells are excluded.
- No multiplicity adjustment over the 3 batch sizes x 2 spreads x 3 ratios;
  intervals are unadjusted 95% intervals and named so.

## Decision rule (per model; step and power separately)

Equivalence margin 2% (the matched-batch linearity check held within 1%;
the in-situ step model's residual spread is about 1.6%).

1. EQUIVALENT WITHIN 2%: for every batch size and both spreads, the 95%
   interval of the ratio lies inside [0.98, 1.02].
2. DIFFERENT BY MORE THAN 2%: some cell's interval lies wholly outside
   [0.98, 1.02]. The cell, the sign and the size are reported, and the
   paper's sentence states the measured deviation.
3. Otherwise: bounded by the widest interval end. The paper may say "within
   x%", with x the largest |interval end − 1| over the cells.

Whichever outcome occurs is reported. The 15x spread is the stress case; if
the two spreads fall in different outcomes, both are stated.

## Predictions

The in-situ step and power models depend on the batch only through the
number of streams and the total resident tokens, so they predict
rho_step = rho_P = 1.000 for every cell.

Mine: rho_step between 0.99 and 1.03 (ragged batches may cost the paged
attention kernel a little; no reason for them to be cheaper); rho_P between
0.99 and 1.01. Outcome 1 for step time: about 60% (7B, both spreads).
Outcome 1 for power: about 80%. Outcome 2 in either unit: about 10%.

## What each outcome changes in the paper

The Section 3 sentence on mixed-context batches (and the stuC response's
"(power unchecked)"):

- Outcome 1 in both units: "a mixed batch steps and draws power like a
  matched batch at its mean context, within 2% (measured at batch 8, 32 and
  64, spreads up to 15x)".
- Outcome 3: the same sentence with the measured bound.
- Outcome 2: the sentence states the measured excess and its sign, and the
  mean-context pricing is listed as an approximation with that error.

## Cost

Inside the J1 node allocation (see `runs/calib_tail/PREANALYSIS.md`): the
7B mixed-context shards take about 41 min per round and do not lengthen the
job. About 7.3 GPU-h for J1 and J2 together.

## Deviation 1 (2026-12-01 15:00 CET, before any measurement row): split layout

Nothing above this line is changed. The whole-node job 6480341 never
started. The coordinator asked for an earlier start (no 4xH100 node was
free), provided the measurement is not weakened.

What changes (node sharing and job layout only):

- Each shard runs as its own single-GPU job on a non-exclusive node
  (`slurm/split_1gpu.slurm` running `slurm/calib_tail_mixed.slurm` with
  `SPLIT_ROLE`, `SPLIT_RND`, `SPLIT_GIDX`): four 7B jobs (the four
  GPU-rounds) and, for the 1.5B, the second half of the two 1.5B
  calibration jobs, as before. The whole-node job is cancelled as soon as
  SLURM has accepted the split jobs.
- The other GPUs of a node now run other users' jobs, not this job's other
  shards.
- "Each physical GPU once" for the 7B is kept by construction: the four 7B
  jobs may only run on four disjoint sets of nodes (node number modulo 4,
  `--exclude`), so no two of them can share a GPU.
- Each job records how many jobs and GPUs its node held at start and end
  and writes a `DONE.*` marker. The summary script takes several job ids.

What does not change: batch sizes, conditions, prompt construction, seeds
(shard r0.g2, r0.g3, r1.g0, r1.g1 keep seeds 2, 3, 10, 11; the 1.5B shards
100 and 101), repetitions, the random condition order within a repetition,
the estimands, the bootstrap stratified by GPU-round, the validity rules,
the decision rule and the predictions.

Why this does not weaken the measurement: every estimand is a ratio of
mixed to matched cells that run interleaved, in random order, within one
repetition on one GPU and one server. A change in neighbour load during a
shard adds noise to single cells; it cannot favour one condition.

Cost: see `runs/calib_tail/PREANALYSIS.md`, deviation 1.

## Deviation 2 (2026-12-01 15:25 CET): transport defect, void shards, client fix

Nothing above this line is changed.

What happened: the first split job of the calibration run (6481135, 7B,
round 0) died with `httpx.ReadError` in its fourth cell, (256, 512),
repetition 2. Cause: the client's pool kept idle connections for 5 s
(httpx default) and the server closes idle connections after 5 s (uvicorn,
set by SGLang). A connection whose idle time crossed 5 s while a pass was
being dispatched was reused in the instant the server closed it. Every cell
whose prefill pass plus dispatch takes more than 5 s is exposed in every
repetition, so that harness could not have completed a shard in either
layout. I cancelled the other seven jobs of this layout at once: 6481136
(1.5B calibration, round 0, 3 min into its run), 6481140 (7B mixed-context
r1.g1, 6 min into its run) and five that had not started.

Fixed now, before any row of these runs is analysed:

- **Void shards.** The three shards that ran with the harness of commit
  cd3adac (6481135, 6481136, 6481140) are void as a whole. Their files stay
  in the run directory under their job ids and enter no analysis, table or
  grid. The reason is the harness version, not a value: I have seen only the
  progress lines of 6481135 (3 completed 7B cells) and no row of the other
  two. All eight shards are run again with the fixed harness, same cells,
  seeds, labels and node sets.
- **Client fix.** `keepalive_expiry=2.0` s in the client pool of
  `harness/calibrate_tail.py` and `harness/mixed_context.py`: an idle
  connection is dropped by the client 3 s before the server would close it.
  The pool stays uncapped (b962d8a). A request on a new local connection
  costs well under a millisecond; requests, prompts, windows and all
  quantities are unchanged.
- The validity rule "a shard that did not finish contributes the cells it
  completed" stays in force for shards run with the fixed harness. If the
  same transport error occurs again, the run stops and the coordinator is
  asked (two-error rule of the brief).
- Smoke of the fix: the 1-GPU smoke is pointed at cells that expose the
  defect (7B (256, 512), (512, 512), (512, 2048), 2 repetitions; mixed
  B = 64 at mean 8192, spread 1024:15360, 256 new tokens, 2 repetitions).
  Its rows are not analysed, but I will have seen them; the result file
  lists every cell seen in a smoke.

## Outcome (2026-12-01, after the data; nothing above was changed)

All six GPU-rounds completed with the fixed harness (7B: jobs 6481199,
6481200, 6481201, 6481202; 1.5B: 6481198, 6481204); every repetition valid.

- 7B (primary): outcome 1 for step time and outcome 1 for power. Largest
  deviations +1.6% (step, batch 32, 3x) and −1.0% (power, same cell).
- 1.5B (secondary): outcome 2 for step time (batch 32 at 15x: +3.6%
  [3.4, 3.9]; batch 64 at 3x: +2.3% [2.1, 2.5]) and outcome 2 for power
  (batch 32 at 15x: −2.6% [2.5, 2.7]).
- Energy per step: within 0.6% (7B) and 1.2% (1.5B) in every cell.

Numbers and tables: `RESULT.md`.
