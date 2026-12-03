# Pre-analysis: the calibration tail, re-measured with the fixed client (calib-tail, J1)

Written 2026-12-01, BEFORE any re-measurement. The job records this file's
sha256 before it starts a server (`code_sha256.<job>.txt`) and refuses to run
if it differs from the sha256 passed at submission. The in-situ predictions
(`predictions.insitu.json`, `predictions.insitu.txt`) were generated and
committed with this file, before the 1-GPU smoke job, which is the first job
to send more than 100 concurrent requests.

## The question

The shipped H100 calibration grids (`runs/calib_h100_7b`, job 5477686;
`runs/calib_h100_1p5b`, job 5478950) have two known defects (supplement
BUGS.md, post-deadline section; commit b962d8a):

1. Rows at nominal batch 128/256/512 ran as waves of 100 requests (httpx
   pool cap), so they did not measure the engine at those batch sizes.
2. `mean_w` is the mean board power over a window that holds the measured
   batch's prefill as well as its decode.

In September the tail rows were replaced by an in-situ model fitted on
scheduler logs (`../next/insitu`), and the paper's by-load analysis was
audited on that patched grid (`runs/insitu_audit`). The tail itself was never
re-measured. This run measures it, tests the in-situ prediction cell by
cell, and reruns the audit on measured rows.

Established from the shipped logs before this run (no new data): the grid's
ctx labels are WORD counts. The resident tokens per stream are 760 / 2550 /
9718 / 38392 for labels 512 / 2048 / 8192 / 32768. The pipeline's KV filter
(`scripts/rank_reversal_load.py`, batch*(label+gen) <= kv_budget) uses the
labels. So two 7B cells that the pipeline keeps cannot be held by the engine
at the real token count: (512, 2048) needs 1.37M tokens and (128, 8192)
1.26M against a pool of 1,201,907; the engine can hold about 448 and 122 of
those requests. For the same reason the shipped 7B rows at (32, 32768) and
(64, 32768) ran at 31 streams (scheduler log of job 5477686). This run does
not change the labels or the filter; it reports what the engine does.

## Design

- One exclusive 4xH100 node, shared with the mixed-context run (J2,
  `runs/mixed_context/PREANALYSIS.md`), `slurm/calib_tail_mixed.slurm`. Two
  rounds; round 1 moves each role two GPUs over, so every cell is measured
  on two physical GPUs. Server flags as in `slurm/calibrate.slurm`
  (`--mem-fraction-static 0.85 --cuda-graph-max-bs 64 --tp 1`), one server
  per GPU. Difference from the shipped calibration: there one GPU worked and
  three idled; here all four work. Power is read per GPU by UUID; the
  node-level energy log records throttle reasons and enforced limits.
- Harness `harness/calibrate_tail.py`. Prompt construction and request body
  are imported from the shipped `harness/calibrate.py` (word prompts, a
  unique nonce first, temperature 1.0, `ignore_eos`, 256 new tokens), with
  the uncapped pool of b962d8a. Five repetitions per cell per GPU. Per
  repetition:
  1. B fresh prompts, 1 new token: `prefill_s` (shipped).
  2. B fresh prompts, 256 new tokens: the shipped row. `decode_s` = wall
     minus `prefill_s`; `decode_tok_s`; `mean_w` over the whole request window
     (prefill + decode). This is the OLD window definition.
  3. The same B prompts again, 256 new tokens. The prompt prefix comes from
     the radix cache, so the window holds decode only: `replay_tok_s`, and
     `replay_w` = mean board power over the window minus its first 1.0 s
     (NVML averaging lag). This is the DECODE-ONLY window definition.
- Cells. "tail": every shipped cell with batch >= 128 that the pipeline's KV
  filter admits (7B: 7 cells; 1.5B: 8 cells). "feasible": for the two 7B
  cells that cannot hold their nominal batch, the same context at a batch
  that fits, (416, 2048) and (112, 8192). "anchor": batch 16 and 64 at ctx
  512 / 2048 / 8192, cells the shipped grid measured cleanly; they show
  node, driver and day drift between July and now. ctx 32768 is not
  measured: the pipeline drops its batch >= 128 cells.
- Achieved engine batch: `#running-req` and `#queue-req` of the SGLang
  scheduler's "Decode batch" lines inside each repetition's windows (server
  log, 1 s stamps), and a 5 Hz client-side poll of the running-request
  gauge. A cell HOLDS its nominal batch if the scheduler log shows
  `#running-req` equal to the nominal batch in every repetition.
- A 1-GPU smoke job (`SMOKE=1`: 7B cells (16,512) and (128,512), 2
  repetitions; 1.5B cell (128,512), 2 repetitions; output in
  `runs/calib_tail_smoke`) checks the pipeline. Its rows are never analysed.
  The summary scripts are debugged on its output and committed before the
  measurement job, which records their sha256.

## Quantities per cell (10 repetitions: 5 per GPU, 2 GPUs)

Point value = median over the 10 repetitions; next to it the minimum and
maximum, and the two per-GPU medians.

- R_old: `decode_tok_s`, the shipped definition (client side).
- R_dec: `replay_tok_s`, decode-only (client side).
- R_eng: the scheduler's own `gen throughput` over pure decode windows (the
  previous line is also a decode line with the same running count, no
  prefill between) at `#running-req` = nominal batch, steps 2 and 3. This is
  the kind of measurement the in-situ field was fitted on.
- P_old: `mean_w` (old window). P_dec: `replay_w` (decode-only window).

## Predictions of the in-situ field (`scripts/calib_tail_predict.py`)

Rate = aggregate tok/s at the cell's batch and resident tokens; power =
steady decode board power. "Reference fit" is the fit the September patched
grid used for that model: calibration-only for the 7B, all-source for the
1.5B. The other fit is shown next to it. The 1.5B fits saw no batch above
100, and its calibration-only fit has a negative per-sequence coefficient
(151k tok/s at batch 512): for the 1.5B every tail number is an
extrapolation, and the calibration-only column is not a credible one.

7B (KV pool 1,201,907 tokens):

| batch | ctx | role | resident tok/stream | fits KV | shipped tok/s | shipped W | in-situ tok/s (reference) | in-situ tok/s (other fit) | in-situ W | reference / shipped rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 512 | tail | 760 | yes | 5829.6 | 545.4 | 9749 | 10377 | 589 | 1.67 |
| 256 | 512 | tail | 760 | yes | 7062.5 | 557.5 | 15513 | 15986 | 689 | 2.20 |
| 512 | 512 | tail | 760 | yes | 6481.4 | 528.9 | 22024 | 21907 | 689 | 3.40 |
| 128 | 2048 | tail | 2550 | yes | 4525 | 609.1 | 6771 | 7070 | 620 | 1.50 |
| 256 | 2048 | tail | 2550 | yes | 5229.9 | 621.1 | 9127 | 9292 | 689 | 1.75 |
| 416 | 2048 | feasible | 2550 | yes | - | - | 10537 | 10569 | 689 | - |
| 512 | 2048 | tail | 2550 | NO, max 448 | 4930.3 | 613 | 11049 | 11023 | 689 | 2.24 |
| 112 | 8192 | feasible | 9718 | yes | - | - | 2949 | 3016 | 649 | - |
| 128 | 8192 | tail | 9718 | NO, max 122 | 2409.2 | 663 | 3046 | 3107 | 657 | 1.26 |

At the batch the engine can hold: (448, 2048) 10,726 tok/s, 689 W;
(122, 8192) 3,012 tok/s, 654 W.

1.5B (KV pool 2,809,830 tokens):

| batch | ctx | role | resident tok/stream | fits KV | shipped tok/s | shipped W | in-situ tok/s (reference) | in-situ tok/s (other fit) | in-situ W | reference / shipped rate |
|---|---|---|---|---|---|---|---|---|---|---|
| 128 | 512 | tail | 761 | yes | 10650.8 | 399.6 | 15623 | 23121 | 400 | 1.47 |
| 256 | 512 | tail | 761 | yes | 11499.1 | 390.4 | 24210 | 53143 | 400 | 2.11 |
| 512 | 512 | tail | 761 | yes | 10135.2 | 351.9 | 33384 | 151503 | 490 | 3.29 |
| 128 | 2048 | tail | 2552 | yes | 9818.8 | 553.5 | 11452 | 14187 | 473 | 1.17 |
| 256 | 2048 | tail | 2552 | yes | 10893.9 | 551.2 | 15476 | 21713 | 493 | 1.42 |
| 512 | 2048 | tail | 2552 | yes | 9654.8 | 522.1 | 18773 | 29552 | 569 | 1.94 |
| 128 | 8192 | tail | 9719 | yes | 5154.2 | 643.1 | 5537 | 5572 | 576 | 1.07 |
| 256 | 8192 | tail | 9719 | yes | 5533 | 649.8 | 6333 | 6450 | 599 | 1.14 |

Anchors (shipped → in-situ reference rate, shipped `mean_w` → in-situ decode
power). 7B: (16,512) 1770.9 → 1842, 447.9 → 405 W; (64,512) 6032.3 → 6433, 579.3 → 498 W; (16,2048) 1617.6 → 1701, 531.3 → 427 W; (64,2048) 4727.8 → 4986, 621.4 → 540 W; (16,8192) 1249.7 → 1301, 607.1 → 488 W; (64,8192) 2549.6 → 2624, 672.5 → 609 W. 1.5B: (16,512) 4267.1 → 5022, 330.5 → 314 W; (64,512) 14071.8 → 15690, 460.1 → 400 W; (16,2048) 3836.5 → 4496, 448.3 → 352 W; (64,2048) 10532.7 → 11488, 589.7 → 473 W; (16,8192) 2793.4 → 3167, 573.5 → 446 W; (64,8192) 5368.1 → 5545, 648.4 → 576 W.

The in-situ rate is a pure decode-step rate. At the clean 7B cells the
shipped `decode_tok_s` is 3-7% below it (request turnover is inside
`decode_s`). So R_eng is the like-for-like comparison for the in-situ rate;
R_old and R_dec are expected a few percent below R_eng.

My predictions:

- 7B: every tail and feasible cell that holds its nominal batch has R_eng
  within 5% of the reference prediction (about 85%), and P_dec within 20 W
  of the in-situ power or at the board limit (about 75%). (512, 2048) and
  (128, 8192) do not hold their nominal batch (about 95%).
- 7B: R_old(measured) / R_old(shipped) is above 1.3 at every tail cell that
  holds its batch (about 95%).
- 1.5B: measured rates exceed the shipped tail rows at ctx 512 and 2048
  (about 90%). The all-source prediction is off by more than 5% in at least
  one cell (about 70%); past the CUDA-graph limit of 64 the per-step cost of
  this small model is not known from data above batch 100.
- P_dec is below P_old in every cell with a long prefill (about 90%).

## Decision rule

1. T1, wave defect. For each tail cell that holds its nominal batch, report
   R_old(measured) / R_old(shipped). The defect is confirmed on hardware for
   a cell if the minimum over repetitions of R_old(measured) exceeds the
   shipped median.
2. T2, in-situ tail. A cell PASSES if R_eng is within 5% of the reference
   in-situ rate AND P_dec is within 20 W of the in-situ power (a cell with
   both at or above 680 W passes on power). Per model: outcome A, every
   tail and feasible cell that holds its batch passes: the September in-situ
   tail is confirmed by measurement. Outcome B, at least one cell fails: the
   failing cells and their errors are listed, and the camera-ready uses the
   measured rows, not the model, there.
3. T3, the by-load audit (`scripts/calib_tail_audit.py`, which runs the
   committed `scripts/reversal_ci.py` with the settings that reproduce
   `runs/insitu_audit/*.baseline.propshare.csv` byte for byte: 16k accuracy
   matrix, shell cost model, slot-share attribution, b in
   {0,1,2,4,8,16,32,64}). Grids:
   - M1 (primary): the shipped grid with every tail row replaced by the 10
     measured rows in the shipped definition (`decode_tok_s`, `mean_w`).
     A tail cell that does not hold its nominal batch gets the reference
     in-situ model rows instead (as in September) and is flagged.
   - M2 (secondary): decode power everywhere. The September
     `tailpatched_power` grid (in-situ decode power in every batch <= 64
     row) with its tail rows replaced by the measured decode-only rows
     (`replay_tok_s`, `replay_w`).
   Reported, per model, against the shipped baseline and against the
   September tail-patched audit: the significance count k/n in every
   (b, unit) cell, and every frontier row whose challenger differs.
   "A significance count changes" = any (b, unit) count differs from the
   shipped baseline. "A frontier pick changes" = any (b, unit, token row)
   challenger differs, appears or disappears. Both are stated plainly
   whichever way they fall. Prediction: M1 repeats the September
   tail-patched audit (counts unchanged except 1.5B b = 64 latency 9/10 →
   10/10; picks change only in latency rows at b >= 32 for the 7B and
   b >= 16 for the 1.5B, all toward wider configurations), about 70% for the
   7B and about 45% for the 1.5B.
4. Anchors. If the median over anchor cells of R_old(measured) /
   R_old(shipped) differs from 1 by more than 5% for a model, the result
   file says that node, driver or day moved the level, and shows the tail
   ratios divided by the anchor ratio of the same ctx next to the raw ones.

Validity rules, fixed now: a repetition is dropped only if the harness
marked it degenerate (as the shipped harness does) or if step 3's cache hit
fraction is below 0.95 (then only its decode-only values are dropped). A
shard that did not finish (`SHARD_DONE` missing) contributes the cells it
completed; the result file says which cells have fewer than 10 repetitions.
No published number is changed; differences are reported.

## Cost

Two rounds of about 50 min (the 7B calibration shard is the longest) plus
two server starts: about 1.8 h wall-clock, about 7.3 GPU-h for J1 and J2
together on one exclusive 4xH100 node (account
hpc-tkajdanowicz-1763478893). Hard limit 2:30 h = 10 GPU-h. Smoke job: one
GPU, about 15 min, about 0.25 GPU-h.

## Addendum 1 (2026-12-01, after the 1-GPU smoke job 6480017, before the measurement job)

Nothing above this line is changed. No row of the measurement job exists yet.
The smoke ran 2 repetitions of the 7B cells (16, 512) and (128, 512) and of
the 1.5B cell (128, 512) on one GPU (`runs/calib_tail_smoke`). Its rows are
not analysed, but I have seen them, so this addendum says what they showed.

What the smoke showed about the measurement:

1. In step 3 the B requests with cached prompts are admitted one at a time:
   one 1-token prefill batch per request, about 8 ms each (scheduler log),
   about 1 s for 128 requests. So the replay window is not a decode-only
   window, and `replay_tok_s` is not a decode rate (7B (128, 512): 7,510
   tok/s, against 9,490 in the shipped definition).
2. NVML board power (`nvmlDeviceGetPowerUsage`) is a moving average over
   about 1 s: after a load step it ramps for 1 s. NVML instant power (field
   186, recorded in the same 20 Hz series) follows a load step within one
   sample.
3. The engine's running-request gauge is refreshed only at scheduler log
   points (each prefill batch, and every 40 decode steps).
4. For the 1.5B, decode is fast against the request arrival rate, so the
   streams of one batch start and finish staggered; the running count is at
   the nominal batch only for the middle part of a window.

Changes, fixed now:

- **P_dec is redefined.** Per repetition: the mean NVML instant power over
  the samples that lie between two consecutive 5 Hz polls of the
  running-request gauge that both read the nominal batch with an empty
  queue, inside the request windows of steps 2 and 3. A repetition with
  fewer than 8 such samples (0.4 s) has no P_dec. Cell value = median over
  repetitions. Because of item 3 this window can hold up to 40 decode steps
  after the first stream finished. The first definition (`replay_w`) is
  still printed, as "P_replay (first def.)".
- T2's power criterion uses the redefined P_dec. T2's thresholds, T1, the
  M1 audit and the anchor rule are unchanged.
- **M2 tail rows** use the rate in the shipped definition (`decode_tok_s`,
  as M1) and the redefined P_dec as power, not `replay_tok_s` and
  `replay_w`.
- R_dec (`replay_tok_s`) stays in the table as registered. It is a replay
  rate that includes admission; no rule uses it.
- Known limit: a 1.5B cell whose decode lasts under about 1 s (the batch-16
  anchors) may have no P_dec.
- The summary scripts (`scripts/calib_tail_summary.py`,
  `scripts/sglang_log.py`, `scripts/calib_tail_audit.py`) are committed with
  this addendum; the measurement job records their sha256.

Smoke values under both definitions, for the record (2 repetitions, one
GPU): 7B (16, 512): P_dec 396 W redefined, 395 W first definition, in-situ
405 W. 7B (128, 512): 550 W redefined, 518 W first, in-situ 589 W;
R_eng 10,396 tok/s against in-situ 9,749 (ratio 1.066). 1.5B (128, 512):
359 W redefined, 310 W first, in-situ 400 W; R_eng 17,575 tok/s against
in-situ 15,623 (ratio 1.125). Under either definition both batch-128 smoke
cells miss the in-situ power by more than 20 W, and both miss the rate by
more than 5%. The redefinition is made because the first window holds
admission and averaging lag; it does not move a smoke cell across a T2
threshold.

The predictions above stand as written. After the smoke I would put the
"every 7B cell within 5%" prediction lower than 85%; that statement is made
after seeing data and is not a pre-registered prediction.

## Deviation 1 (2026-12-01 15:00 CET, before any measurement row): split layout

Nothing above this line is changed. The whole-node job 6480341 never
started. The coordinator asked for an earlier start (no 4xH100 node was
free), provided the measurement is not weakened.

What changes (node sharing and job layout only):

- Each shard of the whole-node layout runs as its own single-GPU job on a
  non-exclusive node (`slurm/split_1gpu.slurm` running
  `slurm/calib_tail_mixed.slurm` with `SPLIT_ROLE`, `SPLIT_RND`,
  `SPLIT_GIDX`): for this run two 7B calibration shards (round 0, round 1)
  and two 1.5B calibration shards. The whole-node job is cancelled as soon
  as SLURM has accepted the split jobs.
- The other GPUs of a node now run other users' jobs, not this job's other
  shards. (The shipped grids were taken on an exclusive node with one GPU
  working and three idle; neither layout repeats that.)
- "Every cell is measured on two physical GPUs" is kept by construction:
  the round-0 job of a model may only run on nodes with an even node
  number, the round-1 job only on nodes with an odd one (`--exclude`), so
  the two shards of a model cannot share a GPU.
- Each shard has 12 CPU cores and 96 GB of its own (whole-node layout: 32
  cores for four shards). Each job records how many jobs and GPUs its node
  held at start and end, and writes a `DONE.*` marker. The summary script
  takes several job ids.

What does not change: cells, repetitions, seeds (the round index), harness,
server flags, the quantities, addendum 1, T1, T2, the M1 and M2 audits, the
anchor rule, the validity rules and the predictions.

Why this does not weaken the measurement: rate and board power are read on
the shard's own GPU (power by UUID) with the shard's own server and client.
What a neighbour can change is host-side timing (request admission, the
scheduler's CPU work) and the GPU's thermal state. The anchor cells exist
to measure such a level shift in each shard against the shipped grid, and
the anchor rule already says what is reported if it exceeds 5%. The result
file will give node, GPU and tenancy per shard.

Cost for J1 and J2 together: eight single-GPU jobs, about 6.7 GPU-h
(limits sum to 10.3 GPU-h); two 1-GPU smokes of the split path, about 0.2
GPU-h.

## Addendum 2 (2026-12-01 15:25 CET): transport defect, void shards, client fix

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

Four shards completed with the fixed harness (jobs 6481197, 6481203 for the
7B; 6481198, 6481204 for the 1.5B), 10 repetitions in every cell.

- T1: the wave defect is confirmed in every tail cell that holds its batch
  (13 of 13). Shipped tail rates are low by a factor of 1.56 to 2.89 (7B)
  and 1.22 to 3.46 (1.5B).
- T2: outcome B for both models. 7B 4 of 7 cells pass (fail: (128, 512),
  (128, 2048), (512, 512)); 1.5B 0 of 8.
- T3, M1: one significance count changes per model against the shipped
  baseline, both in latency at b = 64 (7B 8/11 → 9/11, 1.5B 9/10 → 10/10);
  frontier picks change in 7 (7B) and 11 (1.5B) latency rows, all toward
  wider configurations. No energy count changes. My prediction that M1
  repeats the September audit failed for the 7B (one count, two picks).
- Anchors: 7B within 5% (median 1.044); 1.5B moved (median 1.125).
- Correction: round 0 ran on odd-numbered nodes and round 1 on even-numbered
  ones, the reverse of the deviation 1 text; the two shards of a model ran
  on different nodes and GPUs as required.

Numbers, tables and the post hoc sensitivity check: `RESULT.md`.
