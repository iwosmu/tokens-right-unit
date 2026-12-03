# Pre-analysis: independent-schedule serving replicates (p5-sched)

Written 2026-12-01, BEFORE the job was submitted. The job records this file's
sha256 before it starts a server (`code_sha256.<job>.txt`) and refuses to run
if the sha256 differs from the one passed at submission. Nothing here depends
on the new run's data.

## The question

Section 6 compares four serving arms under live Poisson load: the default
(16,8192), the calibrated static pick (8,8192), the 16k-surface pick
(32,4096), and the occupancy-conditioned controller. The four-arm Latin
square (job 5562514, `slurm/p5_four.slurm`, `runs/p5_four_ls`) balanced arm
order over four replicates, but all four replayed ONE arrival schedule and
problem sequence (seed 7; BUGS.md bug 4). Its replicate spread therefore
holds order, GPU and run-to-run noise, and no schedule-to-schedule variance.
The AI review (W5) asked how dependence is handled; the posted response
gives per-replicate values, says the replicates replay one schedule, and
calls the controller's SLO deficit "same sign, unresolved at replicate
level". The AC requires the final paper to say that the controller result
applies to the tested design. This run adds independent schedules.

Evidence so far (job 5562514, seed 7, from `scripts/p5_schedule_level.py`,
which reproduces the fact sheet in REBUTTAL-DRAFT.md section 1):

| estimand | replicate values | mean |
|---|---|---|
| (8,8192) − default, SLO points | +30.0, +23.3, +26.7, +20.0 | +25.0 |
| (8,8192) − default, median latency, s | −37.1, −32.1, −38.0, −35.9 | −35.8 |
| (8,8192) − default, board energy, % | −21.7, −21.0, −22.4, −21.4 | −21.7 |
| controller − (8,8192), SLO points | −15.0, −1.7, −7.5, −10.8 | −8.75 |
| controller − (8,8192), board energy, % | +16.8, +20.6, +14.4, +13.2 | +16.2 |

## Design

Unchanged from job 5562514: model DeepSeek-R1-Distill-Qwen-7B, SGLang, H100,
one exclusive 4xH100 node, one replicate per GPU, four arms run one after
another on that GPU with 30 s idle between arms; `harness/controller.py`
(sha256 21ef357a..., the file job 5562514 ran); policy table built from
`runs/h100_7b/math500.accmatrix.json` and the SHIPPED
`runs/calib_h100_7b/calib.jsonl` with `--kv-budget 1201907`, accuracy target
0.92, SLO 90 s; rate 0.15 queries/s, 120 queries per arm; open-loop
absolute-deadline arrivals; server flags `--mem-fraction-static 0.85
--cuda-graph-max-bs 64`; energy = NVML board power of the replicate's GPU by
UUID over each arm's window (`scripts/p5_summary.py`). The shipped grid is
used on purpose: the controller under test is the one the paper reports.

Changed:

- Each replicate has its own seed. `controller.py` draws the problem sequence
  and the inter-arrival gaps from two `random.Random(seed)` streams, so a new
  seed gives a new arrival schedule and a new problem sequence. Within a
  replicate all four arms replay the same schedule, as before.
- TWO complete 4x4 Latin squares in one job (8 replicates, seeds 8-15, the
  next eight integers after 7; not chosen by any property of the schedules).
  Square 1 shifts the order-to-GPU map by two. Servers are restarted between
  squares, so every replicate starts on a fresh server.
- Node, date, driver and the CUDA toolkit that builds SGLang's JIT kernels
  (module CUDA/12.8.0 since October) differ from July. Contrasts are within
  replicate, so they are not affected by a common shift.

| replicate | square | GPU | seed | arm order |
|---|---|---|---|---|
| 0 | 0 | 0 | 8 | static → static8 → static32 → controller |
| 1 | 0 | 1 | 9 | static8 → static32 → controller → static |
| 2 | 0 | 2 | 10 | static32 → controller → static → static8 |
| 3 | 0 | 3 | 11 | controller → static → static8 → static32 |
| 4 | 1 | 0 | 12 | static32 → controller → static → static8 |
| 5 | 1 | 1 | 13 | controller → static → static8 → static32 |
| 6 | 1 | 2 | 14 | static → static8 → static32 → controller |
| 7 | 1 | 3 | 15 | static8 → static32 → controller → static |

Schedule facts (computed offline from the seeds; no measurement): realized
arrival rate (n−1)/span and distinct problems among the 120 queries are in
the table under Predictions. Seed 7 realized 0.164/s; seeds 8-15 range
0.135-0.163/s.

Sizing. One square of job 5562514 took 53 min per replicate, about 4.3 GPU-h
per square. With one new square the combined analysis has 5 independent
schedules (t critical value 2.78, df 4); my estimate was that the
controller-minus-(8,8192) SLO contrast would stay unresolved about half the
time. Two squares give 9 schedules (t 2.31, df 8) and an interval roughly
40% narrower, for about 8.6 GPU-h in one node submission. Two squares were
chosen on this power argument (coordinator decision, 2026-12-01) before any
data existed.

A 1-GPU smoke job (`SMOKE=1`: one replicate, 6 queries, seed 99, output in
`runs/p5_four_sched_smoke`) checks the pipeline first. Its data is not used
in any analysis.

## Estimands (one value per replicate)

- A_slo: (8,8192) minus default (16,8192), SLO attainment in points
  (share of queries with latency <= 90 s).
- A_lat: same pair, median latency in seconds (A_lat_pct: relative, %).
- A_E: same pair, board energy over the arm window, % of the default's.
- B_slo: controller minus (8,8192), SLO attainment in points.
- B_E: controller minus (8,8192), board energy, % of (8,8192)'s.

Secondary, reported next to them, not part of the decision rule: accuracy
differences (A_acc, B_acc), controller minus (8,8192) median latency
(B_lat), (32,4096) minus (8,8192) SLO and energy (C_slo, C_E), per-arm
occupancy medians, the controller's action mix.

## Analysis, fixed in advance

`python scripts/p5_schedule_level.py --old-dir runs/p5_four_ls --old-job
5562514 --new-dir runs/p5_four_sched --new-job <job>`. The script is committed
with this file and reproduces the old square's per-replicate values above.

- The unit is the SCHEDULE. The seed-7 square counts as ONE schedule: its
  four replicate values are averaged into one value. Each new replicate is
  one schedule.
- COMBINED (9 schedules: seed 7 plus seeds 8-15): mean and two-sided 95%
  Student t interval, df = 8, each schedule weighted equally. This is the
  primary analysis. The seed-7 value is a mean of four replicates and so
  less noisy than the others; it is not up-weighted.
- NEW ALONE (8 schedules, df = 7): the same interval, reported next to the
  combined one in every table and every sentence that cites this run.
- No multiplicity adjustment across the five estimands; each interval is
  reported as an unadjusted 95% interval and named so.
- The pooled per-query bootstrap of `runs/p5_four_intervals.py` treats
  dependent queries as independent; it may be shown per replicate but
  decides nothing here.

## Decision rule (per estimand)

1. RESOLVED: the combined 95% interval excludes 0. The sign is the sign of
   the mean.
2. UNRESOLVED: the combined interval covers 0.
3. If the combined and the new-alone analyses disagree on resolution, the
   paper states both intervals and does not call the contrast resolved
   without that qualifier.

"In every replicate" may be written only if all 12 replicates (4 old, 8 new)
have the same sign. Whichever outcome occurs is reported in the
camera-ready. No sentence may be stronger than its interval.

## Validity rules, fixed in advance

- A replicate counts only if it is complete: `P5_DONE`, four arms with 120
  rows and an `ARM_DONE` marker each, the expected seed and arm order, the
  static arms at their configs, the same problem sequence in all four arms,
  and a complete energy series. The script enforces these.
- No replicate is dropped for its outcome. `QUERY_ERROR` rows, empty samples
  (`n_empty`), dispatch lag and throttle reasons are reported, not used to
  exclude.
- If a replicate is incomplete (server or logger died, timeout), its data
  is discarded whole and the analysis runs on the complete schedules; the
  result file says which are missing and that order balance is broken. A
  rerun of a failed square uses the same seeds and replaces it whole.

## Predictions

Simulator (trace-replay on the in-situ cost field, calibration-only rate
fit; `scripts/p5_sched_predict.py`, 8 length-resample replicates per seed;
full output in `predictions.simulator.txt`). Seed 7 is a retrodiction; its
measured values are A_slo +25.0, A_lat −35.8, A_E −21.7, B_slo −8.75,
B_E +16.2. The simulator's default-arm median latency is too high at seed 7
(98 s against 82 s measured), so its A_lat is too negative; its energy is
busy-step energy with no idle time.

| seed | realized rate /s | distinct problems | SLO % default / (8,8192) / controller | A_slo | A_lat s | A_E % | B_slo | B_E % |
|---|---|---|---|---|---|---|---|---|
| 7 | 0.164 | 104 | 47.5 / 72.9 / 67.9 | +26.3 | -52.8 | -21.1 | -6.2 | +15.9 |
| 8 | 0.149 | 107 | 45.4 / 74.2 / 66.2 | +27.5 | -62.0 | -20.4 | -7.5 | +11.5 |
| 9 | 0.161 | 108 | 46.7 / 68.3 / 65.8 | +22.9 | -73.5 | -22.9 | -2.5 | +10.8 |
| 10 | 0.161 | 105 | 37.1 / 65.4 / 64.2 | +29.2 | -93.4 | -22.9 | -1.2 | +13.2 |
| 11 | 0.143 | 109 | 47.1 / 74.2 / 70.0 | +25.8 | -50.6 | -21.8 | -4.2 | +13.6 |
| 12 | 0.155 | 107 | 45.0 / 75.8 / 67.9 | +30.0 | -75.7 | -21.1 | -6.7 | +16.4 |
| 13 | 0.163 | 102 | 38.8 / 66.7 / 61.2 | +27.5 | -84.2 | -22.9 | -4.2 | +12.8 |
| 14 | 0.161 | 105 | 37.9 / 61.7 / 60.4 | +22.5 | -87.1 | -22.0 | -1.7 | +10.3 |
| 15 | 0.135 | 111 | 50.0 / 76.2 / 73.8 | +28.3 | -50.9 | -19.9 | -2.1 | +13.3 |

Simulator means over seeds 8-15: A_slo 26.7, A_E -21.7, B_slo -3.8, B_E 12.7.

My predictions for the combined analysis:

- A_slo: mean between +18 and +30 points; resolved > 0 (about 95%); positive
  in all 8 new replicates (about 85%).
- A_lat: resolved < 0 (about 97%); mean between −30 and −50 s.
- A_E: mean between −19% and −23%; resolved < 0 (about 98%).
- B_slo: mean between −3 and −10 points. Replicate noise on one schedule was
  5.6 points (sd), so the expected interval half-width is about 4.5 points.
  Resolved < 0 with about 45% probability; a mean above 0 has about 5%.
- B_E: mean between +9% and +18%; resolved > 0 (about 95%).

## What each outcome changes in the paper

- A resolved (expected): the sentence "calibrated (8,8192) beat the default"
  can say "on 9 independent arrival schedules" with the schedule-level
  intervals, instead of "in every replicate" of one schedule.
- A unresolved in any metric: the static-beats-default claim is scoped to
  the tested schedule in that metric and the interval is given.
- B_slo resolved < 0: "the controller's SLO deficit is resolved at schedule
  level" replaces "same sign, unresolved at replicate level".
- B_slo unresolved: the paper keeps "unresolved" and gives the new interval;
  the claim that survives is the energy one, if B_E is resolved.
- B_slo resolved > 0 or B_E resolved < 0: the controller is not worse than
  (8,8192) in that unit; Section 6's negative result is withdrawn in that
  unit and the paper says so.
- In every case the controller statement stays scoped to the tested design
  (a current-occupancy lookup table), as the AC requires.

## Cost

Two squares at about 53 min each, plus two server starts and the summary:
about 2.0 h wall-clock, about 8 GPU-h on one exclusive 4xH100 node (account
hpc-tkajdanowicz-1763478893). Hard limit 2:45 h = 11 GPU-h. Smoke job: one
GPU for about 15 min, about 0.25 GPU-h.

## Deviation 1 (2026-12-01 15:00 CET, before any data): split layout

Nothing above this line is changed. No measurement row exists: the
whole-node job 6480178 never started. The coordinator asked for an earlier
start (no 4xH100 node was free; SLURM's start estimate was the next
morning), provided the measurement is not weakened.

What changes (node sharing and job layout only):

- Eight single-GPU jobs, one replicate each, on non-exclusive nodes
  (`slurm/split_1gpu.slurm` running `slurm/p5_four_sched.slurm` with
  `SPLIT_REP=r`, r = 0..7), instead of one job on an exclusive 4xH100 node.
  The whole-node job is cancelled as soon as SLURM has accepted the split
  jobs; the two layouts are never queued together for longer than that.
- The other GPUs of a node now run other users' jobs, not the three sibling
  replicates. The replicates of a square no longer run at the same time or
  on the same node, and the four GPUs of a square need not be distinct (the
  analysis script reports how many distinct GPUs each square used; its
  hard check for four applies to the whole-node layout only).
- Each replicate has 12 CPU cores and 96 GB of its own (whole-node layout:
  32 cores and 256 GB for four replicates).
- `scripts/p5_schedule_level.py` takes one job id per replicate. Each job
  also records how many jobs and GPUs its node held at its start and end
  (`node_tenants.*`), and writes a `DONE.rep<r>.<job>.txt` marker.

What does not change: the arms and their configurations, seeds 8-15, the
arm order of each replicate (replicate r keeps ORDERS[(r mod 4 + 2 (r div
4)) mod 4], so each square is still a complete Latin square over arm
order), one fresh server per replicate, rate, query count, SLO, server
flags, harness and policy inputs, the estimands, the estimators (unit =
schedule; seed 7 counts once), the decision rule, and the predictions. The
validity rule "complete replicates only" stands; "a failed square is rerun
with the same seeds" now applies per replicate.

Why this does not weaken the estimands: every estimand is a contrast
between arms that run back to back on the same GPU, the same server process
and the same schedule. For the record, the seed-7 square (job 5562514) ran
on an exclusive node (r14-11); the earlier single-GPU replicate (job
5562531) ran as a one-GPU job. Known cost: load from other tenants can
change during the 53 min of a replicate and add noise to its contrasts.
Arm order is balanced within each square, so this is extra variance, not a
bias toward one arm. It is not adjusted for. The result file will show the
node and GPU of every replicate, the throttle histograms, and the spread of
the eight new schedules next to the within-schedule spread of the seed-7
square.

Cost: eight jobs of about 1.0 h on one GPU, about 8 GPU-h (limit 1:25 h
each, 11.3 GPU-h); one 1-GPU smoke of the split path, about 0.2 GPU-h.

## Outcome (2026-12-01, after the data; nothing above was changed)

All eight replicates completed (jobs 6481160-6481167, 8.07 GPU-h). Every
primary estimand is RESOLVED on the combined nine schedules, and on the
eight new schedules alone: A_slo +32.2 [+29.0, +35.4] points, A_lat −51.3%
[−55.5, −47.1], A_E −23.7% [−25.1, −22.3], B_slo −6.0 [−9.4, −2.6] points,
B_E +14.5% [+13.2, +15.9]. "In every replicate" holds for A_slo, A_lat, A_E
and B_E (12 of 12), and not for B_slo (11 of 12; seed 14 reads +3.3).
Numbers, predictions against the result, secondary and post hoc findings:
`RESULT.md`.
