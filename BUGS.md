# Known Pipeline Defects

The first two sections are the two bugs the validity gates caught before
any number entered the paper. The later sections record defects found
after that, what each one affects, and how it was measured. Section numbers
in this file refer to the submitted version of the paper (see the mapping
in `README.md`).

The submitted paper's Setup section credits the per-model external-validity
gates with "catching two real pipeline bugs (reproducibility appendix)".
The camera-ready cut that sentence for space. This file is that report. Both bugs were found and fixed on 2026-07-12,
before any affected number entered the paper; every published number
descends from post-fix artifacts.

## Bug 1: GPQA answer extraction missed the prompt's answer format

**Detection.** The external-validity gate (`scripts/validity_gate.py`)
compares maj@N against published reference numbers before any surface is
trusted. On GPQA-diamond (7B) it reported 90.7% no-answer and pass@1 of
3.8% — *below* the 25% four-way chance floor, which is impossible for a
model that answers at random. That impossibility flagged an extraction
fault rather than a model fault.

**Root cause.** The GPQA prompt asks for the answer "in the form
`Final answer: X`" (`harness/datasets_io.py`), but the R1-distill models
predominantly deviated from the prompted format and emitted
`ANSWER: <letter>` instead. The extractor (`harness/extract.py`) only
recognized the prompted "final answer" phrasing, so those responses were
scored as abstentions.

**Fix.** The GPQA letter-extraction pattern in `harness/extract.py` now
accepts both the prompted `Final answer: X` phrasing and the models'
`ANSWER: <letter>` output format. The math extraction path was untouched.

**Effect and post-fix state.** After the fix, no-answer fell to 4.2% and
the gate passed: pass@1 43.7 / maj@64 50.5 against a published 49.1 (at a
32k cap; ours is 16k — the paper's cap analysis covers the residual gap).
All shipped GPQA artifacts postdate the fix.

**One thing that was NOT back-filled, so do not use it.** The fix rebuilt the
accuracy matrices by re-extracting from the stored raw response text; it did
**not** rewrite the per-sample `pred` and `correct` annotations already written
into the GPQA generation traces. Those fields therefore still carry the pre-fix
verdicts and still sum to the impossible 3.8% pass@1 quoted above, while
`runs/h100_7b/gpqa_diamond.accmatrix.json` — which every GPQA number in the
paper comes from — gives 43.8% at the 16k cap. The raw traces are not part of
this archive, so nothing here depends on them; this note exists so that anyone
working from the full repository re-extracts from the response text rather than
trusting those two derived fields.

## Bug 2: decode power inflated by prefill contamination (power windowing)

**Detection.** An external review sweep of the calibration loader found
"decode power" values physically implausible at large batch × context
corners (up to 3.3× inflation).

**Root cause.** The calibration analysis derived decode power as
`joules / decode_seconds` over a measurement window that *included the
prefill phase*. Prefill is compute-bound and hotter than decode, so the
quotient over-attributed prefill energy to decode — worst exactly where
prefill is longest (large batch × long context). The inline explanation
lives at the top of `scripts/rank_reversal_load.py`.

**Fix.** Decode power now uses the measured window-mean board power
(`mean_w`) from the calibration record instead of the joule quotient.

**Effect and post-fix state.** Every Joule-side analysis (reversal CIs,
by-load curves, device transfer, power decomposition, figures) was re-run
from the fixed loader. The bias had been *against* wide configurations, so
the paper's reversal story strengthened after the fix (direction
unchanged). One earlier by-load blip (1.5B at b=64) was a bug artifact and
disappeared. No GPU generation compute was affected — the bug lived
entirely in analysis code; all shipped `runs/` artifacts are post-fix.

## Why the shipped artifacts are clean

Both bugs were fixed before the analysis freeze; the canonical artifacts in
`runs/` (accuracy matrices, calibration grids, reversal CSVs) were produced
by the fixed pipeline, and the paper's headline numbers were subsequently
re-verified against these exact files by two independent audit passes.

## A third, disclosed defect: occupancy settle used `>=` instead of `==`

**Where.** `harness/occupancy_validate.py`, the background pool's `settle()`.

**What went wrong.** Each shard holds exactly `b` background decode streams
resident and waits for the server's running-request gauge to reach that
level before measuring. The wait accepted `running >= b`. On the second
round the b-to-GPU assignment rotates, so a GPU that had carried b=32 was
reassigned b=2 while its previous round's streams were still draining; the
`>=` test was satisfied immediately at running=33, and that shard began
measuring before the residuals cleared. Its header records
`settled: {running: 33}`.

**Blast radius, checked row by row.** The residuals cleared before all four
configurations that make up the two headline pairs the paper reports: in
`runs/occ_validate/results.r1.b2.5558286.jsonl`, every one of the 15 rows
for `(1,1024)`, `(1,2048)`, `(32,512)` and `(32,1024)` has a pre-query
`metrics_pre.running` of exactly 2. So **every number quoted in the paper
is unaffected.** Four of the 15 rows for the additional `(1,4096)`
configuration — part of a third pair that the paper does *not* use — show a
pre-query gauge above 2 (max 34) and should be discarded by anyone
re-analysing that pair at b=2 in round 1. Filter on
`metrics_pre.running == b` to reproduce only clean cells; the shipped
`scripts/occ_validate_summary.py` reports each cell's `n` so a filtered
rerun is easy to compare.

**Fix.** `settle()` now requires `running == b` with an empty queue, and the
shard raises rather than warning if that state is not reached. The shipped
harness contains the fixed version; the artifacts were produced by the
version described above, which is why the defect is documented here rather
than silently corrected.

## A fourth, disclosed defect: the serving run's policy table was built on the
## superseded accuracy surface

**Where.** `slurm/p5_serve.slurm` and `slurm/p5_repeats.slurm` pass
`--matrix-cache runs/h100_7b/math500.accmatrix.json`.

**What went wrong.** That file is the **older** accuracy surface: 35
configurations, `L <= 8192`. Every other analysis in the paper — Table 1, both
figures, the multiplicity check, the boundary analysis, the adaptive-allocation
analysis — uses `runs/h100_7b/math500.accmatrix_16k.json` (42 configurations,
`L <= 16384`). The serving section was therefore validating a static
configuration chosen on a surface the rest of the paper had superseded.

**Why it matters.** The two surfaces do not agree on which configuration the
policy table should pick, because `acc(32,4096)` straddles the hard `>= 0.92`
accuracy gate:

| surface | `acc(32,4096)` | resulting table |
| --- | --- | --- |
| `math500.accmatrix.json` (8k) | 0.918800 | `(8,8192)` at every bucket except `b=32`, where `(64,4096)` wins |
| `math500.accmatrix_16k.json` (16k) | 0.920100 | `(32,4096)` at **every** bucket `b` in {0,1,2,4,8,16,32,64} |

That is a **0.13 accuracy-point** difference deciding the whole table, against
a surface whose own draw-to-draw noise is 0.2–0.5 points. Two consequences the
first write-up did not disclose:

1. The `b=32` exception — and hence the "the energy argmin is load-stable
   *except* at the graph limit" structure — is a threshold artifact of that
   crossing, not a property of the surface.
2. On the 16k surface the table is load-**invariant**, so a controller built
   from it would be, by construction, the static `(32,4096)` arm. The map's own
   recommendation on the paper's current surface is *do not condition on
   occupancy*.

**Fix, in two parts.** The disclosure above is in the paper (§6) regardless of
what any further measurement shows: the reported run's table came from the
superseded surface, and that is stated there.

Beyond disclosing it, we measure the other side of the coin.
`harness/controller.py` gained a `static32 = (32,4096)` arm -- the 16k
surface's choice -- and an `all4` arm set, so all four arms replay the identical
seeded Poisson draws on identical absolute-deadline schedules and every contrast
is paired per query. `slurm/p5_four_1gpu.slurm` runs one replicate of the four
arms sequentially on a single GPU; `slurm/p5_four.slurm` is the
better-conditioned 4 GPU x 4 replicate version with a complete 4x4 Latin square
over arm position. `runs/p5_four_intervals.py` generalizes the paired bootstrap
to an arbitrary arm set and contrast list; restricted to the original three arms
it reproduces every estimate and interval in `results/p5_intervals.log` to the
printed precision (SLO `+20.0 [+10.8,+29.2]`, median latency
`-30.7 [-48.7,-17.3]`, accuracy `-0.8 [-4.2,+1.7]`, Wilson `[90.6,98.2]`).

**What the measurement found: pre-registered outcome 4.**
`runs/p5_four/PREANALYSIS.md` was written and committed while arm 2 of 4 was
still executing and no `static32` query had run. It enumerated four possible
outcomes and how each would be reported, including the two bad for the paper.
The run (job 5562531, `runs/p5_four/`) landed on **outcome 4 -- the 16k cost
model's ordering is contradicted on hardware** -- and the paper reports it:

| arm | acc | SLO | median latency | board energy | b_seen med/max |
| --- | --- | --- | --- | --- | --- |
| `static` (16,8192) default | 97.5% | 53.3% | 83.6 s | 0.465 MJ | 114 / 217 |
| `static8` (8,8192) 8k pick | 93.3% | 80.0% | 48.3 s | 0.365 MJ | 39 / 91 |
| `static32` (32,4096) 16k pick | 95.8% | 55.8% | 83.8 s | 0.505 MJ | 238 / 490 |
| `controller` | 96.7% | 75.0% | 60.2 s | 0.428 MJ | 88.5 / 182 |

Paired over the 120 common queries, `static32 - static8` is **-24.2 SLO points
[-34.2,-14.2]** and **+35.5 s median latency [+20.7,+44.7]**, at +38.3% energy
-- worse than the default it was meant to beat -- while the 16k model predicted
it 4.4-20.6% *cheaper* at every bucket. Full outputs:
`results/p5_four_summary.log`, `results/p5_four_intervals.log`.

**Why, and why it matters more than the coin flip.** A policy induces the load
it is then charged for. Only `(8,8192)` stays inside its own model: its
occupancy runs a median of 39 against the `b<=122` ceiling above which the
KV-feasibility filter refuses to price it, whereas `(32,4096)` induces a median
of 238 (peak 490) against a ceiling of 106, and holds the enforced 700 W power
cap for **77%** of its window against 0.8% for `(8,8192)` -- so its reported
energy is censored and its true disadvantage is larger. The lesson is not that
`(32,4096)` is a bad configuration; it is that an occupancy-indexed cost
surface cannot select a policy without a fixed point, and that a hard accuracy
gate cleared by **0.0001** (0.9201 against 0.92) is not a basis for choosing
one.

A note on scope: the run above is one replicate in a fixed arm order on a
*shared* node, so its arm contrasts are internally valid but absolute energies
are not comparable to the dedicated three-arm run. `throttle.5562531.txt`
records the power-cap samples.

**The Latin-square sibling then completed and replicated all of it.** Job
5562514 (`slurm/p5_four.slurm`, artifacts `runs/p5_four_ls/`) ran the same
four arms as 4 GPU x 4 replicates with a complete 4x4 Latin square over arm
position. Pooled over the 480 paired queries
(`runs/p5_four_intervals.py` on the qi-offset concatenation):
`static8 - static` SLO **+25.0 pp [+20.6,+29.4]**, median latency **-37.0 s
[-41.7,-31.3]**, accuracy **+0.0 pp [-1.2,+1.2]**, energy -21.4% to -22.4%
per replicate; `static32 - static8` SLO **-21.5 pp [-26.0,-16.9]**, latency
**+37.8 s [+31.3,+42.8]**, energy +37% to +42%; `controller - static8` SLO
**-8.8 pp [-12.9,-4.6]** (the single-replicate run had left this
indistinguishable), energy +13% to +21%. Every replicate orders the arms'
energies identically (`static8 < controller < static < static32`), and the
censoring mechanism replicates: `static32` holds the enforced 700 W cap for
67--79% of its window against <=0.7% for `static8` on all four GPUs. The
single-replicate accuracy excursion for `static8` (-4.2 pp) does **not**
replicate: the four Latin-square replicates read 0.0/0.0/+0.8/-0.8, so the
paper reports the pooled +0.0 [-1.2,+1.2] and notes the excursion.

**Reproducing.** To rebuild either table yourself:

```python
from harness.controller import build_policy
for m in ["runs/h100_7b/math500.accmatrix.json",
          "runs/h100_7b/math500.accmatrix_16k.json"]:
    policy, accs = build_policy(m, "runs/calib_h100_7b/calib.jsonl",
                               1201907, 0.92, 90.0)
    print(m, policy, accs[(32, 4096)])
```

## Note on the third occupancy pair's `b=2` cell

The `(1,4096)` configuration is part of the third measured pair, whose `b=2`
round-1 cell contains the four over-settled rows described in the previous
section, and whose `b=32` round-1 cell has one row that recorded a pre-query
gauge of 25 rather than 32 (under-settled). No statement in the paper rests on
those cells: the reported third-pair values are the `b=0` ratios and the
`b=8`/`b=32` metered ratios, and the conclusion drawn from the pair is a
*negative* one (its reversal is not confirmed at `n=15`). The Jul-27 b=0
expansion (`runs/occ_b0_expand/`, n=50 x 2 rounds) settled the b=0 side:
the pair is measured cost *parity* at both scales (energy ratio 0.97
[0.87,1.10] at 7B, 1.01 [0.90,1.16] at 1.5B), which is what the paper now
reports.

## Post-deadline (2026-09-01): the calibration grid's tail was wave-executed

*Found after the supplement deadline, from the SGLang scheduler logs
shipped with the runs; recorded here for the camera-ready and for anyone
reusing `runs/calib_h100_*/calib.jsonl`. Full analysis, code and figures:
the companion repository's `insitu/` package and `notes/insitu-results.md`.*

**Detection.** The successor project's induced-occupancy solver predicted
the serving occupancy of the `static16`/`static32` arms 3-5x too high while
getting the lighter arms right; the implied aggregate decode throughput of
the heavy arms (7.3k / 11.8k tok/s) exceeded the grid's largest-batch
values (4.9-6.5k). The scheduler log of the calibration job shows why: the
nominal batch-128/256/512 phases ran as waves of exactly 100 concurrent
requests (`#running-req: 100` then 28; 100, 100, 56; 5x100, 12).

**Root cause.** `harness/calibrate.py` (and `sweep.py`) used
`httpx.AsyncClient()` with the library default `max_connections=100`. The
Jul-25 fix that uncapped the pool in `controller.py`, `cost_validate.py`
and `occupancy_validate.py` was never applied to the calibration client. The engine
therefore never ran batches above 100 during calibration; the recorded
`decode_tok_s` at nominal 128/256/512 is the B=100 aggregate diluted by
wave turnover, and the per-stream rate the loader derives from it is 1.3-5x
too low. The 4090 and A100 grids stop at batch 64 and are unaffected; so is
every grid cell with batch <= 64.

**Second, related defect in the same rows and, to a lesser degree, all
rows.** `mean_w` is the mean over a window that spans the measured batch's
*prefill* as well as its decode (Bug 2 above removed the joules/decode_s
quotient but kept this window mean). Against the engine's own steady-state
decode power (NVML seconds during which the scheduler reports a constant
batch and no prefill), `mean_w` is high by 10-120 W per cell, growing with
the cell's prefill/decode duration ratio, i.e. with batch x context. The
paper's cost-validation run measured the consequence directly (+27% mean
shell-model energy over-charge, concentrated on wide configurations); this
is its mechanism.

**What is affected in the paper.** Every cost that interpolates into the
batch >= 128 rows: live batch b + w > 64, i.e. the b = 32 rows with w = 64,
the b = 64 rows with any w, and the KV-feasibility frontier at those
batches. The b = 0 headline (Table 1, Figures 1-2), the b <= 16 regime-map
cells and the device-transfer numbers use live batches <= 80 and touch the
contaminated rows only through the 64->128 interpolation segment for the
widest configurations. Re-running the shipped by-load analysis
(slot-share attribution) with the tail replaced by an engine-log-derived
roofline model changes no significance count at any load; at b = 32 and
64 the latency-optimal challengers move one step wider (w = 32 -> 64) with
larger deltas, i.e. the reversal that survives load is understated, not
overstated. Replacing `mean_w` by steady-state decode power as well
enlarges every b = 0 energy reversal (7B: (1,2048)->(32,1024) +16.4 becomes
(64,1024) +20.4; all eight frontier pairs stay significant), consistent
with the direction the paper's validation paragraph states.

**Fix.** `calibrate.py` and `sweep.py` now pass
`httpx.Limits(max_connections=None)`. The grids themselves are not
regenerated here; the companion repository supplies (a) patched grids in
the same row format with the tail rows replaced by the roofline model
fitted on the calibration job's own clean scheduler windows, validated
against the engine logs of every later job (B up to 400, within a few
percent) and against the directly metered b = 0 re-executions (wall-clock
within 0.4%, energy within 2.5%, median; the shipped grid: 7% and 17%), and
(b) a proper recalibration recipe (uncapped pool, batch 128-512, power read
over decode-only windows) for the camera-ready.


**Camera-ready measurement (2026-12-01).** The tail was re-measured on
H100 with the fixed client (`harness/calibrate_tail.py`,
`slurm/calib_tail_mixed.slurm`, pre-registered in
`runs/calib_tail/PREANALYSIS.md`, result in `runs/calib_tail/RESULT.md`).
The wave defect shows in all 13 tail cells: the shipped tail rate is low by
1.2x to 3.5x. With the measured rows in the grid, the by-load audit changes
one count class only: the b = 64 latency counts go from 8/11 to 9/11 (7B,
post hoc and fragile) and from 9/10 to 10/10 (1.5B). No energy count and
nothing at b <= 32 changes. Latency picks move to wider configurations.
The camera-ready's Fig. 2 and whole-instance counts use the measured tail
(`runs/calib_tail/whole_instance/`).

## Client keep-alive expiry equal to the server's (2026-12-01)

**Symptom.** The first calibration-tail job (6481135) stopped with
`httpx.ReadError` in its fourth cell.

**Root cause.** The client pool kept idle connections for 5 s (httpx
default). The server closes idle connections after 5 s (uvicorn, as set by
SGLang). A connection that crossed 5 s idle could be reused just as the
server closed it.

**Fix.** `harness/calibrate_tail.py` and `harness/mixed_context.py` set
the client keep-alive expiry to 2 s. The three jobs that ran the old client
(6481135, 6481136, 6481140) are void; their files stay in `runs/calib_tail/`
and `runs/mixed_context/` but enter no result. All later jobs completed
with no transport error.
