# Pre-analysis note for the four-arm serving run (job 5562531)

Written 2026-07-27 ~00:06 CEST, while arm 2 of 4 was still running and **no
`static32` query had been executed**. Committed before the arm existed so the
reading of it cannot be chosen after the fact. Same discipline as the occupancy
run, whose predictions were written to disk before job 5558286 started.

## What is being tested and why

The reported three-arm run built its policy table from
`runs/h100_7b/math500.accmatrix.json` (35 configs, L<=8192). Every other
analysis in the paper uses `math500.accmatrix_16k.json` (42 configs,
L<=16384). The two surfaces disagree about which static configuration the map
recommends, because `acc(32,4096)` straddles the hard 0.92 accuracy gate:
0.9188 on the 8k draws (table -> `(8,8192)` everywhere but b=32) versus 0.9201
on the 16k draws (table -> `(32,4096)` at every bucket). 0.13 accuracy points,
against 0.2-0.5 points of the surface's own draw noise.

So the arm labelled "the map's calibrated static choice" in the reported run is
**not** what the paper's current surface recommends. `static32 = (32,4096)` is.
This run measures it directly, paired per query against the same three arms.

## Predictions from the 16k-surface cost model, recorded now

On the 16k surface the model predicts `(32,4096)` beats `(8,8192)` in predicted
energy at every bucket (4.6% at b=0 rising to 26.0% at b=64) and in predicted
wall-clock (44.7 s vs 57.9 s at b=32). If the model is right, `static32`
should show **lower** board energy and **lower** median latency than
`static8`, hence higher SLO attainment.

Its surface accuracy is 0.9201 against `(8,8192)`'s 0.9348 — barely over the
gate, and 1.5 points lower. So the accuracy risk sits with `static32`.

## How each outcome will be read — decided now, not later

1. **`static32` cheaper AND holds accuracy within noise of `static8`.** The 16k
   surface's choice is validated; §6 reports it as the map's current product
   and the paper's claim strengthens. The controller comparison is unchanged.

2. **`static32` cheaper but accuracy clearly below `static8`/target.** Reported
   as a *negative result about threshold-based policy tables*: a hard accuracy
   gate applied to a surface whose draw noise exceeds the margin picks a
   configuration that does not hold accuracy in deployment. This is a finding,
   not a failure, and it must be reported as prominently as outcome 1.

3. **The two static arms are indistinguishable.** Reported as such: the surface
   disagreement is empirically immaterial, and §6's actual claim -- that a
   calibrated static choice beats the default and that occupancy reaction adds
   nothing -- is robust to which of the two the map picks.

4. **`static32` worse than `static8` on cost.** The 16k cost model's ordering
   is contradicted on hardware; report that plainly and flag the cost model's
   energy over-charge (which grows with width, so it disfavours w=32 least)
   as the likely cause.

In every branch the controller-vs-static conclusion is reported unchanged
unless the data changes it: the controller is measured against all three
statics, and if it beats any of them that is reported too.

## Committed constraints

- Every contrast is paired per query on the shared seeded schedule; no arm is
  compared across runs.
- `runs/p5_four_intervals.py` supplies the intervals, at its default 100,000
  resamples and default seed. It is already validated: restricted to the
  original three arms it reproduces `results/p5_intervals.log` exactly.
- Absolute energy is **not** compared against the canonical run 5554100. That
  run had an exclusive node; this one shares a node, so only the within-run arm
  contrasts are used. Throttle reasons and the enforced power limit are
  recorded per sample and will be reported if anything was capped.
- One replicate, fixed arm order `static, static8, static32, controller`. No
  Latin square here, so arm-order effects are not controlled within this run;
  the three-arm replicates (job 5561057) already probed order, and the 4-GPU
  Latin-square sibling (job 5562514) is queued for the arXiv revision.
- n=120 queries per arm. Differences smaller than the paired interval width
  will be called indistinguishable, not "a trend".

---

## Correction appended 2026-07-27 ~00:33, after `static32` finished but before
## its numbers entered the paper

The prediction above ("4.6% at b=0 rising to 26.0% at b=64") was copied from an
audit report rather than recomputed. Recomputing it directly from
`math500.accmatrix_16k.json` + `calib_h100_7b/calib.jsonl` through
`costmodel.profile_costs`, the predicted `(32,4096)/(8,8192)` energy ratio is:

    b:      0      1      2      4      8     16     32     64
    ratio 0.956  0.932  0.917  0.893  0.861  0.828  0.795  0.794

i.e. `(32,4096)` is predicted **4.4% cheaper at b=0 rising to 20.6% cheaper at
b=64** — not 26.0%. Predicted wall-clock is also lower at every bucket (36.7 s
vs 45.2 s at b=0; 44.7 s vs 57.9 s at b=32; 58.1 s vs 71.5 s at b=64).

The direction of the prediction, which is what the pre-analysis committed to, is
unchanged: the model expected `static32` to be both cheaper and faster. This
correction is appended rather than edited in, so the original text stays on the
record.
