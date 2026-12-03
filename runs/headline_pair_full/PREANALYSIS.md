# Pre-analysis: the headline pair on the rest of MATH-500 (hl-pair)

Written 2026-10-26, BEFORE the job was submitted. Its sha256 is recorded by
the job itself (`code_sha256.<job>.txt`), so the file the job ran against is
the file below. Nothing here depends on the new run's data.

## The question

Table 1, 7B, row (1,2048): the token pick is (1,2048), the latency pick is
(64,1024), the energy pick is (32,1024). Table 1 takes the most accurate
configuration within budget. (64,1024) is more accurate than (32,1024)
(.733 vs .693 on the 16k matrix), so the energy pick is (64,1024) whenever

    R = E(64,1024) / E(1,2048) <= 1.

R alone decides whether the energy and latency picks differ (the three-way
split) or coincide. Evidence so far:

| source | R |
|---|---|
| shipped calibrated surface (`calib.jsonl`) | 1.239 |
| tail-patched + power-corrected grid (not in paper) | 1.052 |
| job 5563637, problems 0-49, 2 rounds (configs on different GPUs) | 1.090 [0.997, 1.209] |
| job 5554099, problems 0-14 (a subset of the 50), 1 round | 0.967 [0.843, 1.176] |

Neither hardware interval resolves the sign. Reviewer ZBw5 Q1 asks for
exactly this.

## Design

- Model DeepSeek-R1-Distill-Qwen-7B, SGLang, H100, b=0, the protocol of
  `harness/occupancy_validate.py` unchanged (guard 2 s, idle baseline 8 s,
  one query at a time, temperature 0.6, top_p 0.95).
- Configs (preset `hl3`, in this order on every shard):
  (32,1024), (1,2048), (64,1024). All three on the SAME GPU for a given
  problem, so every pair is a within-GPU paired contrast (job 5563637 put
  (64,1024) and (1,2048) on different GPUs).
- Problems: MATH-500 indices 50-499 (450 problems), none of them used in any
  earlier hardware run. Four blocks: 50-162, 163-275, 276-387, 388-499.
- Two rounds. Round 0: block k on GPU k. Round 1: block k on GPU (k+2) mod 4,
  so each problem is measured on two physical GPUs.
- One exclusive 4xH100 node on Lem, account hpc-tkajdanowicz-1763478893.
- The only code change is a `--offset` argument (problem slice start) and
  the `hl3` preset; at `--offset 0` the runner is byte-for-byte the old path.

## Analysis, fixed in advance

`scripts/occ_b0_summary.py --dir runs/headline_pair_full --job <job>
--preset hl3`, the same estimator as job 5563637:

- PRIMARY: R as the ratio of per-problem means of E_window (window energy
  of the shard's own GPU by UUID; dedicated = slot-share at b=0), both
  rounds pooled, 95% cluster bootstrap over problems (2000 resamples, seed
  fixed in the script), new problems 50-499 only.
- Secondary, reported next to it: per round; the paired median ratio (paper
  style; never mixed with the mean in one sentence); T(64,1024)/T(1,2048);
  E(32,1024)/E(1,2048); E(64,1024)/E(32,1024); and R on all 500 problems
  (0-49 from job 5563637 plus 50-499 from this job).

## Decision rule (primary only)

1. CI lower bound > 1: (64,1024) exceeds the token pick's energy budget on
   hardware. The energy pick stays (32,1024); the three-way split at this
   row is measured, not only modeled.
2. CI upper bound < 1: (64,1024) fits the budget on hardware. The energy and
   latency picks coincide at this row; on hardware the split is two-way.
3. CI covers 1: unresolved, as now.

Whichever outcome occurs is reported, in the rebuttal if the PC rules allow
new results and in the camera-ready in any case. No sentence about it may be
stronger than the interval it ships with.

## Prediction

Best guess R ~ 1.05 (the power-corrected grid and an inverse-variance pool
of the two earlier passes both land there). The model over-charges energy
more as width grows, so a measured R at or below the shipped 1.239 is
expected. Expected CI half-width with 450 problems x 2 rounds: about
+/-0.035 (scaled from +/-0.106 at 50 problems). If R is truly ~1.05, outcome
1 has roughly 80% probability; if R is truly ~1.00, outcome 3 is near
certain. Secondary expectations: T(64,1024)/T(1,2048) ~ 0.79-0.84,
E(32,1024)/E(1,2048) < 1, E(64,1024)/E(32,1024) > 1.

## Cost

About 62 s per problem per round for the three configs (32 s generation +
3 x 10 s guard/baseline). 113 problems per shard per round: ~2 h; two
rounds ~4 h wall-clock, ~16-20 GPU-h.

## Addendum 2026-10-26 18:10 CET (before any data)

Job 6167479 started 17:42 on node r14-4 and failed after 42 s: all four
SGLang servers died at import (`deep_gemm` asserts a CUDA_HOME; the node had
no /usr/local/cuda and no nvcc on PATH). No problem was run; no result file
exists. Fix: `slurm/_common.sh` now sets CUDA_HOME (system CUDA, else the venv CUDA runtime) when
it is unset, and the job excludes r14-4. Design, analysis and decision rule
above are unchanged. The resubmitted job id replaces 6167479 in the analysis
command.

## Addendum 2026-10-27 07:00 CET (before any data)

Job 6168811 (resubmission of 6167479) started on node r12-7 and failed
after 2.5 min. deep_gemm imported, then CUDA-graph capture failed: SGLang's
JIT kernel calls `$CUDA_HOME/bin/nvcc`, and the venv CUDA runtime has no
nvcc. No problem was run; no result file exists.

Cause: the Lem GPU nodes (now AlmaLinux 9.8, driver 595.91.07) no longer
have a system CUDA in /usr/local. A 1-GPU probe (job 6170053) found CUDA
as environment modules (CUDA/11.x to 13.0.0). Fix: `slurm/_common.sh`
loads `CUDA/12.8.0`, which matches the CUDA build of torch 2.9.1+cu128 and
sgl-kernel 0.3.21, and sets CUDA_HOME from it. The July runs compiled the
same JIT kernels with system CUDA 13; only the toolkit that builds these
small kernels differs. SGLang, torch, the model, the server flags (CUDA
graphs on) and the protocol are unchanged. `slurm/headline_pair_full.slurm`
now fails fast if nvcc or `import deep_gemm` is missing. A 1-GPU smoke test
(job 6170061) started one server with the same flags, captured CUDA graphs
for all 12 batch sizes and answered a request. It ran no MATH-500 problem.

Design, analysis and decision rule above are unchanged. The new job id
replaces 6167479 in the analysis command.

## Outcome (2026-10-27, job 6170083)

Primary: R = 0.981, 95% CI [0.957, 1.009], n = 450 problems, both rounds
pooled, estimator and command as fixed above. The interval covers 1:
outcome 3, unresolved. Per round: 0.974 [0.945, 1.007] and
0.989 [0.959, 1.023]. Secondaries and details: `RESULT.md` in this
directory. Nothing above this section was changed.
