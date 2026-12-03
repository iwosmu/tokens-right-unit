# Pre-analysis: the headline pair on a second engine (vllm-pair)

Written 2026-10-30 ~21:45 CET, BEFORE the job was submitted. Its sha256 is
recorded by the job itself (`code_sha256.<job>.txt`), so the file the job ran
against is the file below. Nothing here depends on the new run's data.

## The question

Reviewer n4Yi Q2: "Does the three-way divergence survive on vLLM or
TensorRT-LLM, where the batch-context cost surface differs?" A full answer
needs a vLLM calibration surface, which does not fit the rebuttal window.
This run answers the part that is directly measurable: at Table 1's 7B
headline row (1,2048), is the token pick beaten in both units on vLLM, as
it is on SGLang (job 6170083: E(32,1024)/E(1,2048) = 0.798 [0.778, 0.821],
T(64,1024)/T(1,2048) = 0.754 [0.735, 0.775])?

## Design

- Model DeepSeek-R1-Distill-Qwen-7B, H100, b=0, vLLM 0.31.0 (released
  2026-10-05) in its own venv. Engine defaults, except
  `--gpu-memory-utilization 0.85` to match SGLang's `--mem-fraction-static
  0.85`. No other server flag.
- Client and protocol identical to job 6170083: `harness/occupancy_validate.py`
  with preset `hl3` (configs (32,1024), (1,2048), (64,1024), in that order),
  guard 2 s, idle baseline 8 s, one query at a time, one request per sample,
  temperature 0.6, top_p 0.95, same prompt text. The only code change is an
  `--engine vllm` path that sends the same request to `/v1/completions` and
  reads vLLM's metric names; `--engine sglang` (default) is unchanged.
  `--keep-text` stores each sample's text for a secondary answer check.
- Energy: the same NVML logger (`harness/energy_logger.py`), window energy of
  the shard's own GPU by UUID.
- Problems: MATH-500 indices 50-499, the same 450 problems as job 6170083,
  same four blocks. ONE round (time): block k on GPU k.
- One exclusive 4xH100 node on Lem, account hpc-tkajdanowicz-1763478893.
- A smoke run (`SMOKE=1`, 2 problems per GPU, into `runs/vllm_pair_smoke`)
  checks the pipeline first. Its data is not used in any analysis.

## Analysis, fixed in advance

`scripts/occ_b0_summary.py --dir runs/vllm_pair --job <job> --preset hl3`,
the estimator of job 6170083, unchanged: ratio of per-problem means, 95%
cluster bootstrap over problems (2000 resamples, seed fixed in the script).

- PRIMARY (two co-primary contrasts, both needed for the claim):
  P1 = E(32,1024)/E(1,2048) (energy pick vs token pick, window energy);
  P2 = T(64,1024)/T(1,2048) (latency pick vs token pick, wall-clock).
- Secondary, reported next to them: R = E(64,1024)/E(1,2048) and the other
  hl3 contrasts; paired median ratios (never mixed with means in one
  sentence); per-config vLLM/SGLang cost ratios on the same problems
  (paired with job 6170083, round 0 and both rounds); if time allows, the
  majority-vote accuracy of each config from the stored text, as a check
  that vLLM samples behave like SGLang's.

## Decision rule (primary only)

1. P1 and P2 both have CI upper bound < 1: on vLLM too, the token pick is
   beaten in both units at the headline row.
2. P1 or P2 has CI lower bound > 1: on vLLM the token pick is NOT beaten in
   that unit at this row.
3. Otherwise: unresolved in the unit(s) whose CI covers 1.

Whichever outcome occurs is reported: in the rebuttal (n4Yi Q2) if the job
finishes before the cutoff of 2026-10-31 20:00 CET, and in the camera-ready
in any case. No sentence about it may be stronger than its interval. This
run does not test the three-way split itself (it would need R and a vLLM
accuracy-matched frontier); no sentence may say it does.

## Prediction

The mechanism (one weight read per decode step, shared by the batch) is
engine-independent, so P1 and P2 should be below 1. vLLM's scheduler and
kernels differ, so the values may shift. Best guess P1 ~ 0.75-0.90,
P2 ~ 0.70-0.85; outcome 1 with roughly 80% probability. R: no confident
prediction (SGLang: 0.981 [0.957, 1.009]).

## Cost

About 62 s per problem for the three configs on SGLang; one round of 113
problems per shard ~2 h, ~8-10 GPU-h, plus a ~15-min smoke run.

## Addendum 2026-10-30 21:25 CET (before any data, before submission)

For time, the run is cut to 200 problems: MATH-500 indices 50-249, four
blocks of 50 (50-99, 100-149, 150-199, 200-249), one round; all are a
subset of job 6170083's problems, so the pairing with SGLang holds. The
separate smoke run is dropped: the job fails fast if vLLM does not import
or a server never becomes healthy. Expected wall-clock ~55 min, ~4 GPU-h.
Expected CI half-width for P1 and P2: about +/-0.04. Design otherwise,
analysis, and decision rule unchanged.

## Addendum 2026-10-30 21:40 CET (before any data, before submission)

The 21:25 cut is reverted: the run uses all 450 problems (50-499, four
blocks as in job 6170083), one round, as in the original design. Reason:
the WCSS login node went down (port 22 unreachable from two networks), so
submission waits anyway and the extra hour no longer matters. No smoke run
(as in the 21:25 addendum). Design, analysis and decision rule as in the
original text.

## Addendum 2026-10-30 22:00 CET (before any data)

Job 6200586 (node r18-3) failed at server start, ~4 min in: vLLM's
FlashInfer top-p/top-k sampler loaded a kernel that the SGLang environment
had JIT-compiled for CUDA 12 into the shared `~/.cache/flashinfer`, and the
vLLM server (CUDA 13) has no libcudart.so.12. No problem was run; no result
file exists. Fix: the servers run with `VLLM_USE_FLASHINFER_SAMPLER=0`, so
vLLM samples with its own PyTorch top-p/top-k sampler. Same sampling
parameters (temperature 0.6, top_p 0.95); the shared cache is left alone.
Design, analysis and decision rule unchanged; the new job id replaces
6200586.

## Outcome (2026-10-30, job 6200739)

P1 = E(32,1024)/E(1,2048) = 0.872 [0.838, 0.905]; P2 = T(64,1024)/T(1,2048)
= 0.856 [0.824, 0.888]; n = 450, one round, estimator and command as fixed
above. Both upper bounds < 1: outcome 1. Secondaries and details:
`RESULT.md` in this directory. Nothing above this section was changed.
