# Result: the headline pair on vLLM (job 6200739)

Pre-registration: `PREANALYSIS.md` (this directory; sha256 70d86382... as run,
recorded in `code_sha256.6200739.txt`). Analysis commands as fixed there:
`scripts/occ_b0_summary.py --dir runs/vllm_pair --job 6200739 --preset hl3`
(output `wcss/analysis.6200739.txt`) and
`scripts/vllm_pair_secondary.py --vllm-job 6200739` (`wcss/secondary.6200739.txt`).

## Run

- Job 6200739, node r18-3, 2026-10-30 21:53-23:48 CET (sacct), 4xH100, one round,
  MATH-500 problems 50-499 (450), preset hl3, b=0. vLLM 0.31.0, torch 2.13.0,
  `--gpu-memory-utilization 0.85`, `VLLM_USE_FLASHINFER_SAMPLER=0`.
- Complete: `DONE vllm_pair rc=0`, 4/4 shards with SHARD_DONE, 1350/1350
  rows, 0 errors, energy series with footer (4 GPUs, 272,264 samples).
- Earlier attempt 6200586 failed at server start (stale CUDA-12 FlashInfer
  cache; addendum in PREANALYSIS.md), no data.
- GPU time charged: 6200739 1:55:18 x 4 GPUs = 7.7 GPU-h; 6200586 0:04 x 4 =
  0.27 GPU-h. Total ~8.0 GPU-h on hpc-tkajdanowicz-1763478893.

## Primary (ratio of per-problem means, 95% cluster bootstrap, n = 450)

| contrast | vLLM (this run) | SGLang, job 6170083 |
|---|---|---|
| P1 = E(32,1024)/E(1,2048) | **0.872 [0.838, 0.905]** | 0.798 [0.778, 0.821] |
| P2 = T(64,1024)/T(1,2048) | **0.856 [0.824, 0.888]** | 0.754 [0.735, 0.775] |

Both upper bounds < 1: **outcome 1**. On vLLM, too, the token pick (1,2048)
is beaten in both units at the headline row, by a smaller margin than on
SGLang.

## Secondary (labelled secondary; not part of the decision rule)

- R = E(64,1024)/E(1,2048) = 1.071 [1.032, 1.110] (SGLang: 0.981
  [0.957, 1.009]). One round, each problem on one GPU. This is NOT a test of
  the three-way split (that needs a vLLM cost surface and frontier); no
  sentence may present it as one.
- Other hl3 contrasts: T(32,1024)/T(1,2048) = 0.782 [0.752, 0.811];
  E(64,1024)/E(32,1024) = 1.228 [1.224, 1.232]; T(64,1024)/T(32,1024) =
  1.096 [1.092, 1.100].
- Paired median ratios (paper style): P1 0.818 [0.670, 0.890];
  P2 0.803 [0.663, 0.871]; R 1.004 [0.835, 1.097].
- vLLM / SGLang cost on the same problems (SGLang both rounds averaged):
  (1,2048) wall 0.852 [0.823, 0.880], energy 0.853 [0.823, 0.881];
  (32,1024) wall 0.956 [0.952, 0.960], energy 0.932 [0.928, 0.935];
  (64,1024) wall 0.968 [0.966, 0.970], energy 0.930 [0.927, 0.933].
  vLLM is cheaper for all three, most for the single long stream; this is
  why the margins shrink.
- Answer check on vLLM samples (majority vote, ONE draw of w samples per
  problem; not the paper's expected-accuracy estimator): (1,2048) 0.600,
  (32,1024) 0.696, (64,1024) 0.762; paired differences vs (1,2048):
  +9.6 pts [+5.3, +13.8] and +16.2 pts [+11.8, +20.0]. Same sign as the
  paper's +16.4 / +20.4; not comparable in size (one draw, problems 50-499).

## Anything odd

- Driver 595.112.07 here vs 595.91.07 in job 6170083 (node image updated
  between Oct 27 and Oct 30). Within-run contrasts are unaffected; the
  cross-engine cost ratios mix engine and this driver change.
- Clocks not locked (no root), as in all runs; recorded in `gpu_state`.
- The first rows ran slower (warm-up); they are kept, as in every run.
