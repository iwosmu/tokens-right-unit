# Result: calibration tail re-measured with the fixed client (calib-tail, J1)

Analysed 2026-12-01 with the pre-registered scripts, unchanged:
- `python scripts/calib_tail_summary.py --dir runs/calib_tail --job 6481197 6481198 6481203 6481204 --pred runs/calib_tail/predictions.insitu.json` → `summary.txt`, grids `calib_h100_{7b,1p5b}.tailmeasured.jsonl` (M1) and `.tailmeasured_decode.jsonl` (M2)
- `python scripts/calib_tail_audit.py --dir runs/calib_tail --reversal-ci <HEAD export>/scripts/reversal_ci.py` → `audit.txt`, CSVs and logs in `audit/`

## Run

- Layout: four single-GPU jobs on shared H100 nodes, one shard each (PREANALYSIS.md deviation 1). Harness with the keep-alive fix (addendum 2). Commit 9bef4ae; each job verified PREANALYSIS.md sha256 13b34ca04eece018761dac3ad2f632398187a62d1b4ea5273dff84397c1fd611 before it started a server.
- Account hpc-tkajdanowicz-1763478893, partition lem-gpu-short. All four COMPLETED, exit 0, `SHARD_DONE` and DONE markers present, no transport error.

| shard | job | node | GPU | elapsed | idle W |
|---|---|---|---|---|---|
| 7B round 0 | 6481197 | r14-9 | GPU-2fb5fced | 0:47:56 | 119.8 |
| 7B round 1 | 6481203 | r14-6 | GPU-352526f1 | 0:47:40 | 114.9 |
| 1.5B round 0 | 6481198 | r14-9 | GPU-d27696f1 | 0:39:57 | 125.6 |
| 1.5B round 1 | 6481204 | r14-12 | GPU-0e75033c | 0:39:42 | 118.3 |

- sacct charge: 7B shards 1.59 GPU-h; 1.5B shards 1.33 GPU-h (these two jobs also hold the 1.5B mixed-context shard of J2). Void shards of the old harness: 0.23 GPU-h. Smokes: see the ledger in `runs/p5_four_sched/STATUS.md`.
- Correction to deviation 1: its text assigns round 0 to even-numbered nodes and round 1 to odd-numbered ones. The submitted exclude lists did the reverse (round 0 on r14-9, round 1 on r14-6 and r14-12). The property the rule protects holds: the two shards of a model ran on different nodes and GPUs.
- Void by addendum 2 (old harness, commit cd3adac): files with job ids 6481135, 6481136, 6481140. They enter nothing below.
- Coverage: every cell has 10 repetitions (5 per GPU). No repetition was dropped. Replay cache fraction 0.998 to 1.000 in every cell that holds its batch.
- Two 7B tail cells do not hold their nominal batch, as predicted from the KV pool: (512, 2048) reached 466 to 467 running requests and (128, 8192) reached 123. They are not judged in T1 or T2 and get in-situ model rows in the audit grids, flagged.

## (a) Shipped, in-situ-predicted and measured, per cell

Rates in tokens/s, power in W. "ctx" is the grid's context label. R_old and P_old use the shipped window definition (fresh pass; the window includes the batch's own prefill). R_eng is the engine-side decode rate at full nominal batch (scheduler log). P_dec is decode-only board power (addendum 1). Brackets: minimum and maximum over the 10 repetitions.

### 7B (in-situ reference: calib_only fit)

| B | ctx | role | shipped rate | in-situ rate | measured R_old | measured R_eng | R_old / shipped | R_eng / in-situ | shipped W | in-situ W | P_old | P_dec | P_dec − in-situ | T2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 512 | anchor | 1771 | 1842 | 1880 [1870, 1895] | 1874 | 1.06 | 1.02 | 447.9 | 405.3 | 422.6 | 388.2 | −17 | |
| 64 | 512 | anchor | 6032 | 6433 | 6294 [6176, 6316] | 6393 | 1.04 | 0.99 | 579.3 | 497.9 | 565.4 | 479.9 | −18 | |
| 128 | 512 | tail | 5830 | 9749 | 10566 [9324, 10661] | 10397 | **1.81** | 1.07 | 545.4 | 589.0 | 613.9 | 551.1 | −38 | FAIL |
| 256 | 512 | tail | 7062 | 15513 | 14858 [14300, 14966] | 15548 | **2.10** | 1.00 | 557.5 | 689.4 | 658.7 | 673.7 | −16 | pass |
| 512 | 512 | tail | 6481 | 22024 | 18727 [18211, 19744] | 19910 | **2.89** | 0.90 | 528.9 | 689.4 | 659.0 | 682.5 | −7 | FAIL |
| 16 | 2048 | anchor | 1618 | 1701 | 1697 [1690, 1710] | 1709 | 1.05 | 1.00 | 531.3 | 426.9 | 523.7 | 396.1 | −31 | |
| 64 | 2048 | anchor | 4728 | 4986 | 4891 [4834, 4925] | 4951 | 1.03 | 0.99 | 621.4 | 539.7 | 617.5 | 517.4 | −22 | |
| 128 | 2048 | tail | 4525 | 6771 | 7040 [6941, 7114] | 7091 | **1.56** | 1.05 | 609.1 | 619.7 | 654.5 | 598.2 | −22 | FAIL |
| 256 | 2048 | tail | 5230 | 9127 | 9176 [9139, 9279] | 9209 | **1.75** | 1.01 | 621.1 | 689.4 | 685.6 | 685.0 | −4 | pass |
| 416 | 2048 | feasible | - | 10537 | 10058 [9957, 10151] | 10062 | - | 0.95 | - | 689.4 | 686.0 | 687.8 | −2 | pass |
| 512 | 2048 | tail, batch not held (466) | 4930 | 11049 | 8531 [8457, 8760] | - | 1.73 | - | 613.0 | 689.4 | 674.2 | - | - | - |
| 16 | 8192 | anchor | 1250 | 1301 | 1305 [1298, 1315] | 1306 | 1.04 | 1.00 | 607.1 | 487.7 | 606.4 | 463.5 | −24 | |
| 64 | 8192 | anchor | 2550 | 2624 | 2604 [2586, 2617] | 2622 | 1.02 | 1.00 | 672.5 | 608.5 | 664.3 | 603.1 | −5 | |
| 112 | 8192 | feasible | - | 2949 | 2957 [2937, 2973] | 2978 | - | 1.01 | - | 648.5 | 673.9 | 633.5 | −15 | pass |
| 128 | 8192 | tail, batch not held (123) | 2409 | 3046 | 2528 [2511, 2563] | - | 1.05 | - | 663.0 | 656.6 | 667.7 | - | - | - |

### 1.5B (in-situ reference: all-source fit)

| B | ctx | role | shipped rate | in-situ rate | measured R_old | measured R_eng | R_old / shipped | R_eng / in-situ | shipped W | in-situ W | P_old | P_dec | P_dec − in-situ | T2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 16 | 512 | anchor | 4267 | 5022 | 5025 [3826, 5130] | 5000 | 1.18 | 1.00 | 330.5 | 314.3 | 288.5 | 310.7 | −4 | |
| 64 | 512 | anchor | 14072 | 15690 | 16108 [13783, 16381] | 16477 | 1.14 | 1.05 | 460.1 | 399.9 | 424.8 | 416.9 | +17 | |
| 128 | 512 | tail | 10651 | 15623 | 19083 [17062, 21120] | 16934 | **1.79** | 1.08 | 399.6 | 399.9 | 407.3 | 350.8 | −49 | FAIL |
| 256 | 512 | tail | 11499 | 24210 | 34085 [28381, 42975] | 30859 | **2.96** | 1.27 | 390.4 | 399.9 | 494.4 | 509.8 | +110 | FAIL |
| 512 | 512 | tail | 10135 | 33384 | 35084 [31946, 41102] | 41208 | **3.46** | 1.23 | 351.9 | 489.7 | 534.2 | 572.2 | +83 | FAIL |
| 16 | 2048 | anchor | 3836 | 4496 | 4391 [3263, 4408] | 4416 | 1.14 | 0.98 | 448.3 | 351.8 | 429.5 | 356.3 | +5 | |
| 64 | 2048 | anchor | 10533 | 11488 | 11344 [9273, 11547] | 11808 | 1.08 | 1.03 | 589.7 | 472.8 | 600.9 | 470.7 | −2 | |
| 128 | 2048 | tail | 9819 | 11452 | 15029 [13615, 16830] | 15298 | **1.53** | 1.34 | 553.5 | 472.8 | 612.2 | 525.6 | +53 | FAIL |
| 256 | 2048 | tail | 10894 | 15476 | 17726 [17079, 17836] | 19115 | **1.63** | 1.24 | 551.2 | 493.4 | 626.0 | 614.5 | +121 | FAIL |
| 512 | 2048 | tail | 9655 | 18773 | 19101 [18422, 19304] | 21513 | **1.98** | 1.15 | 522.1 | 569.5 | 634.2 | 657.5 | +88 | FAIL |
| 16 | 8192 | anchor | 2793 | 3167 | 3090 [3075, 3102] | 3111 | 1.11 | 0.98 | 573.5 | 446.4 | 597.4 | 432.5 | −14 | |
| 64 | 8192 | anchor | 5368 | 5545 | 5603 [5544, 5633] | 5721 | 1.04 | 1.03 | 648.4 | 575.8 | 647.2 | 590.2 | +14 | |
| 128 | 8192 | tail | 5154 | 5537 | 6290 [6196, 6319] | 6398 | **1.22** | 1.16 | 643.1 | 575.8 | 659.8 | 629.3 | +54 | FAIL |
| 256 | 8192 | tail | 5533 | 6333 | 6953 [6882, 7007] | 7007 | **1.26** | 1.11 | 649.8 | 598.9 | 676.1 | 672.3 | +74 | FAIL |

## Pre-registered outcomes

**T1, wave defect: confirmed in every tail cell that holds its batch**, both models (minimum over repetitions above the shipped median in all 13 cells). The shipped tail rows understate the decode rate by a factor of 1.56 to 2.89 (7B) and 1.22 to 3.46 (1.5B). The error grows with batch and shrinks with context.

**T2, in-situ tail: outcome B for both models.**
- 7B: 4 of 7 cells pass. Failures: (128, 512) rate +6.7% and power −38 W; (128, 2048) power −22 W (rate +4.7%, inside the margin); (512, 512) rate −9.6%. The in-situ rate is within 10% and the in-situ power within 38 W in every 7B cell.
- 1.5B: 0 of 8 cells pass. The engine rate exceeds the in-situ rate by 8% to 34% in every cell, and decode power differs by −49 W to +121 W. The September in-situ tail for the 1.5B is not confirmed.
- By the rule, the camera-ready uses the measured rows, not the model, in the failing cells.

**Anchors.** 7B: median measured / shipped 1.044 (range 1.02 to 1.06), within 5%. 1.5B: median 1.125 (range 1.04 to 1.18), **more than 5%: the level moved** between the shipped run and this one (node, driver, day, or the harness; the cause is not established). The in-situ field agrees with the new 1.5B anchors within 5%. Tail ratios divided by the anchor ratio of the same context:
- 7B: (128, 512) 1.72; (256, 512) 2.00; (512, 512) 2.75; (128, 2048) 1.49; (256, 2048) 1.68.
- 1.5B: (128, 512) 1.54; (256, 512) 2.55; (512, 512) 2.98; (128, 2048) 1.38; (256, 2048) 1.46; (512, 2048) 1.78; (128, 8192) 1.14; (256, 8192) 1.17.
The wave defect is confirmed in every cell after this normalisation too.

**Decode-only power against the shipped window (anchors).** The shipped window over-reads decode power by 34 to 143 W (7B) and by up to 165 W (1.5B; in one cell, (16, 512), it reads 22 W below the decode-only value). The over-read grows with context, as expected from prefill inside the window.

## (b) T3, by-load audit with the measured rows

The baseline rerun is byte-identical to `runs/insitu_audit/*.baseline.propshare.csv` and to the canonical `math500.reversal_ci_byload_16k.csv` for both models.

**M1 (primary): shipped grid, tail rows replaced by the measured rows in the shipped definition.**

| model | significance counts that change against the shipped baseline | frontier picks that change |
|---|---|---|
| 7B | **b = 64 latency: 8/11 → 9/11** (row (4, 8192): (32, 4096) +0.009 n.s. → (64, 4096) +0.019 significant). All other counts unchanged, all energy counts unchanged. | 7 rows, all latency, all toward a wider configuration: b = 32 row (2, 16384); b = 64 rows (1, 1024), (1, 2048), (1, 4096), (1, 8192), (2, 16384), (4, 8192) |
| 1.5B | **b = 64 latency: 9/10 → 10/10** (row (4, 4096): (32, 2048) +0.013 n.s. → (64, 2048) +0.029 significant). All other counts unchanged, all energy counts unchanged. | 11 rows, all latency, all toward a wider configuration: b = 16 row (1, 4096); b = 32 rows (1, 4096), (2, 8192); b = 64 rows (1, 1024), (1, 2048), (1, 4096), (1, 8192), (1, 16384), (2, 4096), (2, 8192), (4, 4096) |

So: yes, one significance count changes per model, both at b = 64 in latency and both upward by one row; no energy count and no count at b ≤ 32 changes. Frontier picks change only in latency rows at b ≥ 32 (7B) and b ≥ 16 (1.5B).

Against the September tail-patched audit (in-situ model rows in the tail): 7B differs in one count (the same b = 64 latency 8/11 → 9/11) and 2 picks; 1.5B differs in no count and 3 picks.

Prediction check: I predicted that M1 repeats the September audit. It does not for the 7B (one count and two picks differ). For the 1.5B the counts repeat and three picks differ.

**M2 (secondary): decode power in every row (September `tailpatched_power` grid, tail rows replaced by measured decode-only rows).** Against the September `tailpatched_power` audit: 7B one count (b = 64 latency 8/11 → 9/11) and 2 picks; 1.5B no count and 3 picks. Against the shipped baseline M2 also differs in energy counts (7B b = 1: 1/1 → 2/2; 1.5B b = 0: 11/11 → 11/12, b = 1: 7/9 → 9/10, b = 2: 6/6 → 5/5, b = 4: 5/5 → 3/3). Those energy differences come from the decode-power definition of the September base grid, not from the new tail rows: they are identical in the September audit. Base grids: `../next/runs/insitu/calib_h100_7b_tailpatched_power.jsonl` sha256 da172fb025e4..., `calib_h100_1p5b_tailpatched_power.jsonl` sha256 b8216f9158e6....

In both M1 and M2 no energy candidate appears from b = 2 (7B) or from b = 16 (1.5B), as in the shipped results.

## Post hoc (not registered; description only)

- Anchor-normalised M1 (`audit.posthoc_anchor_normalised.txt`): measured tail rates divided by the anchor ratio of the same context, so that the tail rows sit at the level of the shipped low-batch rows. The 1.5B count change stays (b = 64 latency 9/10 → 10/10). The 7B count change disappears (8/11 stays; the grid then reproduces the September tail-patched audit exactly, 0 counts and 0 picks different). The 7B flip rests on a gain of +0.019 against +0.009 and on a 4% level difference; it is fragile.
- 1.5B, context 512: repetitions spread widely ((256, 512): 28,381 to 42,975 tokens/s; the two GPUs differ by 13% at (128, 512)). At 20,000 to 40,000 tokens/s on a 12-CPU allocation of a shared node the client and the server's CPU side may limit the rate. Treat these three cells as lower-precision.
- 7B cells that do not hold their batch: measured in the shipped definition they give 8531 tokens/s at 466 streams ((512, 2048)) and 2528 at 123 streams ((128, 8192)); the in-situ field predicts 10,726 at 448 and 3012 at 122.

## What this changes for the paper

- The paper's by-load sentence (main.tex l.539-546: "at 7B, 8 of 11 candidate rows are significant at every b from 0 to 64; at 1.5B, 12 of 13 through b=32 and 9 of 10 at b=64") rests on tail rows that understate the decode rate 1.2x to 3.5x. With measured rows: 1.5B b = 64 becomes 10 of 10 (robust); 7B b = 64 becomes 9 of 11 in the registered analysis and stays 8 of 11 after anchor normalisation (fragile). Everything at b ≤ 32 and every energy count is unchanged. "No candidate from b=2 (7B) or b=16 (1.5B)" is unchanged.
- The latency-optimal configurations at b = 64 (and some at b = 16 to 32) move to width 64. Any table cell or sentence that names a b = 32 or b = 64 latency challenger needs the new pick (list above).
- No published number was changed. The shipped grids and CSVs are untouched; the measured grids are separate files in this directory.
