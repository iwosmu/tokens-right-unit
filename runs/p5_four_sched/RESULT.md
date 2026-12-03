# Result: independent-schedule serving replicates (p5-sched, J3)

Analysed 2026-12-01 with the pre-registered script, unchanged estimators:
`python scripts/p5_schedule_level.py --old-dir runs/p5_four_ls --old-job 5562514 --new-dir runs/p5_four_sched --new-job 6481160 6481161 6481162 6481163 6481164 6481165 6481166 6481167`
Full output: `schedule_level.txt`, `schedule_level.json`.

## Run

- Layout: eight single-GPU jobs on non-exclusive H100 nodes, one replicate each (PREANALYSIS.md, deviation 1, written before any data). The whole-node job 6480178 was cancelled before it started.
- Code: commit cd3adac. Each job verified PREANALYSIS.md sha256 a217af9f3f6bdc4298ad9a16ddc89f7d801a7c9ea4cb90eba346af7138df022b before it started a server (`code_sha256.<job>.txt`).
- All eight jobs COMPLETED, exit 0, with `DONE.rep<r>.<job>.txt` markers. Account hpc-tkajdanowicz-1763478893, partition lem-gpu-short.

| replicate | job | seed | first arm | node | elapsed | realized rate /s | other jobs on the node (start) | power-cap samples |
|---|---|---|---|---|---|---|---|---|
| 0 | 6481160 | 8 | static | r14-11 | 1:00:21 | 0.149 | 3 | 13% |
| 1 | 6481161 | 9 | static8 | r14-11 | 0:57:31 | 0.161 | 3 | 18% |
| 2 | 6481162 | 10 | static32 | r14-6 | 0:58:33 | 0.161 | 3 | 16% |
| 3 | 6481163 | 11 | controller | r14-7 | 1:03:37 | 0.143 | 3 | 11% |
| 4 | 6481164 | 12 | static32 | r14-12 | 0:59:49 | 0.155 | 3 | 9% |
| 5 | 6481165 | 13 | controller | r14-12 | 0:58:00 | 0.163 | 3 | 20% |
| 6 | 6481166 | 14 | static | r12-13 | 0:57:31 | 0.161 | 4 | 22% |
| 7 | 6481167 | 15 | static8 | r14-6 | 1:09:03 | 0.135 | 3 | 10% |

- sacct charge: 29,065 s on one GPU each = **8.07 GPU-h** (estimate 8, limit 11.3).
- Eight distinct GPUs on five nodes; each square used four distinct GPUs. "Other jobs" counts the jobs SLURM listed on the node when the replicate started, this replicate included in none of them; every node was shared. Enforced power limit 700 W on every GPU; the last column is the share of 10 Hz samples with the software power cap active over the whole replicate.

## Coverage checks (all pass)

- Every replicate: 4 arms x 120 queries, every arm closed with its ARM_DONE row, arm configurations as registered, the same problem sequence in all four arms of a replicate.
- Seeds 8-15 and arm orders as registered (the script refuses anything else). The nine schedules have nine different problem sequences.
- Request errors 0, empty answers 0, largest submission lag 0.02 s, in all eight replicates.
- No replicate was excluded or rerun.

## Primary estimands

Unit = schedule. "Combined" = the eight new schedules plus the seed-7 square as one value (mean of its four replicates); t interval, df 8. "New alone": df 7.

| estimand | seed-7 square (4 replicates) | new schedules, seeds 8-15 | new alone: mean, 95% interval | combined 9: mean, 95% interval | outcome |
|---|---|---|---|---|---|
| A_slo, (8,8192) − default, SLO points | +30.0, +23.3, +26.7, +20.0 | +32.5, +35.0, +38.3, +35.8, +34.2, +28.3, +29.2, +31.7 | +33.1 [+30.3, +36.0] | **+32.2 [+29.0, +35.4]** | RESOLVED > 0 |
| A_lat, median latency, s | −37.1, −32.1, −38.0, −35.9 | −51.0, −54.6, −66.7, −61.0, −53.3, −58.4, −61.2, −40.6 | −55.9 [−62.5, −49.2] | **−53.6 [−61.3, −45.9]** | RESOLVED < 0 |
| A_lat, % of default | −45.1, −41.3, −46.2, −43.4 | −52.2, −50.8, −57.3, −59.9, −53.9, −52.3, −47.4, −44.1 | −52.2 [−56.5, −48.0] | **−51.3 [−55.5, −47.1]** | RESOLVED < 0 |
| A_E, board energy, % | −21.7, −21.0, −22.4, −21.4 | −23.5, −24.3, −26.0, −24.5, −22.0, −24.8, −25.5, −20.7 | −23.9 [−25.4, −22.4] | **−23.7 [−25.1, −22.3]** | RESOLVED < 0 |
| B_slo, controller − (8,8192), SLO points | −15.0, −1.7, −7.5, −10.8 | −4.2, −10.0, −10.8, −9.2, −4.2, −4.2, **+3.3**, −5.8 | −5.6 [−9.4, −1.8] | **−6.0 [−9.4, −2.6]** | RESOLVED < 0 |
| B_E, controller − (8,8192), board energy, % | +16.8, +20.6, +14.4, +13.2 | +13.3, +11.5, +16.0, +15.9, +16.0, +15.6, +12.6, +13.7 | +14.3 [+12.8, +15.8] | **+14.5 [+13.2, +15.9]** | RESOLVED > 0 |

Decision rule, as registered: every primary estimand is RESOLVED on the combined nine schedules, and the eight new schedules alone give the same verdict for each. "In every replicate" (all 12 replicates the same sign) holds for A_slo, A_lat, A_E and B_E. It does **not** hold for B_slo: the controller attained 3.3 points more than (8,8192) on the seed-14 schedule, so its deficit holds in 11 of 12 replicates and 8 of 9 schedules.

Arm levels on the eight new schedules (mean of replicates): SLO attainment default 43.7%, (8,8192) 76.8%, controller 71.1%, (32,4096) 66.6%. Median latency: default 92 to 129 s, (8,8192) 41 to 68 s.

## Predictions against the result

- A_slo: predicted +18 to +30 points, resolved. Resolved, but larger than predicted: +33.1 on the new schedules (7 of 8 above the simulator's per-seed value).
- A_lat: predicted resolved < 0. Yes.
- A_E: predicted −19 to −23%. Mean −23.9%, just outside the range, same sign.
- B_slo: predicted −3 to −10 points, with only about 45% for "resolved". Mean −5.6, and it is resolved. The simulator's per-seed values (−7.5, −2.5, −1.2, −4.2, −6.7, −4.2, −1.7, −2.1) do not track the measured ones (−4.2, −10.0, −10.8, −9.2, −4.2, −4.2, +3.3, −5.8).
- B_E: predicted +9 to +18%. +14.3%, resolved.

## Secondary (registered as secondary; no decision rule)

- Accuracy, (8,8192) − default: seed-7 square +0.0, +0.0, +0.8, −0.8; new schedules +0.0, −1.7, +0.0, −0.8, −0.8, −3.3, −0.8, −1.7. Combined **−1.0 points [−1.9, −0.2]**; new alone −1.1 [−2.0, −0.2]. On the new schedules (8,8192) is lower in six and equal in two. The seed-7 square's "no detected accuracy change" does not extend to independent schedules.
- Accuracy, controller − (8,8192): combined −0.2 [−1.2, +0.9], unresolved.
- Median latency, controller − (8,8192): combined +6.0 s [+0.2, +11.8]; new alone +5.0 [−1.2, +11.3] (one schedule −11.5 s).
- (32,4096) − (8,8192), SLO points: seed-7 square −29.2, −19.2, −20.0, −17.5; new schedules −2.5, −23.3, −30.0, +6.7, −2.5, −19.2, −23.3, +12.5. Combined **−11.5 [−23.1, +0.2], unresolved**; new alone −10.2 [−23.4, +3.0]. (32,4096) beat (8,8192) on two schedules.
- (32,4096) − (8,8192), board energy: combined +38.5% [+36.8, +40.2]; new range +35.7 to +43.1%.
- Energy order E(8,8192) < E(controller) < E(default) < E(32,4096): holds in all 12 replicates.

## Post hoc (not registered; description only)

- (32,4096) against the default on SLO: seed-7 square +0.8, +4.2, +6.7, +2.5 points; new schedules +30.0, +11.7, +8.3, +42.5, +31.7, +9.2, +5.8, +44.2 (mean +22.9). The seed-7 result "indistinguishable from the default" is specific to that schedule.
- The (32,4096) contrast follows the realized arrival rate: on the three schedules at 0.135 to 0.149 /s it reads −2.5, +6.7, +12.5 points against (8,8192); on the five at 0.155 to 0.163 /s it reads −2.5, −19.2, −23.3, −23.3, −30.0.
- Controller switches to (64,4096): 12 to 20 per replicate on the new schedules (seed-7 square: 13 to 16).
- Occupancy medians on the new schedules: default 98.5 to 159, (8,8192) 32 to 46 (maxima 64 to 97), controller 75 to 100.5, (32,4096) 182.5 to 323 (maxima 300 to 623).

## Anything odd

- Layout deviation (single-GPU jobs on shared nodes) was decided and written down before any data. Its expected cost was extra noise from neighbours. The data show no sign of it: the spread across the eight new schedules, which includes schedule-to-schedule variance, is not larger than the spread within the seed-7 square for the SLO contrasts (A_slo sd 3.4 against 4.3; B_slo 4.6 against 5.6; B_E 1.8 against 3.3). A_E spreads more (1.8 against 0.6), as different schedules should.
- Replicates 0 and 1 ran on r14-11, the node of the seed-7 square, on two of its GPUs.
- The default arm did worse on the new schedules than on seed 7 (SLO 37.5 to 49.2% against 51.7 to 59.2%), which is why A_slo came out above the predicted range. Seed 7 was the most favourable schedule for the default arm, not a typical one.
- Smoke runs 6480004 and 6481096 (6 queries per arm, seeds 99 and 104) are in `runs/p5_four_sched_smoke` and enter no analysis.
