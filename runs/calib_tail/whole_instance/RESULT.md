# Result: whole-instance numbers under load on the measured calibration tail

CPU-only follow-up to `runs/calib_tail/RESULT.md` (2026-12-01). No GPU, no new measurement, no shipped file changed, paper not edited.

Grids:
- **(a)** shipped: `runs/calib_h100_{7b,1p5b}/calib.jsonl`
- **(b)** M1, registered primary: `runs/calib_tail/calib_h100_{7b,1p5b}.tailmeasured.jsonl` (shipped grid, tail rows replaced by measured rows)
- **(c)** M1 anchor-normalised, post hoc sensitivity: `runs/calib_tail/posthoc_anchor_normalised/calib_h100_{7b,1p5b}.tailmeasured.jsonl` (measured rates divided by the anchor ratio of the same context)

Commands:
1. `python runs/calib_tail/whole_instance/make_anchor_normalised_grid.py` (grid c; byte-identical to the grid of the first post hoc audit)
2. `python scripts/calib_tail_audit.py --dir runs/calib_tail/posthoc_anchor_normalised --reversal-ci <HEAD export>/scripts/reversal_ci.py` (slot-share by-load CSVs of grid c)
3. `python runs/calib_tail/whole_instance/whole_instance.py` → `out/report.txt`, `out/results.json`, `out/whole_instance.<run>.<grid>.csv` (every row below except Fig. 2)
4. `python runs/calib_tail/whole_instance/regen_fig2.py` → `fig/` (Fig. 2)

**Every shipped baseline value reproduces on grid (a)** (`out/report.txt`, 19 checks, last line "ALL SHIPPED BASELINE VALUES REPRODUCE"). Cross-checks on (a): the b = 0 rows equal `runs/<run>/math500.reversal_ci_shelltotal_16k.csv` row for row; the latency rows equal the by-load CSV of the same grid at every b (also on b and c); the largest gain per b equals `scripts/figures.py:meter_series`; the pick-difference counts equal `runs/rebuttal_checks/meter_coincidence_tail.txt`.

Only live batches above 64 touch the tail, and only through the batch-128 rows (b + w ≤ 128 on this grid). So b = 0 never changes, and b = 64 changes most.

## The table

Line numbers are those of `../aaai27-paper/main.tex` at 2655a8c.

| # | paper line | statement | printed | (a) shipped | (b) M1 | (c) M1 anchor-norm. | (b) = (c)? | command |
|---|---|---|---|---|---|---|---|---|
| 1 | l.590-592 | whole-instance: significant reversal at every b through 64 | yes | yes | yes | yes | yes | 3 |
| 1 | l.592 | range of the largest significant gain, 7B | +16.4 to +20.4 | +16.4 to +20.4 | +16.4 to +20.4 | +16.4 to +20.4 | yes | 3 |
| 1 | l.592 | same, 1.5B | +17.2 to +23.9 | +17.2 to +23.9 | +17.2 to +23.9 | +17.2 to +23.9 | yes | 3 |
| 2 | l.594-595 | CoV of implied average power, 7B, b = 0 | 15.0% | 15.0% | 15.0% | 15.0% | yes | 3 |
| 2 | l.595 | same, b = 64 | 3.7% | 3.7% | **3.1%** | **3.1%** | yes | 3 |
| 3 | l.596-597 | 7B energy pick ≠ latency pick, b = 0 | 10 of 11 | 10/11 | 10/11 | 10/11 | yes | 3 |
| 3 | l.597-598 | same, b = 8 | 6 of 11 | 6/11 | 6/11 | 6/11 | yes | 3 |
| 3 | l.598 | same, b = 64 | none | 0/11 | **2/11** | 0/11 | **no** | 3 |
| 3 | l.599 | 1.5B energy pick ≠ latency pick, b = 0 | 12 of 13 | 12/13 | 12/13 | 12/13 | yes | 3 |
| 3 | l.599-600 | same, b = 64 | 4 of 10 | 4/10 | **0/10** | **2/10** | **no** | 3 |
| 4 | l.148 (Table 1) | whole-instance, b = 0, significant/candidate rows | 4/6, 11/13 | 4/6, 11/13 | 4/6, 11/13 | 4/6, 11/13 | yes | 3 |
| 4 | l.149-150 (Table 1) | "7B: every row by b = 64" | every row | every row | **not every row** (2 of 11 differ) | every row | **no** | 3 |
| 4 | l.180 | "at 1.5B four rows still differ" | 4 | 4 | **0** | **2** | **no** | 3 |
| 5 | l.554-555 | latency, 7B, b = 0 to 32 (each b) | 8 of 11 | 8/11 | 8/11 | 8/11 | yes | 3 |
| 5 | l.555 | latency, 7B, b = 64 | "at least 8" (submission: 8) | 8/11 | **9/11** | 8/11 | **no** | 3 |
| 5 | l.555 | latency, 1.5B, b = 0 to 32 (each b) | 12 of 13 | 12/13 | 12/13 | 12/13 | yes | 3 |
| 5 | l.556 | latency, 1.5B, b = 64 | 10 of 10 (submission: 9 of 10) | 9/10 | **10/10** | **10/10** | yes | 3 |
| 6 | Fig. 2 | plotted points | - | shipped figure | 7 markers move | same 7 markers | yes (PNG byte-identical) | 4 |
| 7 | l.650-651 | table rule, final surface: (32,4k) at every bucket | every bucket | every bucket | every bucket | every bucket | yes | 3 |
| 7 | l.648-650 | table rule, earlier surface: (8,8k) but (64,4k) at b = 32 | b = 32 only | b = 32 only | **(64,4k) at b = 16, 32, 64** | **(64,4k) at b = 16, 32, 64** | yes | 3 |
| 7 | l.691, l.693 | KV ceilings, (8,8k) and (32,4k) | 122, 106 | 122, 106 | 122, 106 | 122, 106 | yes | 3 |
| 8 | l.679-680 | (32,4k) predicted below (8,8k) "at every bucket" | 4.4-20.6% | 4.4-20.6% | **4.4-26.0%** | **4.4-25.3%** | no (0.7 points at b = 64) | 3 |
| 8 | l.144, l.407, l.558, l.742-743 | slot-share: no candidate from b = 2 (7B), b = 16 (1.5B) | 2, 16 | 2, 16 | 2, 16 | 2, 16 | yes | 2, 3 |
| 8 | l.143 (Table 1) | slot-share, b = 0 | 8/8, 11/11 | 8/8, 11/11 | 8/8, 11/11 | 8/8, 11/11 | yes | 2, 3 |

## Per b (from `out/report.txt`)

Whole-instance energy, largest significant gain (points):

| model | grid | b=0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| 7B | a | 16.4 | 16.4 | 16.4 | 20.3 | 20.3 | 20.3 | 20.4 | 16.4 |
| 7B | b, c | 16.4 | 16.4 | **20.3** | 20.3 | 20.3 | **20.4** | 20.4 | **20.4** |
| 1.5B | a | 17.2 | 17.2 | 21.4 | 21.4 | 21.4 | 22.1 | 23.9 | 22.1 |
| 1.5B | b, c | 17.2 | 17.2 | 21.4 | 21.4 | 21.4 | **23.9** | 23.9 | **23.9** |

Whole-instance energy, significant/candidate rows: identical on all three grids. 7B 4/6, 6/8, 7/8, 8/9, 8/9, 8/10, 8/11, 8/11; 1.5B 11/13, 11/13, 11/13, 11/13, 12/13, 12/13, 12/13, 10/10.

Latency, significant/candidate rows:

| model | grid | b=0 to 32 (each) | b=64 |
|---|---|---|---|
| 7B | a | 8/11 | 8/11 |
| 7B | b | 8/11 | **9/11** |
| 7B | c | 8/11 | 8/11 |
| 1.5B | a | 12/13 | 9/10 |
| 1.5B | b, c | 12/13 | **10/10** |

CoV of implied average power E_tot/T over all priced configurations, % (sample sd / mean):

| model | grid | b=0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| 7B | a | 15.0 | 14.2 | 13.6 | 12.4 | 10.6 | 8.2 | 5.2 | 3.7 |
| 7B | b, c | 15.0 | 14.2 | 13.6 | 12.5 | 10.8 | 8.5 | 5.7 | **3.1** |
| 1.5B | a | 24.0 | 22.8 | 22.1 | 21.0 | 18.9 | 16.3 | 14.0 | 11.6 |
| 1.5B | b | 24.0 | 22.8 | 22.1 | 21.0 | 19.0 | 16.3 | 14.1 | 11.6 |
| 1.5B | c | 24.0 | 22.8 | 22.1 | 21.0 | 19.0 | 16.3 | 14.1 | 11.5 |

Energy pick ≠ latency pick, rows / rows with a reversal:

| model | grid | b=0 | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|---|---|
| 7B | a | 10/11 | 10/11 | 10/11 | 7/11 | 6/11 | 3/11 | 1/11 | 0/11 |
| 7B | b | 10/11 | 10/11 | 9/11 | 7/11 | 6/11 | 2/11 | 2/11 | **2/11** |
| 7B | c | 10/11 | 10/11 | 9/11 | 7/11 | 6/11 | 2/11 | 2/11 | 0/11 |
| 1.5B | a | 12/13 | 11/13 | 11/13 | 10/13 | 9/13 | 3/13 | 0/13 | 4/10 |
| 1.5B | b | 12/13 | 11/13 | 11/13 | 10/13 | 9/13 | 1/13 | 2/13 | **0/10** |
| 1.5B | c | 12/13 | 11/13 | 11/13 | 10/13 | 9/13 | 2/13 | 2/13 | **2/10** |

Rows that differ at b = 64 (token row: energy pick, latency pick):
- 7B (b): (1,4096): (32,2048), (64,2048); (4,8192): (32,4096), (64,4096). In both the latency pick is the wider one.
- 1.5B (c): (1,4096): (64,2048), (32,2048); (1,8192): (16,4096), (8,4096).
- 1.5B (a), the printed four: (1,8192), (2,4096), (1,16384), (4,4096).

## What holds and what does not

- **Holds on (b) and (c):** item 1 in full (a significant whole-instance reversal at every b, and both printed ranges); CoV at b = 0; every b = 0 count; the pick-difference counts at b = 0 and b = 8; Table 1 "4/6, 11/13"; the slot-share boundaries; the final-surface table (32,4k) at every bucket; the KV ceilings.
- **Changes, (b) and (c) agree:** CoV at b = 64 is 3.1%, not 3.7% (flatter, same reading); 1.5B latency at b = 64 is 10/10; the earlier-surface table rule gives (64,4k) at b = 16, 32 and 64, not at b = 32 only.
- **Changes, (b) and (c) disagree:** the b = 64 coincidence counts. 7B: "none" becomes 2 of 11 on (b) and stays 0 of 11 on (c). 1.5B: "4 of 10" becomes 0 of 10 on (b) and 2 of 10 on (c). The count is not stable to a 3% to 16% level shift of the batch-128 rows, in either model, and the two models swap roles between (a) and (b). 7B latency at b = 64 is 9/11 on (b) and 8/11 on (c), as reported before.
- The qualitative sentence survives on every grid: the picks differ on most rows at b = 0 (10/11, 12/13) and on at most 2 rows at b ≥ 16 on (b) and (c). "7B: every row by b = 64" and "at 1.5B four rows still differ" do not.

## Fig. 2 (item 6)

- New files: `fig/fig3_regime.b_m1.worktree.{pdf,png}` (M1) and the same for `a_shipped` and `c_m1_anchornorm`, each also in a `.head` variant. Inputs: the M1 by-load CSVs `runs/calib_tail/audit/h100_{7b,1p5b}.byload_16k.tailmeasured.propshare.csv` and the M1 grids. No shipped figure or CSV was written (sha256 of the shipped figures, by-load CSVs and grids equal before and after).
- Version: `scripts/figures.py` has uncommitted edits (figure size, font sizes, legend labels "slot-share" and "whole-instance"). They do not touch the data path. I ran both versions. **The working-tree version on the shipped grid reproduces the camera-ready figure `../aaai27-paper/figs/fig3_regime.png` byte for byte.** The HEAD version does not reproduce a shipped figure pixel for pixel: it gives 1133 x 597 pixels against 1124 x 597 for `paper/figs/fig3_regime.png` (July; local fonts or matplotlib version) and it has the old legend labels and size. Use the working-tree variant.
- What changes visibly, M1 against shipped (seven markers, none changes between filled and open):
  - 7B panel, latency (dashed, squares): b = 64 rises 16.4 → 20.4. The drop at the right end disappears; the line is flat at 20.4.
  - 7B panel, whole-instance (dotted, triangles): b = 2 rises 16.4 → 20.3 (the step up moves from b = 4 to b = 2); b = 16 20.3 → 20.4 (not visible); b = 64 rises 16.4 → 20.4 (no drop).
  - 1.5B panel, latency: b = 64 rises 22.1 → 23.9 (no drop).
  - 1.5B panel, whole-instance: b = 16 rises 22.1 → 23.9 and b = 64 rises 22.1 → 23.9; the curve joins the latency line from b = 16 instead of only at b = 32.
  - Slot-share curves: unchanged in both panels.
- (b) and (c) give the same figure (PNG byte-identical).

## Serving section (item 7, information only)

- Final accuracy surface (`math500.accmatrix_16k.json`): the table rule gives (32,4096) at every bucket on all three grids. No change.
- Earlier surface (`math500.accmatrix.json`): on the shipped grid (8,8192) at every bucket but b = 32, where it holds (64,4096). On (b) and (c) it holds (64,4096) at b = 16, 32 and 64 and (8,8192) at b = 0 to 8. The paper's sentence describes the table the controller actually ran with (built on the shipped grid), so it is correct as a description of the experiment; (8,8192) is still the modal entry (5 of 8 buckets). A table rebuilt on the measured tail would switch to (64,4096) more often.
- KV ceilings b ≤ 122 for (8,8192) and 106 for (32,4096): identical on all three grids. They do not depend on tail rates or power. They depend on which grid cells survive the KV filter (largest calibrated batch per context: 512, 512, 128, 32 at 512, 2k, 8k, 32k, the same in all three grids) and on the configuration's length profile. One caveat from the measurement: the engine holds 123 streams, not 128, at the 8k cell, so the filter's nominal limit is about 5 streams generous there.

## Other statements priced at b + w > 64 (item 8)

Found by `grep` for b-dependent statements in main.tex; the three values are in the table above.
- l.679-680, "(32,4k) ... predicted costs 4.4-20.6% below (8,8k)'s at every bucket": 4.4-26.0% on (b), 4.4-25.3% on (c). Only the b = 64 bucket moves (−20.6 → −26.0 / −25.3); b ≤ 32 is unchanged. The measured tail makes the surface's wrong prediction larger, not smaller.
- l.648-650, the controller's table: above.
- l.143-144, l.407, l.558, l.742-743, slot-share counts and boundaries: unchanged.
- l.139, l.405-406, l.741, "latency reversal at every mapped occupancy": holds; counts in item 5.
- l.53-54, l.409-411, l.743-745, "whole-instance ... not a proxy at any mapped occupancy, converges to wall-clock": item 1 holds; the convergence is items 2 and 3.
- Not affected (hardware measurements or b + w ≤ 64): the executed pairs under load (l.563-573, l.584-590), every b = 0 number, the device comparison, the live serving results.
