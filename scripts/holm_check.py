"""Multiplicity check behind the paper's Statistics paragraph.

Recomputes an empirical two-sided bootstrap p-value for every b=0 candidate
comparison in the shipped reversal CSVs (pairs are read from those CSVs; the
per-problem accuracies come from the frozen accuracy matrices), then applies
Holm correction both within each panel x unit family and once over all
comparisons pooled into a single family.

B is raised to 200,000 because B=2000 cannot resolve p-values below ~1e-3,
which is above the global-family Bonferroni threshold (0.05/116). Reproduces:
"83 of 93 significant rows retained; MATH-500 7B counts unchanged under both
attributions; both headline rows p<1e-4".

Usage:  python scripts/holm_check.py      (run from the archive root)
"""
import csv
import json

import numpy as np

B = 200_000
PANELS = [
    ("MATH-500 7B (slot-share)", "runs/h100_7b/math500.accmatrix_16k.json",
     "runs/h100_7b/math500.reversal_ci_byload_16k.csv"),
    ("MATH-500 7B (dedicated-total)", "runs/h100_7b/math500.accmatrix_16k.json",
     "runs/h100_7b/math500.reversal_ci_shelltotal_16k.csv"),
    ("MATH-500 1.5B (slot-share)", "runs/h100_1p5b/math500.accmatrix_16k.json",
     "runs/h100_1p5b/math500.reversal_ci_byload_16k.csv"),
    ("MATH-500 1.5B (dedicated-total)",
     "runs/h100_1p5b/math500.accmatrix_16k.json",
     "runs/h100_1p5b/math500.reversal_ci_shelltotal_16k.csv"),
    ("AIME 7B", "runs/h100_7b/aime.accmatrix.json",
     "runs/h100_7b/aime.reversal_ci.csv"),
    ("GPQA-diamond 7B", "runs/h100_7b/gpqa_diamond.accmatrix.json",
     "runs/h100_7b/gpqa_diamond.reversal_ci.csv"),
]


def load_acc(path):
    m = json.load(open(path))
    return ({(int(w), int(L)): np.asarray(v, dtype=np.float64)
             for (w, L), v in zip(m["configs"], m["acc"])}, len(m["pids"]))


def holm(items, alpha=0.05):
    order = sorted(items, key=lambda t: t[1])
    m, out, alive = len(order), {}, True
    for i, (key, p) in enumerate(order):
        if alive and p <= alpha / (m - i):
            out[key] = True
        else:
            alive = False
            out[key] = False
    return out


def main():
    rs = np.random.default_rng(20260725)
    draws = {}
    grand, per_family = [], {}
    for name, mat_path, csv_path in PANELS:
        acc, n = load_acc(mat_path)
        if n not in draws:
            draws[n] = rs.integers(0, n, size=(B, n))
        idx = draws[n]
        rows = [r for r in csv.DictReader(open(csv_path)) if r["b"] == "0"]
        for unit in ("joules", "seconds"):
            fam = []
            for r in (x for x in rows if x["unit"] == unit):
                x = (int(r["w_tok"]), int(r["L_tok"]))
                y = (int(r["w_opt"]), int(r["L_opt"]))
                d = acc[y] - acc[x]
                boot = d[idx].mean(axis=1)
                le = int((boot <= 0).sum())
                ge = int((boot >= 0).sum())
                p = min(1.0, 2.0 * (min(le, ge) + 1) / (B + 1))
                key = (name, unit, x, y)
                fam.append((key, p))
                grand.append((key, p, r["significant"] == "True",
                              float(r["delta"])))
            if fam:
                per_family[(name, unit)] = fam

    print(f"B = {B:,}   min attainable p = {2/(B+1):.2e}")
    print(f"global Bonferroni floor for {len(grand)} comparisons: "
          f"{0.05/len(grand):.2e}\n")

    print("--- within panel x unit families (as in the paper's Table 1) ---")
    changed = []
    for (name, unit), fam in per_family.items():
        dec = holm(fam)
        unadj = sum(1 for k, p, s, d in grand
                    if k[0] == name and k[1] == unit and s)
        print(f"  {name:32s} {unit:8s}  unadj {unadj}/{len(fam)}"
              f"  ->  Holm {sum(dec.values())}/{len(fam)}")
        for k, p, s, d in grand:
            if k[0] == name and k[1] == unit and s != dec[k]:
                changed.append((k, p, d, s, dec[k]))

    print("\n--- decisions that change under within-family Holm ---")
    for k, p, d, s, h in changed or []:
        print(f"  {k[0]} {k[1]}: {k[2]}->{k[3]}  d={d*100:+.2f}  p={p:.2e}"
              f"  unadj={'SIG' if s else 'ns'} -> holm={'SIG' if h else 'ns'}")
    if not changed:
        print("  (none)")

    print(f"\n--- single global family over all {len(grand)} comparisons ---")
    gdec = holm([(k, p) for k, p, _, _ in grand])
    surv = sum(gdec.values())
    print(f"  survive global Holm at alpha=.05: {surv}/{len(grand)}")
    hl = [(k, p, d) for k, p, _, d in grand
          if k[0].startswith("MATH-500 7B") and abs(d - 0.1645) < 2e-3]
    for k, p, d in hl:
        print(f"  headline energy row {k[2]}->{k[3]} ({k[1]}): d={d*100:+.2f}"
              f"  p={p:.2e}  global-Holm={'SIG' if gdec[k] else 'ns'}")
    hl2 = [(k, p, d) for k, p, _, d in grand
           if k[0].startswith("MATH-500 7B") and abs(d - 0.2029) < 2e-3]
    for k, p, d in hl2:
        print(f"  headline latency row {k[2]}->{k[3]} ({k[1]}): d={d*100:+.2f}"
              f"  p={p:.2e}  global-Holm={'SIG' if gdec[k] else 'ns'}")
    # how many of the MATH panels survive the global family
    for pref in ("MATH-500 7B (slot-share)", "MATH-500 1.5B (slot-share)"):
        for unit in ("joules", "seconds"):
            tot = [k for k, p, _, _ in grand if k[0] == pref and k[1] == unit]
            if tot:
                print(f"  {pref} {unit}: {sum(gdec[k] for k in tot)}/{len(tot)}"
                      f" survive the GLOBAL family")


if __name__ == "__main__":
    main()
