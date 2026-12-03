"""Analysis for the b=0 expansion runs (occ-b0 / occ-b0-1p5b, Jul 27).

Reuses the shipped occ_validate_summary.py machinery verbatim (energy
integration, slot-share, the paired-by-problem median-ratio estimator with
its 2000-resample bootstrap) so the expansion numbers are computed by the
same estimator the paper's n=15 numbers came from. Adds, per
runs/occ_b0_expand/PREANALYSIS.md:

  - the full 9-pair set (or the 3-pair 1.5B set via --preset 1p5b);
  - a per-round breakdown next to the pooled estimate (two rounds measured
    on different physical GPUs for the 7B job);
  - the ratio of per-problem MEANS alongside the median paired ratio: the
    shell model's predicted ratio is a mean-profile quantity, so the model
    comparison must use means while the paper's headline style uses medians
    (never mix the two in one sentence).

Usage:
    python scripts/occ_b0_summary.py --dir runs/occ_b0_expand --job 5563637
    python scripts/occ_b0_summary.py --dir runs/occ_b0_expand --job 5563639 \
        --tag 1p5b --preset 1p5b
"""
import argparse
import importlib.util
import json
import os
import random
from collections import defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ovs", Path(__file__).parent / "occ_validate_summary.py")
ovs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovs)

PAIR_SETS = {
    "7b_expand": [
        ((1, 2048), (32, 1024)), ((1, 1024), (32, 512)),
        ((1, 4096), (16, 2048)), ((1, 4096), (64, 1024)),
        ((1, 8192), (64, 2048)), ((1, 16384), (8, 4096)),
        ((2, 16384), (4, 8192)), ((2, 16384), (32, 4096)),
        ((4, 16384), (8, 8192)),
    ],
    "1p5b": [((1, 2048), (32, 1024)), ((1, 1024), (32, 512)),
             ((1, 4096), (16, 2048))],
    "hl3": [((1, 2048), (64, 1024)), ((1, 2048), (32, 1024)),
            ((32, 1024), (64, 1024))],
}

# Shell-model predicted b=0 ratios (challenger/frontier), committed before
# the run in PREANALYSIS.md; regenerate with scripts/b0_pair_predictions.py.
PREDICTED_7B = {
    ((1, 2048), (32, 1024)): (0.714, 0.984),
    ((1, 1024), (32, 512)): (0.603, 0.841),
    ((1, 4096), (16, 2048)): (0.927, 1.140),
    ((1, 4096), (64, 1024)): (0.548, 0.848),
    ((1, 8192), (64, 2048)): (0.862, 1.305),
    ((1, 16384), (8, 4096)): (0.996, 1.107),
    ((2, 16384), (4, 8192)): (0.964, 0.996),
    ((2, 16384), (32, 4096)): (0.927, 1.193),
    ((4, 16384), (8, 8192)): (0.900, 0.943),
}
# hl3 (Oct-26): shipped calib.jsonl ratios, runs/rebuttal_checks/
# headline_ratio_grids.txt; recorded in runs/headline_pair_full/PREANALYSIS.md.
PREDICTED_HL3 = {
    ((1, 2048), (64, 1024)): (0.789, 1.239),
    ((1, 2048), (32, 1024)): (0.714, 0.984),
    ((32, 1024), (64, 1024)): (1.105, 1.259),
}


def med(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else None


def by_problem(rows, key):
    d = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            d[r["problem"]].append(r[key])
    return {p: med(v) for p, v in d.items()}


def paired_median(tok_rows, ch_rows, key, seed=20260726):
    a, c = by_problem(tok_rows, key), by_problem(ch_rows, key)
    rs = [c[p] / a[p] for p in sorted(set(a) & set(c)) if a[p]]
    if not rs:
        return None
    rng = random.Random(seed)
    n = len(rs)
    boot = sorted(med([rs[rng.randrange(n)] for _ in range(n)])
                  for _ in range(2000))
    return med(rs), boot[49], boot[1949], n


def _mean_by_problem(rows, key):
    d = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            d[r["problem"]].append(r[key])
    return {p: sum(v) / len(v) for p, v in d.items()}


def ratio_of_means(tok_rows, ch_rows, key, seed=20260727):
    """sum_y / sum_x over the paired problem set (per-problem MEANS across
    rounds, so every measurement counts), cluster bootstrap over problems.
    This is the estimator commensurate with the shell model's prediction.
    (The median-of-rounds variant used per-problem medians, which for two
    rounds returns the larger value and inflates skewed rows.)"""
    a, c = _mean_by_problem(tok_rows, key), _mean_by_problem(ch_rows, key)
    ps = sorted(p for p in set(a) & set(c)
                if a[p] is not None and c[p] is not None)
    if not ps:
        return None
    xs = [a[p] for p in ps]
    ys = [c[p] for p in ps]
    rng = random.Random(seed)
    n = len(ps)
    boot = []
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        sx = sum(xs[i] for i in idx)
        if sx:
            boot.append(sum(ys[i] for i in idx) / sx)
    boot.sort()
    return sum(ys) / sum(xs), boot[49], boot[1949], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/occ_b0_expand")
    ap.add_argument("--job", required=True)
    ap.add_argument("--tag", default="",
                    help="filename tag (blank = the grouped 7B job; "
                         "'1p5b' = the single-GPU 1.5B job)")
    ap.add_argument("--preset", choices=sorted(PAIR_SETS), default="7b_expand")
    args = ap.parse_args()
    pairs = PAIR_SETS[args.preset]
    predicted = {"7b_expand": PREDICTED_7B,
                 "hl3": PREDICTED_HL3}.get(args.preset, {})

    epath = os.path.join(
        args.dir, f"energy{'.' + args.tag if args.tag else ''}"
                  f".{args.job}.jsonl")
    series = ovs.load_energy(epath)
    print(f"energy series: {len(series)} GPUs, "
          f"{sum(len(v) for v in series.values())} samples\n")

    cells = defaultdict(list)   # (w, L) -> per-measurement dicts (b=0 only)
    import glob as _glob
    pat = os.path.join(args.dir,
                       f"results{'.' + args.tag if args.tag else ''}"
                       f"*r*.{args.job}.jsonl")
    files = sorted(_glob.glob(pat))
    if not files:
        raise SystemExit(f"no results match {pat}")
    for rpath in files:
        tpath = rpath.replace("results.", "trace.")
        trace = ovs.load_trace(tpath) if os.path.exists(tpath) else []
        for line in open(rpath):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("marker") or row.get("error"):
                continue
            if row["b"] != 0:
                continue
            u = row["gpu_uuid"]
            if u not in series:
                continue
            ew, _ = ovs.integrate(series[u], row["t0"], row["t1"])
            _, pbase = ovs.integrate(series[u], row["tb0"], row["tb1"])
            if ew is None or pbase is None:
                continue
            dur = row["t1"] - row["t0"]
            cells[(row["w"], row["L"])].append({
                "wall": dur, "E_window": ew,
                "E_marginal": ew - pbase * dur,
                "round": row.get("round"), "problem": row["problem"]})

    print(f"{'config':>12} {'n':>4} {'wall_s':>9} {'E_win_kJ':>9} "
          f"{'E_marg_kJ':>10}")
    for (w, L) in sorted(cells):
        c = cells[(w, L)]
        print(f"{f'({w},{L})':>12} {len(c):>4} "
              f"{med([x['wall'] for x in c]):>9.2f} "
              f"{med([x['E_window'] for x in c])/1000:>9.3f} "
              f"{med([x['E_marginal'] for x in c])/1000:>10.3f}")

    print("\n=== pairs: challenger / frontier-row, b=0 ===")
    print("    median = paired-by-problem median ratio (paper estimator);")
    print("    means  = ratio of per-problem means (the estimator the shell")
    print("    prediction is commensurate with). Both rounds pooled, then")
    print("    each round alone. E is the measured window (dedicated) total.\n")
    for tok, ch in pairs:
        pred = predicted.get((tok, ch))
        tag = (f"   predicted T {pred[0]:.3f} / E {pred[1]:.3f}"
               if pred else "")
        print(f"  {tok} -> {ch}{tag}")
        a, c = cells.get(tok), cells.get(ch)
        if not a or not c:
            print("    MISSING CELLS\n")
            continue
        for label, sel in [("pooled", None), ("round 0", 0), ("round 1", 1)]:
            aa = [r for r in a if sel is None or r["round"] == sel]
            cc = [r for r in c if sel is None or r["round"] == sel]
            out = [label.rjust(8)]
            for key in ("wall", "E_window"):
                pm = paired_median(aa, cc, key)
                rm = ratio_of_means(aa, cc, key)
                out.append(
                    f"{key}: med {pm[0]:.3f} [{pm[1]:.3f},{pm[2]:.3f}] "
                    f"mean {rm[0]:.3f} [{rm[1]:.3f},{rm[2]:.3f}] n={pm[3]}"
                    if pm and rm else f"{key}: -")
            print("    " + "  ".join(out))
        print()


if __name__ == "__main__":
    main()
