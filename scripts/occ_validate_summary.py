"""Summarize the direct occupancy-axis measurement (job 5558134).

Rebuilds, from measured board power and the recorded batch composition, the
same three energy attributions the paper computes from the shell model, so
the map's central prediction can be checked against hardware rather than
against a model:

    E_window    integral of P(t) over the query window
    E_marginal  E_window - mean(P_baseline) * (t1 - t0)
    E_slotshare integral of P(t) * q_live(t) / (q_live(t) + b_live(t)) dt

q_live(t) comes from the per-sample submit/finish stamps (the measured query
thins as its samples finish, so a nominal w/(b+w) would be wrong); the total
live batch comes from the 5 Hz server-metrics trace, and b_live = total - q_live.

For each headline pair it reports the measured cost ratio at each occupancy:
the paper predicts the energy advantage of the wide challenger shrinks toward
1.0 as b grows, while its wall-clock advantage persists.

Usage:
    python scripts/occ_validate_summary.py --dir runs/occ_validate --job 5558134
"""
import argparse
import bisect
import glob
import json
import os
import random
from collections import defaultdict

PAIRS = [((1, 2048), (32, 1024)), ((1, 1024), (32, 512)),
         ((1, 4096), (16, 2048))]


def load_energy(path):
    """-> (uuid -> list[(t, watts)]) from the node-wide NVML log."""
    series, uuids = defaultdict(list), None
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("type") == "header":
                uuids = r.get("uuids")
            elif r.get("type") == "sample" and uuids:
                for u, g in zip(uuids, r["gpus"]):
                    series[u].append((r["t"], g["w"]))
    for v in series.values():
        v.sort()
    return series


def integrate(series, t0, t1):
    """Trapezoid integral of watts over [t0, t1] -> Joules (and mean W).

    `series` must be sorted; the window is located by bisection so this stays
    O(samples in window) rather than O(len(series)) per call.
    """
    lo = bisect.bisect_left(series, (t0 - 1.0, -1.0))
    hi = bisect.bisect_right(series, (t1 + 1.0, float("inf")))
    pts = series[lo:hi]
    if len(pts) < 2:
        return None, None
    j, dur = 0.0, 0.0
    for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
        lo, hi = max(ta, t0), min(tb, t1)
        if hi <= lo:
            continue
        # linear interpolation across the clipped sub-interval
        span = tb - ta
        if span <= 0:
            continue
        wlo = wa + (wb - wa) * (lo - ta) / span
        whi = wa + (wb - wa) * (hi - ta) / span
        j += 0.5 * (wlo + whi) * (hi - lo)
        dur += hi - lo
    return (j, j / dur) if dur > 0 else (None, None)


def load_trace(path):
    """-> sorted [(t, running)] from the shard's 5 Hz metrics trace."""
    pts = []
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("kind") == "metrics" and "running" in r:
                pts.append((r["t"], r["running"]))
    pts.sort()
    return pts


def q_live_at(samples, t):
    """Measured-query streams still running at t (exact, from stamps)."""
    return sum(1 for s in samples
               if s.get("t_submit", 0) <= t < s.get("t_done", 0))


def running_at(trace, t):
    if not trace:
        return None
    lo, hi = 0, len(trace) - 1
    if t <= trace[0][0]:
        return trace[0][1]
    if t >= trace[-1][0]:
        return trace[-1][1]
    while lo < hi - 1:
        mid = (lo + hi) // 2
        if trace[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    return trace[lo][1]


def slotshare(series, trace, row):
    """Integral of P(t) * q_live/(q_live+b_live) over the query window.

    Single pass over the power samples inside the window: the share is
    evaluated at each interval's midpoint, so cost is O(samples in window)
    rather than O(len(series)) per step.
    """
    t0, t1 = row["t0"], row["t1"]
    samples = row.get("samples") or []
    if not samples:
        return None
    lo = bisect.bisect_left(series, (t0, -1.0))
    hi = bisect.bisect_right(series, (t1, float("inf")))
    pts = series[max(0, lo - 1):min(len(series), hi + 1)]
    if len(pts) < 2:
        return None
    # query-stream finish times: q_live is a step function, so it can be read
    # off a sorted list of stamps instead of rescanning every sample
    subs = sorted(s["t_submit"] for s in samples if s.get("t_submit"))
    dones = sorted(s["t_done"] for s in samples if s.get("t_done"))
    j = 0.0
    for (ta, wa), (tb, wb) in zip(pts, pts[1:]):
        a, b_ = max(ta, t0), min(tb, t1)
        if b_ <= a:
            continue
        span = tb - ta
        if span <= 0:
            continue
        wl = wa + (wb - wa) * (a - ta) / span
        wh = wa + (wb - wa) * (b_ - ta) / span
        mid = 0.5 * (a + b_)
        q = bisect.bisect_right(subs, mid) - bisect.bisect_right(dones, mid)
        if q <= 0:
            continue
        tot = running_at(trace, mid)
        share = 1.0 if (tot is None or tot <= 0) else min(1.0, q / max(tot, q))
        j += 0.5 * (wl + wh) * share * (b_ - a)
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/occ_validate")
    ap.add_argument("--job", required=True)
    ap.add_argument("--tag", default="",
                    help="model tag in the filenames (e.g. 1p5b); blank "
                         "matches the original untagged 7B run")
    args = ap.parse_args()

    epath = os.path.join(args.dir, f"energy.{args.job}.jsonl")
    series = load_energy(epath)
    print(f"energy series: {len(series)} GPUs, "
          f"{sum(len(v) for v in series.values())} samples\n")

    cells = defaultdict(list)   # (b, w, L) -> list of per-measurement dicts
    pat = os.path.join(args.dir, f"results{'.' + args.tag if args.tag else ''}"
                                 f"*r*.{args.job}.jsonl")
    for rpath in sorted(glob.glob(pat)):
        tpath = rpath.replace("results.", "trace.")
        trace = load_trace(tpath) if os.path.exists(tpath) else []
        for line in open(rpath):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("marker") or row.get("error"):
                continue
            u = row["gpu_uuid"]
            if u not in series:
                continue
            ew, _ = integrate(series[u], row["t0"], row["t1"])
            _, pbase = integrate(series[u], row["tb0"], row["tb1"])
            if ew is None or pbase is None:
                continue
            dur = row["t1"] - row["t0"]
            cells[(row["b"], row["w"], row["L"])].append({
                "wall": dur,
                "E_window": ew,
                "E_marginal": ew - pbase * dur,
                "E_slot": slotshare(series[u], trace, row),
                "round": row.get("round"), "problem": row["problem"]})

    def med(xs):
        xs = sorted(x for x in xs if x is not None)
        return xs[len(xs) // 2] if xs else None

    print(f"{'b':>3} {'config':>12} {'n':>4} {'wall_s':>9} {'E_win_kJ':>9} "
          f"{'E_marg_kJ':>10} {'E_slot_kJ':>10}")
    for (b, w, L) in sorted(cells):
        c = cells[(b, w, L)]
        print(f"{b:>3} {f'({w},{L})':>12} {len(c):>4} "
              f"{med([x['wall'] for x in c]):>9.2f} "
              f"{med([x['E_window'] for x in c])/1000:>9.3f} "
              f"{med([x['E_marginal'] for x in c])/1000:>10.3f} "
              f"{(med([x['E_slot'] for x in c]) or 0)/1000:>10.3f}")

    print("\n=== headline pairs: challenger cost / token-optimal cost ===")
    print("    Paired BY PROBLEM, then median over problems: the w=1 rows are")
    print("    single-sample and their duration is stochastic, so a ratio of")
    print("    separate medians is far noisier than pairing on the problem.")
    print("    Paper predicts the ENERGY ratio rises toward 1.0 with b while")
    print("    the WALL-CLOCK ratio stays below 1.0.")
    print("    [lo, hi] = 95% bootstrap CI over problems (2000 resamples).\n")

    def by_problem(rows, key):
        d = defaultdict(list)
        for r in rows:
            if r.get(key) is not None:
                d[r["problem"]].append(r[key])
        return {p: med(v) for p, v in d.items()}

    def paired(tok_rows, ch_rows, key):
        a, c = by_problem(tok_rows, key), by_problem(ch_rows, key)
        rs = [c[p] / a[p] for p in sorted(set(a) & set(c)) if a[p]]
        if not rs:
            return None
        rng = random.Random(20260726)
        n = len(rs)
        boot = sorted(med([rs[rng.randrange(n)] for _ in range(n)])
                      for _ in range(2000))
        return med(rs), boot[49], boot[1949], n

    for tok, ch in PAIRS:
        print(f"  {tok} -> {ch}")
        print(f"    {'b':>4} {'n':>3}  {'wall':>22} {'E_window':>22} "
              f"{'E_marginal':>22} {'E_slot':>22}")
        for b in sorted({k[0] for k in cells}):
            a, c = cells.get((b,) + tok), cells.get((b,) + ch)
            if not a or not c:
                continue
            out, npair = [], 0
            for key in ("wall", "E_window", "E_marginal", "E_slot"):
                r = paired(a, c, key)
                if r is None:
                    out.append(f"{'-':>22}")
                else:
                    m, lo, hi, npair = r
                    out.append(f"{m:>7.3f} [{lo:.3f},{hi:.3f}]".rjust(22))
            print(f"    {b:>4} {npair:>3}  " + " ".join(out))
        print()


if __name__ == "__main__":
    main()
