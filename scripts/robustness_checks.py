"""M3/M4 robustness checks (Jul 20, pre-freeze; see METHODOLOGY-REVIEW.md).

M3 (winner's curse): Table 1 pairs are chosen as max-accuracy-within-budget
on the full data and CI'd on the same data, so the point deltas are selected
maxima. Split-half check: select the frontier + pairs on a random half of
problems, estimate the deltas on the other half; report the shrinkage of the
per-unit headline (max) delta over --splits repetitions.

M4 (cost noise): budgets are point estimates (median-of-reps calibration).
Jitter check: perturb every calibration grid point's P and r multiplicatively
by its own rep-to-rep relative spread, re-run the full pair selection at b=0,
and report the distribution of k-of-n significant counts over --jitters
resamples (accuracy bootstrap fixed; costs enter selection only).

Both run against the cached acc matrix + calibration only (no GPU). The
script first REPRODUCES the canonical b=0 rows (reversal_ci.csv) with the
same cost construction and aborts if any pair or delta differs.
"""
import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import costmodel as cm  # noqa: E402
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "rrl", Path(__file__).resolve().parent / "rank_reversal_load.py")
rrl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rrl)

PROMPT = cm.PROMPT


def load_accmatrix(path):
    d = json.load(open(path))
    cfgs = [tuple(c) for c in d["configs"]]
    acc = {k: v for k, v in zip(cfgs, d["acc"])}
    toks = {k: v for k, v in zip(cfgs, d["toks"])}
    profs = {k: v for k, v in zip(cfgs, d["profiles"])}
    return cfgs, acc, toks, profs, d["pids"]


def build_costs(accm_cfgs, toks, profs, P, R, feas, maxb):
    """b=0, shell wall-clock + propshare (slot-seconds) energy — the Table-1
    MATH-500 construction. Returns {(w,L): dict(tokens, joules, seconds)}."""
    out = {}
    for (w, L) in accm_cfgs:
        if w > maxb:
            continue
        sc = cm.profile_costs(profs[(w, L)], 0, P, R, feas)
        if sc is None:
            continue
        per_sample = toks[(w, L)] / w
        ctx = PROMPT + per_sample / 2
        E = P(w, ctx) * (per_sample / R(w, ctx))  # slot-seconds, b=0: w/(0+w)=1
        out[(w, L)] = dict(tokens=toks[(w, L)], joules=E, seconds=sc["seconds"])
    return out


def select_pairs(costs, acc_mean):
    """Token frontier + best-within-budget per unit; fixed-pair construction
    identical to reversal_ci.py."""
    cfgs = {k: dict(costs[k], acc=acc_mean[k]) for k in costs}
    front = sorted((k for k in cfgs
                    if not any(cfgs[o]["tokens"] <= cfgs[k]["tokens"]
                               and cfgs[o]["acc"] > cfgs[k]["acc"]
                               for o in cfgs)),
                   key=lambda k: cfgs[k]["tokens"])
    pairs = []
    for x in front:
        for unit in ("joules", "seconds"):
            feas_k = [k for k in cfgs if cfgs[k][unit] <= cfgs[x][unit]]
            y = max(feas_k, key=lambda k: cfgs[k]["acc"], default=None)
            if y and y != x and cfgs[y]["acc"] > cfgs[x]["acc"]:
                pairs.append((unit, x, y))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accmatrix", default="runs/h100_7b/math500.accmatrix.json")
    ap.add_argument("--calib", default="runs/calib_h100_7b/calib.jsonl")
    ap.add_argument("--kv-budget", type=int, default=1201907)
    # NOTE: the un-suffixed math500.reversal_ci.csv is the STALE pre-shell
    # artifact; the shell/slot-share canon lives in the _byload CSV (b=0 rows).
    ap.add_argument("--canonical",
                    default="runs/h100_7b/math500.reversal_ci_byload.csv")
    ap.add_argument("--splits", type=int, default=200)
    ap.add_argument("--jitters", type=int, default=100)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg_list, acc, toks, profs, pids = load_accmatrix(args.accmatrix)
    n = len(pids)
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(args.calib, args.kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    feas = cm.make_feasibility(Ptab, ctxs)
    maxb = max(batches)

    costs = build_costs(cfg_list, toks, profs, P, R, feas, maxb)
    acc_mean = {k: sum(acc[k]) / n for k in costs}
    pairs = select_pairs(costs, acc_mean)

    # ---- reproduction gate vs canonical CSV (b=0 rows) ----
    canon = {}
    for r in csv.DictReader(open(args.canonical)):
        if int(r["b"]) != 0:
            continue
        canon[(r["unit"], (int(r["w_tok"]), int(r["L_tok"])))] = (
            (int(r["w_opt"]), int(r["L_opt"])), float(r["delta"]))
    mism = []
    for unit, x, y in pairs:
        point = acc_mean[y] - acc_mean[x]
        cy, cd = canon.get((unit, x), (None, None))
        if cy != y or cd is None or abs(cd - point) > 5e-4:
            mism.append((unit, x, y, point, cy, cd))
    if len(canon) != len(pairs) or mism:
        print(f"REPRODUCTION FAILED: {len(pairs)} pairs vs {len(canon)} "
              f"canonical; mismatches: {mism}")
        sys.exit(1)
    print(f"reproduction OK: {len(pairs)} canonical b=0 pairs matched "
          f"(pair identity and delta to 5e-4)")

    rng = random.Random(args.seed)

    # ---- M3: split-half selection ----
    full_max = {u: max(acc_mean[y] - acc_mean[x]
                       for (uu, x, y) in pairs if uu == u)
                for u in ("joules", "seconds")}
    est = {"joules": [], "seconds": []}
    for _ in range(args.splits):
        idx = list(range(n))
        rng.shuffle(idx)
        A, B = idx[: n // 2], idx[n // 2:]
        accA = {k: sum(acc[k][i] for i in A) / len(A) for k in costs}
        accB = {k: sum(acc[k][i] for i in B) / len(B) for k in costs}
        for unit in ("joules", "seconds"):
            best, bd = None, -1.0
            for (uu, x, y) in select_pairs(costs, accA):
                if uu != unit:
                    continue
                d = accA[y] - accA[x]
                if d > bd:
                    best, bd = (x, y), d
            if best:
                est[unit].append(accB[best[1]] - accB[best[0]])
    for unit in ("joules", "seconds"):
        e = est[unit]
        e_mean = sum(e) / len(e)
        e_sorted = sorted(e)
        print(f"M3 split-half [{unit}]: full-sample max delta "
              f"{full_max[unit]*100:+.1f}; held-out estimate "
              f"{e_mean*100:+.1f} (p5 {e_sorted[int(0.05*len(e))]*100:+.1f}, "
              f"p95 {e_sorted[int(0.95*len(e))-1]*100:+.1f}) over "
              f"{len(e)} splits -> shrinkage "
              f"{(full_max[unit]-e_mean)*100:.2f} pts")

    # ---- M4: calibration jitter ----
    # per-point relative rep spreads for P (mean_w) and r (per-stream tok/s)
    reps = defaultdict(lambda: ([], []))
    for line in open(args.calib):
        r = json.loads(line)
        if r["batch"] == 0 or r["decode_s"] < 0.05:
            continue
        if args.kv_budget and r["batch"] * (r["ctx"] + r["gen"]) > args.kv_budget:
            continue
        ws, rs = reps[(r["batch"], r["ctx"])]
        ws.append(r["mean_w"])
        rs.append(r["decode_tok_s"] / r["batch"])

    def rel_spread(xs):
        if len(xs) < 2:
            return 0.0
        m = sum(xs) / len(xs)
        return ((sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5) / m

    spreads = {k: (rel_spread(v[0]), rel_spread(v[1])) for k, v in reps.items()}

    # paired-bootstrap significance, cached per pair (accuracy side is fixed)
    idx_draws = [[rng.randrange(n) for _ in range(n)] for _ in range(args.boot)]
    sig_cache = {}

    def significant(x, y):
        if (x, y) not in sig_cache:
            ax, ay = acc[x], acc[y]
            deltas = sorted(sum(ay[i] - ax[i] for i in idx) / n
                            for idx in idx_draws)
            sig_cache[(x, y)] = deltas[int(0.025 * args.boot)] > 0
        return sig_cache[(x, y)]

    counts = {"joules": defaultdict(int), "seconds": defaultdict(int)}
    for _ in range(args.jitters):
        Pj, Rj = {}, {}
        for k in Ptab:
            sp, sr = spreads.get(k, (0.0, 0.0))
            Pj[k] = Ptab[k] * (1 + rng.gauss(0, sp))
            Rj[k] = Rtab[k] * (1 + rng.gauss(0, sr))
        Pf = rrl.make_grid_fn(Pj, batches, ctxs)
        Rf = rrl.make_grid_fn(Rj, batches, ctxs)
        cj = build_costs(cfg_list, toks, profs, Pf, Rf, feas, maxb)
        pj = select_pairs(cj, {k: acc_mean[k] for k in cj})
        for unit in ("joules", "seconds"):
            k = sum(1 for (u, x, y) in pj if u == unit and significant(x, y))
            t = sum(1 for (u, _, _) in pj if u == unit)
            counts[unit][(k, t)] += 1
    base = {u: (sum(1 for (uu, x, y) in pairs if uu == u and significant(x, y)),
                sum(1 for (uu, _, _) in pairs if uu == u))
            for u in ("joules", "seconds")}
    for unit in ("joules", "seconds"):
        dist = sorted(counts[unit].items(), key=lambda kv: -kv[1])
        print(f"M4 jitter [{unit}]: baseline k/n = {base[unit][0]}/"
              f"{base[unit][1]}; over {args.jitters} calibration resamples: "
              + ", ".join(f"{k}/{t}x{c}" for (k, t), c in dist))


if __name__ == "__main__":
    main()
