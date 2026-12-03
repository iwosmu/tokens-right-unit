"""Static-vs-dynamic power decomposition.

Objection this answers: "E = P*T with roughly constant P, so your
Joule-optimal is just the latency-optimal restated." Decompose measured
board power into the idle (static) floor and the load-dependent (dynamic)
part, then re-derive the b=0 J-optimal config per frontier row under three
energy models:

  measured   E = P(B,ctx) * T          (the paper's number)
  static     E = const * T             (would force J-opt == s-opt)
  dynamic    E = (P(B,ctx)-P_idle) * T (idle floor stripped)

If J-opt(measured) != s-opt and sits between J-opt(dynamic) and s-opt, the
Joule objective is genuinely its own axis: the idle floor pushes wide
(finish fast), dynamic power pushes narrow (spend fewer joint watt-seconds).

Usage:
    python scripts/power_decomp.py \
        --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
        --surface runs/h100_7b/math500.surface.csv
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "rrl", ROOT / "scripts" / "rank_reversal_load.py")
rrl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rrl)
_spec2 = importlib.util.spec_from_file_location(
    "costmodel", ROOT / "scripts" / "costmodel.py")
cm = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(cm)

import csv

PROMPT = 120


def idle_power(path):
    ws = [json.loads(l)["mean_w"] for l in open(path)
          if json.loads(l)["batch"] == 0]
    if not ws:
        raise SystemExit(f"no idle (batch=0) row in {path}")
    return sum(ws) / len(ws)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--surface")
    ap.add_argument("--matrix-cache",
                    help="use shell costs from an acc-matrix cache instead of "
                         "legacy surface costs")
    ap.add_argument("--kv-budget", type=int, default=None)
    args = ap.parse_args()

    p_idle = idle_power(args.calib)
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(args.calib, args.kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    maxb = batches[-1]

    print(f"idle (static) power: {p_idle:.0f} W")
    print(f"{'batch':>6} {'P_decode (W)':>13} {'dynamic (W)':>12} {'static share':>13}")
    mid_ctx = ctxs[len(ctxs) // 2]
    for b in batches:
        if (b, mid_ctx) in Ptab:
            p = Ptab[(b, mid_ctx)]
            print(f"{b:>6} {p:>13.0f} {p - p_idle:>12.0f} {p_idle / p:>12.1%}")

    feas = cm.make_feasibility(Ptab, ctxs)
    if args.matrix_cache:
        d = json.load(open(args.matrix_cache))
        n = len(d["pids"])
        rows = [dict(w=k[0], L=k[1], acc=sum(a) / n, tok=t, prof=pr)
                for k, a, t, pr in zip(map(tuple, d["configs"]), d["acc"],
                                       d["toks"], d["profiles"])]
    else:
        rows = [dict(w=int(r["width"]), L=int(r["length"]),
                     acc=float(r["acc"]), tok=float(r["mean_gen_tokens"]),
                     prof=None)
                for r in csv.DictReader(open(args.surface))]
    cfgs = {}
    for row in rows:
        w, L, acc, tok = row["w"], row["L"], row["acc"], row["tok"]
        if w > maxb:
            continue
        per_sample = tok / w
        ctx = PROMPT + per_sample / 2
        if row["prof"] is not None:
            sc = cm.profile_costs(row["prof"], 0, P, R, feas)
            if sc is None:
                continue
            T, E = sc["seconds"], sc["joules_total"]
            cfgs[(w, L)] = dict(acc=acc, tokens=tok, seconds=T,
                                measured=E, static=T,
                                dynamic=E - p_idle * T)
        else:
            T = per_sample / R(w, ctx)
            pw = P(w, ctx)
            cfgs[(w, L)] = dict(
                acc=acc, tokens=tok, seconds=T,
                measured=pw * T, static=T, dynamic=(pw - p_idle) * T)

    front = sorted((k for k in cfgs
                    if not any(cfgs[o]["tokens"] <= cfgs[k]["tokens"]
                               and cfgs[o]["acc"] > cfgs[k]["acc"]
                               for o in cfgs)),
                   key=lambda k: cfgs[k]["tokens"])

    def opt_within(key, budget):
        feas = [k for k in cfgs if cfgs[k][key] <= budget]
        return max(feas, key=lambda k: cfgs[k]["acc"], default=None)

    print(f"\nb=0 optimal config per frontier row under each energy model:")
    print(f"{'token-opt':>16} {'s-opt':>12} {'J measured':>12} "
          f"{'J static':>12} {'J dynamic':>12}")
    n_div = 0
    for x in front:
        row = [f"(w={x[0]},L={x[1]})"]
        opts = {}
        for key in ("seconds", "measured", "static", "dynamic"):
            y = opt_within(key, cfgs[x][key])
            opts[key] = y
            row.append(f"w={y[0]},L={y[1]}" if y else "-")
        print(f"{row[0]:>16} {row[1]:>12} {row[2]:>12} {row[3]:>12} {row[4]:>12}")
        if opts["measured"] != opts["seconds"]:
            n_div += 1
        # sanity: static-model J-opt must equal s-opt (same objective)
        assert opts["static"] == opts["seconds"], "static != s-opt ?!"
    print(f"\nJ-opt(measured) != s-opt on {n_div}/{len(front)} frontier rows "
          f"(static-only model forces 0/{len(front)} by construction)")


if __name__ == "__main__":
    main()
