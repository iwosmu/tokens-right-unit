"""G3 first look: does the cost-optimal (w, L) policy move across devices?

For each device's calibration and a shared accuracy surface, compute at b=0
(dedicated): for each accuracy target on the token-optimal frontier, the
Joule-cheapest and seconds-cheapest config reaching >= that accuracy.
Divergence = the argmin config differs between devices.

Usage:
    python scripts/device_swap.py --surface runs/h100_7b/math500.surface.csv \
        --calib h100=runs/calib_h100_7b/calib.jsonl \
        --calib 4090d=runs/calib_4090d.deepseek_r1_distill_qwen_7b_/calib.jsonl \
        --calib a100=runs/calib_a100_40g.deepseek_r1_distill_qwen_7b_/calib.jsonl
"""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "rrl", Path(__file__).parent / "rank_reversal_load.py")
rrl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rrl)
spec2 = importlib.util.spec_from_file_location(
    "costmodel", Path(__file__).parent / "costmodel.py")
cm = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(cm)

PROMPT = 120


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--surface")
    ap.add_argument("--matrix-cache",
                    help="acc-matrix cache (reversal_ci --matrix-cache); "
                         "enables the shrinkage-aware shell cost model")
    ap.add_argument("--calib", action="append", required=True,
                    help="name=path[:kv_budget_tokens], repeatable; budget from the "
                         "server log's max_total_num_tokens")
    ap.add_argument("--background", type=int, default=0,
                    help="background decode batch b (marginal joins at b)")
    args = ap.parse_args()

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
    b = args.background
    devices = {}
    for spec_ in args.calib:
        name, rest = spec_.split("=", 1)
        path, _, budget = rest.partition(":")
        Ptab, Rtab, batches, ctxs, _noise = rrl.load_calib(
            path, kv_budget=int(budget) if budget else None)
        P = rrl.make_grid_fn(Ptab, batches, ctxs)
        R = rrl.make_grid_fn(Rtab, batches, ctxs)
        feas = cm.make_feasibility(Ptab, ctxs)
        cfgs = []
        for row in rows:
            w, L, acc, tok = row["w"], row["L"], row["acc"], row["tok"]
            if b + w > batches[-1]:
                continue  # off this device's measured grid
            per_sample = tok / w
            ctx = PROMPT + per_sample / 2
            if row["prof"] is not None:
                sc = cm.profile_costs(row["prof"], b, P, R, feas)
                if sc is None:
                    continue  # KV-infeasible on this device
                T, E = sc["seconds"], sc["joules_total"]
            else:
                T = per_sample / R(b + w, ctx)
                E = P(b + w, ctx) * T * w / (b + w)
            cfgs.append(dict(w=w, L=L, acc=acc, tokens=tok, joules=E, seconds=T))
        devices[name] = cfgs

    # shared config set (drop configs missing on any device's grid)
    keys = set.intersection(*({(c["w"], c["L"]) for c in devices[d]} for d in devices))
    for d in devices:
        devices[d] = [c for c in devices[d] if (c["w"], c["L"]) in keys]

    ref = list(devices)[0]
    frontier = sorted((c for c in devices[ref]
                       if not any(o["tokens"] <= c["tokens"] and o["acc"] > c["acc"]
                                  for o in devices[ref])),
                      key=lambda c: c["acc"])

    def cheapest(cfgs, key, acc):
        feas = [c for c in cfgs if c["acc"] >= acc]
        return min(feas, key=lambda c: c[key]) if feas else None

    name = lambda c: f"(w={c['w']:>2},L={c['L']:>5})" if c else "  --  "
    devs = list(devices)
    print(f"{'target acc':>10} | " + " | ".join(f"{d+' J-opt':>16}" for d in devs)
          + " || " + " | ".join(f"{d+' s-opt':>16}" for d in devs))
    j_div = s_div = n = 0
    for f in frontier:
        jo = [cheapest(devices[d], "joules", f["acc"]) for d in devs]
        so = [cheapest(devices[d], "seconds", f["acc"]) for d in devs]
        n += 1
        j_div += len({(c["w"], c["L"]) for c in jo if c}) > 1
        s_div += len({(c["w"], c["L"]) for c in so if c}) > 1
        print(f"{f['acc']:>10.3f} | " + " | ".join(f"{name(c):>16}" for c in jo)
              + " || " + " | ".join(f"{name(c):>16}" for c in so))
    print(f"\n{n} accuracy targets; J-policy diverges on {j_div}, "
          f"s-policy diverges on {s_div} (shared grid: {len(keys)} configs, b={b})")

    # policy-transfer cost: run device A's optimal picks on device B; % penalty
    # vs B's native optimum, averaged (and maxed) over the accuracy targets
    print("\nPolicy-transfer penalty (A's policy executed on B, % worse than B-native):")
    for key in ("joules", "seconds"):
        print(f"  [{key}]")
        for a in devs:
            row = []
            for bdev in devs:
                pens = []
                for f in frontier:
                    pick_a = cheapest(devices[a], key, f["acc"])
                    nat_b = cheapest(devices[bdev], key, f["acc"])
                    if not (pick_a and nat_b):
                        continue
                    cost_ab = next(c[key] for c in devices[bdev]
                                   if (c["w"], c["L"]) == (pick_a["w"], pick_a["L"]))
                    pens.append(cost_ab / nat_b[key] - 1)
                row.append(f"{100*sum(pens)/len(pens):5.1f}/{100*max(pens):5.1f}"
                           if pens else "  --  ")
            print(f"    {a:>6} -> " + "  ".join(f"{bdev}:{v}" for bdev, v in zip(devs, row)))
    print("  (mean/max % over targets; diagonal = 0 by construction)")


if __name__ == "__main__":
    main()
