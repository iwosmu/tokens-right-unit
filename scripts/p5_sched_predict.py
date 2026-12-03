"""Per-schedule predictions for the independent-schedule serving replicates.

Written before job submission (runs/p5_four_sched/PREANALYSIS.md). For each
arrival seed it rebuilds the exact schedule harness/controller.py draws
(two random.Random(seed) streams: problem sequence and inter-arrival gaps)
and replays the arms in the trace-replay simulator of the companion
repository (../next/fixedpoint/des.py) on the in-situ cost field
(../next/insitu, calibration-only rate fit). Seed 7 is the schedule job
5562514 ran: its row is a retrodiction that can be checked against the
measured replicates; seeds 8-15 are predictions.

The simulator's energy is board power integrated over busy decode steps (no
idle time inside the arm window), so energy contrasts are indicative only.

    AAAI27_ROOT=. PYTHONPATH=../next .venv/bin/python scripts/p5_sched_predict.py
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "next"))
sys.path.insert(0, str(ROOT))

from fixedpoint import (ACCMATRIX_8K, CALIB, KV_BUDGET, ACC_TARGET, SLO_S,  # noqa: E402
                        RATE, QUERIES)
from fixedpoint import des  # noqa: E402
from insitu.field import InsituField  # noqa: E402
from harness import datasets_io  # noqa: E402
from harness.controller import build_policy  # noqa: E402

ARMS = ("static", "static8", "static32", "controller")


def schedule(seed, rate=RATE, queries=QUERIES):
    probs = datasets_io.load("math500")
    rng = random.Random(seed)
    pids = [probs[rng.randrange(len(probs))]["id"] for _ in range(queries)]
    gap_rng = random.Random(seed)
    t, arr = 0.0, []
    for _ in range(queries):
        t += gap_rng.expovariate(rate)
        arr.append(t)
    return pids, arr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(7, 16)))
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--rate-fit", default="calib_only")
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    policy, _ = build_policy(str(ACCMATRIX_8K), str(CALIB), KV_BUDGET,
                             ACC_TARGET, SLO_S)
    field = InsituField("r1-7b", args.rate_fit)
    pools = des.length_pools()
    med = statistics.median
    arms = tuple(args.arms)
    out = {}
    print(f"field insitu/{args.rate_fit}; {args.reps} length-resample reps per "
          f"(seed, arm); SLO {SLO_S:.0f} s; rate {RATE}; {QUERIES} queries")
    print("seed  realized_rate  distinct_problems | SLO% static/static8/static32/ctrl"
          " | med latency s | A_slo  A_lat_s  A_E%  | B_slo  B_E%")
    for seed in args.seeds:
        pids, arr = schedule(seed)
        realized = (len(arr) - 1) / (arr[-1] - arr[0])
        per = {a: [] for a in arms}
        for rep in range(args.reps):
            for a in arms:
                s = des.simulate(a, field, pools, pids, arr, policy=policy,
                                 seed=1000 + rep)
                lat = s["latency"]
                per[a].append(dict(
                    slo=100.0 * sum(l <= SLO_S for l in lat) / len(lat),
                    lat=med(lat), joules=s["joules"],
                    b=med(s["b_seen"])))
        m = {a: {k: med(r[k] for r in per[a]) for k in ("slo", "lat", "joules", "b")}
             for a in arms}
        nan = dict(slo=float("nan"), lat=float("nan"), joules=float("nan"), b=float("nan"))
        m.setdefault("static32", nan)
        # paired within length-resample replicate, then median over replicates
        d = lambda f: med(f(rep) for rep in range(args.reps))
        A_slo = d(lambda r: per["static8"][r]["slo"] - per["static"][r]["slo"])
        A_lat = d(lambda r: per["static8"][r]["lat"] - per["static"][r]["lat"])
        A_E = d(lambda r: 100.0 * (per["static8"][r]["joules"] / per["static"][r]["joules"] - 1))
        B_slo = d(lambda r: per["controller"][r]["slo"] - per["static8"][r]["slo"])
        B_E = d(lambda r: 100.0 * (per["controller"][r]["joules"] / per["static8"][r]["joules"] - 1))
        out[seed] = dict(realized_rate=realized, distinct=len(set(pids)), arms=m,
                         A_slo=A_slo, A_lat=A_lat, A_E=A_E, B_slo=B_slo, B_E=B_E)
        print(f"{seed:4d}  {realized:.3f}/s       {len(set(pids)):3d}              | "
              f"{m['static']['slo']:5.1f} {m['static8']['slo']:5.1f} "
              f"{m['static32']['slo']:5.1f} {m['controller']['slo']:5.1f} | "
              f"{m['static']['lat']:5.1f} {m['static8']['lat']:5.1f} "
              f"{m['static32']['lat']:5.1f} {m['controller']['lat']:5.1f} | "
              f"{A_slo:+6.1f} {A_lat:+7.1f} {A_E:+6.1f} | {B_slo:+6.1f} {B_E:+6.1f}", flush=True)
    if args.json:
        json.dump(out, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
