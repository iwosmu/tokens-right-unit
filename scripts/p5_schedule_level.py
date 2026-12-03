"""Schedule-level analysis of the four-arm serving replicates.

Pre-registered in runs/p5_four_sched/PREANALYSIS.md (written and committed
before the job was submitted). One value per replicate for each estimand,
then t-intervals over SCHEDULES:

  A_slo  calibrated static (8,8192) minus default (16,8192): SLO attainment, points
  A_lat  same pair: median latency, seconds   (A_lat_pct: relative, %)
  A_E    same pair: board energy over the arm window, % of the default's
  B_slo  controller minus (8,8192): SLO attainment, points
  B_E    controller minus (8,8192): board energy, % of (8,8192)'s

The four replicates of job 5562514 replayed ONE arrival schedule (seed 7),
so in the combined analysis they enter as ONE schedule-level value (their
mean). The new replicates each have their own seed and enter one each.

    python scripts/p5_schedule_level.py \
        --old-dir runs/p5_four_ls --old-job 5562514 \
        --new-dir runs/p5_four_sched --new-job <job>
"""
import argparse
import importlib.util
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("p5_summary", ROOT / "scripts" / "p5_summary.py")
p5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(p5)

# two-sided 95% Student t critical values, by degrees of freedom
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120}
ESTIMANDS = ("A_slo", "A_lat", "A_lat_pct", "A_E", "B_slo", "B_E")
UNITS = {"A_slo": "pts", "A_lat": "s", "A_lat_pct": "%", "A_E": "%",
         "B_slo": "pts", "B_E": "%"}
SECONDARY = ("A_acc", "B_acc", "B_lat", "C_slo", "C_E")
ARMS = ("static", "static8", "static32", "controller")
EXPECTED = {"static": (16, 8192), "static8": (8, 8192), "static32": (32, 4096)}
ORDERS = ["static,static8,static32,controller", "static8,static32,controller,static",
          "static32,controller,static,static8", "controller,static,static8,static32"]


def replicate(serve, energy, slo_s, queries):
    recs = p5.read_jsonl(serve)
    headers = [r for r in recs if r.get("marker") == "RUN_HEADER"]
    if len(headers) != 1:
        raise ValueError(f"{serve}: expected one RUN_HEADER, found {len(headers)}")
    h = headers[0]
    samples, times = p5.load_energy(energy, h.get("gpu_uuid") or "")
    by_arm, markers = defaultdict(list), {}
    errors = 0
    for r in recs:
        arm = r.get("arm")
        if not arm:
            continue
        if r.get("marker") == "QUERY_ERROR":
            errors += 1
        elif "qi" in r:
            by_arm[arm].append(r)
        elif r.get("marker") == "ARM_DONE":
            markers[arm] = r
    checks = []
    for arm in ARMS:
        rows = by_arm.get(arm, [])
        if len(rows) != queries:
            raise ValueError(f"{serve}: arm {arm} has {len(rows)} rows, want {queries}")
        if len({r["qi"] for r in rows}) != queries:
            raise ValueError(f"{serve}: arm {arm} has duplicate query indices")
        if arm not in markers:
            raise ValueError(f"{serve}: arm {arm} has no ARM_DONE")
        if arm in EXPECTED and {(r["w"], r["L"]) for r in rows} != {EXPECTED[arm]}:
            raise ValueError(f"{serve}: arm {arm} served an unexpected config")
    ids = [tuple(r["id"] for r in sorted(by_arm[a], key=lambda r: r["qi"])) for a in ARMS]
    if len(set(ids)) != 1:
        raise ValueError(f"{serve}: arms did not replay the same problem sequence")
    st = {a: p5.arm_stats(by_arm[a], markers[a], samples, times, slo_s) for a in ARMS}
    n_empty = sum(r.get("n_empty", 0) for a in ARMS for r in by_arm[a])
    max_lag = max(r.get("lag_s", 0.0) for a in ARMS for r in by_arm[a])
    s, s8, s32, c = (st[a] for a in ARMS)
    vals = dict(
        A_slo=100 * (s8["slo"] - s["slo"]),
        A_lat=s8["latency"] - s["latency"],
        A_lat_pct=100 * (s8["latency"] / s["latency"] - 1),
        A_E=100 * (s8["energy"] / s["energy"] - 1),
        B_slo=100 * (c["slo"] - s8["slo"]),
        B_E=100 * (c["energy"] / s8["energy"] - 1),
        A_acc=100 * (s8["accuracy"] - s["accuracy"]),
        B_acc=100 * (c["accuracy"] - s8["accuracy"]),
        B_lat=c["latency"] - s8["latency"],
        C_slo=100 * (s32["slo"] - s8["slo"]),
        C_E=100 * (s32["energy"] / s8["energy"] - 1),
    )
    return dict(header=h, stats=st, vals=vals, errors=errors, n_empty=n_empty,
                max_lag=max_lag, ids=ids[0])


def t_interval(xs):
    n = len(xs)
    m = statistics.mean(xs)
    if n < 2:
        return m, float("nan"), float("nan"), float("nan")
    sd = statistics.stdev(xs)
    half = T975[n - 1] * sd / math.sqrt(n)
    return m, sd, m - half, m + half


def verdict(lo, hi):
    if lo > 0:
        return "RESOLVED > 0"
    if hi < 0:
        return "RESOLVED < 0"
    return "unresolved (interval covers 0)"


def fmt(xs, d=1):
    return ", ".join(f"{x:+.{d}f}" for x in xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-dir", default="runs/p5_four_ls")
    ap.add_argument("--old-job", default="5562514")
    ap.add_argument("--new-dir", default="runs/p5_four_sched")
    ap.add_argument("--new-job", default=None, nargs="+",
                    help="one job id (whole-node layout) or one job id per replicate, "
                         "in replicate order (split layout)")
    ap.add_argument("--new-reps", type=int, default=8)
    ap.add_argument("--seed-base", type=int, default=8)
    ap.add_argument("--slo-s", type=float, default=90.0)
    ap.add_argument("--queries", type=int, default=120)
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    old = []
    for i in range(4):
        r = replicate(f"{args.old_dir}/serve.rep{i}.{args.old_job}.jsonl",
                      f"{args.old_dir}/energy.{args.old_job}.jsonl",
                      args.slo_s, args.queries)
        if r["header"]["seed"] != 7 or r["header"]["arm_order"] != ORDERS[i]:
            raise ValueError(f"old replicate {i}: unexpected seed/order")
        old.append(r)
    new = []
    if args.new_job:
        if len(args.new_job) not in (1, args.new_reps):
            raise ValueError("--new-job takes one job id or one per replicate")
        for i in range(args.new_reps):
            job = args.new_job[i] if len(args.new_job) > 1 else args.new_job[0]
            r = replicate(f"{args.new_dir}/serve.rep{i}.{job}.jsonl",
                          f"{args.new_dir}/energy.{job}.jsonl",
                          args.slo_s, args.queries)
            want_seed = args.seed_base + i
            want_order = ORDERS[((i % 4) + 2 * (i // 4)) % 4]
            if r["header"]["seed"] != want_seed:
                raise ValueError(f"new replicate {i}: seed {r['header']['seed']} != {want_seed}")
            if r["header"]["arm_order"] != want_order:
                raise ValueError(f"new replicate {i}: order {r['header']['arm_order']} != {want_order}")
            new.append(r)
        if len({r["ids"] for r in new} | {old[0]["ids"]}) != len(new) + 1:
            raise ValueError("two schedules share a problem sequence")
        for sq in (0, 1):
            n_gpu = len({r["header"]["gpu_uuid"] for r in new[4 * sq:4 * sq + 4]})
            if len(args.new_job) == 1 and n_gpu != 4:
                raise ValueError(f"square {sq} did not use four distinct GPUs")
            print(f"square {sq}: {n_gpu} distinct GPUs over its replicates")

    print("Per replicate (old = job %s, seed 7; new = job %s)"
          % (args.old_job, " ".join(args.new_job) if args.new_job else None))
    print("rep  seed order(first arm)  rate/s | SLO% def/s8/s32/ctrl | med lat s def/s8/ctrl |"
          " E MJ def/s8/ctrl | acc% def/s8/ctrl | b_med def/s8/ctrl | errors empty maxlag")
    for tag, reps in (("old", old), ("new", new)):
        for i, r in enumerate(reps):
            st, h = r["stats"], r["header"]
            print(f"{tag}{i}  {h['seed']:3d}  {h['arm_order'].split(',')[0]:10s}  "
                  f"{st['static']['rate']:.3f} | "
                  f"{100*st['static']['slo']:5.1f} {100*st['static8']['slo']:5.1f} "
                  f"{100*st['static32']['slo']:5.1f} {100*st['controller']['slo']:5.1f} | "
                  f"{st['static']['latency']:6.1f} {st['static8']['latency']:6.1f} "
                  f"{st['controller']['latency']:6.1f} | "
                  f"{st['static']['energy']/1e6:.3f} {st['static8']['energy']/1e6:.3f} "
                  f"{st['controller']['energy']/1e6:.3f} | "
                  f"{100*st['static']['accuracy']:.1f} {100*st['static8']['accuracy']:.1f} "
                  f"{100*st['controller']['accuracy']:.1f} | "
                  f"{st['static']['b_median']:g} {st['static8']['b_median']:g} "
                  f"{st['controller']['b_median']:g} | "
                  f"{r['errors']} {r['n_empty']} {r['max_lag']:.2f}")
    print()

    result = {}
    for group, names in (("PRIMARY estimands", ESTIMANDS), ("Secondary", SECONDARY)):
        print(group)
        for e in names:
            u = UNITS.get(e, "")
            o = [r["vals"][e] for r in old]
            n = [r["vals"][e] for r in new]
            print(f"  {e} [{u}]")
            m, sd, lo, hi = t_interval(o)
            print(f"    old square, 4 replicates of ONE schedule: {fmt(o)}; mean {m:+.2f}, sd {sd:.2f}"
                  f" (naive t df=3 [{lo:+.2f}, {hi:+.2f}]: within-schedule spread only, not used)")
            row = dict(old=o, old_mean=m)
            if n:
                m8, sd8, lo8, hi8 = t_interval(n)
                pos = sum(x > 0 for x in n)
                print(f"    new schedules alone (n={len(n)}): {fmt(n)}; mean {m8:+.2f}, sd {sd8:.2f}, "
                      f"95% t df={len(n)-1} [{lo8:+.2f}, {hi8:+.2f}] -> {verdict(lo8, hi8)}; "
                      f"signs +{pos}/-{len(n)-pos}")
                comb = [m] + n
                m9, sd9, lo9, hi9 = t_interval(comb)
                pos9 = sum(x > 0 for x in comb)
                print(f"    COMBINED schedules (n={len(comb)}; seed 7 = one value): mean {m9:+.2f}, sd {sd9:.2f}, "
                      f"95% t df={len(comb)-1} [{lo9:+.2f}, {hi9:+.2f}] -> {verdict(lo9, hi9)}; "
                      f"signs +{pos9}/-{len(comb)-pos9}")
                row.update(new=n, new_mean=m8, new_sd=sd8, new_ci=[lo8, hi8],
                           new_verdict=verdict(lo8, hi8), comb_mean=m9, comb_sd=sd9,
                           comb_ci=[lo9, hi9], comb_verdict=verdict(lo9, hi9))
            result[e] = row
        print()
    if args.json:
        json.dump(result, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()
