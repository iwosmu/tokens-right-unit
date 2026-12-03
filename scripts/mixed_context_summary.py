"""Mixed-context against matched batches: step-time, power and energy ratios.

Pre-registered in runs/mixed_context/PREANALYSIS.md. For each model, batch
size and spread: rho = mean(mixed) / mean(matched) over all repetitions of
all GPU-rounds, with a paired bootstrap stratified by GPU-round (10,000
resamples, seed 20261201), plus the per-GPU-round ratios and the engine-side
step ratio from the SGLang scheduler logs.

    python scripts/mixed_context_summary.py --dir runs/mixed_context --job <job> \
        --server-dirs runs/mixed_context runs/calib_tail
"""
import argparse
import glob
import importlib.util
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("sglang_log", ROOT / "scripts" / "sglang_log.py")
sl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sl)

MARGIN = 0.02
BOOT, SEED = 10_000, 20_261_201
UNITS = ("step", "power", "energy")


def valid(r, gen):
    b = r["batch"]
    return (r["cached_frac"] >= 0.99 and r["completion_tokens_min"] == gen
            and r["completion_tokens_sum"] == b * gen
            and r["prompt_tokens_sum"] == b * r["mean_ctx"]
            and r["window"]["run_max"] == b and r["mean_w"] is not None)


def ratio(reps, cond, unit):
    """reps: list of {cond: (step, power)}; ratio of means mixed/matched."""
    f = {"step": lambda x: x[0], "power": lambda x: x[1], "energy": lambda x: x[0] * x[1]}[unit]
    num = sum(f(r[cond]) for r in reps)
    den = sum(f(r["matched"]) for r in reps)
    return num / den


def verdict(lo, hi):
    if 1 - MARGIN <= lo and hi <= 1 + MARGIN:
        return "equivalent within 2%"
    if hi < 1 - MARGIN or lo > 1 + MARGIN:
        return "DIFFERENT by more than 2%"
    return f"bounded: within {100 * max(abs(lo - 1), abs(hi - 1)):.1f}%"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/mixed_context")
    ap.add_argument("--job", required=True, nargs="+",
                    help="one job id (whole-node layout) or the ids of the split jobs")
    ap.add_argument("--server-dirs", nargs="+", default=["runs/mixed_context", "runs/calib_tail"])
    args = ap.parse_args()
    D, JOBS = Path(args.dir), args.job
    J = "+".join(JOBS)
    offs = {j: sl.utc_offset(D / f"node_clock.{j}.txt") for j in JOBS}

    for tag in ("7b", "1p5b"):
        files = sorted(f for j in JOBS for f in glob.glob(str(D / f"mixed.{tag}.r*.g*.{j}.jsonl")))
        if not files:
            print(f"== {tag}: no result files")
            continue
        # data[(batch, spread)][shard] = list of reps {cond: (step, power, eng_step, power_untrimmed)}
        data = defaultdict(lambda: defaultdict(list))
        n_bad = defaultdict(int)
        print(f"== {tag}  job {J}")
        for f in files:
            parts = Path(f).name.split(".")
            rnd, g, job = parts[2], parts[3], parts[4]
            rows = [json.loads(l) for l in open(f) if l.strip()]
            head = next(r for r in rows if r.get("marker") == "SHARD_HEADER")
            done = any(r.get("marker") == "SHARD_DONE" for r in rows)
            logs = [p for d in args.server_dirs
                    for p in glob.glob(str(Path(d) / f"server.*.{rnd}.{g}.{job}.log"))]
            events = sl.parse(logs[0], offs[job])[1] if len(logs) == 1 else []
            gen = head["gen"]
            print(f"   shard {rnd}.{g} job {job} gpu {head['gpu_uuid']} served {head['served_model']} "
                  f"kv_budget {head.get('max_total_num_tokens')} complete={done} "
                  f"server log {'ok' if events else 'MISSING'}")
            by = defaultdict(dict)
            for r in rows:
                if "cond" not in r or r.get("warmup"):
                    continue
                eng = sl.window(events, r["t0"], r["t1"], r["batch"]) if events else {"thr": None}
                r["_eng_step"] = (1000.0 * r["batch"] / eng["thr"]) if eng.get("thr") else None
                by[(r["batch"], r["rep"])][r["cond"]] = r
            spreads = [c for c in head["conds"] if c != "matched"]
            for (b, rep), conds in sorted(by.items()):
                for sp in spreads:
                    if "matched" not in conds or sp not in conds:
                        n_bad[(b, sp)] += 1
                        continue
                    if not (valid(conds["matched"], gen) and valid(conds[sp], gen)):
                        n_bad[(b, sp)] += 1
                        continue
                    data[(b, sp)][f"{rnd}.{g}"].append({
                        c: (conds[c]["step_ms"], conds[c]["mean_w"], conds[c]["_eng_step"],
                            conds[c]["mean_w_untrimmed"]) for c in ("matched", sp)} | {"_sp": sp})
        rng = random.Random(SEED)
        worst = {u: [] for u in UNITS}
        for (b, sp) in sorted(data):
            shards = data[(b, sp)]
            reps_all = [dict(matched=r["matched"], mixed=r[sp]) for s in shards.values() for r in s]
            n = len(reps_all)
            m_step = statistics.mean(r["matched"][0] for r in reps_all)
            m_pow = statistics.mean(r["matched"][1] for r in reps_all)
            print(f"  B={b} spread {sp}: {n} valid repetitions in {len(shards)} GPU-rounds "
                  f"({n_bad[(b, sp)]} invalid); matched step {m_step:.3f} ms, power {m_pow:.1f} W")
            strata = [[dict(matched=r["matched"], mixed=r[sp]) for r in s] for s in shards.values()]
            boots = {u: [] for u in UNITS}
            for _ in range(BOOT):
                sample = []
                for s in strata:
                    sample += [s[rng.randrange(len(s))] for _ in s]
                for u in UNITS:
                    boots[u].append(ratio(sample, "mixed", u))
            for u in UNITS:
                point = ratio(reps_all, "mixed", u)
                bs = sorted(boots[u])
                lo, hi = bs[int(0.025 * BOOT)], bs[int(0.975 * BOOT) - 1]
                per = [ratio(s, "mixed", u) for s in strata]
                v = verdict(lo, hi)
                worst[u].append((max(abs(lo - 1), abs(hi - 1)), b, sp, v))
                print(f"    rho_{u:6s} = {point:.4f}  95% [{lo:.4f}, {hi:.4f}]  {v}; "
                      f"per GPU-round {', '.join(f'{x:.4f}' for x in per)}")
            eng = [(r["mixed"][2], r["matched"][2]) for r in reps_all
                   if r["mixed"][2] and r["matched"][2]]
            if eng:
                print(f"    engine-side step ratio (scheduler log): "
                      f"{sum(a for a, _ in eng) / sum(c for _, c in eng):.4f} (n={len(eng)})")
            unt = sum(r["mixed"][3] for r in reps_all) / sum(r["matched"][3] for r in reps_all)
            print(f"    untrimmed-window power ratio: {unt:.4f}")
        for u in ("step", "power"):
            if not worst[u]:
                continue
            vs = [w[3] for w in worst[u]]
            if all(v.startswith("equivalent") for v in vs):
                out = "outcome 1: equivalent within 2% at every batch size and spread"
            elif any(v.startswith("DIFFERENT") for v in vs):
                out = "outcome 2: " + "; ".join(f"B={w[1]} {w[2]} {w[3]}" for w in worst[u]
                                               if w[3].startswith("DIFFERENT"))
            else:
                w = max(worst[u])
                out = f"outcome 3: bounded within {100 * w[0]:.1f}% (widest: B={w[1]}, spread {w[2]})"
            print(f"  {tag} {u}: {out}")
        print()


if __name__ == "__main__":
    main()
