"""Calibration tail: shipped vs in-situ-predicted vs measured, per cell.

Pre-registered in runs/calib_tail/PREANALYSIS.md. Reads the measured rows
(harness/calibrate_tail.py), the SGLang scheduler logs of the same shards
(achieved engine batch, engine-side decode throughput), the shipped grids
and the in-situ predictions written before the run. Prints the per-cell
table and the T1 / T2 / anchor verdicts, and writes the grids the by-load
audit (scripts/calib_tail_audit.py) runs on:

  <dir>/calib_h100_<m>.tailmeasured.jsonl         M1: shipped rows, measured tail (old definition)
  <dir>/calib_h100_<m>.tailmeasured_decode.jsonl  M2: September decode-power grid, measured decode-only tail

    python scripts/calib_tail_summary.py --dir runs/calib_tail --job <job>
"""
import argparse
import bisect
import glob
import importlib.util
import json
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("sglang_log", ROOT / "scripts" / "sglang_log.py")
sl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sl)

MODELS = {"7b": dict(role="cal7", grid="runs/calib_h100_7b/calib.jsonl", kv=1201907,
                     power_grid="../next/runs/insitu/calib_h100_7b_tailpatched_power.jsonl"),
          "1p5b": dict(role="cal15", grid="runs/calib_h100_1p5b/calib.jsonl", kv=2809830,
                       power_grid="../next/runs/insitu/calib_h100_1p5b_tailpatched_power.jsonl")}
RATE_TOL, POWER_TOL_W, CAP_W = 0.05, 20.0, 680.0
MIN_PDEC_SAMPLES = 8          # 0.4 s at 20 Hz
med = statistics.median


def decode_power(pw_t, pw_wi, polls, windows, batch):
    """Decode-only board power of one repetition (PREANALYSIS.md, addendum 1):
    mean NVML instant power over the samples that fall between two consecutive
    5 Hz polls of the engine's running-request gauge that both read the nominal
    batch with an empty queue, inside the request windows of steps 2 and 3."""
    tot, n, secs = 0.0, 0, 0.0
    for ta, tb in windows:
        for (t1, r1, q1), (t2, r2, q2) in zip(polls, polls[1:]):
            if t1 < ta or t2 > tb or r1 != batch or r2 != batch or q1 or q2:
                continue
            lo, hi = bisect.bisect_left(pw_t, t1), bisect.bisect_left(pw_t, t2)
            tot += sum(pw_wi[lo:hi])
            n += hi - lo
            secs += t2 - t1
    return dict(w=tot / n if n >= MIN_PDEC_SAMPLES else None, n=n, s=round(secs, 2))


def load_rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def fmt(x, d=0):
    return "-" if x is None else f"{x:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/calib_tail")
    ap.add_argument("--job", required=True, nargs="+",
                    help="one job id (whole-node layout) or the ids of the split jobs")
    ap.add_argument("--pred", default="runs/calib_tail/predictions.insitu.json")
    ap.add_argument("--no-grids", action="store_true")
    args = ap.parse_args()
    D, JOBS = Path(args.dir), args.job
    J = "+".join(JOBS)
    pred = json.load(open(args.pred))
    offs = {j: sl.utc_offset(D / f"node_clock.{j}.txt") for j in JOBS}

    for m, cfg in MODELS.items():
        files = sorted(f for j in JOBS for f in glob.glob(str(D / f"calib.{m}.r*.{j}.jsonl")))
        if not files:
            print(f"== {m}: no result files")
            continue
        P = {(c["batch"], c["ctx"]): c for c in pred[m]["cells"]}
        cells = defaultdict(list)
        shards = []
        for f in files:
            rnd = f.split(".")[-3]                       # 'r0'
            job = f.split(".")[-2]
            logs = glob.glob(str(D / f"server.{cfg['role']}.{rnd}.g*.{job}.log"))
            if len(logs) != 1:
                raise SystemExit(f"{f}: expected one server log, found {logs}")
            meta, events = sl.parse(logs[0], offs[job])
            rows = load_rows(f)
            pw = [p for p in load_rows(D / f"power.{m}.{rnd}.{job}.jsonl")
                  if p.get("wi") is not None and p.get("type") != "header"]
            pw_t, pw_wi = [p["t"] for p in pw], [p["wi"] for p in pw]
            polls = [(q["t"], q["running"], q["queued"])
                     for q in load_rows(D / f"metrics.{m}.{rnd}.{job}.jsonl") if q.get("kind") == "metrics"]
            head = next(r for r in rows if r.get("marker") == "SHARD_HEADER")
            done = any(r.get("marker") == "SHARD_DONE" for r in rows)
            idle = next((r for r in rows if r.get("role") == "idle"), None)
            shards.append(dict(file=f, rnd=f"{rnd} (job {job})", gpu=head["gpu_uuid"], done=done,
                               kv=meta["kv_budget"], idle_w=idle["mean_w"] if idle else None,
                               model=head.get("model")))
            for r in rows:
                if "batch" not in r or r.get("role") in (None, "idle"):
                    continue
                r["_rnd"] = rnd
                r["_job"] = job
                r["_eng_old"] = sl.window(events, r["t0"], r["t1"], r["batch"])
                r["_eng_rep"] = sl.window(events, r["t2"], r["t3"], r["batch"])
                r["_pdec"] = decode_power(pw_t, pw_wi, polls,
                                          [(r["t0"], r["t1"]), (r["t2"], r["t3"])], r["batch"])
                cells[(r["batch"], r["ctx"])].append(r)
        ship = defaultdict(list)
        for r in load_rows(ROOT / cfg["grid"]):
            ship[(r["batch"], r["ctx"])].append(r)

        print(f"== {m}  job {J}")
        for s in shards:
            print(f"   shard {s['rnd']} gpu {s['gpu']} model {s['model']} kv_budget {s['kv']} "
                  f"idle {s['idle_w']} W complete={s['done']}")
        print("   B  ctx role     n | engine batch max old/replay (holds) | tok/s: shipped  in-situ  "
              "R_eng  R_old [min,max] (per GPU)  R_dec | R_eng/insitu  R_old/shipped | "
              "W: shipped  in-situ  P_old  P_dec [min,max] (s/rep)  P_dec-insitu  P_replay(first def.) | cache | T2")
        summary = {}
        for key in sorted(cells, key=lambda k: (k[1], k[0])):
            rows = cells[key]
            b, c = key
            p = P.get(key, {})
            role = rows[0]["role"]
            bmax_old = [r["_eng_old"]["b_max"] for r in rows]
            bmax_rep = [r["_eng_rep"]["b_max"] for r in rows]
            holds = all(x == b for x in bmax_old) and all(x == b for x in bmax_rep)
            r_old = [r["decode_tok_s"] for r in rows]
            ok_rep = [r for r in rows if r["replay_cached_frac"] >= 0.95]
            r_dec = [r["replay_tok_s"] for r in ok_rep]
            p_old = [r["mean_w"] for r in rows if r["mean_w"] is not None]
            p_dec = [r["_pdec"]["w"] for r in rows if r["_pdec"]["w"] is not None]
            p_rep = [r["replay_w"] for r in ok_rep if r["replay_w"] is not None]
            pdec_s = med(r["_pdec"]["s"] for r in rows)
            eng = [x for r in rows for x in (r["_eng_old"]["thr"], r["_eng_rep"]["thr"]) if x]
            per_gpu = [med(r["decode_tok_s"] for r in rows if r["_rnd"] == g)
                       for g in sorted({r["_rnd"] for r in rows})]
            sh = ship.get(key)
            sh_r = med(r["decode_tok_s"] for r in sh) if sh else None
            sh_w = med(r["mean_w"] for r in sh) if sh else None
            R_eng = med(eng) if eng else None
            R_old, R_dec = med(r_old), (med(r_dec) if r_dec else None)
            P_old, P_dec = (med(p_old) if p_old else None), (med(p_dec) if p_dec else None)
            ins_r, ins_w = p.get("insitu_ref_tok_s"), p.get("insitu_w")
            t2 = None
            if holds and R_eng and P_dec is not None and ins_r:
                rate_ok = abs(R_eng / ins_r - 1) <= RATE_TOL
                pow_ok = abs(P_dec - ins_w) <= POWER_TOL_W or (P_dec >= CAP_W and ins_w >= CAP_W)
                t2 = rate_ok and pow_ok
            summary[key] = dict(role=role, n=len(rows), holds=holds, R_eng=R_eng, R_old=R_old,
                                R_old_min=min(r_old), R_dec=R_dec, P_old=P_old, P_dec=P_dec,
                                sh_r=sh_r, sh_w=sh_w, ins_r=ins_r, ins_w=ins_w, t2=t2,
                                bmax=max(x for x in bmax_old + bmax_rep if x is not None)
                                if any(x is not None for x in bmax_old + bmax_rep) else None)
            print(f" {b:4d} {c:5d} {role:8s} {len(rows):2d} | "
                  f"{max(x or 0 for x in bmax_old):4d}/{max(x or 0 for x in bmax_rep):4d} ({'yes' if holds else 'NO'}) | "
                  f"{fmt(sh_r):>7s} {fmt(ins_r):>7s} {fmt(R_eng):>7s} {fmt(R_old):>7s} "
                  f"[{min(r_old):.0f},{max(r_old):.0f}] ({', '.join(f'{x:.0f}' for x in per_gpu)}) {fmt(R_dec):>7s} | "
                  f"{fmt(R_eng / ins_r if R_eng and ins_r else None, 3):>6s} "
                  f"{fmt(R_old / sh_r if sh_r else None, 3):>6s} | "
                  f"{fmt(sh_w, 1):>6s} {fmt(ins_w, 1):>6s} {fmt(P_old, 1):>6s} {fmt(P_dec, 1):>6s} "
                  f"[{fmt(min(p_dec) if p_dec else None, 0)},{fmt(max(p_dec) if p_dec else None, 0)}] "
                  f"({pdec_s:.1f}) "
                  f"{fmt(P_dec - ins_w if P_dec is not None and ins_w else None, 1):>6s} "
                  f"{fmt(med(p_rep) if p_rep else None, 1):>6s} | "
                  f"{min(r['replay_cached_frac'] for r in rows):.3f} | "
                  f"{'-' if t2 is None else ('pass' if t2 else 'FAIL')}")

        # ---- verdicts ------------------------------------------------------
        tail = {k: v for k, v in summary.items() if v["role"] == "tail"}
        feas = {k: v for k, v in summary.items() if v["role"] == "feasible"}
        anch = {k: v for k, v in summary.items() if v["role"] == "anchor"}
        print("  T1 (wave defect): tail cells that hold their batch, R_old measured/shipped "
              "(confirmed if min over reps > shipped median)")
        for k, v in sorted(tail.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            if not v["holds"]:
                print(f"    {k}: does not hold nominal batch (engine max {v['bmax']})")
                continue
            print(f"    {k}: {v['R_old'] / v['sh_r']:.2f}  "
                  f"{'confirmed' if v['R_old_min'] > v['sh_r'] else 'NOT confirmed'}")
        judged = {k: v for k, v in {**tail, **feas}.items() if v["holds"]}
        fails = [k for k, v in judged.items() if v["t2"] is False]
        unjudged = [k for k, v in judged.items() if v["t2"] is None]
        print(f"  T2 (in-situ tail, rate within {RATE_TOL:.0%} and decode power within "
              f"{POWER_TOL_W:.0f} W): {len(judged) - len(fails) - len(unjudged)}/{len(judged)} pass"
              f"; fail {sorted(fails)}; not judged {sorted(unjudged)} -> outcome "
              f"{'A (confirmed)' if judged and not fails and not unjudged else 'B'}")
        if anch:
            ar = [v["R_old"] / v["sh_r"] for v in anch.values() if v["sh_r"]]
            print(f"  anchors: R_old measured/shipped median {med(ar):.3f} "
                  f"(range {min(ar):.3f}-{max(ar):.3f}) -> "
                  f"{'level moved by more than 5%' if abs(med(ar) - 1) > 0.05 else 'within 5%'}")
            by_ctx = {c: med(v["R_old"] / v["sh_r"] for (b, cc), v in anch.items() if cc == c)
                      for c in sorted({k[1] for k in anch})}
            print("  tail ratios divided by the anchor ratio of the same ctx: " + ", ".join(
                f"{k}: {v['R_old'] / v['sh_r'] / by_ctx[k[1]]:.2f}"
                for k, v in sorted(tail.items(), key=lambda kv: (kv[0][1], kv[0][0]))
                if v["holds"] and k[1] in by_ctx))
            print("  anchors, decode-only minus old-window power (W): " + ", ".join(
                f"{k}: {v['P_dec'] - v['P_old']:+.0f}" for k, v in sorted(anch.items())
                if v["P_dec"] is not None and v["P_old"] is not None))
        print()

        if args.no_grids:
            continue
        # ---- grids for the audit ------------------------------------------
        def tail_rows(key, decode):
            v = summary.get(key)
            if v is None:
                return None
            if not v["holds"]:
                return [dict(r, flag="engine cannot hold nominal batch; in-situ model row")
                        for r in P[key]["model_rows"]]
            out = []
            for i, r in enumerate(cells[key]):
                if decode:
                    # rate in the shipped definition, power decode-only (addendum 1)
                    w = r["_pdec"]["w"]
                    if w is None:
                        continue
                    out.append(dict(batch=r["batch"], ctx=r["ctx"], gen=r["gen"], rep=i + 1,
                                    prefill_s=r["prefill_s"], decode_s=r["decode_s"],
                                    decode_tok_s=r["decode_tok_s"], mean_w=round(w, 1),
                                    joules=round(w * r["decode_s"], 1),
                                    j_per_decode_tok=round(w * r["decode_s"]
                                                           / max(r["completion_tokens"], 1), 5),
                                    source=f"measured-decode:{r['_job']}:{r['_rnd']}"))
                else:
                    out.append({k: r[k] for k in ("batch", "ctx", "gen", "prefill_s", "decode_s",
                                                  "decode_tok_s", "mean_w", "joules",
                                                  "j_per_decode_tok")}
                               | dict(rep=i + 1, source=f"measured:{r['_job']}:{r['_rnd']}"))
            return out

        for name, base, decode in (("tailmeasured", ROOT / cfg["grid"], False),
                                   ("tailmeasured_decode", ROOT / cfg["power_grid"], True)):
            if not Path(base).exists():
                print(f"  grid {name}: base {base} missing, skipped")
                continue
            out, replaced, modelled, kept = [], [], [], []
            seen = set()
            for r in load_rows(base):
                key = (r["batch"], r["ctx"])
                if r["batch"] < 128:
                    out.append(r)
                    continue
                if key in seen:
                    continue
                seen.add(key)
                new = tail_rows(key, decode) if key in tail else None
                if new is None:
                    # not re-measured (the pipeline's KV filter drops it): shipped rows verbatim
                    out += [x for x in load_rows(ROOT / cfg["grid"]) if (x["batch"], x["ctx"]) == key]
                    kept.append(key)
                else:
                    out += new
                    (replaced if summary[key]["holds"] else modelled).append(key)
            path = D / f"calib_h100_{m}.{name}.jsonl"
            with open(path, "w") as f:
                for r in out:
                    f.write(json.dumps(r) + "\n")
            print(f"  grid {name}: {path}  measured cells {sorted(replaced)}; in-situ model rows "
                  f"(batch not held) {sorted(modelled)}; shipped rows kept (KV-filtered anyway) {sorted(kept)}")
        print()


if __name__ == "__main__":
    main()
