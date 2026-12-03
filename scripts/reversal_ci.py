"""Paired-bootstrap CIs on rank reversals (P4 mandatory: "k of n significant
at 95%", never bare counts).

Pipeline:
  1. Per-problem, per-config accuracy matrix a[pid][(w,L)] = P(majority vote
     correct), estimated from --draws random w-subsets truncated to L
     (same emulation subsample.py uses; validated vs real-budget regrids).
  2. Cost each config in tokens / seconds / Joules with the calibration grid
     (same attribution machinery as rank_reversal_load.py) at background b.
  3. Point estimate: token-optimal frontier; for each frontier config x, the
     accuracy-best config within x's measured J (resp. s) budget -> pair.
  4. Paired bootstrap over PROBLEMS (B resamples): delta* = acc*(y) - acc*(x)
     on the same problem resample. Reversal is significant if the 2.5th
     percentile of delta* > 0.

Pairs are FIXED at the point estimate (selection is not re-run per replicate);
this tests the specific measured comparison, stated as such in the paper.

Usage:
    python scripts/reversal_ci.py \
        --samples runs/h100_7b/math500.samples.jsonl --dataset math500 \
        --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
        --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
        --widths 1 2 4 8 16 32 64 --lengths 512 1024 2048 4096 8192 \
        --backgrounds 0 --out runs/h100_7b/math500.reversal_ci.csv
"""
import argparse
import csv
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import datasets_io, extract  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "rrl", ROOT / "scripts" / "rank_reversal_load.py")
rrl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rrl)
_spec2 = importlib.util.spec_from_file_location(
    "costmodel", ROOT / "scripts" / "costmodel.py")
cm = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(cm)

PROMPT = 120  # ~MATH prompt tokens (matches rank_reversal_load)


def build_acc_matrix(samples_path, dataset, tokenizer_name, widths, lengths,
                     draws, seed, cache=None):
    if cache and Path(cache).exists():
        d = json.load(open(cache))
        if (d["samples"] == samples_path and d["draws"] == draws
                and d["seed"] == seed and "profiles" in d
                and set(map(tuple, d["configs"])) >=
                {(w, L) for w in widths for L in lengths}):
            keep = {(w, L) for w in widths for L in lengths}
            keys = list(map(tuple, d["configs"]))
            acc = {k: v for k, v in zip(keys, d["acc"]) if k in keep}
            toks = {k: v for k, v in zip(keys, d["toks"]) if k in keep}
            profs = {k: v for k, v in zip(keys, d["profiles"]) if k in keep}
            print(f"acc matrix loaded from {cache}")
            return d["pids"], acc, toks, profs
    pids, acc, toks, profs = _build_acc_matrix(samples_path, dataset,
                                               tokenizer_name, widths,
                                               lengths, draws, seed)
    if cache:
        json.dump({"samples": samples_path, "draws": draws, "seed": seed,
                   "pids": pids, "configs": list(acc),
                   "acc": [acc[k] for k in acc],
                   "toks": [toks[k] for k in acc],
                   "profiles": [profs[k] for k in acc]}, open(cache, "w"))
        print(f"acc matrix cached to {cache}")
    return pids, acc, toks, profs


def _build_acc_matrix(samples_path, dataset, tokenizer_name, widths, lengths,
                      draws, seed):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tokenizer_name)
    gold = {r["id"]: r for r in datasets_io.load(dataset)}
    # shared clean loader: torn-line skip + (id, sample_idx) dedupe
    by_problem = datasets_io.load_samples_clean(samples_path)

    rng = random.Random(seed)
    pred_at = {}
    for pid, samples in by_problem.items():
        for s in samples:
            ids = tok.encode(s["text"], add_special_tokens=False)
            for L in lengths:
                text = s["text"] if len(ids) <= L else tok.decode(ids[:L])
                pred_at[(pid, s["sample_idx"], L)] = extract.extract(text, dataset)

    pids = sorted(by_problem)
    acc = {}      # (w, L) -> list aligned with pids: P(majority correct)
    toks = {}     # (w, L) -> mean gen tokens per query (over draws+problems)
    profs = {}    # (w, L) -> mean ascending length profile [l_(1)..l_(w)]
    for w in widths:
        for L in lengths:
            per_pid, gen = [], []
            prof_sum = [0.0] * w
            nprof = 0
            for pid in pids:
                samples = by_problem[pid]
                if len(samples) < w:
                    per_pid = []
                    break
                g = gold[pid]["answer"]
                hits = 0
                for _ in range(draws):
                    draw = rng.sample(samples, w)
                    preds = [pred_at[(pid, s["sample_idx"], L)] for s in draw]
                    winner, _ = extract.majority_vote(preds)
                    hits += extract.is_correct(winner, g, dataset)
                    lens = sorted(min(s["completion_tokens"] or 0, L)
                                  for s in draw)
                    gen.append(sum(lens))
                    for i, x in enumerate(lens):
                        prof_sum[i] += x
                    nprof += 1
                per_pid.append(hits / draws)
            if per_pid:
                acc[(w, L)] = per_pid
                toks[(w, L)] = sum(gen) / len(gen)
                profs[(w, L)] = [x / nprof for x in prof_sum]
    return pids, acc, toks, profs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--kv-budget", type=int, default=None)
    ap.add_argument("--widths", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[512, 1024, 2048, 4096, 8192])
    ap.add_argument("--draws", type=int, default=200,
                    help="w-subset draws per problem for the acc matrix")
    ap.add_argument("--boot", type=int, default=2000,
                    help="problem-level bootstrap resamples")
    ap.add_argument("--backgrounds", type=int, nargs="+", default=[0])
    ap.add_argument("--attribution", choices=["marginal", "propshare"],
                    default="marginal")
    ap.add_argument("--costmodel", choices=["legacy", "shell"],
                    default="shell",
                    help="shell = shrinkage-aware (batch thins as short "
                         "samples finish; audit Jul 12); legacy = mean-length")
    ap.add_argument("--reselect", action="store_true",
                    help="also bootstrap the SELECTION (per replicate, re-run "
                         "frontier+argmax and record reversal existence)")
    ap.add_argument("--matrix-cache", default=None,
                    help="JSON path; reuse the (expensive) acc matrix across "
                         "runs — it does not depend on background/attribution")
    ap.add_argument("--prompt-tokens", type=int, default=PROMPT,
                    help="mean prompt tokens for the context estimate "
                         "(120 fits MATH-500/AIME; GPQA prompts are longer — "
                         "measure with the samples' prompt_tokens field)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    pids, accm, toks, profs = build_acc_matrix(
        args.samples, args.dataset, args.tokenizer,
        args.widths, args.lengths, args.draws, args.seed,
        cache=args.matrix_cache)
    n = len(pids)
    print(f"acc matrix: {len(accm)} configs x {n} problems "
          f"({args.draws} draws each)")

    Ptab, Rtab, batches, ctxs, noise = rrl.load_calib(args.calib, args.kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    maxb = batches[-1]
    floor = 2.0 * noise

    rng = random.Random(args.seed + 1)
    idx_draws = [[rng.randrange(n) for _ in range(n)] for _ in range(args.boot)]
    rows = []
    feas = cm.make_feasibility(Ptab, ctxs)
    for b in args.backgrounds:
        cfgs = {}
        for (w, L), per_pid in accm.items():
            if b + w > maxb:
                continue
            per_sample = toks[(w, L)] / w
            ctx = args.prompt_tokens + per_sample / 2
            if args.costmodel == "shell":
                sc = cm.profile_costs(profs[(w, L)], b, P, R, feas,
                                      prompt=args.prompt_tokens)
                if sc is None:
                    continue  # KV-infeasible at some shell (no silent clamp)
                T = sc["seconds"]
                if args.attribution == "marginal":
                    dP = P(b + w, ctx) - P(b, ctx)
                    if b > 0 and abs(dP) < floor:
                        # below rep-noise floor: marginal energy unmeasurable;
                        # config stays in the seconds analysis (J-only drop)
                        E = None
                    else:
                        # marginal shell energy: shells minus background draw
                        E = sc["joules_total"] - P(b, ctx) * T if b > 0                             else sc["joules_total"]
                else:
                    E = P(b + w, ctx) * (per_sample / R(b + w, ctx))                         * w / (b + w)  # slot-seconds basis (backfilled server)
            else:
                if b + w > feas(ctx):
                    continue  # audit gap 2 guard applies to legacy too
                T = per_sample / R(b + w, ctx)
                dP = P(b + w, ctx) - P(b, ctx)
                if args.attribution == "marginal":
                    if b > 0 and abs(dP) < floor:
                        E = None  # J-only drop; keep for seconds (M7)
                    else:
                        E = dP * T
                else:
                    E = P(b + w, ctx) * T * w / (b + w)
            cfgs[(w, L)] = dict(acc=sum(per_pid) / n, tokens=toks[(w, L)],
                                joules=E, seconds=T)

        # token-optimal frontier (accuracy-monotone in token cost)
        front = sorted((k for k in cfgs
                        if not any(cfgs[o]["tokens"] <= cfgs[k]["tokens"]
                                   and cfgs[o]["acc"] > cfgs[k]["acc"]
                                   for o in cfgs)),
                       key=lambda k: cfgs[k]["tokens"])

        def best_within(key, budget):
            feas = [k for k in cfgs
                    if cfgs[k][key] is not None and cfgs[k][key] <= budget]
            return max(feas, key=lambda k: cfgs[k]["acc"], default=None)

        pairs = []  # (unit, x, y) fixed at point estimate
        for x in front:
            for unit in ("joules", "seconds"):
                if cfgs[x][unit] is None:
                    continue  # noise-floored marginal energy: no J pair
                y = best_within(unit, cfgs[x][unit])
                if y and y != x and cfgs[y]["acc"] > cfgs[x]["acc"]:
                    pairs.append((unit, x, y))

        sig = {"joules": 0, "seconds": 0}
        tot = {"joules": 0, "seconds": 0}
        for unit, x, y in pairs:
            ax, ay = accm[x], accm[y]
            deltas = sorted(
                sum(ay[i] - ax[i] for i in idx) / n for idx in idx_draws)
            lo = deltas[int(0.025 * args.boot)]
            hi = deltas[int(0.975 * args.boot) - 1]
            point = cfgs[y]["acc"] - cfgs[x]["acc"]
            tot[unit] += 1
            s = lo > 0
            sig[unit] += s
            rows.append(dict(b=b, unit=unit, w_tok=x[0], L_tok=x[1],
                             w_opt=y[0], L_opt=y[1],
                             acc_tok=round(cfgs[x]["acc"], 4),
                             acc_opt=round(cfgs[y]["acc"], 4),
                             delta=round(point, 4), ci_lo=round(lo, 4),
                             ci_hi=round(hi, 4), significant=s))
            print(f"b={b} [{unit[0].upper()}] (w={x[0]},L={x[1]}) -> "
                  f"(w={y[0]},L={y[1]})  d={point:+.3f}  "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]  {'SIG' if s else 'ns'}")

        print(f"b={b}, attribution={args.attribution}: "
              f"J-reversals {sig['joules']}/{tot['joules']} significant; "
              f"s-reversals {sig['seconds']}/{tot['seconds']} significant "
              f"(paired bootstrap over {n} problems, B={args.boot})")

        if args.reselect:
            # bootstrap the EXISTENCE claim: re-run frontier+selection per
            # replicate (costs fixed; accuracies resampled). Supports/refutes
            # "reversals vanish at this load" beyond the fixed-pair test.
            Rsel = min(500, args.boot)
            exists = {"joules": 0, "seconds": 0}
            keys = list(cfgs)
            for idx in idx_draws[:Rsel]:
                a_r = {k: sum(accm[k][i] for i in idx) / n for k in keys}
                fr = [k for k in keys
                      if not any(cfgs[o]["tokens"] <= cfgs[k]["tokens"]
                                 and a_r[o] > a_r[k] for o in keys)]
                for unit in ("joules", "seconds"):
                    for x in fr:
                        if cfgs[x][unit] is None:
                            continue  # noise-floored marginal energy (M7)
                        y = max((k for k in keys
                                 if cfgs[k][unit] is not None
                                 and cfgs[k][unit] <= cfgs[x][unit]),
                                key=lambda k: a_r[k], default=None)
                        if y and y != x and a_r[y] > a_r[x] + 1e-9:
                            exists[unit] += 1
                            break
            print(f"  reselection ({Rsel} reps): >=1 J-reversal in "
                  f"{100*exists['joules']/Rsel:.0f}% of replicates; "
                  f">=1 s-reversal in {100*exists['seconds']/Rsel:.0f}%")
        print()

    with open(args.out, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
