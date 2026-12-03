"""Rank-reversal under background load (kills the batch=w single-query caveat).

The pilot priced a width-w query as if it owned the machine (batch = w,
full board power). Real serving: the query JOINS a server already decoding
b background streams. Marginal pricing:

  T(w, L | b)  = per_sample_len / r(b + w)          r(B) = per-stream tok/s
  E marginal   = [P(b + w) - P(b)] * T              P(B) = decode board power
  E propshare  = P(b + w) * T * w / (b + w)         (equal share per stream)
  tokens       = unchanged (token accounting is load-blind -- the point)

Marginal charges the query only the power it adds; proportional-share splits
board power evenly across resident streams. Both are defensible; the paper
should report where the reversal holds under each. At b = 0 both reduce to
the pilot's solo view (query charged full board power).
P and r are bilinear-interpolated on the calibration grid (batch x ctx);
b + w beyond the grid's max batch is skipped and reported.

Usage:
    python scripts/rank_reversal_load.py \
        --calib runs/calib_4090/calib.jsonl \
        --surface runs/pilot_1p5b_n16/math500.surface.csv \
        --backgrounds 0 1 2 4 8 16
"""
import argparse
import csv
import json
from collections import defaultdict

PROMPT = 120  # ~MATH prompt tokens


def load_calib(path, kv_budget=None):
    """-> ({(batch, ctx): decode_power_W}, {(batch, ctx): per_stream_tok_s},
    sorted batches, sorted ctxs). kv_budget (tokens, from the server log's
    max_total_num_tokens) drops grid points where the whole batch cannot be
    resident -- sglang runs waves there and the batch label overstates true
    concurrency."""
    acc = defaultdict(list)
    for line in open(path):
        r = json.loads(line)
        if r["batch"] == 0:
            continue  # idle-baseline row (static power), not a rate measurement
        if r["decode_s"] < 0.05:
            continue  # degenerate rep: prefill estimate ate the window (t_dec -> 1e-6 guard)
        if kv_budget and r["batch"] * (r["ctx"] + r["gen"]) > kv_budget:
            continue  # KV-infeasible corner: wave-executed, batch label is a lie
        # Decode power: use the measured window-mean board power (mean_w).
        # NOT joules/decode_s — the window includes prefill, so that ratio
        # inflates "power" up to 3.3x at large batch*ctx (found in the Jul 12
        # paper sweep; it over-charged exactly the wide configs). mean_w is a
        # slight over-estimate of decode power (prefill is compute-bound and
        # hotter), i.e. conservative AGAINST the J-reversal claim; prefill-
        # power bounding puts true decode power within ~13% of mean_w at the
        # worst grid point and the reversal story is invariant in that band.
        acc[(r["batch"], r["ctx"])].append(
            (r["mean_w"],
             r["decode_tok_s"] / r["batch"]))            # per-stream tok/s
    med = lambda xs: sorted(xs)[len(xs) // 2]
    P, R = {}, {}
    spreads = []
    for k, vals in acc.items():
        ws = [v[0] for v in vals]
        P[k] = med(ws)
        R[k] = med([v[1] for v in vals])
        if len(ws) > 1:
            m = sum(ws) / len(ws)
            spreads.append((sum((w - m) ** 2 for w in ws) / (len(ws) - 1)) ** 0.5)
    # rep-to-rep power noise: past the knee dP ~ 0 and marginal attribution
    # divides by noise -- callers flag |dP| below this floor as meaningless
    noise = med(spreads) if spreads else 0.0
    batches = sorted({b for b, _ in P})
    ctxs = sorted({c for _, c in P})
    return P, R, batches, ctxs, noise


def interp1(x, xs, ys):
    """Piecewise-linear, clamped at the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            t = (x - xs[i]) / (xs[i + 1] - xs[i])
            return ys[i] + t * (ys[i + 1] - ys[i])


def make_grid_fn(table, batches, ctxs):
    # grid may be ragged after KV filtering: use each ctx's available batches
    by_ctx = {c: sorted(b for (b, cc) in table if cc == c) for c in ctxs}

    def fn(batch, ctx):
        if batch == 0:
            return 0.0  # marginal baseline: no background -> pilot's solo view
        cs = [c for c in ctxs if by_ctx[c]]
        per_ctx = [interp1(batch, by_ctx[c], [table[(b, c)] for b in by_ctx[c]])
                   for c in cs]
        return interp1(ctx, cs, per_ctx)
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calib", required=True)
    ap.add_argument("--surface", required=True)
    ap.add_argument("--backgrounds", type=int, nargs="+",
                    default=[0, 1, 2, 4, 8, 16])
    ap.add_argument("--attribution", choices=["marginal", "propshare"],
                    default="marginal")
    ap.add_argument("--kv-budget", type=int, default=None,
                    help="max_total_num_tokens from the server log; drops "
                         "wave-executed grid corners")
    ap.add_argument("--noise-mult", type=float, default=2.0,
                    help="flag marginal dP below noise-mult x rep-to-rep "
                         "power std as unreliable")
    args = ap.parse_args()

    Ptab, Rtab, batches, ctxs, noise = load_calib(args.calib, args.kv_budget)
    floor = args.noise_mult * noise
    if args.attribution == "marginal":
        print(f"power noise floor: {noise:.1f} W rep-to-rep -> marginal dP < "
              f"{floor:.1f} W flagged unreliable (excluded from J columns)")
    P = make_grid_fn(Ptab, batches, ctxs)
    R = make_grid_fn(Rtab, batches, ctxs)
    maxb, maxc = batches[-1], ctxs[-1]

    surface = list(csv.DictReader(open(args.surface)))

    def costs(b):
        cfgs, skipped = [], 0
        for row in surface:
            w, L = int(row["width"]), int(row["length"])
            acc, tok = float(row["acc"]), float(row["mean_gen_tokens"])
            if b + w > maxb:
                skipped += 1
                continue
            per_sample = tok / w
            ctx = PROMPT + per_sample / 2
            T = per_sample / R(b + w, ctx)
            jnoisy = False
            if args.attribution == "marginal":
                dP = P(b + w, ctx) - P(b, ctx)
                jnoisy = b > 0 and abs(dP) < floor
                E = dP * T
            else:
                E = P(b + w, ctx) * T * w / (b + w)
            cfgs.append(dict(w=w, L=L, acc=acc, tokens=tok, joules=E,
                             seconds=T, extrap=ctx > maxc, jnoisy=jnoisy))
        return cfgs, skipped

    def frontier(cfgs, key):
        return sorted((c for c in cfgs
                       if not any(o[key] <= c[key] and o["acc"] > c["acc"]
                                  for o in cfgs)),
                      key=lambda c: c[key])

    def best_within(cfgs, key, budget):
        feas = [c for c in cfgs if c[key] <= budget]
        return max(feas, key=lambda c: c["acc"]) if feas else None

    name = lambda c: f"(w={c['w']:>2}, L={c['L']:>4})" + ("*" if c["extrap"] else " ")

    print(f"{'bg':>4} {'frontier':>8} {'J-rev':>6} {'s-rev':>6} "
          f"{'max +acc @ =J':>14} {'max +acc @ =s':>14} {'max J-saved @ >=acc':>20}")
    detail = {}
    for b in args.backgrounds:
        cfgs, skipped = costs(b)
        jclean = [c for c in cfgs if not c["jnoisy"]]
        nflag = len(cfgs) - len(jclean)
        front = frontier(cfgs, "tokens")
        rj = rs = 0
        dj = ds = 0.0
        save = 0.0
        lines = []
        for x in front:
            yj = None if x["jnoisy"] else best_within(jclean, "joules", x["joules"])
            ys = best_within(cfgs, "seconds", x["seconds"])
            if yj and (yj["w"], yj["L"]) != (x["w"], x["L"]):
                rj += 1
                dj = max(dj, yj["acc"] - x["acc"])
            if ys and (ys["w"], ys["L"]) != (x["w"], x["L"]):
                rs += 1
                ds = max(ds, ys["acc"] - x["acc"])
            if not x["jnoisy"]:
                cheap = min((c for c in jclean if c["acc"] >= x["acc"]),
                            key=lambda c: c["joules"], default=None)
                if cheap and (cheap["w"], cheap["L"]) != (x["w"], x["L"]) \
                        and x["joules"] > 0:
                    save = max(save, 1 - cheap["joules"] / x["joules"])
            jtxt = ("J-opt  (dP<floor: n/a)      " if yj is None else
                    f"J-opt {name(yj)} {yj['acc'] - x['acc']:+.3f}")
            lines.append(f"    {name(x)} acc={x['acc']:.3f} -> "
                         f"{jtxt} | "
                         f"s-opt {name(ys)} {ys['acc'] - x['acc']:+.3f}")
        detail[b] = lines
        note = f"  ({skipped} cfgs skipped: b+w>{maxb})" if skipped else ""
        if nflag:
            note += f"  ({nflag} cfgs J-flagged: |dP| < noise floor)"
        print(f"{b:>4} {len(front):>8} {rj:>6} {rs:>6} "
              f"{dj:>+14.3f} {ds:>+14.3f} {save:>19.0%}{note}")

    print("\nPer-background detail (token-optimal frontier -> cost-optimal):")
    for b, lines in detail.items():
        print(f"\n  background b={b}:")
        print("\n".join(lines))
    print("\n(* = ctx extrapolated past calib grid)")


if __name__ == "__main__":
    main()
