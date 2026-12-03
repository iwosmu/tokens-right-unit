"""Whole-instance ("dedicated-total", E_tot) numbers under load on three grids.

Recomputes every number of the paper that prices a configuration at a live
batch above 64 (b + w > 64), on
  (a) the shipped grid            runs/calib_h100_<m>/calib.jsonl
  (b) M1, registered primary      runs/calib_tail/calib_h100_<m>.tailmeasured.jsonl
  (c) M1 anchor-normalised        runs/calib_tail/posthoc_anchor_normalised/... (post hoc)

Same machinery as scripts/reversal_ci.py (shell cost model, token frontier,
challenger fixed at the point estimate, 2,000-resample paired problem
bootstrap, seed stream random.Random(1)), with energy = joules_total of
scripts/costmodel.py at background b. Cross-checks, all on grid (a):
  - b = 0 rows equal runs/<run>/math500.reversal_ci_shelltotal_16k.csv
  - the seconds rows equal the by-load CSV of the same grid at every b
  - the largest significant gain per b equals scripts/figures.py:meter_series
  - pick-difference counts equal runs/rebuttal_checks/meter_coincidence_tail.txt

    python runs/calib_tail/whole_instance/whole_instance.py

Writes out/whole_instance.<run>.<grid>.csv, out/report.txt, out/results.json.
CPU only. Reads shipped files, writes none of them.
"""
import csv
import importlib.util
import json
import random
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rrl = _load("rrl", ROOT / "scripts" / "rank_reversal_load.py")
cm = _load("costmodel", ROOT / "scripts" / "costmodel.py")

MODELS = {"7b": dict(run="h100_7b", kv=1201907), "1p5b": dict(run="h100_1p5b", kv=2809830)}
GRIDS = {
    "a_shipped": "runs/calib_h100_{m}/calib.jsonl",
    "b_m1": "runs/calib_tail/calib_h100_{m}.tailmeasured.jsonl",
    "c_m1_anchornorm": "runs/calib_tail/posthoc_anchor_normalised/calib_h100_{m}.tailmeasured.jsonl",
}
BYLOAD = {  # slot-share by-load CSV of the same grid (seconds rows are attribution-free)
    "a_shipped": "runs/{run}/math500.reversal_ci_byload_16k.csv",
    "b_m1": "runs/calib_tail/audit/{run}.byload_16k.tailmeasured.propshare.csv",
    "c_m1_anchornorm": "runs/calib_tail/posthoc_anchor_normalised/audit/{run}.byload_16k.tailmeasured.propshare.csv",
}
BGS = [0, 1, 2, 4, 8, 16, 32, 64]
BOOT, SEED, PROMPT = 2000, 0, 120
FIELDS = ["b", "unit", "w_tok", "L_tok", "w_opt", "L_opt", "acc_tok", "acc_opt",
          "delta", "ci_lo", "ci_hi", "significant"]


def load_matrix(path):
    d = json.load(open(ROOT / path))
    keys = list(map(tuple, d["configs"]))
    accm, toks, profs = (dict(zip(keys, d[k])) for k in ("acc", "toks", "profiles"))
    return len(d["pids"]), keys, accm, toks, profs


def load_grid(path, kv):
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(ROOT / path, kv)
    return dict(P=rrl.make_grid_fn(Ptab, batches, ctxs), R=rrl.make_grid_fn(Rtab, batches, ctxs),
                feas=cm.make_feasibility(Ptab, ctxs), maxb=batches[-1], Ptab=Ptab, ctxs=ctxs)


def costed(mx, g, b):
    n, keys, accm, toks, profs = mx
    cfgs = {}
    for k in keys:
        if b + k[0] > g["maxb"]:
            continue
        sc = cm.profile_costs(profs[k], b, g["P"], g["R"], g["feas"], prompt=PROMPT)
        if sc is None:
            continue  # KV-infeasible at some shell
        cfgs[k] = dict(acc=sum(accm[k]) / n, tokens=toks[k],
                       joules=sc["joules_total"], seconds=sc["seconds"])
    return cfgs


def frontier(cfgs):
    return sorted((k for k in cfgs
                   if not any(cfgs[o]["tokens"] <= cfgs[k]["tokens"]
                              and cfgs[o]["acc"] > cfgs[k]["acc"] for o in cfgs)),
                  key=lambda k: cfgs[k]["tokens"])


def table(mx, g):
    """reversal_ci.py's table with whole-instance energy as the joules unit."""
    n, keys, accm, toks, profs = mx
    rng = random.Random(SEED + 1)
    idx_draws = [[rng.randrange(n) for _ in range(n)] for _ in range(BOOT)]
    rows = []
    for b in BGS:
        cfgs = costed(mx, g, b)
        for x in frontier(cfgs):
            for unit in ("joules", "seconds"):
                within = [k for k in cfgs if cfgs[k][unit] <= cfgs[x][unit]]
                y = max(within, key=lambda k: cfgs[k]["acc"], default=None)
                if not (y and y != x and cfgs[y]["acc"] > cfgs[x]["acc"]):
                    continue
                ax, ay = accm[x], accm[y]
                deltas = sorted(sum(ay[i] - ax[i] for i in idx) / n for idx in idx_draws)
                lo, hi = deltas[int(0.025 * BOOT)], deltas[int(0.975 * BOOT) - 1]
                rows.append(dict(b=b, unit=unit, w_tok=x[0], L_tok=x[1], w_opt=y[0], L_opt=y[1],
                                 acc_tok=round(cfgs[x]["acc"], 4), acc_opt=round(cfgs[y]["acc"], 4),
                                 delta=round(cfgs[y]["acc"] - cfgs[x]["acc"], 4),
                                 ci_lo=round(lo, 4), ci_hi=round(hi, 4), significant=lo > 0))
    return rows


def as_text(rows):
    return [tuple(str(r[f]) for f in FIELDS) for r in rows]


def read_csv(path):
    return [tuple(r[f] for f in FIELDS) for r in csv.DictReader(open(ROOT / path))]


def counts(rows, unit):
    c = {}
    for r in rows:
        if r["unit"] == unit:
            t = c.setdefault(r["b"], [0, 0])
            t[1] += 1
            t[0] += bool(r["significant"])
    return {b: tuple(c.get(b, (0, 0))) for b in BGS}


def max_sig_gain(rows):
    out = {}
    for b in BGS:
        v = [r["delta"] for r in rows if r["b"] == b and r["unit"] == "joules" and r["significant"]]
        out[b] = round(100 * max(v), 2) if v else None
    return out


def cov_power(mx, g):
    """Coefficient of variation (sample sd / mean) of implied average power
    E_tot / T over every configuration priced at b."""
    out = {}
    for b in BGS:
        p = [v["joules"] / v["seconds"] for v in costed(mx, g, b).values()]
        out[b] = (round(100 * statistics.stdev(p) / statistics.mean(p), 2), len(p))
    return out


def pick_diff(mx, g):
    """runs/rebuttal_checks/meter_coincidence_tail.py: per token-frontier row,
    whole-instance energy pick against latency pick (point picks); rows with a
    reversal in either unit; rows where the two picks differ."""
    out = {}
    for b in BGS:
        cf = costed(mx, g, b)
        rows, diff = 0, []
        for x in frontier(cf):
            yj = max((k for k in cf if cf[k]["joules"] <= cf[x]["joules"]), key=lambda k: cf[k]["acc"])
            ys = max((k for k in cf if cf[k]["seconds"] <= cf[x]["seconds"]), key=lambda k: cf[k]["acc"])
            if yj == x and ys == x:
                continue
            rows += 1
            if yj != ys:
                diff.append((x, yj, ys))
        out[b] = (len(diff), rows, diff)
    return out


def slot_share_counts(path):
    c = {b: [0, 0] for b in BGS}
    for r in csv.DictReader(open(ROOT / path)):
        if r["unit"] == "joules":
            c[int(r["b"])][1] += 1
            c[int(r["b"])][0] += r["significant"] == "True"
    return {b: tuple(v) for b, v in c.items()}


def ceiling(prof, g):
    ok = [b for b in range(0, 600) if cm.profile_costs(prof, b, g["P"], g["R"], g["feas"]) is not None]
    return max(ok) if ok else None


def fmt_counts(c):
    return " ".join(f"b={b}:{s}/{t}" for b, (s, t) in c.items())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(ROOT))
    from harness.controller import build_policy, B_BUCKETS  # the p5 table rule, unchanged
    fig = _load("figures", ROOT / "scripts" / "figures.py")
    res, lines, bad = {}, [], []

    def say(s=""):
        print(s)
        lines.append(s)

    def check(label, got, want):
        ok = got == want
        say(f"    CHECK {label}: computed {got}, printed {want} -> {'reproduces' if ok else 'DOES NOT REPRODUCE'}")
        if not ok:
            bad.append(label)

    for m, cfg in MODELS.items():
        run = cfg["run"]
        mx = load_matrix(f"runs/{run}/math500.accmatrix_16k.json")
        res[m] = {}
        for gname, gpath in GRIDS.items():
            g = load_grid(gpath.format(m=m), cfg["kv"])
            rows = table(mx, g)
            with open(OUT / f"whole_instance.{run}.{gname}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
            byload = BYLOAD[gname].format(run=run)
            sec_same = ([r for r in as_text(rows) if r[1] == "seconds"]
                        == [r for r in read_csv(byload) if r[1] == "seconds"])
            gain, cov, pd = max_sig_gain(rows), cov_power(mx, g), pick_diff(mx, g)
            jc, sc_, ss = counts(rows, "joules"), counts(rows, "seconds"), slot_share_counts(byload)
            ms = fig.meter_series(ROOT / f"runs/{run}/math500.accmatrix_16k.json",
                                  ROOT / gpath.format(m=m), cfg["kv"], BGS)["joules_meter"]
            ms_same = [None if not s else round(p, 2) for p, s in zip(ms[0], ms[3])] == [gain[b] for b in BGS]
            r = res[m][gname] = dict(
                max_sig_gain=gain, whole_instance_counts=jc, latency_counts=sc_, slot_share_counts=ss,
                cov_power=cov, pick_diff={b: (d, n) for b, (d, n, _) in pd.items()},
                pick_diff_rows={b: [list(map(list, t)) for t in v[2]] for b, v in pd.items()},
                seconds_rows_equal_byload_csv=sec_same, meter_series_equal=ms_same)
            say(f"== {m} grid {gname} ({gpath.format(m=m)})")
            say(f"  seconds rows equal the by-load CSV of this grid ({byload}): {sec_same}")
            say(f"  largest significant gain equals figures.meter_series: {ms_same}")
            say(f"  whole-instance energy, significant/candidate rows: {fmt_counts(jc)}")
            say("  whole-instance energy, largest significant gain (points): "
                + " ".join(f"b={b}:{'none' if v is None else f'{v:+.1f}'}" for b, v in gain.items()))
            vals = [v for v in gain.values() if v is not None]
            say(f"    range over b: {min(vals):+.1f} to {max(vals):+.1f}; significant reversal at every b: {len(vals) == len(BGS)}")
            say(f"  latency, significant/candidate rows: {fmt_counts(sc_)}")
            say(f"  slot-share energy (by-load CSV), significant/candidate rows: {fmt_counts(ss)}")
            say("  CoV of implied average power, % (n configs): "
                + " ".join(f"b={b}:{v:.1f} ({n})" for b, (v, n) in cov.items()))
            say("  energy pick != latency pick, rows/rows with a reversal: "
                + " ".join(f"b={b}:{d}/{n}" for b, (d, n, _) in pd.items()))
            for b, (d, n, lst) in pd.items():
                if lst and b in (16, 32, 64):
                    say(f"    b={b} differing rows (token row, energy pick, latency pick): {lst}")
            if gname == "a_shipped":
                st = read_csv(f"runs/{run}/math500.reversal_ci_shelltotal_16k.csv")
                check("b=0 rows equal math500.reversal_ci_shelltotal_16k.csv",
                      [x for x in as_text(rows) if x[0] == "0"] == st, True)
                check("seconds rows equal the shipped by-load CSV", sec_same, True)
                check("largest gain equals figures.meter_series", ms_same, True)
                if m == "7b":
                    check("l.588-590 range 7B", (f"{min(vals):+.1f}", f"{max(vals):+.1f}"), ("+16.4", "+20.4"))
                    check("l.592-593 CoV 7B b=0, b=64", (f"{cov[0][0]:.1f}", f"{cov[64][0]:.1f}"), ("15.0", "3.7"))
                    check("l.594-598 picks differ 7B b=0, 8, 64", (pd[0][:2], pd[8][:2], pd[64][:2]), ((10, 11), (6, 11), (0, 11)))
                    check("Table 1 whole-instance b=0, 7B", jc[0], (4, 6))
                    check("submitted latency counts 7B, every b", set(sc_.values()), {(8, 11)})
                else:
                    check("l.588-590 range 1.5B", (f"{min(vals):+.1f}", f"{max(vals):+.1f}"), ("+17.2", "+23.9"))
                    check("l.594-598 picks differ 1.5B b=0, 64", (pd[0][:2], pd[64][:2]), ((12, 13), (4, 10)))
                    check("Table 1 whole-instance b=0, 1.5B", jc[0], (11, 13))
                    check("submitted latency counts 1.5B, b<=32 and b=64",
                          (set(v for b, v in sc_.items() if b <= 32), sc_[64]), ({(12, 13)}, (9, 10)))
            say()

    # Serving section (7B): the p5 table rule and the KV ceilings, per grid
    say("== serving section, 7B: table rule of harness/controller.py:build_policy(acc >= 0.92, SLO 90 s)")
    res["serving"] = {}
    for gname, gpath in GRIDS.items():
        gp = str(ROOT / gpath.format(m="7b"))
        g = load_grid(gpath.format(m="7b"), MODELS["7b"]["kv"])
        r = res["serving"][gname] = {}
        say(f"  grid {gname}")
        for sname, mpath in (("final surface (accmatrix_16k)", "runs/h100_7b/math500.accmatrix_16k.json"),
                             ("earlier surface (accmatrix, L<=8k)", "runs/h100_7b/math500.accmatrix.json")):
            pol, acc = build_policy(str(ROOT / mpath), gp, MODELS["7b"]["kv"], 0.92, 90.0)
            mx = load_matrix(mpath)
            ratio = {}
            for b in B_BUCKETS:
                cf = costed(mx, g, b)
                ratio[b] = round(100 * (cf[(32, 4096)]["joules"] / cf[(8, 8192)]["joules"] - 1), 1)
            ceil = {str(k): ceiling(mx[4][k], g) for k in ((8, 8192), (32, 4096))}
            r[sname] = dict(policy={b: list(pol[b]) for b in B_BUCKETS}, e32_vs_e8_pct=ratio, ceiling=ceil,
                            acc_32_4096=round(acc[(32, 4096)], 4))
            say(f"    {sname}: table " + " ".join(f"b={b}:{pol[b]}" for b in B_BUCKETS))
            say(f"      predicted E(32,4096) against E(8,8192), %: " + " ".join(f"b={b}:{v:+.1f}" for b, v in ratio.items())
                + f"  -> range {max(ratio.values()):+.1f} to {min(ratio.values()):+.1f}")
            say(f"      largest b the KV filter still prices: {ceil}; acc(32,4096) = {acc[(32, 4096)]:.4f}")
            if gname == "a_shipped":
                if "final" in sname:
                    check("l.651 (32,4k) at every bucket", set(pol.values()), {(32, 4096)})
                    check("l.679 predicted 4.4-20.6% below", (f"{-max(ratio.values()):.1f}", f"{-min(ratio.values()):.1f}"), ("4.4", "20.6"))
                    check("l.691-693 ceilings 122 and 106", (ceil["(8, 8192)"], ceil["(32, 4096)"]), (122, 106))
                else:
                    check("l.649 (8,8k) at every bucket but b=32, there (64,4k)",
                          ({b: pol[b] for b in B_BUCKETS if pol[b] != (8, 8192)}), {32: (64, 4096)})
        r["largest_calibrated_batch_by_ctx"] = {c: max(b for (b, cc) in g["Ptab"] if cc == c) for c in g["ctxs"]}
        say(f"    largest calibrated batch per context after the KV filter: {r['largest_calibrated_batch_by_ctx']}")
    say()
    say("ALL SHIPPED BASELINE VALUES REPRODUCE" if not bad else f"NOT REPRODUCED: {bad}")
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    json.dump(res, open(OUT / "results.json", "w"), indent=1, default=str)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
