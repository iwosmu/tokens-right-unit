"""Headline figures (first real versions; refine in P6).

fig1_divergence.pdf  -- accuracy vs budget in tokens / seconds / Joules
    (H100-7B MATH-500, b=0). The token-optimal frontier config at a mid
    budget is marked in all three panels: optimal in tokens, dominated in
    seconds and Joules by wider-shallower configs -- the three-way
    divergence at a glance.

fig3_regime.pdf      -- reversal magnitude vs background occupancy b, under
    BOTH energy attributions. Latency reversals never converge; slot-share
    (propshare) energy reversals decay to zero at a model-size-dependent
    knee, but dedicated-total ("instance meter") energy reversals do not
    decay at all -- the billing convention, not the hardware, decides
    whether tokens price energy. The paper's organizing figure.

Usage:
    python scripts/figures.py --outdir figs_out
"""
import argparse
import csv
import importlib.util
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

# Match the AAAI style file (newtxtext = Times). The kit requires every
# glyph in an illustration to print at >= 9pt; fig1 goes in at \textwidth
# and fig3 at \columnwidth, both scaled ~0.98, so source sizes are 9.5+.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "STIXGeneral",
                   "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.45,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
})


def _compact(x, _pos=None):
    """1500 -> '1.5k', 20000 -> '20k', 50 -> '50'."""
    if x >= 1000:
        s = f"{x / 1000:g}"
        return f"{s}k"
    return f"{x:g}"

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "rrl", ROOT / "scripts" / "rank_reversal_load.py")
rrl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rrl)
_spec2 = importlib.util.spec_from_file_location(
    "costmodel", ROOT / "scripts" / "costmodel.py")
cm = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(cm)
import json


def cost_configs_shell(matrix_cache, calib, kv_budget, b=0):
    """Configs costed with the shrinkage-aware shell model, from an acc-matrix
    cache (written by reversal_ci.py --matrix-cache)."""
    d = json.load(open(matrix_cache))
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(calib, kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    feas = cm.make_feasibility(Ptab, ctxs)
    n = len(d["pids"])
    cfgs = {}
    for key, acc, toks, prof in zip(map(tuple, d["configs"]), d["acc"],
                                    d["toks"], d["profiles"]):
        sc = cm.profile_costs(prof, b, P, R, feas)
        if sc is None:
            continue
        cfgs[key] = dict(acc=sum(acc) / n, tokens=toks,
                         seconds=sc["seconds"], joules=sc["joules_total"])
    return cfgs

PROMPT = 120
# colorblind-safe (Okabe-Ito hues, darkened where needed so every semantic
# color passes the kit's WCAG 4.5:1 contrast floor against white); C_GRAY
# is the background allocation cloud / zero line at >=4.5:1 as well
C_TOK, C_SEC, C_JOU = "#000000", "#0072B2", "#BE5400"
C_15, C_7 = "#008460", "#BB4D8A"
C_GRAY = "#767676"


def cost_configs(surface_csv, calib, kv_budget, max_w=None):
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(calib, kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    maxb = batches[-1]
    cfgs = {}
    for row in csv.DictReader(open(surface_csv)):
        w, L = int(row["width"]), int(row["length"])
        if w > maxb or (max_w and w > max_w):
            continue
        tok = float(row["mean_gen_tokens"])
        per_sample = tok / w
        ctx = PROMPT + per_sample / 2
        T = per_sample / R(w, ctx)
        cfgs[(w, L)] = dict(acc=float(row["acc"]), tokens=tok,
                            seconds=T, joules=P(w, ctx) * T)
    return cfgs


def pareto(cfgs, key):
    pts = sorted(((v[key], v["acc"]) for v in cfgs.values()))
    front, best = [], -1
    for x, a in pts:
        if a > best:
            front.append((x, a))
            best = a
    return front


def fig1(cfgs, out):
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.62), sharey=True)
    units = [("tokens", "generated tokens", C_TOK),
             ("seconds", "wall-clock seconds", C_SEC),
             ("joules", "GPU-board Joules", C_JOU)]
    unit_word = {"seconds": "seconds", "joules": "Joules"}
    # the exemplar: token-optimal frontier config at a mid budget
    x_star = (1, 2048)
    marks = {"tokens": x_star}
    for key in ("seconds", "joules"):
        budget = cfgs[x_star][key]
        marks[key] = max((k for k, v in cfgs.items() if v[key] <= budget),
                         key=lambda k: cfgs[k]["acc"])
    for panel, (ax, (key, label, color)) in enumerate(zip(axes, units)):
        xs = [v[key] for v in cfgs.values()]
        ys = [v["acc"] for v in cfgs.values()]
        ax.scatter(xs, ys, s=9, c=C_GRAY, zorder=1, linewidths=0)
        fx, fy = zip(*pareto(cfgs, key))
        ax.plot(fx, fy, c=color, lw=1.6, zorder=2)
        v = cfgs[x_star]
        # legends carry markers only (cloud/frontier and the (w,L) configs
        # are named in the caption): an opaque box wide enough for the full
        # labels slices the frontier's low-accuracy start into a stray
        # sliver (panel a) or hides it outright (b, c)
        sq = ax.scatter([v[key]], [v["acc"]], marker="s", s=42, c=C_TOK,
                        zorder=4, label="token-optimal")
        m = marks[key]
        handles = [sq]
        if m != x_star:
            mv = cfgs[m]
            # white halo separates the star from the frontier line it
            # necessarily sits on (it IS a frontier point)
            ax.scatter([mv[key]], [mv["acc"]], marker="*", s=260,
                       c="white", zorder=3.5, linewidths=0)
            st = ax.scatter([mv[key]], [mv["acc"]], marker="*", s=130,
                            c=color, edgecolors="black", linewidths=0.4,
                            zorder=4,
                            label=f"best at equal {unit_word[key]}")
            ax.annotate("", xy=(mv[key], mv["acc"]),
                        xytext=(v[key], v["acc"]),
                        arrowprops=dict(arrowstyle="->", color=color, lw=1),
                        zorder=3)
            # mid-right is the one region both panels leave empty: below
            # the plateau, right of the marks, above the legend
            ax.text(0.97, 0.45,
                    f"+{100 * (mv['acc'] - v['acc']):.1f} pts",
                    transform=ax.transAxes, fontsize=9.5, ha="right",
                    va="bottom", color=color, zorder=5)
            handles = [sq, st]
        ax.set_xscale("log")
        subs = (1.0,) if key == "tokens" else (1.0, 2.0, 5.0)
        ax.xaxis.set_major_locator(LogLocator(base=10, subs=subs))
        ax.xaxis.set_major_formatter(FuncFormatter(_compact))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(label)
        ax.set_title(f"({'abc'[panel]})", loc="left")
        ax.legend(handles=handles, loc="lower right", handletextpad=0.3,
                  borderaxespad=0.2, frameon=False)
    axes[0].set_ylabel("MATH-500 accuracy")
    fig.tight_layout(pad=0.4, w_pad=1.0)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), bbox_inches="tight")
    print(f"wrote {out}")


def ci_series(byload_csv, bgs):
    """Per background: largest SIGNIFICANT delta (with CI) per unit; 0 (and
    sig=False) if no significant reversal exists at that load."""
    rows = list(csv.DictReader(open(byload_csv)))
    out = {}
    for unit in ("joules", "seconds"):
        pts, los, his, sig = [], [], [], []
        for b in bgs:
            cand = [r for r in rows
                    if int(r["b"]) == b and r["unit"] == unit
                    and r["significant"] == "True"]
            if cand:
                r = max(cand, key=lambda r: float(r["delta"]))
                pts.append(100 * float(r["delta"]))
                los.append(100 * float(r["ci_lo"]))
                his.append(100 * float(r["ci_hi"]))
                sig.append(True)
            else:
                pts.append(0.0)
                los.append(0.0)
                his.append(0.0)
                sig.append(False)
        out[unit] = (pts, los, his, sig)
    return out


def meter_series(matrix_cache, calib, kv_budget, bgs, boot=2000, seed=0,
                 prompt=PROMPT):
    """Per background: largest SIGNIFICANT energy reversal under the
    DEDICATED-TOTAL ("instance meter") attribution -- E_tot of the paper's
    Eq. (2), the whole board draw over the query window, at every b -- with
    paired problem-bootstrap CIs. Same contract as ci_series: 0/sig=False
    where the selection returns no positive candidate.

    Identical machinery to scripts/reversal_ci.py (token frontier, challenger
    frozen at the point estimate, 2,000-resample problem bootstrap, same seed
    stream); only the energy attribution differs from the shipped by-load
    CSVs, which carry slot-share. Verified to reproduce
    runs/h100_7b/math500.reversal_ci_shelltotal_16k.csv row for row at b=0
    (that file is the b=0 dedicated-total run; at b=0 the model's marginal
    attribution has no background term to subtract, so it coincides with
    dedicated-total there).
    """
    d = json.load(open(matrix_cache))
    n = len(d["pids"])
    keys = list(map(tuple, d["configs"]))
    accm, toks, profs = (dict(zip(keys, d[k]))
                         for k in ("acc", "toks", "profiles"))
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(calib, kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    feas = cm.make_feasibility(Ptab, ctxs)
    maxb = batches[-1]
    rng = random.Random(seed + 1)
    idx_draws = [[rng.randrange(n) for _ in range(n)] for _ in range(boot)]

    pts, los, his, sig = [], [], [], []
    for b in bgs:
        cfgs = {}
        for k in keys:
            if b + k[0] > maxb:
                continue
            sc = cm.profile_costs(profs[k], b, P, R, feas, prompt=prompt)
            if sc is None:
                continue  # KV-infeasible at some shell (no silent clamp)
            cfgs[k] = dict(acc=sum(accm[k]) / n, tokens=toks[k],
                           joules=sc["joules_total"])
        front = [k for k in cfgs
                 if not any(cfgs[o]["tokens"] <= cfgs[k]["tokens"]
                            and cfgs[o]["acc"] > cfgs[k]["acc"] for o in cfgs)]
        best = None
        for x in front:
            y = max((k for k in cfgs
                     if cfgs[k]["joules"] <= cfgs[x]["joules"]),
                    key=lambda k: cfgs[k]["acc"], default=None)
            if not y or y == x or cfgs[y]["acc"] <= cfgs[x]["acc"]:
                continue
            ax_, ay = accm[x], accm[y]
            deltas = sorted(sum(ay[i] - ax_[i] for i in ii) / n
                            for ii in idx_draws)
            lo = deltas[int(0.025 * boot)]
            if lo <= 0:
                continue  # not significant: same test ci_series applies
            point = cfgs[y]["acc"] - cfgs[x]["acc"]
            hi = deltas[int(0.975 * boot) - 1]
            if best is None or point > best[0]:
                best = (point, lo, hi)
        if best is None:
            pts.append(0.0), los.append(0.0), his.append(0.0), sig.append(False)
        else:
            pts.append(100 * best[0]), los.append(100 * best[1])
            his.append(100 * best[2]), sig.append(True)
    return {"joules_meter": (pts, los, his, sig)}


def fig3(outdir):
    bgs = [0, 1, 2, 4, 8, 16, 32, 64]
    # One panel per model: the metered-energy optimum genuinely converges
    # onto the latency optimum (that IS the claim), so their curves must be
    # allowed to merge readably — impossible with six series in one panel.
    series = {
        "7B": dict(byload="runs/h100_7b/math500.reversal_ci_byload_16k.csv",
                   matrix="runs/h100_7b/math500.accmatrix_16k.json",
                   calib="runs/calib_h100_7b/calib.jsonl", kv=1201907,
                   color=C_7),
        "1.5B": dict(byload="runs/h100_1p5b/math500.reversal_ci_byload_16k.csv",
                     matrix="runs/h100_1p5b/math500.accmatrix_16k.json",
                     calib="runs/calib_h100_1p5b/calib.jsonl", kv=2809830,
                     color=C_15),
    }
    # style keys the unit/attribution; slot-share is the hero decay line so
    # it is heaviest; metered is thinnest and drawn LAST so its dots stay
    # visible where it rides on top of the latency curve at high b
    tracks = (("seconds", "--", "s", 0.10, 1.3, "latency"),
              ("joules", "-", "o", -0.10, 1.9, "slot-share"),
              ("joules_meter", (0, (1.2, 1.1)), "^", 0.0, 1.2,
               "whole-instance"))
    fig, axes = plt.subplots(1, 2, figsize=(3.29, 1.88), sharey=True,
                             gridspec_kw={"wspace": 0.07})
    track_keys = []
    for ax, (name, cfg) in zip(axes, series.items()):
        if not Path(cfg["byload"]).exists():
            print(f"fig3: {cfg['byload']} missing, skipping {name}")
            continue
        s = ci_series(cfg["byload"], bgs)
        if Path(cfg["matrix"]).exists() and Path(cfg["calib"]).exists():
            s.update(meter_series(cfg["matrix"], cfg["calib"], cfg["kv"], bgs))
        else:
            print(f"fig3: {cfg['matrix']} missing, no metered series {name}")
        for unit, ls, marker, toff, lw, _lab in tracks:
            if unit not in s:
                continue
            xs = [i + toff for i in range(len(bgs))]
            pts, los, his, sig = s[unit]
            # "not detected" is not a zero-effect estimate: break the line
            # and the band there rather than drawing through the sentinel.
            det = [p if s_ else float("nan") for p, s_ in zip(pts, sig)]
            dlo = [v if s_ else float("nan") for v, s_ in zip(los, sig)]
            dhi = [v if s_ else float("nan") for v, s_ in zip(his, sig)]
            ax.plot(xs, det, ls=ls, lw=lw, c=cfg["color"])
            # filled marker = significant reversal; open marker on the zero
            # baseline = no reversal detected at that b (not an estimate of 0)
            on = [i for i, s_ in enumerate(sig) if s_]
            off = [i for i, s_ in enumerate(sig) if not s_]
            ax.plot([xs[i] for i in on], [pts[i] for i in on], marker,
                    ms=3.8, c=cfg["color"], lw=0)
            ax.plot([xs[i] for i in off], [pts[i] for i in off], marker,
                    ms=3.8, mfc="white", mec=cfg["color"], mew=0.9, lw=0)
            ax.fill_between(xs, dlo, dhi, color=cfg["color"],
                            alpha=0.11, linewidth=0)
            if ax is axes[0]:
                track_keys.append(matplotlib.lines.Line2D(
                    [], [], c="black", ls=ls, lw=1.2, marker=marker,
                    ms=3.4, label=_lab))
        ax.set_title(name, fontsize=9.5, color=cfg["color"], pad=2.5,
                     fontweight="bold")
        ax.set_xticks(range(len(bgs)), [str(b) for b in bgs], fontsize=9)
        ax.set_xlim(-0.45, len(bgs) - 1 + 0.45)
        ax.axhline(0, c=C_GRAY, lw=0.6, zorder=0)
        ax.tick_params(axis="x", pad=2)
        ax.tick_params(axis="y", labelsize=9)
    axes[0].set_ylabel("largest detected gain over\ntoken-opt (accuracy pts)",
                       fontsize=9)
    # style legend once, in the 7B panel's dead space (slot-share is gone
    # from b=2 there, leaving the mid-right of that panel empty); latency,
    # slot-share, metered reordered for reading order top-to-bottom
    order = [1, 2, 0]
    axes[0].legend(handles=[track_keys[i] for i in order], loc="center",
                   bbox_to_anchor=(0.62, 0.33), frameon=False, fontsize=9,
                   handlelength=1.25, handletextpad=0.3, labelspacing=0.35,
                   borderaxespad=0.0)
    out = outdir / "fig3_regime.pdf"
    # deterministic layout: supxlabel/tight_layout fight the tight save-crop
    fig.subplots_adjust(left=0.215, right=0.995, top=0.90, bottom=0.275,
                        wspace=0.07)
    fig.text(0.605, 0.045, "background decode streams $b$ (occupancy)",
             ha="center", va="bottom", fontsize=9.5)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(str(out).replace(".pdf", ".png"), bbox_inches="tight")
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figs_out")
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    cfgs = cost_configs_shell("runs/h100_7b/math500.accmatrix_16k.json",
                              "runs/calib_h100_7b/calib.jsonl", 1201907)
    fig1(cfgs, outdir / "fig1_divergence.pdf")
    fig3(outdir)


if __name__ == "__main__":
    main()
