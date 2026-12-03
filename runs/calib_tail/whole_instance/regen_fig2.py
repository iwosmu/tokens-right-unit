"""Regenerate the regime figure (Fig. 2, fig:regime; scripts/figures.py:fig3)
from another calibration grid, into NEW files. No shipped figure or CSV is
written.

figures.py:fig3 reads cwd-relative paths. This script runs the unmodified
function inside a temporary directory whose runs/... entries are symlinks:
  runs/<run>/math500.reversal_ci_byload_16k.csv -> by-load CSV of the grid
  runs/<run>/math500.accmatrix_16k.json         -> the shipped accuracy matrix
  runs/calib_<run>/calib.jsonl                  -> the grid
for grid in (a) shipped, (b) M1, (c) M1 anchor-normalised, and for two
versions of scripts/figures.py: HEAD (git show HEAD:scripts/figures.py) and
the working tree (which has uncommitted layout and label edits).

    python runs/calib_tail/whole_instance/regen_fig2.py

Writes fig/fig3_regime.<grid>.<version>.{pdf,png}, fig/series.json and
fig/report.txt (series per grid, marker changes, pixel comparison with the
shipped figures).
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"
RUNS = {"7b": "h100_7b", "1p5b": "h100_1p5b"}
GRIDS = {
    "a_shipped": ("runs/calib_h100_{m}/calib.jsonl", "runs/{run}/math500.reversal_ci_byload_16k.csv"),
    "b_m1": ("runs/calib_tail/calib_h100_{m}.tailmeasured.jsonl",
             "runs/calib_tail/audit/{run}.byload_16k.tailmeasured.propshare.csv"),
    "c_m1_anchornorm": ("runs/calib_tail/posthoc_anchor_normalised/calib_h100_{m}.tailmeasured.jsonl",
                        "runs/calib_tail/posthoc_anchor_normalised/audit/{run}.byload_16k.tailmeasured.propshare.csv"),
}
BGS = [0, 1, 2, 4, 8, 16, 32, 64]
SHIPPED = {  # read only
    "repo paper/figs (submission)": ROOT / "paper" / "figs" / "fig3_regime.png",
    "paper repo figs (camera-ready)": ROOT.parent / "aaai27-paper" / "figs" / "fig3_regime.png",
}


def load_module(path):
    spec = importlib.util.spec_from_file_location(f"figures_{abs(hash(str(path)))}", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def head_export(tmp):
    d = Path(tmp) / "head" / "scripts"
    d.mkdir(parents=True)
    for f in ("figures.py", "rank_reversal_load.py", "costmodel.py"):
        (d / f).write_bytes(subprocess.run(["git", "show", f"HEAD:scripts/{f}"], cwd=ROOT,
                                           check=True, capture_output=True).stdout)
    return d / "figures.py"


def shadow(tmp, gname, tag):
    d = Path(tmp) / f"shadow_{gname}_{tag}"
    grid, byload = GRIDS[gname]
    for m, run in RUNS.items():
        (d / "runs" / run).mkdir(parents=True)
        (d / "runs" / f"calib_{run}").mkdir(parents=True)
        os.symlink(ROOT / byload.format(run=run), d / "runs" / run / "math500.reversal_ci_byload_16k.csv")
        os.symlink(ROOT / "runs" / run / "math500.accmatrix_16k.json", d / "runs" / run / "math500.accmatrix_16k.json")
        os.symlink(ROOT / grid.format(m=m), d / "runs" / f"calib_{run}" / "calib.jsonl")
    return d


def pixel_diff(a, b):
    from PIL import Image
    import numpy as np
    ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
    if ia.size != ib.size:
        return f"sizes differ {ia.size} vs {ib.size}"
    d = np.abs(np.asarray(ia, dtype=int) - np.asarray(ib, dtype=int)).max(axis=2)
    return f"same size {ia.size}; pixels that differ {int((d > 0).sum())} of {d.size} (max channel difference {int(d.max())})"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    lines = []

    def say(s=""):
        print(s)
        lines.append(s)

    series = {}
    with tempfile.TemporaryDirectory() as tmp:
        versions = {"worktree": ROOT / "scripts" / "figures.py"}
        try:  # the pre-camera-ready layout, only inside the original git checkout
            versions = {"head": head_export(tmp), **versions}
        except (subprocess.CalledProcessError, FileNotFoundError):
            pass
        dirty = subprocess.run(["git", "diff", "--stat", "scripts/figures.py"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        say(f"scripts/figures.py working tree against HEAD: {dirty or 'no difference'}")
        cwd0 = os.getcwd()
        for vname, vpath in versions.items():
            mod = load_module(vpath)
            for gname in GRIDS:
                sh = shadow(tmp, gname, vname)
                out = Path(tmp) / f"out_{gname}_{vname}"
                out.mkdir()
                os.chdir(sh)
                try:
                    mod.fig3(out)
                    if gname not in series:  # same data path in every version
                        s = {}
                        for m, run in RUNS.items():
                            d = mod.ci_series(f"runs/{run}/math500.reversal_ci_byload_16k.csv", BGS)
                            d.update(mod.meter_series(f"runs/{run}/math500.accmatrix_16k.json",
                                                      f"runs/calib_{run}/calib.jsonl",
                                                      1201907 if m == "7b" else 2809830, BGS))
                            s[m] = {u: [None if not sig else round(p, 2) for p, sig in zip(v[0], v[3])]
                                    for u, v in d.items()}
                        series[gname] = s
                finally:
                    os.chdir(cwd0)
                for ext in ("pdf", "png"):
                    (FIG / f"fig3_regime.{gname}.{vname}.{ext}").write_bytes((out / f"fig3_regime.{ext}").read_bytes())
    json.dump(series, open(FIG / "series.json", "w"), indent=1)

    say()
    say("Does the (a) regeneration reproduce a shipped figure? (PNG, pixel by pixel)")
    for vname in versions:
        for label, path in SHIPPED.items():
            if path.exists():
                say(f"  {vname} version on the shipped grid against {label}: "
                    + pixel_diff(FIG / f"fig3_regime.a_shipped.{vname}.png", path))
    say()
    say("Plotted series: largest detected gain (accuracy points) per b; None = open marker (no reversal detected)")
    names = {"seconds": "latency (dashed, squares)", "joules": "slot-share energy (solid, circles)",
             "joules_meter": "whole-instance energy (dotted, triangles)"}
    for m in RUNS:
        say(f"  panel {m}")
        for u, nm in names.items():
            for gname in GRIDS:
                say(f"    {nm:42s} {gname:16s} " + " ".join(
                    f"b={b}:{'open' if v is None else f'{v:.1f}'}" for b, v in zip(BGS, series[gname][m][u])))
    say()
    for gname in ("b_m1", "c_m1_anchornorm"):
        say(f"Markers that move, {gname} against a_shipped:")
        n = 0
        for m in RUNS:
            for u, nm in names.items():
                for b, x, y in zip(BGS, series["a_shipped"][m][u], series[gname][m][u]):
                    if x != y:
                        n += 1
                        say(f"  panel {m}, {nm}, b={b}: {x} -> {y}")
        if not n:
            say("  none")
    say()
    say("b_m1 against c_m1_anchornorm, plotted points: "
        + ("identical" if series["b_m1"] == series["c_m1_anchornorm"] else "differ"))
    (FIG / "report.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
