"""By-load audit on the measured calibration tail (runs/calib_tail/PREANALYSIS.md, T3).

Runs scripts/reversal_ci.py (the committed version; pass --reversal-ci to
point at an export of HEAD) with the settings that reproduce
runs/insitu_audit/*.baseline.propshare.csv, on the shipped grid and on the
measured-tail grids written by scripts/calib_tail_summary.py, then compares
significance counts and frontier picks against the shipped baseline and the
September tail-patched audit.

    python scripts/calib_tail_audit.py --dir runs/calib_tail \
        --reversal-ci <HEAD export>/scripts/reversal_ci.py
"""
import argparse
import csv
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "7b": dict(run="h100_7b", kv=1201907, grid="runs/calib_h100_7b/calib.jsonl",
               tok="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"),
    "1p5b": dict(run="h100_1p5b", kv=2809830, grid="runs/calib_h100_1p5b/calib.jsonl",
                 tok="deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"),
}
BGS = ["0", "1", "2", "4", "8", "16", "32", "64"]


def run(rc, cfg, calib, out):
    cmd = [sys.executable, rc, "--samples", f"runs/{cfg['run']}/math500.samples.jsonl",
           "--dataset", "math500", "--tokenizer", cfg["tok"], "--calib", str(calib),
           "--kv-budget", str(cfg["kv"]), "--widths", "1", "2", "4", "8", "16", "32", "64",
           "--lengths", "512", "1024", "2048", "4096", "8192", "16384",
           "--backgrounds", *BGS, "--attribution", "propshare", "--costmodel", "shell",
           "--matrix-cache", f"runs/{cfg['run']}/math500.accmatrix_16k.json", "--out", str(out)]
    log = Path(str(out)[:-4] + ".log")
    with open(log, "w") as f:
        subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=True)


def load(path):
    rows = {}
    for r in csv.DictReader(open(path)):
        rows[(int(r["b"]), r["unit"], int(r["w_tok"]), int(r["L_tok"]))] = (
            (int(r["w_opt"]), int(r["L_opt"])), float(r["delta"]), r["significant"] == "True")
    return rows


def counts(rows):
    c = defaultdict(lambda: [0, 0])
    for (b, unit, _, _), (_, _, sig) in rows.items():
        c[(b, unit)][1] += 1
        c[(b, unit)][0] += sig
    return c


def compare(name, base, other):
    cb, co = counts(base), counts(other)
    diff_counts = [(k, tuple(cb.get(k, [0, 0])), tuple(co.get(k, [0, 0])))
                   for k in sorted(set(cb) | set(co)) if tuple(cb.get(k, [0, 0])) != tuple(co.get(k, [0, 0]))]
    picks = []
    for k in sorted(set(base) | set(other)):
        a, o = base.get(k), other.get(k)
        if a is None or o is None or a[0] != o[0]:
            picks.append((k, a, o))
    sig_flips = [(k, base[k][2], other[k][2]) for k in sorted(set(base) & set(other))
                 if base[k][2] != other[k][2]]
    print(f"  {name}: significance counts changed in {len(diff_counts)} (b, unit) cells; "
          f"frontier picks changed in {len(picks)} rows; significance flips on a common row: {len(sig_flips)}")
    for (b, unit), x, y in diff_counts:
        print(f"    count b={b} {unit}: {x[0]}/{x[1]} -> {y[0]}/{y[1]}")
    for (b, unit, w, L), a, o in picks:
        fa = f"({a[0][0]},{a[0][1]}) {a[1]:+.3f}{' SIG' if a[2] else ' ns'}" if a else "none"
        fo = f"({o[0][0]},{o[0][1]}) {o[1]:+.3f}{' SIG' if o[2] else ' ns'}" if o else "none"
        print(f"    pick b={b} {unit} row ({w},{L}): {fa} -> {fo}")
    for k, x, y in sig_flips:
        print(f"    flip b={k[0]} {k[1]} row ({k[2]},{k[3]}): {x} -> {y}")
    return len(diff_counts), len(picks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/calib_tail")
    ap.add_argument("--reversal-ci", default=str(ROOT / "scripts" / "reversal_ci.py"))
    ap.add_argument("--sept-dir", default="runs/insitu_audit")
    args = ap.parse_args()
    D = ROOT / args.dir
    A = D / "audit"
    A.mkdir(parents=True, exist_ok=True)
    for m, cfg in MODELS.items():
        print(f"== {m}")
        base_csv = A / f"{cfg['run']}.byload_16k.baseline.propshare.csv"
        run(args.reversal_ci, cfg, ROOT / cfg["grid"], base_csv)
        sept_base = ROOT / args.sept_dir / f"{cfg['run']}.math500.byload_16k.baseline.propshare.csv"
        canon = ROOT / "runs" / cfg["run"] / "math500.reversal_ci_byload_16k.csv"
        same = [p.name for p in (sept_base, canon) if p.exists() and p.read_bytes() == base_csv.read_bytes()]
        print(f"  baseline rerun byte-identical to: {same or 'NOTHING (stop: the pipeline does not reproduce)'}")
        base = load(base_csv)
        print("  baseline counts: " + ", ".join(
            f"b={b} {u[0].upper()} {v[0]}/{v[1]}" for (b, u), v in sorted(counts(base).items())))
        for name in ("tailmeasured", "tailmeasured_decode"):
            grid = D / f"calib_h100_{m}.{name}.jsonl"
            if not grid.exists():
                print(f"  {name}: grid missing")
                continue
            out = A / f"{cfg['run']}.byload_16k.{name}.propshare.csv"
            run(args.reversal_ci, cfg, grid, out)
            cur = load(out)
            compare(f"{name} vs shipped baseline", base, cur)
            sept = ROOT / args.sept_dir / (f"{cfg['run']}.math500.byload_16k."
                                           f"{'tailpatched' if name == 'tailmeasured' else 'tailpatched_power'}.propshare.csv")
            if sept.exists():
                compare(f"{name} vs September {sept.name.split('.')[-3]}", load(sept), cur)
        print()


if __name__ == "__main__":
    main()
