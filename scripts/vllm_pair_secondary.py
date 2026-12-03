"""Secondary analyses for the vLLM headline-pair run (runs/vllm_pair/PREANALYSIS.md).

Primary numbers come from scripts/occ_b0_summary.py, unchanged. This adds,
as pre-registered secondaries:

  1. per-config vLLM / SGLang cost ratios (wall-clock and window energy) on
     the same problems, paired by problem: ratio of per-problem means,
     cluster bootstrap over problems, SGLang = job 6170083 (both rounds
     averaged per problem; round 0 alone shown too);
  2. a sanity check on the vLLM samples: majority-vote accuracy of each
     config on these problems (one draw of w samples per problem), and the
     paired accuracy differences challenger - token pick.

Usage (WCSS login node, repo root):
    python scripts/vllm_pair_secondary.py --vllm-job <id>
"""
import argparse
import importlib.util
import json
import os
import random
from collections import defaultdict
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "ovs", Path(__file__).parent / "occ_validate_summary.py")
ovs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ovs)

CONFIGS = [(1, 2048), (32, 1024), (64, 1024)]


def load_cells(d, job):
    """(w, L) -> {problem: [ {wall, E_window, round, samples} ... ]}"""
    series = ovs.load_energy(os.path.join(d, f"energy.{job}.jsonl"))
    cells = defaultdict(lambda: defaultdict(list))
    import glob
    for rpath in sorted(glob.glob(os.path.join(d, f"results.*.{job}.jsonl"))):
        for line in open(rpath):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("marker") or row.get("error") or row.get("b") != 0:
                continue
            u = row["gpu_uuid"]
            if u not in series:
                continue
            ew, _ = ovs.integrate(series[u], row["t0"], row["t1"])
            if ew is None:
                continue
            cells[(row["w"], row["L"])][row["problem"]].append({
                "wall": row["t1"] - row["t0"], "E_window": ew,
                "round": row.get("round"), "samples": row["samples"]})
    return cells


def mean_by_problem(cell, key, rnd=None):
    out = {}
    for p, ms in cell.items():
        v = [m[key] for m in ms if rnd is None or m["round"] == rnd]
        if v:
            out[p] = sum(v) / len(v)
    return out


def ratio_of_means(x, y, seed=20261030):
    ps = sorted(set(x) & set(y))
    xs, ys = [x[p] for p in ps], [y[p] for p in ps]
    rng = random.Random(seed)
    n = len(ps)
    if not n:
        return None
    boot = []
    for _ in range(2000):
        idx = [rng.randrange(n) for _ in range(n)]
        boot.append(sum(ys[i] for i in idx) / sum(xs[i] for i in idx))
    boot.sort()
    return sum(ys) / sum(xs), boot[49], boot[1949], n


def mean_diff(a, b, seed=20261030):
    """mean(b - a) over shared problems, bootstrap over problems."""
    ps = sorted(set(a) & set(b))
    ds = [b[p] - a[p] for p in ps]
    rng = random.Random(seed)
    n = len(ds)
    boot = sorted(sum(ds[rng.randrange(n)] for _ in range(n)) / n
                  for _ in range(2000))
    return sum(ds) / n, boot[49], boot[1949], n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-dir", default="runs/vllm_pair")
    ap.add_argument("--vllm-job", required=True)
    ap.add_argument("--sglang-dir", default="runs/headline_pair_full")
    ap.add_argument("--sglang-job", default="6170083")
    args = ap.parse_args()

    v = load_cells(args.vllm_dir, args.vllm_job)
    s = load_cells(args.sglang_dir, args.sglang_job)

    print("=== 1. vLLM / SGLang cost per config, same problems "
          "(ratio of per-problem means, 95% cluster bootstrap) ===")
    for c in CONFIGS:
        for key in ("wall", "E_window"):
            vv = mean_by_problem(v[c], key)
            for lab, rnd in [("SGLang both rounds", None),
                             ("SGLang round 0", 0)]:
                ss = mean_by_problem(s[c], key, rnd)
                r = ratio_of_means(ss, vv)
                if r is None:
                    print(f"  {str(c):>11} {key:>8} vs {lab:<18}: -")
                    continue
                print(f"  {str(c):>11} {key:>8} vs {lab:<18}: "
                      f"{r[0]:.3f} [{r[1]:.3f},{r[2]:.3f}] n={r[3]}")

    print("\n=== 2. vLLM samples: majority-vote accuracy (one draw per "
          "problem; sanity check, not the paper's estimator) ===")
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from harness import datasets_io, extract
    gold = {i: r["answer"] for i, r in enumerate(datasets_io.load("math500"))}
    acc = {}
    for c in CONFIGS:
        acc[c] = {}
        for p, ms in v[c].items():
            samp = [{"pred": extract.extract(x.get("text") or "", "math500")}
                    for x in ms[0]["samples"]]
            acc[c][p] = 1.0 if extract.vote_accuracy(
                samp, gold[p], "math500") else 0.0
        n = len(acc[c])
        if not n:
            continue
        print(f"  {str(c):>11}: {sum(acc[c].values()) / n:.3f}  n={n}")
    for ch in [(32, 1024), (64, 1024)]:
        if not set(acc[(1, 2048)]) & set(acc[ch]):
            continue
        d = mean_diff(acc[(1, 2048)], acc[ch])
        print(f"  {ch} - (1, 2048): {100 * d[0]:+.1f} pts "
              f"[{100 * d[1]:+.1f},{100 * d[2]:+.1f}] n={d[3]}")


if __name__ == "__main__":
    main()
