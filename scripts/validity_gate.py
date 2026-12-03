"""Per-model external-validity gate (P1): before a model's surfaces are
trusted, its full-budget accuracy must reproduce published numbers.

Reports pass@1 (mean over all N samples — directly comparable to the pass@1
tables in the R1 / Qwen3 reports) and maj@N (all-sample majority vote), on
the untruncated texts.

Usage:
    python scripts/validity_gate.py --samples runs/h100_7b/math500.samples.jsonl \
        --dataset math500 --published-pass1 0.928
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import datasets_io, extract


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--published-pass1", type=float, default=None)
    args = ap.parse_args()

    gold = {r["id"]: r for r in datasets_io.load(args.dataset)}
    # shared clean loader: torn-line skip + (id, sample_idx) dedupe
    by_problem = datasets_io.load_samples_clean(args.samples)

    n_samples = 0
    n_correct = 0
    maj_hits = 0
    for pid, samples in by_problem.items():
        g = gold[pid]["answer"]
        preds = [extract.extract(s["text"], args.dataset) for s in samples]
        n_samples += len(preds)
        n_correct += sum(extract.is_correct(p, g, args.dataset) for p in preds)
        winner, _ = extract.majority_vote(preds)
        maj_hits += extract.is_correct(winner, g, args.dataset)

    n = len(by_problem)
    counts = {len(v) for v in by_problem.values()}
    pass1 = n_correct / n_samples
    majn = maj_hits / n
    print(f"problems: {n}  samples/problem: {sorted(counts)}")
    print(f"pass@1  = {pass1:.4f}")
    print(f"maj@N   = {majn:.4f}")
    if args.published_pass1 is not None:
        d = pass1 - args.published_pass1
        # binomial se on pass@1 at problem level ~ sqrt(p(1-p)/n)
        se = (pass1 * (1 - pass1) / n) ** 0.5
        verdict = "PASS" if abs(d) <= max(0.02, 2 * se) else "INVESTIGATE"
        print(f"published pass@1 = {args.published_pass1:.4f}  "
              f"delta = {d:+.4f}  -> {verdict}")


if __name__ == "__main__":
    main()
