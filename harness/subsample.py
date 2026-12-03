"""Offline accuracy-surface builder: A(width, length) from one logged pass.

Simulates every (w, L) configuration by bootstrap-subsampling w of the N
logged samples per problem and truncating each to L tokens before answer
extraction. A sample truncated before it produced an answer counts as no-vote
(pred=None) — the conservative emulation of a hard length budget.
(s1-style "force the final answer" emulation is an upgrade; validate both
against the small real regrid, see PAPER.md §5.1.)

Usage:
    python -m harness.subsample --samples runs/smoke/math500.samples.jsonl \
        --dataset math500 --widths 1 2 4 8 --lengths 512 1024 2048 4096 \
        --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B --boot 200 \
        --out runs/smoke/math500.surface.csv
"""

import argparse
import csv
import json
import random
from collections import defaultdict

from transformers import AutoTokenizer

from . import datasets_io, extract


def load_samples(path):
    # shared clean loader: torn-line skip + (id, sample_idx) dedupe
    return datasets_io.load_samples_clean(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--lengths", type=int, nargs="+",
                    default=[1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    gold = {r["id"]: r for r in datasets_io.load(args.dataset)}
    by_problem = load_samples(args.samples)
    rng = random.Random(args.seed)

    # pre-truncate: pred at each length budget, per sample
    pred_at = {}  # (id, sample_idx, L) -> pred | None
    for pid, samples in by_problem.items():
        for s in samples:
            ids = tok.encode(s["text"], add_special_tokens=False)
            for L in args.lengths:
                text = s["text"] if len(ids) <= L else tok.decode(ids[:L])
                pred_at[(pid, s["sample_idx"], L)] = extract.extract(
                    text, args.dataset)

    rows = []
    for w in args.widths:
        for L in args.lengths:
            accs, gen_toks = [], []
            for pid, samples in by_problem.items():
                if len(samples) < w:
                    continue
                g = gold[pid]
                hits = 0
                for _ in range(args.boot):
                    draw = rng.sample(samples, w)
                    preds = [pred_at[(pid, s["sample_idx"], L)] for s in draw]
                    winner, _ = extract.majority_vote(preds)
                    hits += extract.is_correct(winner, g["answer"], args.dataset)
                    gen_toks.append(sum(min(s["completion_tokens"] or 0, L)
                                        for s in draw))
                accs.append(hits / args.boot)
            if accs:
                rows.append({"width": w, "length": L,
                             "acc": sum(accs) / len(accs),
                             "n_problems": len(accs),
                             "mean_gen_tokens": sum(gen_toks) / len(gen_toks)})
                print(rows[-1])

    with open(args.out, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
