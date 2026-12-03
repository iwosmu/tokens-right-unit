"""BoN / weighted-vote accuracy surfaces from PRM scores (P4 anti-strawman).

Rebuilds A(w, L) with reward-model selection replacing majority voting:
  bon      -- answer of the highest-scored sample among the w drawn
  weighted -- answer with the highest sum of RM scores over the w drawn
(majority is subsample.py; run all three on the same draws seed for paired
comparison.)

RM score per sample = aggregation over step_scores from harness/rm_score.py
(default: last step -- the standard PRM-as-ORM readout; --agg min|prod|last).
Samples the RM did not score (shouldn't happen) or with no extracted answer
at L count as no-vote.

Usage (after runs/*/math500.rm_scores.jsonl lands):
    python scripts/bon_surface.py \
        --samples runs/h100_7b/math500.samples.jsonl \
        --rm-scores runs/h100_7b/math500.rm_scores.jsonl \
        --dataset math500 --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
        --widths 1 2 4 8 16 32 64 --lengths 8192 16384 \
        --selection bon --boot 200 \
        --out runs/h100_7b/math500.surface_bon.csv
"""
import argparse
import csv
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from harness import datasets_io, extract  # noqa: E402


def agg_score(steps, how):
    if not steps:
        return float("-inf")
    if how == "last":
        return steps[-1]
    if how == "min":
        return min(steps)
    return math.exp(sum(math.log(max(s, 1e-9)) for s in steps))  # prod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--rm-scores", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--widths", type=int, nargs="+",
                    default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--lengths", type=int, nargs="+", default=[8192, 16384])
    ap.add_argument("--selection", choices=["bon", "weighted"], default="bon")
    ap.add_argument("--agg", choices=["last", "min", "prod"], default="last")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    gold = {r["id"]: r for r in datasets_io.load(args.dataset)}

    score = {}  # (id, sample_idx, L) -> float
    for line in open(args.rm_scores):
        r = json.loads(line)
        score[(r["id"], r["sample_idx"], r["L"])] = agg_score(
            r["step_scores"], args.agg)
    print(f"{len(score)} RM scores loaded")

    # shared clean loader: torn-line skip + (id, sample_idx) dedupe
    by_problem = datasets_io.load_samples_clean(args.samples)

    pred_at = {}
    for pid, samples in by_problem.items():
        for s in samples:
            ids = tok.encode(s["text"], add_special_tokens=False)
            for L in args.lengths:
                text = s["text"] if len(ids) <= L else tok.decode(ids[:L])
                pred_at[(pid, s["sample_idx"], L)] = extract.extract(
                    text, args.dataset)

    rng = random.Random(args.seed)
    rows = []
    missing = 0
    for w in args.widths:
        for L in args.lengths:
            accs, gen_toks = [], []
            for pid, samples in by_problem.items():
                if len(samples) < w:
                    accs = []
                    break
                g = gold[pid]["answer"]
                hits = 0
                for _ in range(args.boot):
                    draw = rng.sample(samples, w)
                    voters = []
                    for s in draw:
                        p = pred_at[(pid, s["sample_idx"], L)]
                        if p is None:
                            continue
                        key = (pid, s["sample_idx"], L)
                        if key not in score:
                            missing += 1
                            continue
                        voters.append((score[key], p))
                    if voters:
                        if args.selection == "bon":
                            winner = max(voters)[1]
                        else:
                            tally = defaultdict(float)
                            for sc, p in voters:
                                tally[extract.normalize(p)] = \
                                    tally[extract.normalize(p)] + sc
                            best = max(tally, key=tally.get)
                            winner = next(p for _, p in voters
                                          if extract.normalize(p) == best)
                        hits += extract.is_correct(winner, g, args.dataset)
                    gen_toks.append(sum(min(s["completion_tokens"] or 0, L)
                                        for s in draw))
                accs.append(hits / args.boot)
            if accs:
                rows.append({"width": w, "length": L,
                             "acc": sum(accs) / len(accs),
                             "n_problems": len(accs),
                             "mean_gen_tokens": sum(gen_toks) / len(gen_toks),
                             "selection": args.selection, "agg": args.agg})
                print(rows[-1])
    if missing:
        print(f"WARNING: {missing} draw-voters lacked RM scores")

    with open(args.out, "w", newline="") as f:
        wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wtr.writeheader()
        wtr.writerows(rows)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
