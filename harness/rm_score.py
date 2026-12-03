"""PRM re-scoring of logged P1 traces (best-of-N and PRM-weighted selection).

Scores each logged sample with Qwen2.5-Math-PRM-7B so BoN/weighted selection
can replace majority voting in the offline analysis. This checks that the
results do not depend on majority voting as the selection rule.

Long-CoT handling (PRM context is 4k, R1 traces reach 16k): we score the
SOLUTION VIEW of each trace at each requested length budget L --
the post-</think> summary when the truncated trace contains one, else the
trailing steps of the truncated trace. Steps are "\n\n" blocks; leading steps
are dropped until the conversation fits the PRM context. Saved per step so
aggregation (last / min / prod) is an analysis-time choice.

Resumable: existing (id, sample_idx, L) rows in --out are skipped.

Run on 1 H100:
    python -m harness.rm_score --samples runs/h100_7b/math500.samples.jsonl \
        --dataset math500 --gen-tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
        --lengths 16384 8192 --out runs/h100_7b/math500.rm_scores.jsonl
"""
import argparse
import json
import os
from collections import defaultdict

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from transformers.cache_utils import DynamicCache

from . import datasets_io

# The PRM's trust_remote_code modeling file is a vintage Qwen2 copy that calls
# Cache APIs removed in newer transformers; restore their old semantics.
if not hasattr(DynamicCache, "get_usable_length"):
    DynamicCache.get_usable_length = (
        lambda self, new_seq_length, layer_idx=0: self.get_seq_length(layer_idx))
if not hasattr(DynamicCache, "get_max_length"):
    DynamicCache.get_max_length = lambda self: None

PRM_DEFAULT = "Qwen/Qwen2.5-Math-PRM-7B"
SYSTEM = "Please reason step by step, and put your final answer within \\boxed{}."
CTX_LIMIT = 4000  # PRM context 4096, keep headroom
SEP = "<extra_0>"


def solution_view(text):
    """Post-</think> summary if present and non-trivial, else the full text."""
    if "</think>" in text:
        tail = text.split("</think>")[-1].strip()
        if len(tail) > 20:
            return tail
    return text


def to_steps(text, max_steps=48):
    steps = [s.strip() for s in text.split("\n\n") if s.strip()]
    if not steps:
        return [text.strip() or "(empty)"]
    if len(steps) > max_steps:  # merge evenly, preserving order
        k = -(-len(steps) // max_steps)
        steps = ["\n\n".join(steps[i:i + k]) for i in range(0, len(steps), k)]
    return steps


def make_step_rewards(logits, token_masks):
    probabilities = F.softmax(logits, dim=-1)
    probabilities = probabilities * token_masks.unsqueeze(-1)
    all_scores_res = []
    for i in range(probabilities.size(0)):
        sample = probabilities[i]
        positive_probs = sample[sample != 0].view(-1, 2)[:, 1]
        all_scores_res.append(positive_probs.cpu().tolist())
    return all_scores_res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--gen-tokenizer", required=True,
                    help="generator tokenizer (for L-truncation of traces)")
    ap.add_argument("--model", default=PRM_DEFAULT)
    ap.add_argument("--lengths", type=int, nargs="+", default=[16384, 8192])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        args.model, device_map=device, torch_dtype=torch.bfloat16,
        trust_remote_code=True).eval()
    gen_tok = AutoTokenizer.from_pretrained(args.gen_tokenizer)
    sep_id = tok.encode(SEP)[0]

    queries = {r["id"]: r["prompt"] for r in datasets_io.load(args.dataset)}

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            r = json.loads(line)
            done.add((r["id"], r["sample_idx"], r["L"]))
        print(f"resume: {len(done)} rows already scored")

    def build_conversation(pid, sample_text, L):
        ids = gen_tok.encode(sample_text, add_special_tokens=False)
        view = solution_view(sample_text if len(ids) <= L
                             else gen_tok.decode(ids[:L]))
        steps = to_steps(view)
        # bounded: every iteration strictly shrinks the step list or the
        # single step's token count (a fixed-size re-truncation to
        # CTX_LIMIT-400 used to spin forever on long problem statements)
        for _ in range(len(steps) + 8):
            messages = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": queries[pid]},
                {"role": "assistant", "content": SEP.join(steps) + SEP},
            ]
            conv = tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=False)
            n = len(tok.encode(conv))
            if n <= CTX_LIMIT:
                return conv, len(steps)
            if len(steps) > 1:
                steps = steps[1:]  # drop leading steps until it fits
                continue
            # single oversized step: truncate against the measured overhead
            step_ids = tok.encode(steps[0])
            keep = CTX_LIMIT - (n - len(step_ids)) - 50
            if keep < 200:  # prompt+template nearly fill the PRM context
                raise RuntimeError(f"cannot fit ({pid}, L={L}) into PRM ctx")
            steps = [tok.decode(step_ids[-keep:])]
        raise RuntimeError(f"no convergence fitting ({pid}, L={L})")

    todo = []
    by_problem = defaultdict(int)
    for line in open(args.samples):
        r = json.loads(line)
        by_problem[r["id"]] += 1
        for L in args.lengths:
            if (r["id"], r["sample_idx"], L) not in done:
                todo.append((r["id"], r["sample_idx"], L, r["text"]))
    print(f"{len(todo)} scorings to do "
          f"({len(by_problem)} problems, lengths {args.lengths})")

    out = open(args.out, "a")
    batch, meta = [], []

    @torch.no_grad()
    def flush():
        if not batch:
            return
        enc = tok(batch, return_tensors="pt", padding=True).to(device)
        logits = model(input_ids=enc.input_ids,
                       attention_mask=enc.attention_mask).logits
        masks = enc.input_ids == sep_id
        rewards = make_step_rewards(logits, masks)
        for (pid, sidx, L, nsteps), scores in zip(meta, rewards):
            out.write(json.dumps({
                "id": pid, "sample_idx": sidx, "L": L, "n_steps": nsteps,
                "step_scores": [round(s, 5) for s in scores]}) + "\n")
        out.flush()
        batch.clear()
        meta.clear()

    skipped = 0
    for i, (pid, sidx, L, text) in enumerate(todo):
        try:
            conv, nsteps = build_conversation(pid, text, L)
        except RuntimeError as e:
            skipped += 1
            print(f"  skip: {e}", flush=True)
            continue
        batch.append(conv)
        meta.append((pid, sidx, L, nsteps))
        if len(batch) >= args.batch_size:
            flush()
        if (i + 1) % 500 == 0:
            print(f"  {i + 1}/{len(todo)}", flush=True)
    flush()
    out.close()
    print("RM_SCORE DONE")


if __name__ == "__main__":
    main()
