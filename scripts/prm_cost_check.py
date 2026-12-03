"""M2 verification (Jul 20): price deployed PRM scoring against the
calibration grid and bound its share of every rebuilt configuration's
seconds and Joules (7B MATH-500, w <= 64, L in {8192, 16384}).

Per sample, the PRM prefill = the exact conversation rm_score.py scores
(system + problem + solution-view steps, <= 4000 PRM tokens). Priced
conservatively: slowest warm batch-1 prefill rate on the H100-7B grid,
board-power ceiling. Compared against shell wall-clock, slot-share
energy, and dedicated-total energy at b=0.
"""
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import costmodel as cm  # noqa: E402
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "rrl", REPO / "scripts" / "rank_reversal_load.py")
rrl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rrl)

from transformers import AutoTokenizer  # noqa: E402
from harness import datasets_io  # noqa: E402

# mirrored from harness/rm_score.py (importing it pulls in torch, which the
# analysis venv doesn't carry) — keep in sync
CTX_LIMIT = 4000
SEP = "<extra_0>"
SYSTEM = ("Please reason step by step, and put your final answer within "
          "\\boxed{}.")


def solution_view(text):
    if "</think>" in text:
        tail = text.split("</think>")[-1].strip()
        if len(tail) > 20:
            return tail
    return text


def to_steps(text, max_steps=48):
    steps = [s.strip() for s in text.split("\n\n") if s.strip()]
    if not steps:
        return [text.strip() or "(empty)"]
    if len(steps) > max_steps:
        k = -(-len(steps) // max_steps)
        steps = ["\n\n".join(steps[i:i + k]) for i in range(0, len(steps), k)]
    return steps

SAMPLE_EVERY = 16  # systematic 1/16 sample of the 32k traces

prm_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Math-PRM-7B",
                                        trust_remote_code=True)
gen_tok = AutoTokenizer.from_pretrained(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B")
queries = {r["id"]: r["prompt"] for r in datasets_io.load("math500")}


def conversation_tokens(pid, sample_text, L):
    """Token count of the exact conversation rm_score.build_conversation
    produces (same fitting loop, count-only)."""
    ids = gen_tok.encode(sample_text, add_special_tokens=False)
    view = solution_view(sample_text if len(ids) <= L
                         else gen_tok.decode(ids[:L]))
    steps = to_steps(view)
    for _ in range(len(steps) + 8):
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": queries[pid]},
            {"role": "assistant", "content": SEP.join(steps) + SEP},
        ]
        conv = prm_tok.apply_chat_template(messages, tokenize=False,
                                           add_generation_prompt=False)
        n = len(prm_tok.encode(conv))
        if n <= CTX_LIMIT:
            return n
        if len(steps) > 1:
            steps = steps[1:]
            continue
        step_ids = prm_tok.encode(steps[0])
        keep = CTX_LIMIT - (n - len(step_ids)) - 50
        if keep < 200:
            return CTX_LIMIT  # skipped in scoring; charge the cap
        steps = [prm_tok.decode(step_ids[-keep:])]
    return CTX_LIMIT


mean_conv = {}
for L in (8192, 16384):
    tot = cnt = 0
    with open(REPO / "runs/h100_7b/math500.samples.jsonl") as f:
        for i, line in enumerate(f):
            if i % SAMPLE_EVERY:
                continue
            r = json.loads(line)
            tot += conversation_tokens(r["id"], r["text"], L)
            cnt += 1
    mean_conv[L] = tot / cnt
    print(f"L={L}: mean PRM conversation tokens {mean_conv[L]:.0f} "
          f"(n={cnt})")

# conservative rate/power: slowest warm batch-1 prefill row, power ceiling
rates, pmax = [], 0.0
with open(REPO / "runs/calib_h100_7b/calib.jsonl") as f:
    for line in f:
        r = json.loads(line)
        if r["batch"] == 0:
            continue
        pmax = max(pmax, r["mean_w"])
        # warm rows only: the rep-0 ctx=512 row is cold-start dominated
        if r["batch"] == 1 and r["prefill_s"] > 0.01 \
                and r["ctx"] / r["prefill_s"] > 10000:
            rates.append(r["ctx"] / r["prefill_s"])
rate = min(rates)
print(f"conservative batch-1 prefill rate {rate:.0f} tok/s "
      f"(slowest warm row), power ceiling {pmax:.0f} W")

d = json.load(open(REPO / "runs/h100_7b/math500.accmatrix.json"))
cfgs = [tuple(c) for c in d["configs"]]
profs = {k: v for k, v in zip(cfgs, d["profiles"])}
toks = {k: v for k, v in zip(cfgs, d["toks"])}
Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(
    str(REPO / "runs/calib_h100_7b/calib.jsonl"), 1201907)
P = rrl.make_grid_fn(Ptab, batches, ctxs)
R = rrl.make_grid_fn(Rtab, batches, ctxs)
feas = cm.make_feasibility(Ptab, ctxs)

worst = dict(seconds=0.0, slot=0.0, total=0.0)
for (w, L) in sorted(cfgs):
    if L not in (8192, 16384) or w > max(batches):
        continue
    sc = cm.profile_costs(profs[(w, L)], 0, P, R, feas)
    if sc is None:
        continue
    prm_s = w * mean_conv[L] / rate
    prm_j = prm_s * pmax
    per_sample = toks[(w, L)] / w
    ctx = cm.PROMPT + per_sample / 2
    slot_j = P(w, ctx) * (per_sample / R(w, ctx))
    fr = dict(seconds=prm_s / sc["seconds"], slot=prm_j / slot_j,
              total=prm_j / sc["joules_total"])
    print(f"  ({w},{L}): PRM {prm_s:.2f}s {prm_j:.0f}J -> "
          f"{fr['seconds']*100:.2f}% s, {fr['slot']*100:.2f}% slot-J, "
          f"{fr['total']*100:.2f}% total-J")
    for k in worst:
        worst[k] = max(worst[k], fr[k])
print(f"WORST CASE: {worst['seconds']*100:.2f}% seconds, "
      f"{worst['slot']*100:.2f}% slot-share J, "
      f"{worst['total']*100:.2f}% dedicated-total J")
