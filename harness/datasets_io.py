"""Dataset loaders. Emits a uniform record: {id, dataset, prompt, answer, meta}.

NOTE: GPQA is gated on HuggingFace — accept terms at
https://huggingface.co/datasets/Idavidrein/gpqa and `huggingface-cli login`
on the machine running sweeps BEFORE the H100 window.
"""

import hashlib
import random

from datasets import load_dataset

MATH_TEMPLATE = (
    "Solve the following math problem. Reason step by step, then put your "
    "final answer in \\boxed{{}}.\n\n{problem}"
)
GPQA_TEMPLATE = (
    "Answer the following multiple-choice question. Reason step by step, then "
    "give your final answer as a single letter in the form "
    "\"Final answer: X\".\n\n{question}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}"
)


def _mk(dataset: str, idx: int, prompt: str, answer: str, **meta) -> dict:
    return {"id": f"{dataset}/{idx}", "dataset": dataset, "prompt": prompt,
            "answer": answer, "meta": meta}


def load_math500() -> list[dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [_mk("math500", i, MATH_TEMPLATE.format(problem=r["problem"]),
                r["answer"], level=r.get("level"), subject=r.get("subject"))
            for i, r in enumerate(ds)]


def load_aime() -> list[dict]:
    out = []
    for name, ds_id in [("aime24", "HuggingFaceH4/aime_2024"),
                        ("aime25", "yentinglin/aime_2025")]:
        ds = load_dataset(ds_id, split="train")
        for i, r in enumerate(ds):
            out.append(_mk(name, i, MATH_TEMPLATE.format(problem=r["problem"]),
                           str(r["answer"])))
    return out


def load_gpqa_diamond(seed: int = 0) -> list[dict]:
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    rng = random.Random(seed)
    out = []
    for i, r in enumerate(ds):
        opts = [(r["Correct Answer"], True), (r["Incorrect Answer 1"], False),
                (r["Incorrect Answer 2"], False), (r["Incorrect Answer 3"], False)]
        rng.shuffle(opts)
        letters = "ABCD"
        answer = letters[[j for j, (_, ok) in enumerate(opts) if ok][0]]
        prompt = GPQA_TEMPLATE.format(question=r["Question"],
                                      a=opts[0][0], b=opts[1][0],
                                      c=opts[2][0], d=opts[3][0])
        out.append(_mk("gpqa_diamond", i, prompt, answer))
    return out


LOADERS = {"math500": load_math500, "aime": load_aime,
           "gpqa_diamond": load_gpqa_diamond}


def load(name: str, limit: int | None = None) -> list[dict]:
    recs = LOADERS[name]()
    if limit:
        recs = recs[:limit]
    return recs


def prompt_hash(prompt: str) -> str:
    return hashlib.sha1(prompt.encode()).hexdigest()[:12]


def load_samples_clean(path) -> dict:
    """Sample-file loader shared by every consumer (subsample, reversal_ci,
    bon_surface, validity_gate): skips torn lines (wall-kill / concurrent-
    writer truncation) and dedupes on (id, sample_idx) so a duplicated row
    can never be drawn twice into one majority vote. Returns
    {problem_id: [record, ...]}."""
    import json
    from collections import defaultdict
    by_problem = defaultdict(list)
    torn = 0
    seen = set()
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                torn += 1
                continue
            key = (r["id"], r["sample_idx"])
            if key in seen:
                continue
            seen.add(key)
            by_problem[r["id"]].append(r)
    if torn:
        print(f"WARNING: {path}: skipped {torn} unparseable line(s)")
    return by_problem
