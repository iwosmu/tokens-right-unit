"""Answer extraction + majority voting from generated samples.

Extraction is deliberately conservative; upgrade path is the `math-verify`
package for equivalence checking (optional dep — falls back to normalized
string match).
"""

import re
from collections import Counter

try:
    from math_verify import parse as mv_parse, verify as mv_verify
    HAVE_MV = True
except ImportError:
    HAVE_MV = False

BOXED_RE = re.compile(r"\\boxed\s*\{")
# The GPQA prompt asks for "Final answer: X", but the R1-distill models
# predominantly emit "ANSWER: <letter>" instead; accept both (the validity
# gate caught 90.7% no-answer with the prompted phrasing alone — Jul 12).
FINAL_LETTER_RE = re.compile(
    r"(?:^|\b)ANSWER[:\s]*\(?([A-D])\)?|final answer[:\s]*\(?([A-D])\)?",
    re.IGNORECASE | re.MULTILINE)


def extract_boxed(text: str) -> str | None:
    """Last \\boxed{...} with brace matching."""
    starts = [m.end() for m in BOXED_RE.finditer(text)]
    if not starts:
        return None
    s = starts[-1]
    depth, i = 1, s
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    return text[s:i - 1].strip() if depth == 0 else None


def extract(text: str, dataset: str) -> str | None:
    if dataset.startswith("gpqa"):
        m = FINAL_LETTER_RE.findall(text)
        if not m:
            return None
        a, b = m[-1]
        return (a or b).upper()
    return extract_boxed(text)


def normalize(ans: str) -> str:
    a = ans.strip().strip("$").replace(" ", "").replace("\\left", "").replace("\\right", "")
    a = re.sub(r"\\text\{([^}]*)\}", r"\1", a)
    a = re.sub(r"\\!|\\,|\\;", "", a)
    return a.rstrip(".")


def is_correct(pred: str | None, gold: str, dataset: str) -> bool:
    if pred is None:
        return False
    if dataset.startswith("gpqa"):
        return pred.strip().upper() == gold.strip().upper()
    if HAVE_MV:
        try:
            return bool(mv_verify(mv_parse(f"${gold}$"), mv_parse(f"${pred}$")))
        except Exception:
            pass
    return normalize(pred) == normalize(gold)


def majority_vote(preds: list[str | None]) -> tuple[str | None, int]:
    """Returns (winner, vote_count). None-predictions are dropped."""
    votes = Counter(normalize(p) for p in preds if p is not None)
    if not votes:
        return None, 0
    norm_winner, count = votes.most_common(1)[0]
    # return an original-form representative of the winning class
    for p in preds:
        if p is not None and normalize(p) == norm_winner:
            return p, count
    return None, 0


def vote_accuracy(samples: list[dict], gold: str, dataset: str) -> bool:
    """samples: [{'pred': str|None, ...}]. Majority-vote correctness."""
    winner, _ = majority_vote([s["pred"] for s in samples])
    return is_correct(winner, gold, dataset)
