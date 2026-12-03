"""Shrinkage-aware cost model (Jul 12 audit, gap 1).

Prices a width-w query whose w samples have (truncated) lengths l_1<=...<=l_w
by integrating over the thinning batch: after the k shortest streams finish,
w-k remain and decode at per-stream rate r(b+w-k) drawing board power
P(b+w-k). Exact given the logged lengths and the calibration grid:

    T = sum_k (l_k - l_{k-1}) / r(b + w - k + 1)                 (wall-clock)
    E_total = sum_k (l_k - l_{k-1}) / r(...) * P(b + w - k + 1)  (dedicated)
    E_slot  = mean_len(w) / r(b + w) * P(b + w) * w/(b + w)      (prop-share,
              continuous batching backfills freed slots -> slot-seconds basis)

The old model (T = mean_len / r(b+w)) understates wall-clock by up to 2.6x at
low cap-saturation configs (L=8192); at the headline small-L configs the two
agree within 1-9% (95%+ cap saturation).

Also enforces per-ctx KV feasibility (audit gap 2): a step whose live batch
exceeds the largest KV-feasible calibration batch at its context is REJECTED
(returns None) instead of silently clamping.
"""
import sys
from pathlib import Path

PROMPT = 120


def profile_costs(profile, b, P, R, by_ctx_max, prompt=PROMPT):
    """profile: ascending mean order-statistic lengths [l_(1)..l_(w)] for a
    config (mean over bootstrap draws). Returns dict(seconds, joules_total)
    or None if any step is KV-infeasible at its context."""
    w = len(profile)
    T = 0.0
    E = 0.0
    prev = 0.0
    for k, lk in enumerate(profile):          # k streams already finished
        dl = lk - prev
        prev = lk
        if dl <= 0:
            continue
        live = b + w - k                       # streams decoding this shell
        ctx = prompt + (lk + (profile[k - 1] if k else 0)) / 2
        feas = by_ctx_max(ctx)
        if live > feas:
            return None                        # audit gap 2: no silent clamp
        r = R(live, ctx)
        if r <= 0:
            return None
        T += dl / r
        E += dl / r * P(live, ctx)
    return dict(seconds=T, joules_total=E)


def make_feasibility(Ptab, ctxs):
    """Largest calibrated (KV-feasible) batch at each ctx, interpolated
    conservatively (min of neighbours) between grid contexts."""
    by_ctx = {c: max(b for (b, cc) in Ptab if cc == c) for c in ctxs}
    sc = sorted(by_ctx)

    def feas(ctx):
        lo = [c for c in sc if c <= ctx]
        hi = [c for c in sc if c >= ctx]
        cands = []
        if lo:
            cands.append(by_ctx[lo[-1]])
        if hi:
            cands.append(by_ctx[hi[0]])
        return min(cands) if cands else 0
    return feas
