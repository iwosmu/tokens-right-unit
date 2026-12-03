"""P5: live-state-conditioned (w, L) controller + Poisson load harness.

ONE Poisson load level, arms on identical query sequences and identical
absolute-deadline arrival schedules (open-loop; poll latency cannot
stretch the realized schedule — fixes the Jul-25 audit defect):
  static     -- fixed (w=16, L=8192) for every query
  static8    -- fixed (w=8, L=8192): the table's choice on the L<=8192
                accuracy surface (math500.accmatrix.json)
  static32   -- fixed (w=32, L=4096): the table's choice on the L<=16384
                surface (math500.accmatrix_16k.json) that Table 1 and the
                regime map use. The two surfaces disagree because
                acc(32,4096) straddles the hard 0.92 gate -- 0.9188 on the
                8k draws, 0.9201 on the 16k draws, a 0.13-point difference
                against a surface whose own draw noise is 0.2-0.5 points.
                Running both is the only way to keep the "map's calibrated
                static choice" claim from resting on that coin flip.
  controller -- reads the cached live running-request count b (background
                1 Hz sampler) at each arrival and picks the precomputed
                policy for that occupancy: the cheapest-energy config with
                surface accuracy >= --acc-target and shell-predicted
                wall-clock <= --slo-s at that b; degrades to
                max-acc-within-SLO when infeasible.

The policy table is precomputed offline from the acc-matrix cache + the
device calibration (scripts/costmodel.py); the runtime is a dict lookup —
the point is WHAT the engine state buys, not controller sophistication.

Run inside a SLURM job (server + energy logger already up):
    python -m harness.controller --port $PORT \
        --matrix-cache runs/h100_7b/math500.accmatrix.json \
        --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
        --rate 0.15 --queries 120 --arm both \
        --out runs/p5/serve.jsonl
"""
import argparse
import asyncio
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness import datasets_io, extract  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rrl = _load("rrl", ROOT / "scripts" / "rank_reversal_load.py")
cm = _load("costmodel", ROOT / "scripts" / "costmodel.py")

B_BUCKETS = [0, 1, 2, 4, 8, 16, 32, 64]


def build_policy(matrix_cache, calib, kv_budget, acc_target, slo_s):
    """Per occupancy bucket: cheapest-energy config with surface accuracy
    >= acc_target AND predicted wall-clock <= slo_s. If no config meets
    both, degrade gracefully: max-accuracy config within the SLO (the
    live-state action at high load is protecting latency, not accuracy)."""
    d = json.load(open(matrix_cache))
    n = len(d["pids"])
    cfgs = {tuple(k): dict(acc=sum(a) / n, prof=pr)
            for k, a, pr in zip(map(tuple, d["configs"]), d["acc"],
                                d["profiles"])}
    Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(calib, kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    feas = cm.make_feasibility(Ptab, ctxs)
    policy = {}
    for b in B_BUCKETS:
        costed = {}
        for key, v in cfgs.items():
            sc = cm.profile_costs(v["prof"], b, P, R, feas)
            if sc is not None and sc["seconds"] <= slo_s:
                costed[key] = (v["acc"], sc["joules_total"])
        ok = {k: e for k, (a, e) in costed.items() if a >= acc_target}
        if ok:
            policy[b] = min(ok, key=ok.get)
        elif costed:  # degrade: best accuracy achievable within the SLO
            policy[b] = max(costed, key=lambda k: costed[k][0])
        else:         # nothing fits: shortest predicted config
            policy[b] = min(cfgs, key=lambda k: sum(cfgs[k]["prof"]))
    return policy, {k: v["acc"] for k, v in cfgs.items()}


import re
_RUNNING_RE = re.compile(r"sglang:num_running_reqs\{[^}]*\}\s+([0-9.]+)")


async def occupancy(client, base):
    """Returns the live running-request count, or None if the poll fails
    or the gauge is absent (callers keep their last known value rather
    than assuming b=0)."""
    try:
        r = await client.get(f"{base}/metrics", timeout=10)
        r.raise_for_status()
        m = _RUNNING_RE.search(r.text)
        return int(float(m.group(1))) if m else None
    except Exception:
        return None


class OccupancySampler:
    """Background /metrics poller. Arrivals read the cached value instantly,
    so poll latency can never delay the arrival schedule (the Jul-25 audit
    defect: in-line polls stretched the congested arm's realized schedule
    load-dependently). A failed poll keeps the last known value instead of
    resetting to b=0."""

    def __init__(self, client, base, interval=1.0):
        self.client, self.base, self.interval = client, base, interval
        self.value, self.stamp = 0, time.monotonic()
        self._task = None

    async def _loop(self):
        while True:
            b = await occupancy(self.client, self.base)
            if b is not None:
                self.value, self.stamp = b, time.monotonic()
            await asyncio.sleep(self.interval)

    def start(self):
        self._task = asyncio.create_task(self._loop())

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    def read(self):
        return self.value, time.monotonic() - self.stamp


def bucket(b):
    return max(x for x in B_BUCKETS if x <= max(b, 0))


async def run_query(client, base, prompt, w, L):
    async def one():
        for attempt in range(3):
            try:
                r = await client.post(f"{base}/generate", json={
                    "text": prompt,
                    "sampling_params": {"max_new_tokens": L,
                                        "temperature": 0.6,
                                        "top_p": 0.95}}, timeout=3600)
                r.raise_for_status()
                return r.json().get("text", "")
            except Exception:
                if attempt == 2:
                    return ""  # failed sample casts no vote; run continues
                await asyncio.sleep(1.0 + attempt)
    return await asyncio.gather(*[one() for _ in range(w)])


ARM_CONFIGS = {"static": (16, 8192), "static8": (8, 8192),
               "static32": (32, 4096)}


async def run_arm(arm, base, problems, gold, args, policy, out, gaps):
    """Open-loop absolute-deadline arrivals: dispatch times are fixed up
    front from the shared inter-arrival draws, so nothing the client does
    (occupancy polling included) can stretch the realized schedule. This
    replaces the in-line poll-then-sleep loop whose poll latency delayed
    subsequent arrivals load-dependently (Jul-25 audit defect).

    Monotonic clock for scheduling (NTP-step-safe); wall clock only for
    the logged t0/t1. Unlimited client connection pool: the default
    100-connection cap silently throttled the original run's concurrency
    (both arms plateaued at exactly b=100)."""
    limits = httpx.Limits(max_connections=None,
                          max_keepalive_connections=100)
    loop = asyncio.get_running_loop()
    async with httpx.AsyncClient(limits=limits) as client:
        sampler = OccupancySampler(client, base)
        sampler.start()
        t_start = time.time()
        m_start = loop.time()
        deadlines = []
        t = m_start
        for g in gaps:
            t += g
            deadlines.append(t)
        pending = []
        try:
            for qi, (prob, deadline) in enumerate(zip(problems, deadlines)):
                await asyncio.sleep(max(0.0, deadline - loop.time()))
                b, poll_age = sampler.read()
                w, L = ARM_CONFIGS.get(arm) or policy[bucket(b)]

                async def handle(qi=qi, prob=prob, w=w, L=L, b=b,
                                 poll_age=poll_age, deadline=deadline):
                    t0 = time.time()
                    m0 = loop.time()
                    texts = await run_query(client, base, prob["prompt"],
                                            w, L)
                    t1 = time.time()
                    preds = [extract.extract(t, args.dataset)
                             for t in texts]
                    winner, _ = extract.majority_vote(preds)
                    ok = extract.is_correct(winner,
                                            gold[prob["id"]]["answer"],
                                            args.dataset)
                    out.write(json.dumps(dict(
                        arm=arm, qi=qi, id=prob["id"], b_seen=b, w=w, L=L,
                        t0=t0, t1=t1, latency_s=round(t1 - t0, 3),
                        correct=bool(ok), poll_age_s=round(poll_age, 3),
                        n_empty=sum(1 for t in texts if not t),
                        lag_s=round(m0 - deadline, 3))) + "\n")
                    out.flush()
                pending.append(asyncio.create_task(handle()))
            results = await asyncio.gather(*pending,
                                           return_exceptions=True)
            for i, res in enumerate(results):
                if isinstance(res, Exception):
                    out.write(json.dumps(dict(
                        arm=arm, qi=i, marker="QUERY_ERROR",
                        error=repr(res))) + "\n")
        finally:
            await sampler.stop()
            out.write(json.dumps(dict(arm=arm, marker="ARM_DONE",
                                      t_start=t_start,
                                      t_end=time.time())) + "\n")
            out.flush()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--matrix-cache", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--kv-budget", type=int, default=None)
    ap.add_argument("--dataset", default="math500")
    ap.add_argument("--rate", type=float, default=0.15,
                    help="Poisson arrival rate (queries/s)")
    ap.add_argument("--queries", type=int, default=120)
    ap.add_argument("--acc-target", type=float, default=0.92)
    ap.add_argument("--slo-s", type=float, default=90.0)
    ap.add_argument("--arm",
                    choices=["static", "static8", "static32", "controller",
                             "both", "all", "all4"],
                    default="both")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gpu-uuid", default="",
                    help="NVML UUID this run occupies. Required when several "
                         "replicates share a node: the energy log stores one "
                         "series per GPU and the consumer cannot otherwise "
                         "tell which is its own.")
    ap.add_argument("--arm-order",
                    help="comma-separated arm order, e.g. "
                         "'controller,static8,static'. Every review round "
                         "flagged the original run's FIXED order (controller "
                         "last, so thermal carryover counted against it); "
                         "permuting it across repeats removes order as an "
                         "explanation for the arm ranking.")
    ap.add_argument("--settle", type=float, default=30.0,
                    help="idle seconds between arms (separates energy windows)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    policy, accs = build_policy(args.matrix_cache, args.calib,
                                args.kv_budget, args.acc_target, args.slo_s)
    print("policy table (b -> (w, L)):", policy)
    base = f"http://127.0.0.1:{args.port}"
    gold = {r["id"]: r for r in datasets_io.load(args.dataset)}
    probs = datasets_io.load(args.dataset)
    rng = random.Random(args.seed)
    problems = [probs[rng.randrange(len(probs))] for _ in range(args.queries)]
    # One shared set of inter-arrival draws, fixed before any arm runs:
    # every arm replays the identical absolute-deadline schedule.
    gap_rng = random.Random(args.seed)
    gaps = [gap_rng.expovariate(args.rate) for _ in range(args.queries)]

    out = open(args.out, "a")
    out.write(json.dumps(dict(marker="RUN_HEADER", policy={
        str(k): v for k, v in policy.items()}, arm_configs=ARM_CONFIGS,
        static=ARM_CONFIGS["static"],
        acc_target=args.acc_target, slo_s=args.slo_s,
        rate=args.rate, queries=args.queries, seed=args.seed,
        arm_order=args.arm_order or "default",
        gpu_uuid=args.gpu_uuid or None,
        scheduler="open-loop-absolute-deadline")) + "\n")
    arms = {"both": ["static", "controller"],
            "all": ["static", "static8", "controller"],
            "all4": ["static", "static8", "static32",
                     "controller"]}.get(args.arm, [args.arm])
    if args.arm_order:
        want = [a.strip() for a in args.arm_order.split(",") if a.strip()]
        if sorted(want) != sorted(arms):
            raise SystemExit(f"--arm-order {want} is not a permutation of "
                             f"the selected arms {arms}")
        arms = want
    print("arm order:", arms)
    for i, arm in enumerate(arms):
        if i:
            await asyncio.sleep(args.settle)
        print(f"=== arm: {arm} ===")
        await run_arm(arm, base, problems, gold, args, policy, out, gaps)
    out.close()
    print("P5_DONE")


if __name__ == "__main__":
    asyncio.run(main())
