"""Direct measurement of the regime map's occupancy axis (Jul-26 gap).

The paper's b=0 corner is measured end-to-end, but every b>0 claim — the
energy reversal decaying with occupancy while the latency reversal persists —
comes from the shell model with synthetically added background streams. This
harness measures those headline pairs directly against real co-tenant load.

For each (w, L) config at background occupancy b: hold b background decode
streams resident, sample a background-only baseline power window, then fire
the w-sample query. Everything needed to rebuild the paper's three energy
attributions offline is logged, including the time-varying batch composition:

    E_window    = integral of board power over [t0, t1]
    E_marginal  = E_window - mean(P_baseline) * (t1 - t0)
    E_slotshare = integral of P(t) * q_live(t) / (q_live(t) + b_live(t)) dt

The last one is the attribution behind the paper's Fig. 2, and it needs the
batch to be resolved over TIME, not a nominal w/(b+w): the measured query
thins as its samples finish. We therefore log every sample's submit/finish
timestamps (so q_live(t) is exact) alongside a continuous server-metrics
trace (so total live batch, and hence b_live(t), is known).

One shard per GPU: each shard owns one b level, its own server, and its own
CUDA device, so all levels measure concurrently on an exclusive node. The
b-to-GPU assignment is ROTATED across rounds by the SLURM script so that
occupancy is not confounded with physical GPU identity.

Run inside a SLURM job; see slurm/occupancy_validate.slurm.

--engine vllm (Oct 30, second-engine check) sends the same requests to a vLLM
OpenAI-compatible server instead of SGLang's native /generate: same prompt
text, same sampling, one request per sample. Only the transport and the
metric names change; see slurm/vllm_pair.slurm.
"""
import argparse
import asyncio
import json
import time

import httpx

from . import datasets_io

# Table-1 headline pairs: (token-optimal frontier row, equal-budget
# challenger). Both members are measured under identical co-tenant conditions,
# which is what makes the within-b comparison clean.
#
# The 1.5B panel's low-budget candidates happen to sit at the same (w,L) as
# the 7B ones, so the config list is shared; what differs is the predicted
# boundary (7B b~2, 1.5B b~16), which is why each preset is run at its own
# background levels. Measuring a boundary that MOVES with model scale tests a
# different prediction than re-measuring the same one.
PAIR_SETS = {
    "7b": [((1, 2048), (32, 1024)),    # energy headline, +16.4 pts at b=0
           ((1, 1024), (32, 512)),     # energy, +12.8 pts at b=0
           ((1, 4096), (16, 2048))],   # +9.4 pts at b=0
    "1p5b": [((1, 2048), (32, 1024)),  # energy headline, +21.4 pts at b=0
             ((1, 1024), (32, 512)),   # +17.2 pts at b=0
             ((1, 4096), (16, 2048))], # +19.2 pts at b=0
    # Jul-27 b=0 expansion (7B): every pair the 16k shell-total frontier
    # names, sharded into four groups so the whole set measures concurrently
    # on an exclusive node at b=0. A pair's two configs stay in ONE group —
    # the paired contrast must never straddle GPUs. Predicted ratios are
    # pre-registered in runs/occ_b0_expand/PREANALYSIS.md (committed before
    # the run) via scripts/b0_pair_predictions.py.
    "b0g1": [((1, 2048), (32, 1024)),   # energy headline, remeasure at n=50
             ((1, 8192), (64, 2048))],  # seconds pick at the 8k row
    "b0g2": [((1, 1024), (32, 512)),    # energy, remeasure at n=50
             ((1, 16384), (8, 4096))],  # seconds pick at the 16k row
    "b0g3": [((1, 4096), (16, 2048)),   # third pair, unresolved at n=15
             ((1, 4096), (64, 1024)),   # joules frontier pick at this row
             ((4, 16384), (8, 8192))],  # both units pick it
    "b0g4": [((2, 16384), (4, 8192)),   # joules deep-cap reversal
             ((2, 16384), (32, 4096))], # seconds deep-cap pick; Sec-6 config
    # Oct 26 follow-up: the headline row's three picks on ONE GPU,
    # on MATH-500 problems no earlier run used (--offset 50). Whether
    # E(64,1024)/E(1,2048) <= 1 decides if the energy and latency picks
    # coincide; pre-registered in runs/headline_pair_full/PREANALYSIS.md.
    "hl3": [((1, 2048), (64, 1024)),    # the open ratio
            ((1, 2048), (32, 1024)),    # energy headline, replicate
            ((32, 1024), (64, 1024))],  # energy pick vs latency pick
}
# Canonical cost_validate ordering for the configs it shares, so the b=0
# shard's first round sees the same cache/order history as job 5554099.
# 16k-cap configs (absent from that run) append after the canonical ones.
CONFIG_SETS = {
    "7b": [(1, 4096), (16, 2048), (32, 1024), (1, 1024), (32, 512), (1, 2048)],
    "1p5b": [(1, 4096), (16, 2048), (32, 1024), (1, 1024), (32, 512), (1, 2048)],
    "b0g1": [(32, 1024), (64, 2048), (1, 2048), (1, 8192)],
    "b0g2": [(8, 4096), (1, 1024), (32, 512), (1, 16384)],
    "b0g3": [(1, 4096), (16, 2048), (64, 1024), (8, 8192), (4, 16384)],
    "b0g4": [(4, 8192), (32, 4096), (2, 16384)],
    "hl3": [(32, 1024), (1, 2048), (64, 1024)],
}

BG_MAX_TOKENS = 16384

# Set once in main(). "sglang" is the paper's protocol; "vllm" is the
# second-engine replication.
ENGINE = "sglang"
MODEL = None
KEEP_TEXT = False


async def gen_one(client, base, prompt, L, extra=None, timeout=900):
    """One generation. Returns submit/finish stamps so q_live(t) is exact."""
    if ENGINE == "vllm":
        return await _gen_one_vllm(client, base, prompt, L, extra, timeout)
    sp = {"max_new_tokens": L, "temperature": 0.6, "top_p": 0.95}
    if extra:
        sp.update(extra)
    t_sub = time.time()
    r = await client.post(f"{base}/generate",
                          json={"text": prompt, "sampling_params": sp},
                          timeout=timeout)
    r.raise_for_status()
    d = r.json()
    meta = d.get("meta_info", {}) or {}
    return {"t_submit": t_sub, "t_done": time.time(),
            "completion_tokens": meta.get("completion_tokens"),
            "prompt_tokens": meta.get("prompt_tokens"),
            "cached_tokens": meta.get("cached_tokens"),
            "finish_reason": meta.get("finish_reason")}


async def _gen_one_vllm(client, base, prompt, L, extra, timeout):
    """Same request on vLLM's /v1/completions. vLLM tokenizes the prompt
    with add_special_tokens=True, as SGLang's /generate does for text."""
    body = {"model": MODEL, "prompt": prompt, "max_tokens": L,
            "temperature": 0.6, "top_p": 0.95}
    if extra:
        body.update(extra)          # ignore_eos is a vLLM extra parameter
    t_sub = time.time()
    r = await client.post(f"{base}/v1/completions", json=body,
                          timeout=timeout)
    r.raise_for_status()
    d = r.json()
    usage = d.get("usage") or {}
    choice = (d.get("choices") or [{}])[0]
    details = usage.get("prompt_tokens_details") or {}
    out = {"t_submit": t_sub, "t_done": time.time(),
           "completion_tokens": usage.get("completion_tokens"),
           "prompt_tokens": usage.get("prompt_tokens"),
           "cached_tokens": details.get("cached_tokens"),
           "finish_reason": choice.get("finish_reason")}
    if KEEP_TEXT:
        out["text"] = choice.get("text")
    return out


def _parse_metrics(text):
    """running / queued / used-token gauges from the Prometheus endpoint.

    Match the metric name EXACTLY. A prefix test is not safe here: the
    endpoint also exports longer names that start with these strings (e.g.
    an offline-batch variant), and taking the last prefix match reads 0 while
    the engine is in fact fully loaded — which silently makes every
    occupancy-conditioned measurement wrong.
    """
    keys = {"sglang:num_running_reqs": "running",
            "sglang:num_queue_reqs": "queued",
            "sglang:num_used_tokens": "used_tokens",
            # vLLM exports a request count, not a token count, for KV use
            "vllm:num_requests_running": "running",
            "vllm:num_requests_waiting": "queued",
            "vllm:kv_cache_usage_perc": "kv_usage"}
    got = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        head, _, value = line.rpartition(" ")
        name = head.split("{", 1)[0].strip()
        key = keys.get(name)
        if key is None:
            continue
        try:
            got[key] = float(value)
        except ValueError:
            pass
    return got


async def read_metrics(client, base):
    try:
        r = await client.get(f"{base}/metrics", timeout=5)
        r.raise_for_status()
    except Exception:
        return None
    return _parse_metrics(r.text)


class MetricsTrace:
    """Continuous occupancy trace: without it slot-share is unrecoverable."""

    def __init__(self, client, base, out, hz=5.0):
        self.client, self.base, self.out = client, base, out
        self.dt, self.stop, self.task = 1.0 / hz, False, None

    async def _run(self):
        while not self.stop:
            m = await read_metrics(self.client, self.base)
            if m is not None:
                m["t"] = time.time()
                m["kind"] = "metrics"
                self.out.write(json.dumps(m) + "\n")
            await asyncio.sleep(self.dt)

    def start(self):
        self.task = asyncio.create_task(self._run())

    async def shutdown(self):
        self.stop = True
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)


class Background:
    """Holds exactly b background decode streams resident.

    ignore_eos is essential: max_new_tokens is only a cap, so without it a
    background stream can finish in seconds and the occupancy this whole
    experiment conditions on quietly sags.
    """

    def __init__(self, client, base, b, prompts, out):
        self.client, self.base, self.b = client, base, b
        self.prompts, self.out = prompts, out
        self.tasks, self.stop, self.n = set(), False, 0

    def _spawn(self):
        # unique nonce at the PROMPT START so recycled rows are not exact
        # prefix-cache hits (a cache hit is not a co-tenant decode stream)
        sid = self.n
        self.n += 1
        p = f"[bg{sid}-{time.time():.6f}] " + self.prompts[sid % len(self.prompts)]
        t = asyncio.create_task(gen_one(
            self.client, self.base, p, BG_MAX_TOKENS,
            extra={"ignore_eos": True}, timeout=7200))
        t.bg_id = sid
        self.tasks.add(t)
        self.out.write(json.dumps({"kind": "bg_spawn", "sid": sid,
                                   "t": time.time()}) + "\n")
        return t

    async def start(self):
        for _ in range(self.b):
            self._spawn()
        self.keeper = asyncio.create_task(self._keep())

    async def _keep(self):
        while not self.stop:
            for t in [x for x in self.tasks if x.done()]:
                self.tasks.discard(t)
                exc = None
                if not t.cancelled():
                    exc = t.exception()
                self.out.write(json.dumps({
                    "kind": "bg_end", "sid": getattr(t, "bg_id", None),
                    "t": time.time(), "error": repr(exc) if exc else None}) + "\n")
                if not self.stop:
                    self._spawn()
            await asyncio.sleep(0.25)

    async def settle(self, timeout=240):
        """Block until the running gauge equals b with an empty queue.

        Must be EQUALITY, not `>= b`. The pool holds exactly b streams, so a
        higher reading means someone else's requests are still resident — e.g.
        a previous round on this GPU that used a larger b and is still
        draining. Accepting `>=` lets a shard start measuring at the wrong
        occupancy, which is exactly the variable the experiment conditions on.
        """
        t_end = time.time() + timeout
        last = None
        while time.time() < t_end:
            m = await read_metrics(self.client, self.base)
            if m is not None:
                last = m
                if m.get("running") == self.b and m.get("queued", 0) == 0:
                    return m
            await asyncio.sleep(1.0)
        return last

    async def shutdown(self):
        self.stop = True
        self.keeper.cancel()
        await asyncio.gather(self.keeper, return_exceptions=True)
        tasks = list(self.tasks)
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--background", type=int, required=True)
    ap.add_argument("--gpu-uuid", required=True,
                    help="NVML UUID this shard runs on (CUDA ordinals do not "
                         "have to match NVML indices)")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--problems", type=int, default=15)
    ap.add_argument("--offset", type=int, default=0,
                    help="first MATH-500 index; problem ids stay global")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--guard", type=float, default=2.0,
                    help="cooldown after a query before the baseline window")
    ap.add_argument("--baseline", type=float, default=8.0,
                    help="background-only power window (canonical settle=8s)")
    ap.add_argument("--query-timeout", type=float, default=900.0)
    ap.add_argument("--preset", choices=sorted(PAIR_SETS), default="7b",
                    help="which model's candidate pairs to measure")
    ap.add_argument("--engine", choices=["sglang", "vllm"], default="sglang")
    ap.add_argument("--model", default=None,
                    help="served model id (required for --engine vllm)")
    ap.add_argument("--keep-text", action="store_true",
                    help="store each sample's text (vllm only), for an "
                         "answer check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--trace", required=True,
                    help="occupancy/background-event trace (JSONL)")
    args = ap.parse_args()
    global ENGINE, MODEL, KEEP_TEXT
    ENGINE, MODEL, KEEP_TEXT = args.engine, args.model, args.keep_text
    if ENGINE == "vllm" and not MODEL:
        raise SystemExit("--engine vllm needs --model")
    pairs = PAIR_SETS[args.preset]
    configs = CONFIG_SETS[args.preset]

    base = f"http://127.0.0.1:{args.port}"
    rows = datasets_io.load("math500")
    end = args.offset + args.problems
    probs = [r["prompt"] for r in rows[args.offset:end]]
    if len(probs) != args.problems:
        raise SystemExit(f"asked for {args.problems} problems from "
                         f"{args.offset}, dataset has {len(rows)}")
    bg_prompts = [r["prompt"] for r in rows[end:end + 64]]
    out = open(args.out, "a", buffering=1)
    trace = open(args.trace, "a", buffering=1)

    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100)
    async with httpx.AsyncClient(limits=limits) as client:
        info = None
        try:
            if ENGINE == "vllm":
                info = {"models": (await client.get(f"{base}/v1/models",
                                                    timeout=30)).json(),
                        "version": (await client.get(f"{base}/version",
                                                     timeout=30)).json()}
            else:
                r = await client.get(f"{base}/get_server_info", timeout=30)
                info = r.json()
        except Exception as e:
            info = {"error": repr(e)}

        await gen_one(client, base, probs[0], 256)  # warmup / graph capture

        mt = MetricsTrace(client, base, trace)
        mt.start()

        bg = Background(client, base, args.background, bg_prompts, trace)
        settled = None
        if args.background:
            await bg.start()
            settled = await bg.settle()
            got = (settled or {}).get("running", -1)
            if got != args.background:
                # a shard that never reached its occupancy is measuring
                # something other than what it claims — fail loudly
                await mt.shutdown()
                raise RuntimeError(f"occupancy settled at {got}, "
                                   f"wanted {args.background}")

        out.write(json.dumps({
            "marker": "SHARD_HEADER", "b": args.background,
            "gpu_uuid": args.gpu_uuid, "round": args.round, "port": args.port,
            "configs": configs, "pairs": pairs, "preset": args.preset,
            "engine": ENGINE,
            "repeats": args.repeats,
            "problems": args.problems, "offset": args.offset,
            "settled": settled,
            "baseline_s": args.baseline, "guard_s": args.guard,
            "server_info": info, "t": time.time()}) + "\n")

        for rep in range(args.repeats):
            for w, L in configs:
                for pi, prompt in enumerate(probs):
                    # guard, then a background-only window. The guard keeps the
                    # previous query's cooldown and cleanup out of the baseline.
                    await asyncio.sleep(args.guard)
                    tb0 = time.time()
                    await asyncio.sleep(args.baseline)
                    tb1 = time.time()
                    m_pre = await read_metrics(client, base)

                    t0 = time.time()
                    tasks = [asyncio.create_task(
                        gen_one(client, base, prompt, L,
                                timeout=args.query_timeout))
                        for _ in range(w)]
                    try:
                        samples = await asyncio.wait_for(
                            asyncio.gather(*tasks),
                            timeout=args.query_timeout + 60)
                    except BaseException as e:
                        # never leave siblings running into the next cell
                        for t in tasks:
                            t.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
                        out.write(json.dumps({
                            "rep": rep, "round": args.round,
                            "b": args.background, "gpu_uuid": args.gpu_uuid,
                            "w": w, "L": L, "problem": args.offset + pi,
                            "t0": t0,
                            "t1": time.time(), "error": repr(e)}) + "\n")
                        raise
                    t1 = time.time()
                    m_post = await read_metrics(client, base)

                    out.write(json.dumps({
                        "rep": rep, "round": args.round, "b": args.background,
                        "gpu_uuid": args.gpu_uuid, "w": w, "L": L,
                        "problem": args.offset + pi, "tb0": tb0, "tb1": tb1,
                        "t0": t0, "t1": t1, "wall_s": round(t1 - t0, 3),
                        "metrics_pre": m_pre, "metrics_post": m_post,
                        "samples": samples}) + "\n")
                print(f"[b={args.background} r{args.round}] rep {rep} "
                      f"(w={w}, L={L}) done", flush=True)

        # trailing baseline so every cell has a bracketing background window
        await asyncio.sleep(args.guard)
        tb0 = time.time()
        await asyncio.sleep(args.baseline)
        out.write(json.dumps({"marker": "TRAILING_BASELINE", "tb0": tb0,
                              "tb1": time.time()}) + "\n")

        if args.background:
            await bg.shutdown()
        await mt.shutdown()

    out.write(json.dumps({"marker": "SHARD_DONE", "b": args.background,
                          "round": args.round, "t": time.time()}) + "\n")
    out.close()
    trace.close()
    print(f"OCCUPANCY_VALIDATE_DONE b={args.background} round={args.round}")


if __name__ == "__main__":
    asyncio.run(main())
