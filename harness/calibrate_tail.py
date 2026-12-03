"""Calibration tail, re-measured with the fixed client (Dec 2026, camera-ready).

The shipped H100 grids (runs/calib_h100_{7b,1p5b}/calib.jsonl) ran every
nominal batch >= 128 in waves of 100 requests (httpx pool cap, fixed in
b962d8a) and their mean_w spans the measured batch's prefill. This harness
re-measures chosen (batch, ctx) cells with the shipped protocol, unchanged
where it matters (prompt construction and request body are imported from
harness/calibrate.py), and adds what the shipped rows lack:

  per rep, for a cell (B, ctx):
    1. B fresh prompts, max_new_tokens=1            -> prefill_s      (shipped)
    2. B fresh prompts, G tokens, ignore_eos        -> the shipped row:
         decode_s = t_all - prefill_s, decode_tok_s, mean_w over the whole
         request window (prefill + decode): the OLD window definition
    3. the SAME B prompts as step 2 again, G tokens -> replay_*: the prompt
         prefix is served from the radix cache (cached_frac ~ 1), so the
         window holds decode only: the DECODE-ONLY window definition

  board power of THIS shard's GPU by UUID (harness/gpu_power.py), raw series
  kept; a 5 Hz /metrics trace (running / queued requests) so the achieved
  engine batch is visible from the client side as well as in the SGLang
  scheduler log; every phase's wall-clock stamps, so any other window can be
  rebuilt offline.

    python -m harness.calibrate_tail --port $PORT --gpu-uuid $UUID \
        --cells 16:512:anchor 128:512:tail ... --gen 256 --repeats 5 \
        --out runs/calib_tail/calib.7b.r0.$JOB.jsonl \
        --power runs/calib_tail/power.7b.r0.$JOB.jsonl \
        --trace runs/calib_tail/metrics.7b.r0.$JOB.jsonl
"""
import argparse
import asyncio
import json
import random
import time

import httpx

from .calibrate import dummy_prompt, run_batch
from .gpu_power import GpuPower
from .occupancy_validate import MetricsTrace, read_metrics

TRIM_S = 1.0   # dropped from the start of a decode-only power window (NVML averaging lag)
# The client drops a pooled connection after 2 s idle. httpx's default is 5 s,
# the same as the server's keep-alive timeout (uvicorn, set by SGLang), so a
# connection could be reused in the instant the server closed it: job 6481135
# died of httpx.ReadError in the first cell whose prefill pass plus dispatch
# exceeded 5 s. The pool stays uncapped (b962d8a).
KEEPALIVE_EXPIRY_S = 2.0


def _tok(outs, key):
    return [((o.get("meta_info") or {}).get(key) or 0) for o in outs]


class RunningPeak:
    """Peak / share-at-nominal of the running-request gauge inside a window,
    from a 5 Hz poll of /metrics (client-side view of the achieved batch)."""

    def __init__(self, client, base, hz=5.0):
        self.client, self.base, self.dt = client, base, 1.0 / hz
        self.samples, self.task = [], None

    async def _run(self):
        while True:
            m = await read_metrics(self.client, self.base)
            if m is not None:
                self.samples.append((time.time(), m.get("running"), m.get("queued")))
            await asyncio.sleep(self.dt)

    def start(self):
        self.task = asyncio.create_task(self._run())

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    def summary(self, t0, t1, nominal):
        run = [r for t, r, q in self.samples if t0 <= t <= t1 and r is not None]
        que = [q for t, r, q in self.samples if t0 <= t <= t1 and q is not None]
        if not run:
            return dict(run_max=None, run_at_nominal=None, queue_max=None, n_poll=0)
        return dict(run_max=max(run),
                    run_at_nominal=round(sum(r == nominal for r in run) / len(run), 3),
                    queue_max=max(que) if que else None, n_poll=len(run))


async def measure_cell(client, mclient, base, rng, power, batch, ctx, role, gen, repeats):
    rows, rep, retries = [], 0, 0
    while rep < repeats:
        peak = RunningPeak(mclient, base)
        peak.start()
        # 1. prefill-only estimate (shipped)
        prompts = [dummy_prompt(rng, ctx) for _ in range(batch)]
        tp0 = time.time()
        t_pre, _ = await run_batch(client, base, prompts, 1)
        tp1 = time.time()
        # 2. the shipped measured window (fresh prompts: no cache)
        prompts = [dummy_prompt(rng, ctx) for _ in range(batch)]
        t0 = time.time()
        t_all, outs = await run_batch(client, base, prompts, gen)
        t1 = time.time()
        # 3. replay of the same prompts: prefix cached -> decode-only window
        t2 = time.time()
        t_rep, outs2 = await run_batch(client, base, prompts, gen)
        t3 = time.time()
        await asyncio.sleep(0.3)        # let the sampler pass t3
        await peak.stop()

        dec_tokens = sum(_tok(outs, "completion_tokens"))
        rep_tokens = sum(_tok(outs2, "completion_tokens"))
        ptoks = _tok(outs, "prompt_tokens")
        cached2 = sum(_tok(outs2, "cached_tokens"))
        t_dec = max(t_all - t_pre, 1e-6)
        if t_dec < 0.1 and retries < 2:
            print(f"  degenerate rep (t_dec={t_dec:.4f}s), retrying "
                  f"(batch={batch}, ctx={ctx})", flush=True)
            retries += 1
            continue
        rep += 1
        old = power.window(t0, t1)
        dec = power.window(t2 + TRIM_S, t3)
        dec_all = power.window(t2, t3)
        row = {
            # --- the shipped row format (harness/calibrate.py) ---
            "batch": batch, "ctx": ctx, "gen": gen, "rep": rep,
            "prefill_s": round(t_pre, 4), "decode_s": round(t_dec, 4),
            "decode_tok_s": round(dec_tokens / t_dec, 1),
            "mean_w": round(old["mean_w"], 1) if old["mean_w"] is not None else None,
            "joules": round(old["joules"], 1) if old["joules"] is not None else None,
            "j_per_decode_tok": (round(old["joules"] / max(dec_tokens, 1), 5)
                                 if old["joules"] is not None else None),
            # --- additions ---
            "role": role, "all_s": round(t_all, 4),
            "mean_wi": old["mean_wi"], "n_power": old["n"],
            "replay_s": round(t_rep, 4),
            "replay_tok_s": round(rep_tokens / max(t_rep, 1e-6), 1),
            "replay_w": round(dec["mean_w"], 1) if dec["mean_w"] is not None else None,
            "replay_w_untrimmed": (round(dec_all["mean_w"], 1)
                                   if dec_all["mean_w"] is not None else None),
            "replay_wi": dec["mean_wi"], "n_power_replay": dec["n"],
            "replay_cached_frac": round(cached2 / max(sum(_tok(outs2, "prompt_tokens")), 1), 4),
            "prompt_tokens_mean": round(sum(ptoks) / max(len(ptoks), 1), 1),
            "prompt_tokens_min": min(ptoks), "prompt_tokens_max": max(ptoks),
            "completion_tokens": dec_tokens, "replay_completion_tokens": rep_tokens,
            "t_pre0": tp0, "t_pre1": tp1, "t0": t0, "t1": t1, "t2": t2, "t3": t3,
            "old_window": peak.summary(t0, t1, batch),
            "replay_window": peak.summary(t2, t3, batch),
        }
        rows.append(row)
        print({k: row[k] for k in ("batch", "ctx", "rep", "role", "prefill_s",
                                   "decode_s", "decode_tok_s", "mean_w",
                                   "replay_tok_s", "replay_w",
                                   "replay_cached_frac")},
              row["old_window"], flush=True)
    return rows


async def amain(args):
    base = f"http://{args.host}:{args.port}"
    rng = random.Random(args.seed)
    cells = []
    for spec in args.cells:
        b, c, role = spec.split(":")
        cells.append((int(b), int(c), role))
    out = open(args.out, "a", buffering=1)
    trace = open(args.trace, "a", buffering=1)
    power = GpuPower(args.gpu_uuid, args.power)
    power.start()
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100,
                          keepalive_expiry=KEEPALIVE_EXPIRY_S)
    async with httpx.AsyncClient(limits=limits) as client, \
            httpx.AsyncClient() as mclient:
        info = (await mclient.get(f"{base}/get_server_info", timeout=30)).json()
        out.write(json.dumps({"marker": "SHARD_HEADER", "gpu_uuid": args.gpu_uuid,
                              "cells": cells, "gen": args.gen, "repeats": args.repeats,
                              "seed": args.seed, "trim_s": TRIM_S,
                              "keepalive_expiry_s": KEEPALIVE_EXPIRY_S,
                              "model": info.get("model_path"),
                              "max_total_num_tokens": info.get("max_total_num_tokens"),
                              "cuda_graph_max_bs": info.get("cuda_graph_max_bs"),
                              "sglang_version": info.get("version"),
                              "t": time.time()}) + "\n")
        mt = MetricsTrace(mclient, base, trace)
        mt.start()
        # idle baseline (shipped batch=0 row)
        ti0 = time.time()
        await asyncio.sleep(args.idle_s)
        ti1 = time.time()
        idle = power.window(ti0, ti1)
        out.write(json.dumps({"batch": 0, "ctx": 0, "gen": 0, "rep": 0, "prefill_s": 0.0,
                              "decode_s": round(args.idle_s, 1), "decode_tok_s": 0.0,
                              "mean_w": round(idle["mean_w"], 1),
                              "joules": round(idle["joules"], 1),
                              "j_per_decode_tok": 0.0, "role": "idle",
                              "mean_wi": idle["mean_wi"], "t0": ti0, "t1": ti1}) + "\n")
        print("idle baseline:", idle, flush=True)
        # global warmup (shipped)
        await run_batch(client, base, [dummy_prompt(rng, 64)] * 2, 32)
        for batch, ctx, role in cells:
            rows = await measure_cell(client, mclient, base, rng, power, batch, ctx,
                                      role, args.gen, args.repeats)
            for r in rows:
                out.write(json.dumps(r) + "\n")
        await mt.shutdown()
    power.stop()
    out.write(json.dumps({"marker": "SHARD_DONE", "t": time.time()}) + "\n")
    out.close()
    trace.close()
    print("CALIBRATE_TAIL_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--cells", nargs="+", required=True,
                    help="batch:ctx:role, measured in the order given")
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--idle-s", type=float, default=30.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--power", required=True)
    ap.add_argument("--trace", required=True)
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
