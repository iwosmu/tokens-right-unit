"""Mixed-context batches against matched batches at the same mean context
(Dec 2026, camera-ready).

The cost model prices a batch by its size and its MEAN context. Its
calibration grid only contains matched batches (every stream at the same
context). This harness measures, on one GPU, the decode step time and the
board power of

    matched   B streams, each with a prompt of exactly c_mean tokens
    mixed     B/2 streams at c1 tokens and B/2 at c2 tokens, (c1+c2)/2 = c_mean

so both conditions hold the same number of streams and the same resident KV
tokens at every decode step (all streams grow by one token per step).

Per (B, condition, repetition):
  prime    send the B prompts with max_new_tokens=1: the prefill happens
           here and the prompt KV stays in the radix cache
  measure  send the SAME B prompts with G new tokens, ignore_eos: the prefix
           is served from the cache (cached_frac ~ 1), so the window is
           decode only. step_ms = wall / G; power = mean board power of this
           shard's GPU (by UUID) over the window minus its first TRIM_S.
Prompts are token-exact: random words (harness/calibrate.py's generator, a
unique nonce first so no two prompts share a prefix), tokenized here and cut
to the requested length, sent as input_ids. Within a repetition the
conditions run in a random order (seeded), so drift is not aligned with
condition; contrasts are paired by repetition.

    python -m harness.mixed_context --port $PORT --gpu-uuid $UUID \
        --model deepseek-ai/DeepSeek-R1-Distill-Qwen-7B \
        --batches 8 32 64 --mean-ctx 8192 --spreads 4096:12288 1024:15360 \
        --gen 1024 --reps 10 --out ... --power ... --trace ...
"""
import argparse
import asyncio
import json
import random
import time

import httpx

from .calibrate import dummy_prompt
from .calibrate_tail import KEEPALIVE_EXPIRY_S, RunningPeak, TRIM_S
from .gpu_power import GpuPower
from .occupancy_validate import MetricsTrace


def make_ids(tok, rng, n_tokens):
    """Token-exact prompt: nonce + random words, cut to n_tokens ids."""
    ids = tok(dummy_prompt(rng, n_tokens + 64))["input_ids"]
    if len(ids) < n_tokens:
        raise RuntimeError(f"prompt has {len(ids)} tokens, need {n_tokens}")
    return ids[:n_tokens]


async def send(client, base, batch_ids, gen):
    async def one(ids):
        r = await client.post(f"{base}/generate", json={
            "input_ids": ids,
            "sampling_params": {"temperature": 1.0, "max_new_tokens": gen,
                                "ignore_eos": True},
        }, timeout=None)
        r.raise_for_status()
        return r.json().get("meta_info") or {}
    t0 = time.time()
    metas = await asyncio.gather(*[one(i) for i in batch_ids])
    return t0, time.time(), metas


def lengths(cond, batch, mean_ctx):
    if cond == "matched":
        return [mean_ctx] * batch
    c1, c2 = (int(x) for x in cond.split(":"))
    return [c1] * (batch // 2) + [c2] * (batch - batch // 2)


async def cell(client, mclient, base, tok, rng, power, batch, cond, mean_ctx, gen):
    lens = lengths(cond, batch, mean_ctx)
    rng.shuffle(lens)                      # submission order is not sorted by length
    batch_ids = [make_ids(tok, rng, n) for n in lens]
    peak = RunningPeak(mclient, base)
    peak.start()
    tp0, tp1, _ = await send(client, base, batch_ids, 1)          # prime
    await asyncio.sleep(1.0)
    t0, t1, metas = await send(client, base, batch_ids, gen)      # measure
    await asyncio.sleep(0.3)
    await peak.stop()
    ptok = [m.get("prompt_tokens") or 0 for m in metas]
    ctok = [m.get("completion_tokens") or 0 for m in metas]
    cached = [m.get("cached_tokens") or 0 for m in metas]
    trimmed = power.window(t0 + TRIM_S, t1)
    full = power.window(t0, t1)
    wall = t1 - t0
    return {
        "batch": batch, "cond": cond, "mean_ctx": mean_ctx, "gen": gen,
        "wall_s": round(wall, 4), "step_ms": round(1000.0 * wall / gen, 4),
        "mean_w": trimmed["mean_w"], "mean_w_untrimmed": full["mean_w"],
        "mean_wi": trimmed["mean_wi"], "n_power": trimmed["n"],
        "joules": full["joules"],
        "prompt_tokens_sum": sum(ptok), "prompt_tokens_min": min(ptok),
        "prompt_tokens_max": max(ptok), "completion_tokens_sum": sum(ctok),
        "completion_tokens_min": min(ctok),
        "cached_frac": round(sum(cached) / max(sum(ptok), 1), 4),
        "prime_s": round(tp1 - tp0, 4), "t_prime0": tp0, "t_prime1": tp1,
        "t0": t0, "t1": t1, "window": peak.summary(t0, t1, batch),
    }


async def amain(args):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    base = f"http://127.0.0.1:{args.port}"
    conds = ["matched"] + list(args.spreads)
    for s in args.spreads:
        c1, c2 = (int(x) for x in s.split(":"))
        if c1 + c2 != 2 * args.mean_ctx:
            raise SystemExit(f"spread {s} does not average to {args.mean_ctx}")
    for b in args.batches:
        if b % 2:
            raise SystemExit("batch sizes must be even")
    rng = random.Random(args.seed)
    order_rng = random.Random(args.seed + 1)
    out = open(args.out, "a", buffering=1)
    trace = open(args.trace, "a", buffering=1)
    power = GpuPower(args.gpu_uuid, args.power)
    power.start()
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100,
                          keepalive_expiry=KEEPALIVE_EXPIRY_S)
    async with httpx.AsyncClient(limits=limits) as client, \
            httpx.AsyncClient() as mclient:
        info = (await mclient.get(f"{base}/get_server_info", timeout=30)).json()
        out.write(json.dumps({
            "marker": "SHARD_HEADER", "gpu_uuid": args.gpu_uuid, "model": args.model,
            "served_model": info.get("model_path"), "batches": args.batches,
            "conds": conds, "mean_ctx": args.mean_ctx, "gen": args.gen,
            "reps": args.reps, "seed": args.seed, "trim_s": TRIM_S,
            "keepalive_expiry_s": KEEPALIVE_EXPIRY_S,
            "max_total_num_tokens": info.get("max_total_num_tokens"),
            "cuda_graph_max_bs": info.get("cuda_graph_max_bs"),
            "sglang_version": info.get("version"), "t": time.time()}) + "\n")
        mt = MetricsTrace(mclient, base, trace)
        mt.start()
        for batch in args.batches:
            # one discarded warm-up cell per batch size (first use of a batch size)
            r = await cell(client, mclient, base, tok, rng, power, batch, "matched",
                           args.mean_ctx, args.gen)
            out.write(json.dumps(dict(r, rep=-1, pos=0, warmup=True)) + "\n")
            for rep in range(args.reps):
                order = conds[:]
                order_rng.shuffle(order)
                for pos, cond in enumerate(order):
                    await asyncio.sleep(args.guard)
                    r = await cell(client, mclient, base, tok, rng, power, batch, cond,
                                   args.mean_ctx, args.gen)
                    r.update(rep=rep, pos=pos, warmup=False)
                    out.write(json.dumps(r) + "\n")
                    print(f"B={batch} rep={rep} {cond:>12s} step={r['step_ms']:.3f} ms "
                          f"P={r['mean_w'] if r['mean_w'] is not None else float('nan'):.1f} W "
                          f"cached={r['cached_frac']} "
                          f"run_max={r['window']['run_max']}", flush=True)
        await mt.shutdown()
    power.stop()
    out.write(json.dumps({"marker": "SHARD_DONE", "t": time.time()}) + "\n")
    out.close()
    trace.close()
    print("MIXED_CONTEXT_DONE", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--gpu-uuid", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--batches", type=int, nargs="+", default=[8, 32, 64])
    ap.add_argument("--mean-ctx", type=int, default=8192)
    ap.add_argument("--spreads", nargs="+", default=["4096:12288", "1024:15360"])
    ap.add_argument("--gen", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--guard", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--power", required=True)
    ap.add_argument("--trace", required=True)
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
