"""P2 cost-model calibration: measure (tokens/s, Watts, J/token) over a
(batch size x context length) grid with dummy prompts, per model per device.

Method per grid point (B, C):
  - B *distinct* random-ish prompts of ~C tokens (distinct so RadixAttention
    does NOT share prefixes — we want the uncached regime here; the cached
    regime is measured by sweep.py's cached_tokens field).
  - One warmup round, then measure: G decode tokens per request with
    ignore_eos, wall-clock + mean board power from a paired energy_logger
    window. Prefill time estimated from a G=1 run.

Before real (paper) runs: stop co-tenant GPU processes, lock clocks
(sudo nvidia-smi -lgc <sm_clk>), and note ambient/thermal state. Dev runs on
pracus are for pipeline validation only.

Usage (server already running with --enable-metrics):
    python -m harness.calibrate --port 30000 --out runs/calib_4090 \
        --batches 1 2 4 8 16 32 --contexts 512 2048 8192 --gen 256
"""

import argparse
import asyncio
import json
import random
import statistics
import time
from pathlib import Path

import httpx
import pynvml

WORDS = ("alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu "
         "nu xi omicron pi rho sigma tau upsilon phi chi psi omega").split()


def dummy_prompt(rng: random.Random, n_words: int) -> str:
    # ~1 token/word for these; distinct across requests to defeat prefix cache
    return f"[{rng.random():.12f}] " + " ".join(rng.choice(WORDS) for _ in range(n_words))


class PowerWindow:
    """Samples NVML power on gpu 0 in a task; returns mean W + integrated J."""

    def __init__(self, hz: float = 20.0):
        self.hz = hz
        self.samples: list[tuple[float, float]] = []
        self._stop = False

    async def _run(self):
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        while not self._stop:
            self.samples.append((time.time(), pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0))
            await asyncio.sleep(1.0 / self.hz)
        pynvml.nvmlShutdown()

    def start(self):
        self.task = asyncio.create_task(self._run())

    async def stop(self) -> tuple[float, float]:
        self._stop = True
        await self.task
        if len(self.samples) < 2:
            return 0.0, 0.0
        ws = [w for _, w in self.samples]
        joules = sum(0.5 * (ws[i] + ws[i + 1]) * (self.samples[i + 1][0] - self.samples[i][0])
                     for i in range(len(ws) - 1))
        return statistics.mean(ws), joules


async def run_batch(client, base, prompts, gen_tokens):
    async def one(p):
        r = await client.post(f"{base}/generate", json={
            "text": p,
            "sampling_params": {"temperature": 1.0, "max_new_tokens": gen_tokens,
                                "ignore_eos": True},
        }, timeout=None)
        r.raise_for_status()
        return r.json()
    t0 = time.time()
    outs = await asyncio.gather(*[one(p) for p in prompts])
    return time.time() - t0, outs


async def measure_point(client, base, rng, batch, ctx, gen, repeats):
    rows = []
    rep = 0
    retries = 0
    while rep < repeats:
        prompts = [dummy_prompt(rng, ctx) for _ in range(batch)]
        # prefill-only estimate
        t_pre, _ = await run_batch(client, base, prompts, 1)
        # measured decode window (fresh prompts to avoid cache)
        prompts = [dummy_prompt(rng, ctx) for _ in range(batch)]
        pw = PowerWindow()
        pw.start()
        t_all, outs = await run_batch(client, base, prompts, gen)
        mean_w, joules = await pw.stop()
        dec_tokens = sum(o["meta_info"]["completion_tokens"] for o in outs)
        t_dec = max(t_all - t_pre, 1e-6)
        if t_dec < 0.1 and retries < 2:
            # prefill estimate stalled past the measured window; rep is degenerate
            print(f"  degenerate rep (t_dec={t_dec:.4f}s), retrying "
                  f"(batch={batch}, ctx={ctx})")
            retries += 1
            continue
        rep += 1
        rows.append({
            "batch": batch, "ctx": ctx, "gen": gen, "rep": rep,
            "prefill_s": round(t_pre, 4), "decode_s": round(t_dec, 4),
            "decode_tok_s": round(dec_tokens / t_dec, 1),
            "mean_w": round(mean_w, 1), "joules": round(joules, 1),
            "j_per_decode_tok": round(joules / max(dec_tokens, 1), 5),
        })
        print(rows[-1])
    return rows


async def amain(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = f"http://{args.host}:{args.port}"
    rng = random.Random(args.seed)
    rows = []
    # httpx's default pool caps in-flight requests at 100: with the default
    # client, nominal batches above 100 were executed as waves of 100 and the
    # grid's tail rows (128/256/512) did not measure the engine at those
    # batch sizes (found 2026-09-01 from the scheduler logs; see BUGS.md).
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100)
    async with httpx.AsyncClient(limits=limits) as client:
        # idle baseline: board power with weights resident, no decode (batch=0 row;
        # static/dynamic decomposition in analysis — skip this row when fitting rates)
        pw = PowerWindow()
        pw.start()
        await asyncio.sleep(args.idle_s)
        idle_w, idle_j = await pw.stop()
        rows.append({"batch": 0, "ctx": 0, "gen": 0, "rep": 0,
                     "prefill_s": 0.0, "decode_s": round(args.idle_s, 1),
                     "decode_tok_s": 0.0, "mean_w": round(idle_w, 1),
                     "joules": round(idle_j, 1), "j_per_decode_tok": 0.0})
        print("idle baseline:", rows[-1])
        # global warmup
        await run_batch(client, base, [dummy_prompt(rng, 64)] * 2, 32)
        for ctx in args.contexts:
            for batch in args.batches:
                rows += await measure_point(client, base, rng, batch, ctx,
                                            args.gen, args.repeats)
    path = out / "calib.jsonl"
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64])
    ap.add_argument("--contexts", type=int, nargs="+", default=[512, 2048, 8192])
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--idle-s", type=float, default=30.0,
                    help="idle power baseline window (s), recorded as a batch=0 row")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
