"""End-to-end cost-model validation (Jul 12 audit, gap 1 adjudicator).

For each (w, L) config: fire w concurrent real generations of the same
MATH-500 problem (temperature sampling, max_new_tokens=L), measure wall-clock
(submit -> last completion) and board energy over exactly that window (from
the energy logger's 10Hz samples). Repeat over --problems problems.

Output rows let the offline analysis compare measured T/E against the
legacy (mean-length), max-length, and shell (shrinkage-aware) cost models.

Run inside a SLURM job with a dedicated server + energy logger (the energy
logger is a separate process; see slurm/cost_validate.slurm):
    python -m harness.cost_validate --port $PORT \
        --out runs/cost_validate/results.jsonl
"""
import argparse
import asyncio
import json
import time

import httpx

from . import datasets_io

CONFIGS = [(1, 4096), (8, 4096), (16, 2048), (32, 1024), (64, 512),
           (64, 2048), (16, 8192), (32, 8192),
           # Jul-25 extension: complete the Table-1 headline pairs so the
           # energy reversal is exhibited in RAW measured Joules (token-
           # optimal frontier rows vs their equal-budget winners).
           (1, 1024), (32, 512), (1, 2048), (64, 1024), (32, 2048),
           (1, 8192), (2, 8192)]

# Jul-27 extension (--config-set 16k): the configs the L<=16384 frontier and
# its picks use that job 5554099 never measured. Until these are validated the
# 16k rows of Table 1 rest on a model checked only at L<=8192.
CONFIGS_16K = [(4, 4096), (4, 8192), (8, 8192), (32, 4096), (64, 8192),
               (1, 16384), (2, 16384), (4, 16384), (8, 16384), (16, 16384)]


async def gen_one(client, base, prompt, L):
    r = await client.post(f"{base}/generate", json={
        "text": prompt,
        "sampling_params": {"max_new_tokens": L, "temperature": 0.6,
                            "top_p": 0.95}}, timeout=3600)
    r.raise_for_status()
    d = r.json()
    return d.get("meta_info", {}).get("completion_tokens") or \
        len(d.get("output_ids", [])) or None


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--problems", type=int, default=15)
    ap.add_argument("--settle", type=float, default=8.0,
                    help="idle seconds between configs (separates energy windows)")
    ap.add_argument("--config-set", choices=["canonical", "16k"],
                    default="canonical",
                    help="16k = the L<=16384 frontier configs job 5554099 "
                         "did not cover")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    configs = CONFIGS if args.config_set == "canonical" else CONFIGS_16K

    base = f"http://127.0.0.1:{args.port}"
    probs = [r["prompt"] for r in datasets_io.load("math500")[:args.problems]]
    out = open(args.out, "a")

    limits = httpx.Limits(max_connections=None,
                          max_keepalive_connections=100)
    async with httpx.AsyncClient(limits=limits) as client:
        # warmup
        await gen_one(client, base, probs[0], 256)
        for w, L in configs:
            for pi, prompt in enumerate(probs):
                await asyncio.sleep(args.settle)
                t0 = time.time()
                try:
                    lens = await asyncio.gather(
                        *[gen_one(client, base, prompt, L)
                          for _ in range(w)])
                except Exception as e:
                    # one failed measurement must not abort the night;
                    # the row is marked and excluded from analysis
                    out.write(json.dumps({
                        "w": w, "L": L, "problem": pi, "t0": t0,
                        "t1": time.time(), "error": repr(e)}) + "\n")
                    out.flush()
                    continue
                t1 = time.time()
                out.write(json.dumps({
                    "w": w, "L": L, "problem": pi, "t0": t0, "t1": t1,
                    "wall_s": round(t1 - t0, 3),
                    "lens": lens}) + "\n")
                out.flush()
            print(f"config (w={w}, L={L}) done")
    print("COST_VALIDATE_DONE")


if __name__ == "__main__":
    asyncio.run(main())
