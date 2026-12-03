"""Generation-pass driver: drives an SGLang server over a dataset, N samples
per problem, logging every sample with timing + token counts. Resumable.

Server (separate shell / tmux):
    python -m sglang.launch_server --model-path <hf_id> --port 30000 \
        --enable-metrics [--tp 2]

Sweep:
    python -m harness.sweep --dataset math500 --n 8 --max-tokens 4096 \
        --out runs/smoke --limit 20

Every sample is one JSONL row:
  {id, sample_idx, text, pred, correct, completion_tokens, e2e_s, finish_reason}
Run alongside energy_logger.py; pair logs by wall-clock timestamps.
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

from . import datasets_io, extract


async def gen_one(client, base, rec, k, args, sem):
    async with sem:
        t0 = time.time()
        r = await client.post(f"{base}/generate", json={
            "text": rec["prompt"],
            "sampling_params": {
                "temperature": args.temp,
                "top_p": args.top_p,
                "max_new_tokens": args.max_tokens,
            },
        }, timeout=None)
        r.raise_for_status()
        d = r.json()
        text = d["text"]
        pred = extract.extract(text, rec["dataset"])
        return {
            "id": rec["id"], "sample_idx": k, "t0": t0, "e2e_s": round(time.time() - t0, 3),
            "text": text, "pred": pred,
            "correct": extract.is_correct(pred, rec["answer"], rec["dataset"]),
            "completion_tokens": d["meta_info"].get("completion_tokens"),
            "prompt_tokens": d["meta_info"].get("prompt_tokens"),
            "finish_reason": (d["meta_info"].get("finish_reason") or {}).get("type"),
            "cached_tokens": d["meta_info"].get("cached_tokens"),
        }


async def run(args):
    recs = datasets_io.load(args.dataset, args.limit)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples_path = out / f"{args.dataset}.samples.jsonl"

    done = set()
    if samples_path.exists():
        with samples_path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                    done.add((r["id"], r["sample_idx"]))
                except json.JSONDecodeError:
                    pass
    todo = [(rec, k) for rec in recs for k in range(args.n)
            if (rec["id"], k) not in done]
    print(f"{args.dataset}: {len(recs)} problems x {args.n} samples; "
          f"{len(done)} done, {len(todo)} to go")

    base = f"http://{args.host}:{args.port}"
    sem = asyncio.Semaphore(args.concurrency)
    f = samples_path.open("a", buffering=1)
    t_start = time.time()
    # uncapped pool: httpx defaults to max_connections=100, which silently
    # serializes anything above 100 in-flight requests (see BUGS.md, 2026-09-01)
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=100)
    async with httpx.AsyncClient(limits=limits) as client:
        if args.expect_model:
            r = await client.get(f"{base}/get_server_info", timeout=30)
            if args.expect_model not in r.text:
                raise SystemExit(
                    f"FATAL: server at {base} is not serving {args.expect_model} "
                    f"— check for port collision (get_server_info mismatch)")
        # snapshot server info + metrics (radix cache stats) around the run
        for name in ("get_server_info", "metrics"):
            try:
                r = await client.get(f"{base}/{name}", timeout=10)
                (out / f"{args.dataset}.{name}.pre.txt").write_text(r.text)
            except httpx.HTTPError:
                pass
        # NOTE: samples for the same problem are launched adjacently so the
        # radix cache shares the prompt prefix across them.
        tasks = [gen_one(client, base, rec, k, args, sem) for rec, k in todo]
        n_done = 0
        for coro in asyncio.as_completed(tasks):
            row = await coro
            f.write(json.dumps(row) + "\n")
            n_done += 1
            if n_done % 50 == 0:
                rate = n_done / (time.time() - t_start)
                print(f"  {n_done}/{len(todo)}  ({rate:.1f} samples/s)")
        for name in ("get_server_info", "metrics"):
            try:
                r = await client.get(f"{base}/{name}", timeout=10)
                (out / f"{args.dataset}.{name}.post.txt").write_text(r.text)
            except httpx.HTTPError:
                pass
    f.close()
    print(f"wrote {samples_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(datasets_io.LOADERS))
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=30000)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--expect-model", default=None,
                    help="hard-fail unless the server's model_path contains this "
                         "(shared-node port collisions serve the wrong model silently)")
    ap.add_argument("--out", required=True)
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
