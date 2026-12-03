#!/usr/bin/env bash
# P0 exit gate: full pipeline end-to-end on a single local RTX 4090.
# Run from the repo root with the venv active. Expects ~20 min.
set -euo pipefail

MODEL=${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
PORT=${PORT:-30000}
# 0.60 default: our local GPU carried ~4GB of resident services; raise on clean GPUs
MEM_FRAC=${MEM_FRAC:-0.60}
OUT=runs/smoke

mkdir -p "$OUT"

echo "[1/5] launching sglang server ($MODEL, mem-frac $MEM_FRAC)..."
python -m sglang.launch_server --model-path "$MODEL" --port "$PORT" \
  --mem-fraction-static "$MEM_FRAC" --cuda-graph-max-bs 16 > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

echo "[2/5] waiting for server..."
for i in $(seq 1 120); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server failed to start"; tail -30 "$OUT/server.log"; exit 1; }

echo "[3/5] starting energy logger..."
python harness/energy_logger.py --out "$OUT/energy.jsonl" &
ENERGY_PID=$!

echo "[4/5] sweep: 20 MATH-500 problems x 8 samples..."
python -m harness.sweep --dataset math500 --n 8 --max-tokens 4096 \
  --limit 20 --port "$PORT" --out "$OUT"

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true

echo "[5/5] building accuracy surface..."
python -m harness.subsample --samples "$OUT/math500.samples.jsonl" \
  --dataset math500 --widths 1 2 4 8 --lengths 512 1024 2048 4096 \
  --tokenizer "$MODEL" --boot 100 --out "$OUT/math500.surface.csv"

echo "SMOKE TEST PASSED"
echo "  samples : $OUT/math500.samples.jsonl"
echo "  energy  : $OUT/energy.jsonl (footer has integrated Joules)"
echo "  surface : $OUT/math500.surface.csv"
