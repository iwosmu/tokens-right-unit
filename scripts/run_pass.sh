#!/usr/bin/env bash
# Generation-pass runner: one model, several datasets, energy-logged.
# Usage: MODEL=... N=16 MAXTOK=8192 MEM_FRAC=0.60 TP=1 \
#        bash scripts/run_pass.sh <run_name> <dataset> [dataset...]
set -euo pipefail

MODEL=${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}
N=${N:-64}
MAXTOK=${MAXTOK:-16384}
MEM_FRAC=${MEM_FRAC:-0.85}
TP=${TP:-1}
PORT=${PORT:-30000}
CONCURRENCY=${CONCURRENCY:-64}

RUN_NAME=$1; shift
OUT="runs/$RUN_NAME"
mkdir -p "$OUT"
echo "{\"model\": \"$MODEL\", \"n\": $N, \"maxtok\": $MAXTOK, \"tp\": $TP, \"t\": $(date +%s)}" >> "$OUT/config.jsonl"

echo "[run_pass] launching server: $MODEL (tp=$TP, mem_frac=$MEM_FRAC)"
python -m sglang.launch_server --model-path "$MODEL" --port "$PORT" --tp "$TP" \
  --mem-fraction-static "$MEM_FRAC" --enable-metrics > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for i in $(seq 1 240); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  sleep 5
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "SERVER FAILED"; tail -30 "$OUT/server.log"; exit 1; }

python harness/energy_logger.py --out "$OUT/energy.jsonl" &
ENERGY_PID=$!
trap 'kill -TERM $ENERGY_PID 2>/dev/null; kill $SERVER_PID 2>/dev/null || true' EXIT

for DS in "$@"; do
  echo "[run_pass] dataset: $DS"
  python -m harness.sweep --dataset "$DS" --n "$N" --max-tokens "$MAXTOK" \
    --port "$PORT" --concurrency "$CONCURRENCY" --out "$OUT"
done

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true
echo "[run_pass] DONE -> $OUT"
