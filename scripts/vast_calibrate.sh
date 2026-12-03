#!/usr/bin/env bash
# Portable cost-model calibration for rented GPUs (vast.ai / RunPod) — no SLURM.
#
# Local-side flow (from the repo root, INSTANCE=root@host -p PORT from vast):
#   1. rsync -az -e "ssh -p $PORT" --exclude .git --exclude runs --exclude .venv \
#        ./ root@$HOST:~/aaai27/
#   2. ssh -p $PORT root@$HOST 'cd ~/aaai27 && PILOT=1 bash scripts/vast_calibrate.sh'
#      -> sanity-check the printed TELEMETRY block + pilot rows BEFORE paying for
#         the full run (power readings nonzero and plausible? clocks stable?)
#   3. ssh -p $PORT root@$HOST 'cd ~/aaai27 && RUN=calib_4090d bash scripts/vast_calibrate.sh'
#   4. rsync -az -e "ssh -p $PORT" root@$HOST:~/aaai27/runs/ runs/
#
# Env knobs: RUN (output dir name, default calib_rental) · MODELS · BATCHES ·
#   CONTEXTS · PILOT=1 (tiny grid + telemetry check, ~10 min) · PORT (default 30000)
#
# Caveat for big grid points: if the KV cache can't hold batch×ctx, sglang QUEUES
# requests and the measured rate silently reflects a smaller effective batch.
# After the run, grep the server log for "#queue-req" — drop any (batch, ctx)
# point that queued. Default grids below are sized to avoid this.
set -euo pipefail
cd "$(dirname "$0")/.."

PORT="${PORT:-30000}"
RUN="${RUN:-calib_rental}"
OUT="runs/$RUN"
mkdir -p "$OUT"

echo "=== TELEMETRY CHECK ==="
nvidia-smi --query-gpu=name,memory.total,power.draw,power.limit,clocks.sm,clocks.max.sm \
  --format=csv | tee "$OUT/gpu_telemetry.txt"
PWR=$(nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits | head -1)
python3 -c "
p = float('$PWR')
assert p > 5, f'power.draw={p}W — NVML power telemetry looks broken on this host, ABORT and pick another listing'
print(f'power telemetry OK ({p} W idle-ish)')"
# clock lock: usually refused on rentals; record either way (paper reports measured clocks)
if nvidia-smi -lgc "$(nvidia-smi --query-gpu=clocks.max.sm --format=csv,noheader,nounits | head -1)" 2>/dev/null; then
  echo "clocks LOCKED" | tee "$OUT/clock_state.txt"
else
  echo "clock lock unavailable — recording clocks instead" | tee "$OUT/clock_state.txt"
fi
nvidia-smi -q -d POWER,CLOCK > "$OUT/gpu_state.pre.txt"

echo "=== ENV ==="
# sgl_kernel dlopens libnuma; absent from slim pytorch docker images
ldconfig -p | grep -q libnuma || (apt-get update -q && apt-get install -y -q libnuma1)
command -v uv >/dev/null || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate
python -c "import sglang" 2>/dev/null || uv pip install "sglang[all]" pynvml httpx

VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
if [ "${PILOT:-0}" = "1" ]; then
  MODELS="${MODELS:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B}"
  BATCHES="${BATCHES:-1 8}"; CONTEXTS="${CONTEXTS:-512}"; GEN=128; REPEATS=2; IDLE=15
elif [ "$VRAM_MB" -ge 60000 ]; then  # A100/H100 80GB class
  MODELS="${MODELS:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
  BATCHES="${BATCHES:-1 2 4 8 16 32 64 128 256}"; CONTEXTS="${CONTEXTS:-512 2048 8192 32768}"
  GEN=256; REPEATS=5; IDLE=30
else                                  # 24GB class (desktop 4090)
  MODELS="${MODELS:-deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
  BATCHES="${BATCHES:-1 2 4 8 16 32 64}"; CONTEXTS="${CONTEXTS:-512 2048 8192}"
  GEN=256; REPEATS=5; IDLE=30
fi
echo "grid: batches=[$BATCHES] contexts=[$CONTEXTS] models=[$MODELS]"

for MODEL in $MODELS; do
  TAG=$(basename "$MODEL" | tr '[:upper:]' '[:lower:]' | tr -c 'a-z0-9' '_')
  echo "=== $MODEL ==="
  python -m sglang.launch_server --model-path "$MODEL" --mem-fraction-static 0.85 \
    --cuda-graph-max-bs 64 --port "$PORT" > "$OUT/server.$TAG.log" 2>&1 &
  SERVER=$!
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
    sleep 5
    kill -0 $SERVER 2>/dev/null || { echo "server died — see $OUT/server.$TAG.log"; exit 1; }
  done
  python -m harness.calibrate --port "$PORT" --batches $BATCHES --contexts $CONTEXTS \
    --gen $GEN --repeats $REPEATS --idle-s $IDLE --out "$OUT.$TAG"
  kill $SERVER; wait $SERVER 2>/dev/null || true
  grep -qE "#queue-req: [1-9]" "$OUT/server.$TAG.log" 2>/dev/null && \
    echo "WARNING: server queued requests — inspect $OUT/server.$TAG.log, drop affected points" || true
done
nvidia-smi -q -d POWER,CLOCK > "$OUT/gpu_state.post.txt"
echo "DONE — pull with: rsync -az -e \"ssh -p <PORT>\" root@<HOST>:~/aaai27/runs/ runs/"
