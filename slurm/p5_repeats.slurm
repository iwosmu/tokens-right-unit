#!/bin/bash
#SBATCH --job-name=p5-rep
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:45:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Replication of the three-arm serving experiment. Every review round objected
# that the reported run is a single run with a FIXED arm order (controller
# last, so thermal carryover counted against it). This runs three more
# replicates concurrently, each with a DIFFERENT arm order, to test whether the
# arm ranking survives both repetition and position.
#
# Three replicates on three GPUs, the fourth left idle for node power
# headroom. Within a replicate all three arms run sequentially on the SAME GPU
# with the same neighbours, so the arm comparison — the thing being tested —
# is internally controlled even if absolute energy shifts relative to the
# single-tenant canonical run. Absolute comparability to that run is checked
# afterwards, not assumed.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
OUT=runs/p5_repeats
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

export CUDA_DEVICE_ORDER=PCI_BUS_ID
git -C "$WORKDIR" rev-parse HEAD > "$OUT/git.$SLURM_JOB_ID.txt" 2>/dev/null || true
sha256sum harness/controller.py slurm/p5_repeats.slurm \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME" >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 4 ] || { echo "FATAL: expected 4 GPUs"; exit 1; }

# LATIN SQUARE: every arm occupies every position exactly once across the three
# replicates, and no replicate repeats the canonical order
# (static,static8,controller). Without balance, an arm that never sits in the
# hottest position keeps a systematic advantage.
#   pos1: controller static8   static
#   pos2: static8    static    controller
#   pos3: static     controller static8
ORDERS=("controller,static8,static" \
        "static8,static,controller" \
        "static,controller,static8")
SEEDS=(7 7 7)   # identical workload across replicates: only the order changes

PORTS=(); SERVER_PIDS=()
for i in 0 1 2; do
  P=$((23000 + (SLURM_JOB_ID % 10000) + i * 41))
  PORTS+=("$P")
  TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.gpu$i" \
  TRITON_CACHE_DIR="$TMPDIR/triton.gpu$i" \
  CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" \
    python -m sglang.launch_server --model-path "$MODEL" --tp 1 \
      --mem-fraction-static 0.85 --cuda-graph-max-bs "${CUDA_GRAPH_BS:-64}" \
      --port "$P" --enable-metrics \
      > "$OUT/server.rep$i.$SLURM_JOB_ID.log" 2>&1 &
  SERVER_PIDS+=($!)
  echo "launched server rep=$i uuid=${GPU_UUIDS[$i]} port=$P pid=${SERVER_PIDS[$i]}"
done

REP_PIDS=()
cleanup() {
  for pid in "${REP_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  kill -TERM "${ENERGY_PID:-}" 2>/dev/null || true
  wait "${ENERGY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

for i in 0 1 2; do
  P="${PORTS[$i]}"; LOG="$OUT/server.rep$i.$SLURM_JOB_ID.log"; ok=0
  for t in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$P/health" >/dev/null 2>&1; then
      grep -q "address already in use" "$LOG" && { echo "FATAL: port $P bind failure"; exit 1; }
      curl -s "http://127.0.0.1:$P/get_server_info" | grep -q "$MODEL" || \
        { echo "FATAL: server on :$P is not serving $MODEL"; exit 1; }
      ok=1; break
    fi
    kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server rep=$i died"; tail -40 "$LOG"; exit 1; }
    sleep 5
  done
  [ "$ok" = 1 ] || { echo "FATAL: server rep=$i never healthy"; tail -40 "$LOG"; exit 1; }
  echo "server rep=$i healthy on :$P"
done

python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
sleep 15

for i in 0 1 2; do
  P="${PORTS[$i]}"
  timeout --signal=TERM --kill-after=30s 100m \
    python -m harness.controller --port "$P" \
    --matrix-cache runs/h100_7b/math500.accmatrix.json \
    --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
    --rate "${RATE:-0.15}" --queries "${QUERIES:-120}" --arm all \
    --arm-order "${ORDERS[$i]}" --seed "${SEEDS[$i]}" \
    --gpu-uuid "${GPU_UUIDS[$i]}" \
    --out "$OUT/serve.rep$i.$SLURM_JOB_ID.jsonl" \
    > "$OUT/rep$i.$SLURM_JOB_ID.log" 2>&1 &
  REP_PIDS+=($!)
  echo "launched replicate $i order=${ORDERS[$i]} on gpu=$i port=$P"
done

# supervise so a dead server or logger cannot leave replicates measuring noise
alive=1; rc=0
while [ "$alive" = 1 ]; do
  alive=0
  for pid in "${REP_PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
  [ "$alive" = 0 ] && break
  kill -0 "$ENERGY_PID" 2>/dev/null || { echo "FATAL: energy logger died"; rc=1; break; }
  for i in 0 1 2; do
    kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server rep=$i died mid-run"; rc=1; break 2; }
  done
  sleep 10
done
# a dead server/logger must not leave replicates blocking on long HTTP waits
if [ "$rc" -ne 0 ]; then
  for pid in "${REP_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
fi
for pid in "${REP_PIDS[@]}"; do wait "$pid" || rc=1; done

sleep 5
kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true

tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"' || \
  { echo "FATAL: energy logger wrote no footer"; rc=1; }
for i in 0 1 2; do
  grep -q P5_DONE "$OUT/rep$i.$SLURM_JOB_ID.log" 2>/dev/null || \
    { echo "INCOMPLETE: replicate $i"; rc=1; }
done

for i in 0 1 2; do
  echo "=== replicate $i (order ${ORDERS[$i]}) ==="
  python scripts/p5_summary.py \
    --serve "$OUT/serve.rep$i.$SLURM_JOB_ID.jsonl" \
    --energy "$OUT/energy.$SLURM_JOB_ID.jsonl" \
    --gpu-uuid "${GPU_UUIDS[$i]}" \
    > "$OUT/summary.rep$i.$SLURM_JOB_ID.log" 2>&1 || rc=1
  tail -6 "$OUT/summary.rep$i.$SLURM_JOB_ID.log"
done

echo "DONE p5_repeats rc=$rc"
exit "$rc"
