#!/bin/bash
#SBATCH --job-name=occ-val
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=6:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Direct measurement of the regime map's occupancy axis. The node is exclusive
# and bills four GPUs either way, so each GPU carries one background-occupancy
# level concurrently: wall-clock is one shard, not four.
#
# TWO ROUNDS with a rotated b-to-GPU assignment. Without the rotation, "GPU 3"
# and "b=32" are the same variable and any per-GPU difference (cooling
# position, clock behaviour, silicon) is indistinguishable from an occupancy
# effect. Rotating costs nothing: it replaces two repeats with two rounds.
#
# GPUs are addressed by UUID, never by ordinal — CUDA ordinals and NVML
# indices are not guaranteed to correspond, and mismatching them would
# attribute every shard's power to the wrong GPU.

# NB: assign on its own line. `WORKDIR=x source ...` sets the variable only
# for the duration of the source call, and this script uses $WORKDIR after it.
WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

# Overridable per invocation, e.g. for the 1.5B boundary (predicted b~16):
#   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B,\
#     PRESET=1p5b,BLEVELS="0 8 16 32",TAG=1p5b slurm/occupancy_validate.slurm
MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
PRESET="${PRESET:-7b}"
TAG="${TAG:-7b}"
read -r -a B_IN <<< "${BLEVELS:-0 2 8 32}"
[ "${#B_IN[@]}" -eq 4 ] || { echo "FATAL: BLEVELS must name 4 levels"; exit 1; }
OUT=runs/occ_validate
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

# --- provenance: this run is not repeatable, so pin what produced it -------
export CUDA_DEVICE_ORDER=PCI_BUS_ID
git -C "$WORKDIR" rev-parse HEAD > "$OUT/git.$SLURM_JOB_ID.txt" 2>/dev/null || true
sha256sum harness/occupancy_validate.py slurm/occupancy_validate.slurm \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" 2>/dev/null || true
python -m pip freeze > "$OUT/environment.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME"; } >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 4 ] || { echo "FATAL: expected 4 GPUs, saw ${#GPU_UUIDS[@]}"; exit 1; }

PORTS=(); SERVER_PIDS=()
for i in 0 1 2 3; do
  P=$((21000 + (SLURM_JOB_ID % 10000) + i * 37))
  PORTS+=("$P")
  TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.gpu$i" \
  TRITON_CACHE_DIR="$TMPDIR/triton.gpu$i" \
  CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" \
    python -m sglang.launch_server --model-path "$MODEL" --tp 1 \
      --mem-fraction-static 0.85 --cuda-graph-max-bs "${CUDA_GRAPH_BS:-64}" \
      --port "$P" --enable-metrics \
      > "$OUT/server.gpu$i.$SLURM_JOB_ID.log" 2>&1 &
  SERVER_PIDS+=($!)
  echo "launched server gpu=$i uuid=${GPU_UUIDS[$i]} port=$P pid=${SERVER_PIDS[$i]}"
done

SHARD_PIDS=()
cleanup() {
  for pid in "${SHARD_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  kill -TERM "${ENERGY_PID:-}" 2>/dev/null || true
  wait "${ENERGY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

for i in 0 1 2 3; do
  P="${PORTS[$i]}"; LOG="$OUT/server.gpu$i.$SLURM_JOB_ID.log"; ok=0
  for t in $(seq 1 300); do
    if curl -sf "http://127.0.0.1:$P/health" >/dev/null 2>&1; then
      grep -q "address already in use" "$LOG" && { echo "FATAL: port $P bind failure"; exit 1; }
      curl -s "http://127.0.0.1:$P/get_server_info" | grep -q "$MODEL" || \
        { echo "FATAL: server on :$P is not serving $MODEL"; exit 1; }
      ok=1; break
    fi
    kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server gpu=$i died"; tail -40 "$LOG"; exit 1; }
    sleep 5
  done
  [ "$ok" = 1 ] || { echo "FATAL: server gpu=$i never healthy"; tail -40 "$LOG"; exit 1; }
  echo "server gpu=$i healthy on :$P"
done

python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
sleep 15   # clean pre-measurement baseline on every GPU

rc=0
# round 0: b-to-GPU as listed; round 1: rotated by two, so every b level is
# measured on two different physical GPUs
ROUND0=("${B_IN[0]}" "${B_IN[1]}" "${B_IN[2]}" "${B_IN[3]}")
# rotate by two so every level is measured on two different physical GPUs
ROUND1=("${B_IN[2]}" "${B_IN[3]}" "${B_IN[0]}" "${B_IN[1]}")

run_round() {   # $1=round index, $2..=b level per GPU
  local rnd=$1; shift
  local -a BS=("$@")
  SHARD_PIDS=()
  for i in 0 1 2 3; do
    local B="${BS[$i]}" P="${PORTS[$i]}"
    python -m harness.occupancy_validate --port "$P" --background "$B" \
      --gpu-uuid "${GPU_UUIDS[$i]}" --round "$rnd" \
      --problems "${PROBLEMS:-15}" --repeats 1 \
      --preset "$PRESET" \
      --out "$OUT/results.$TAG.r$rnd.b$B.$SLURM_JOB_ID.jsonl" \
      --trace "$OUT/trace.$TAG.r$rnd.b$B.$SLURM_JOB_ID.jsonl" \
      > "$OUT/shard.$TAG.r$rnd.b$B.$SLURM_JOB_ID.log" 2>&1 &
    SHARD_PIDS+=($!)
    echo "round $rnd: shard b=$B on gpu=$i port=$P pid=${SHARD_PIDS[$i]}"
  done
  # supervise: a dead server or logger must not leave shards measuring noise
  local alive=1
  while [ "$alive" = 1 ]; do
    alive=0
    for pid in "${SHARD_PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    kill -0 "$ENERGY_PID" 2>/dev/null || { echo "FATAL: energy logger died"; return 1; }
    for i in 0 1 2 3; do
      kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server gpu=$i died mid-round"; return 1; }
    done
    sleep 10
  done
  local r=0
  for pid in "${SHARD_PIDS[@]}"; do wait "$pid" || r=1; done
  return $r
}

run_round 0 "${ROUND0[@]}" || rc=1
if [ "$rc" = 0 ]; then
  sleep 30   # let every GPU return to idle between rounds
  run_round 1 "${ROUND1[@]}" || rc=1
else
  echo "skipping round 1: round 0 failed"
fi

sleep 5
kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true

# the logger writes a per-GPU integrated-energy footer on shutdown; without it
# the energy series is truncated and the run is not analysable
if ! tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"'; then
  echo "FATAL: energy logger wrote no footer — energy series incomplete"; rc=1
fi
for f in "$OUT"/results.$TAG.r*."$SLURM_JOB_ID".jsonl; do
  grep -q SHARD_DONE "$f" || { echo "INCOMPLETE: $f"; rc=1; }
done

echo "DONE occupancy_validate rc=$rc"
exit "$rc"
