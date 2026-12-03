#!/bin/bash
#SBATCH --job-name=vllm-pair
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --exclude=r14-4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=06:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Second-engine replication of the headline pair (Oct 30: does the
# divergence survive on vLLM?). Same client, energy logger,
# prompts, sampling, b=0 protocol, preset hl3 and problems 50-499 as job
# 6170083 (SGLang), so every problem is a paired cross-engine comparison.
# Only the server changes: vLLM 0.31.0 in its own venv (VLLM_VENV), engine
# defaults except --gpu-memory-utilization 0.85 (matches SGLang's
# --mem-fraction-static 0.85). One round (time). SMOKE=1 runs 2 problems
# per GPU into runs/vllm_pair_smoke.
# Pre-registered in runs/vllm_pair/PREANALYSIS.md before submission.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

VLLM_VENV="${VLLM_VENV:-$HOME/aaai27/.venv-vllm}"
"$VLLM_VENV/bin/python" -c "import vllm; print('vllm', vllm.__version__)" \
  || { echo "FATAL: vllm import failed in $VLLM_VENV"; exit 1; }
echo "preflight ok"

MODEL="${MODEL:-deepseek-ai/DeepSeek-R1-Distill-Qwen-7B}"
OFFSETS=(50 163 276 388)       # block k = problems OFFSETS[k] .. +COUNTS[k]-1
COUNTS=(113 113 112 112)        # 450 problems, indices 50-499 (= job 6170083)
BLOCKS0=(0 1 2 3)
OUT=runs/vllm_pair
if [ "${SMOKE:-0}" = 1 ]; then COUNTS=(2 2 2 2); OUT=runs/vllm_pair_smoke; fi
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

export CUDA_DEVICE_ORDER=PCI_BUS_ID
git -C "$WORKDIR" rev-parse HEAD > "$OUT/git.$SLURM_JOB_ID.txt" 2>/dev/null || true
sha256sum harness/occupancy_validate.py slurm/vllm_pair.slurm \
  runs/vllm_pair/PREANALYSIS.md \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" 2>/dev/null || true
python -m pip freeze > "$OUT/environment.$SLURM_JOB_ID.txt" 2>/dev/null || true
"$VLLM_VENV/bin/python" -m pip freeze > "$OUT/environment_vllm.$SLURM_JOB_ID.txt" 2>/dev/null \
  || uv pip freeze --python "$VLLM_VENV/bin/python" > "$OUT/environment_vllm.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME"; } >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 4 ] || { echo "FATAL: expected 4 GPUs, saw ${#GPU_UUIDS[@]}"; exit 1; }

PORTS=(); SERVER_PIDS=()
for i in 0 1 2 3; do
  P=$((21000 + (SLURM_JOB_ID % 10000) + i * 37))
  PORTS+=("$P")
  # vLLM ships its own torch/CUDA libs: start it with the SGLang venv's
  # library path and CUDA module out of the way. FlashInfer's sampler would
  # load a CUDA-12 kernel that SGLang cached in the shared $HOME (job 6200586
  # died on libcudart.so.12); vLLM's PyTorch top-p/top-k sampler is used.
  env -u LD_LIBRARY_PATH -u CUDA_HOME -u VIRTUAL_ENV \
  PATH="$VLLM_VENV/bin:/usr/bin:/bin" \
  TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.gpu$i" \
  TRITON_CACHE_DIR="$TMPDIR/triton.gpu$i" \
  VLLM_CACHE_ROOT="$TMPDIR/vllm.gpu$i" \
  VLLM_USE_FLASHINFER_SAMPLER=0 \
  CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" \
    "$VLLM_VENV/bin/vllm" serve "$MODEL" --port "$P" --host 127.0.0.1 \
      --gpu-memory-utilization 0.85 \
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
  for t in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:$P/health" >/dev/null 2>&1; then
      grep -q "address already in use" "$LOG" && { echo "FATAL: port $P bind failure"; exit 1; }
      curl -s "http://127.0.0.1:$P/v1/models" | grep -q "$MODEL" || \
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
run_round() {   # $1=round index, $2..=problem block per GPU
  local rnd=$1; shift
  local -a GS=("$@")
  SHARD_PIDS=()
  for i in 0 1 2 3; do
    local K="${GS[$i]}" P="${PORTS[$i]}"
    local G="blk$K"
    python -m harness.occupancy_validate --port "$P" --background 0 \
      --engine vllm --model "$MODEL" --keep-text \
      --gpu-uuid "${GPU_UUIDS[$i]}" --round "$rnd" \
      --offset "${OFFSETS[$K]}" --problems "${COUNTS[$K]}" --repeats 1 \
      --preset hl3 \
      --out "$OUT/results.$G.r$rnd.$SLURM_JOB_ID.jsonl" \
      --trace "$OUT/trace.$G.r$rnd.$SLURM_JOB_ID.jsonl" \
      > "$OUT/shard.$G.r$rnd.$SLURM_JOB_ID.log" 2>&1 &
    SHARD_PIDS+=($!)
    echo "round $rnd: shard block=$K on gpu=$i port=$P pid=${SHARD_PIDS[$i]}"
  done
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

run_round 0 "${BLOCKS0[@]}" || rc=1

sleep 5
kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true

if ! tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"'; then
  echo "FATAL: energy logger wrote no footer — energy series incomplete"; rc=1
fi
for f in "$OUT"/results.*."$SLURM_JOB_ID".jsonl; do
  grep -q SHARD_DONE "$f" || { echo "INCOMPLETE: $f"; rc=1; }
done

echo "DONE vllm_pair rc=$rc"
exit "$rc"
