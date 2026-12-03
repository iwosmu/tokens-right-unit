#!/bin/bash
#SBATCH --job-name=p5-serve
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=6:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# P5 minimum-viable live-serving run: Poisson load, static-w16 vs live-state
# controller, total energy + latency + accuracy. EXCLUSIVE node (energy).

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}" source "$HOME/aaai27/repo/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
OUT=runs/p5
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks

launch_server "$MODEL" 1 0.85 "$OUT/server.$SLURM_JOB_ID.log"
ulimit -n 65536 || true
python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
trap 'kill -TERM $ENERGY_PID 2>/dev/null || true; wait $ENERGY_PID 2>/dev/null || true' EXIT

python -m harness.controller --port "$PORT" \
  --matrix-cache runs/h100_7b/math500.accmatrix.json \
  --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
  --rate "${RATE:-0.15}" --queries "${QUERIES:-120}" --arm all \
  --out "$OUT/serve.$SLURM_JOB_ID.jsonl"

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true
echo "DONE p5"
