#!/bin/bash
#SBATCH --job-name=cost-val
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=8:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# End-to-end cost-model validation (audit gap 1). EXCLUSIVE node: energy
# measurements need single tenancy, same as calibration.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}" source "$HOME/aaai27/repo/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
OUT=runs/cost_validate
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks

launch_server "$MODEL" 1 0.85 "$OUT/server.$SLURM_JOB_ID.log"
ulimit -n 65536 || true
python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
trap 'kill -TERM $ENERGY_PID 2>/dev/null || true; wait $ENERGY_PID 2>/dev/null || true' EXIT

python -m harness.cost_validate --port "$PORT" --problems 15 \
  --out "$OUT/results.$SLURM_JOB_ID.jsonl"

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true
echo "DONE cost_validate"
