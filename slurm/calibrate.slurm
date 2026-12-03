#!/bin/bash
#SBATCH --job-name=calibrate
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=06:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# P2 cost-model calibration — EXCLUSIVE node (clean power), one model per run:
#   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=calib_h100_7b slurm/calibrate.slurm
# NOTE: requests all 4 GPUs to guarantee sole tenancy; server uses GPU 0 only.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}" source "$HOME/aaai27/repo/slurm/_common.sh"

: "${MODEL:?}"; : "${RUN:?}"
TP="${TP:-1}"; OUT="runs/$RUN"; mkdir -p "$OUT" logs

record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
export CUDA_VISIBLE_DEVICES=0

launch_server "$MODEL" "$TP" "0.85" "$OUT/server.$SLURM_JOB_ID.log"
python -m harness.calibrate --port "$PORT" \
  --batches 1 2 4 8 16 32 64 128 256 512 \
  --contexts 512 2048 8192 32768 \
  --gen 256 --repeats 5 --out "$OUT"
echo "DONE $RUN"
