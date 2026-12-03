#!/bin/bash
#SBATCH --job-name=gen-pass
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# P1 generation pass. Submit e.g.:
#   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=h100_7b,DATASETS="math500 aime gpqa_diamond",N=64,MAXTOK=16384 slurm/gen_pass.slurm
# 32B: add --gres=gpu:hopper:2 and TP=2 at submit time:
#   sbatch --gres=gpu:hopper:2 --export=ALL,MODEL=...-32B,TP=2,RUN=h100_32b,... slurm/gen_pass.slurm

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}" source "$HOME/aaai27/repo/slurm/_common.sh"

: "${MODEL:?}"; : "${RUN:?}"; : "${DATASETS:?}"
TP="${TP:-1}"; N="${N:-64}"; MAXTOK="${MAXTOK:-16384}"; MEM_FRAC="${MEM_FRAC:-0.85}"

OUT="runs/$RUN"; mkdir -p "$OUT" logs
echo "{\"model\":\"$MODEL\",\"n\":$N,\"maxtok\":$MAXTOK,\"tp\":$TP,\"job\":\"$SLURM_JOB_ID\"}" >> "$OUT/config.jsonl"
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"

launch_server "$MODEL" "$TP" "$MEM_FRAC" "$OUT/server.$SLURM_JOB_ID.log"
python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!

for DS in $DATASETS; do
  echo "=== $DS ==="
  python -m harness.sweep --dataset "$DS" --n "$N" --max-tokens "$MAXTOK" \
    --port "$PORT" --concurrency 128 --expect-model "$MODEL" --out "$OUT"
done

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true
touch "$OUT/DONE"  # watchdog.sh stops resubmitting once this exists
echo "DONE $RUN"
