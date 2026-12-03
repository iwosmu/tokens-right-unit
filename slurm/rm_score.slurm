#!/bin/bash
#SBATCH --job-name=rm-score
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# P4 BoN anti-strawman: PRM re-scoring of logged traces. Submit:
#   sbatch --export=ALL,SAMPLES=runs/h100_7b/math500.samples.jsonl,DATASET=math500,GENTOK=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,OUT=runs/h100_7b/math500.rm_scores.jsonl slurm/rm_score.slurm
# No sglang server involved — plain transformers forward passes.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}" source "$HOME/aaai27/repo/slurm/_common.sh"

: "${SAMPLES:?}"; : "${DATASET:?}"; : "${GENTOK:?}"; : "${OUT:?}"

record_gpu_state "$(dirname "$OUT")/gpu_state.rm.$SLURM_JOB_ID.txt"
python -m harness.rm_score --samples "$SAMPLES" --dataset "$DATASET" \
  --gen-tokenizer "$GENTOK" --lengths 16384 8192 --out "$OUT" \
  --batch-size "${BATCH:-16}"
