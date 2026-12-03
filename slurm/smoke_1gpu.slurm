#!/bin/bash
#SBATCH --job-name=smoke1
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# 1-GPU smoke wrapper (Dec 2026, camera-ready runs). Runs the body of a
# full-node job script in its SMOKE mode on one non-exclusive GPU, so the
# pipeline is exercised end to end (CUDA module, engine start, harness,
# energy logger, summary) before a 4-GPU node is paid for:
#   sbatch --export=ALL,TARGET=p5_four_sched.slurm slurm/smoke_1gpu.slurm
# The target reads SMOKE=1, expects exactly one visible GPU and writes to
# runs/<run>_smoke. Smoke data is never used in an analysis.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
: "${TARGET:?set TARGET to a script name in slurm/}"
export SMOKE=1
source "$WORKDIR/slurm/$TARGET"
