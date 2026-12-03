#!/bin/bash
#SBATCH --job-name=split1
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# 1-GPU wrapper for the split layout of the camera-ready measurement jobs
# (Dec 2026; deviation notes in the PREANALYSIS.md of each run). It runs the
# body of a job script on one non-exclusive GPU. The target reads its split
# variables from the environment:
#   p5_four_sched.slurm     SPLIT_REP=<0..7>                    one replicate
#   calib_tail_mixed.slurm  SPLIT_ROLE=<cal7|cal15|mix7> SPLIT_RND=<0|1> SPLIT_GIDX=<0..3>
#   sbatch --job-name=p5s-r3 --time=01:25:00 \
#     --export=ALL,TARGET=p5_four_sched.slurm,SPLIT_REP=3,GIT_COMMIT=...,EXPECT_PRE_SHA=... \
#     slurm/split_1gpu.slurm
# With SMOKE=1 in the environment the target runs its smoke configuration on
# the same split code path.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
: "${TARGET:?set TARGET to a script name in slurm/}"
source "$WORKDIR/slurm/$TARGET"
