#!/usr/bin/env bash
# Cron-driven resubmit watchdog — runs ON the WCSS login node, every 20 min:
#   */20 * * * * bash $HOME/aaai27/repo/slurm/watchdog.sh >> $HOME/aaai27/watchdog.log 2>&1
# P1 jobs need more than one 24h wall-clock window (qwen8b ~40h); sweep.py is
# resumable, so resubmitting by name after a wall kill continues where it died.
# A run is finished when gen_pass.slurm touches runs/$RUN/DONE — skip those.
# (One extra short server-launch per job is expected right after a job that
# predates the DONE marker completes: the resubmit no-ops the sweep, writes
# DONE, and the loop stops. Cheap, self-limiting.)
export PATH="/opt/slurm/current/bin:$PATH"
cd "$HOME/aaai27/repo" || exit 1
mkdir -p logs

DS="math500 aime gpqa_diamond"

sub() {  # $1=jobname $2=rundir, rest = sbatch args
  [ -f "runs/$2/DONE" ] && return 0
  # If squeue itself fails (slurmctld RPC flake), we CANNOT know the queue
  # state -- do NOT resubmit (Jul 14 incident: 3 concurrent gen-qwen8b after
  # resubmits during RPC failures). Missing a cycle is cheap; duplicates are not.
  Q=$(squeue -u "$USER" -h -o %j 2>/dev/null)
  if [ $? -ne 0 ]; then
    echo "$(date '+%F %T') squeue failed; skipping resubmit check for $1"
    return 0
  fi
  echo "$Q" | grep -qx "$1" && return 0
  sbatch --job-name="$1" "${@:3}" && echo "$(date '+%F %T') resubmitted $1"
}

sub gen-7b      h100_7b      --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=h100_7b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-1p5b    h100_1p5b    --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B,RUN=h100_1p5b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-14b     h100_14b     --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-14B,RUN=h100_14b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-qwen8b  h100_qwen8b  --export=ALL,MODEL=Qwen/Qwen3-8B,RUN=h100_qwen8b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-llama8b h100_llama8b --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Llama-8B,RUN=h100_llama8b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-32b     h100_32b     --gres=gpu:hopper:2 --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-32B,TP=2,RUN=h100_32b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
