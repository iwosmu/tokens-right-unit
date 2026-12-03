#!/usr/bin/env bash
# Runs ON the WCSS login node. Idempotent driver: finish cache move -> prefetch
# -> submit P1+P2 jobs. Pidfile-locked (pgrep self-match burned us thrice).
# State: ~/aaai27/autopilot.log · lock: ~/aaai27/autopilot.pid
cd ~/aaai27/repo
PIDFILE=~/aaai27/autopilot.pid

if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  echo "ALREADY_ARMED ($(cat "$PIDFILE"))"
  exit 0
fi

(
echo $BASHPID > "$PIDFILE"
exec >> ~/aaai27/autopilot.log 2>&1
echo "=== autopilot start $(date) pid $BASHPID ==="

# 1. wait for any in-flight cache move (anchored pattern cannot self-match)
while pgrep -f "^mv .*hf_cache" >/dev/null; do sleep 20; done

# 2. prefetch (resumes partial downloads; idempotent; full output kept)
bash slurm/setup_env.sh > ~/aaai27/setup_run.log 2>&1
if grep -q "SETUP COMPLETE" ~/aaai27/setup_run.log; then
  echo "prefetch complete"
else
  echo "AUTOPILOT_RETRY: prefetch failed — last lines:"
  tail -5 ~/aaai27/setup_run.log
  rm -f "$PIDFILE"
  exit 1
fi

# 3. submit jobs (skip any already queued/running by name)
mkdir -p logs
sub() {
  if squeue -u "$USER" -h -o %j | grep -qx "$1"; then echo "skip $1 (queued)"; return; fi
  sbatch --job-name="$1" "${@:2}" && echo "submitted $1"
}
DS="math500 aime gpqa_diamond"
sub gen-7b     --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=h100_7b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-1p5b   --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B,RUN=h100_1p5b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-14b    --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-14B,RUN=h100_14b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-qwen8b --export=ALL,MODEL=Qwen/Qwen3-8B,RUN=h100_qwen8b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub gen-32b    --gres=gpu:hopper:2 --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-32B,TP=2,RUN=h100_32b,DATASETS="$DS",N=64,MAXTOK=16384 slurm/gen_pass.slurm
sub calib-7b   --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=calib_h100_7b slurm/calibrate.slurm
echo "AUTOPILOT_DONE"
squeue -u "$USER" -o "%j %T %r" | head -10
rm -f "$PIDFILE"
) &
disown
echo "ARMED"
