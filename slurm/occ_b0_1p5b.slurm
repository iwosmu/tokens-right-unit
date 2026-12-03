#!/bin/bash
#SBATCH --job-name=occ-b0-1p5b
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=08:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# 1.5B sibling of the b=0 expansion (Jul 27): the three reported pairs at
# n=50 (they were n=15 in job 5560997, and the third pair is unresolved at
# BOTH scales — this run is what can resolve it at 1.5B). One non-exclusive
# GPU, one server, two sequential rounds on the SAME device: at b=0 there is
# no occupancy to rotate against, so the second round is a pure repeat that
# separates run-to-run noise from the pair contrasts.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
OUT=runs/occ_b0_expand
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.1p5b.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

git -C "$WORKDIR" rev-parse HEAD > "$OUT/git.1p5b.$SLURM_JOB_ID.txt" 2>/dev/null || true
sha256sum harness/occupancy_validate.py slurm/occ_b0_1p5b.slurm \
  > "$OUT/code_sha256.1p5b.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.1p5b.$SLURM_JOB_ID.csv"
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME"; } >> "$OUT/gpu_map.1p5b.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 1 ] || {
  echo "FATAL: expected exactly 1 visible GPU, saw ${#GPU_UUIDS[@]}: ${GPU_UUIDS[*]}"
  exit 1; }
MY_UUID="${GPU_UUIDS[0]}"

launch_server "$MODEL" 1 0.85 "$OUT/server.1p5b.$SLURM_JOB_ID.log"
python harness/energy_logger.py --out "$OUT/energy.1p5b.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
trap 'kill -TERM $ENERGY_PID 2>/dev/null || true; wait $ENERGY_PID 2>/dev/null || true' EXIT
sleep 15   # clean pre-measurement baseline

rc=0
for rnd in 0 1; do
  python -m harness.occupancy_validate --port "$PORT" --background 0 \
    --gpu-uuid "$MY_UUID" --round "$rnd" \
    --problems "${PROBLEMS:-50}" --repeats 1 \
    --preset 1p5b \
    --out "$OUT/results.1p5b.r$rnd.$SLURM_JOB_ID.jsonl" \
    --trace "$OUT/trace.1p5b.r$rnd.$SLURM_JOB_ID.jsonl" \
    > "$OUT/shard.1p5b.r$rnd.$SLURM_JOB_ID.log" 2>&1 || { rc=1; break; }
  sleep 30   # idle gap between rounds
done

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true
if ! tail -5 "$OUT/energy.1p5b.$SLURM_JOB_ID.jsonl" | grep -q '"joules"'; then
  echo "FATAL: energy logger wrote no footer — energy series incomplete"; rc=1
fi
for f in "$OUT"/results.1p5b.r*."$SLURM_JOB_ID".jsonl; do
  grep -q SHARD_DONE "$f" || { echo "INCOMPLETE: $f"; rc=1; }
done
echo "DONE occ_b0_1p5b rc=$rc"
exit "$rc"
