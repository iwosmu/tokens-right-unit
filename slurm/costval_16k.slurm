#!/bin/bash
#SBATCH --job-name=costval16k
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=06:00:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Cost-model validation extended to the L<=16384 configs (Jul 27). Job
# 5554099 validated 15 configs, all L<=8192; the 16k rows of Table 1 have
# been priced by a model checked only below their cap. Same protocol
# (n=15 problems, 8 s settle between windows), new config list.
#
# ONE non-exclusive GPU on a possibly shared node: absolute energy carries
# the same caveat as p5_four_1gpu (per-GPU NVML is still ours by UUID, but
# chassis co-tenancy is possible and is recorded, not assumed away). The
# wall-clock side — where the validation actually bites — is unaffected:
# the server and its queries own this GPU alone.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
OUT=runs/cost_validate
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

git -C "$WORKDIR" rev-parse HEAD > "$OUT/git.$SLURM_JOB_ID.txt" 2>/dev/null || true
sha256sum harness/cost_validate.py slurm/costval_16k.slurm \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
{ echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME"; } >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 1 ] || {
  echo "FATAL: expected exactly 1 visible GPU, saw ${#GPU_UUIDS[@]}: ${GPU_UUIDS[*]}"
  exit 1; }

launch_server "$MODEL" 1 0.85 "$OUT/server.$SLURM_JOB_ID.log"
python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
trap 'kill -TERM $ENERGY_PID 2>/dev/null || true; wait $ENERGY_PID 2>/dev/null || true' EXIT
sleep 15   # clean pre-measurement baseline

python -m harness.cost_validate --port "$PORT" --problems 15 \
  --config-set 16k \
  --out "$OUT/results.16k.$SLURM_JOB_ID.jsonl"

kill -TERM $ENERGY_PID; wait $ENERGY_PID 2>/dev/null || true
if ! tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"'; then
  echo "FATAL: energy logger wrote no footer — energy series incomplete"; exit 1
fi
echo "DONE costval_16k"
