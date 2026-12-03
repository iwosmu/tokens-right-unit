#!/bin/bash
#SBATCH --job-name=p5-four1
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=01:45:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Single-GPU sibling of p5_four.slurm. Same purpose -- add the fourth arm
# static32 = (32,4096), the choice the L<=16384 accuracy surface makes, which
# the reported three-arm run never tested because its policy table was built
# on the superseded L<=8192 surface (see BUGS.md).
#
# WHY A SECOND JOB. The 4-GPU exclusive sibling sat in the queue with an
# estimated start two days out, which is past the submission deadline. This
# variant asks for ONE non-exclusive GPU, which schedules into node gaps.
#
# WHAT IS AND IS NOT COMPARABLE. The canonical three-arm run (job 5554100)
# allocated an exclusive 4-GPU node but served on ONE GPU, leaving three idle.
# This job serves on one GPU of a SHARED node, so co-tenant work may sit in the
# same chassis. NVML board power is per-GPU and this run pins its own device by
# UUID, so the reading is still this GPU's. What weakens is absolute energy
# comparability against 5554100; what does NOT weaken is the arm comparison,
# because all four arms run sequentially on the same GPU under the same
# neighbours. The arm contrast is the thing under test. Throttle reasons and
# the enforced power limit are recorded per sample and checked below, so a
# capped run reports itself instead of quietly returning depressed Joules.
#
# One replicate, so no Latin square: the arm order is stated and fixed, and
# order effects were already probed by the three-arm replicates (job 5561057).

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
OUT=runs/p5_four
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

export CUDA_DEVICE_ORDER=PCI_BUS_ID
sha256sum harness/controller.py slurm/p5_four_1gpu.slurm \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME" >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

# Under SLURM's device cgroup nvidia-smi lists only the allocated GPU, so both
# the server and the energy logger see the same single device. Assert that
# rather than assume it: if more than one is visible, the logger's series index
# and the served device could diverge and the energy would be misattributed.
mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 1 ] || {
  echo "FATAL: expected exactly 1 visible GPU, saw ${#GPU_UUIDS[@]}: ${GPU_UUIDS[*]}"
  exit 1; }
MY_UUID="${GPU_UUIDS[0]}"
echo "serving on $MY_UUID (node $SLURMD_NODENAME)"

# launch_server uses the global $PORT set by _common.sh, exports SERVER_PID,
# waits for health, asserts the port was not stolen and that the right model is
# being served, and exits on failure. It also installs its own EXIT trap, so our
# fuller cleanup trap must be installed AFTER it returns or it would be clobbered.
launch_server "$MODEL" 1 0.85 "$OUT/server.$SLURM_JOB_ID.log"
echo "server healthy on :$PORT"

cleanup() {
  kill -TERM "${CTRL_PID:-}" 2>/dev/null || true
  kill -TERM "${SERVER_PID:-}" 2>/dev/null || true
  kill -TERM "${ENERGY_PID:-}" 2>/dev/null || true
  wait "${ENERGY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
sleep 15

rc=0
timeout --signal=TERM --kill-after=30s 95m \
  python -m harness.controller --port "$PORT" \
  --matrix-cache runs/h100_7b/math500.accmatrix.json \
  --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
  --rate "${RATE:-0.15}" --queries "${QUERIES:-120}" --arm all4 \
  --arm-order "${ORDER:-static,static8,static32,controller}" \
  --seed "${SEED:-7}" --gpu-uuid "$MY_UUID" \
  --out "$OUT/serve.$SLURM_JOB_ID.jsonl" \
  > "$OUT/ctrl.$SLURM_JOB_ID.log" 2>&1 &
CTRL_PID=$!

while kill -0 "$CTRL_PID" 2>/dev/null; do
  kill -0 "$ENERGY_PID" 2>/dev/null || { echo "FATAL: energy logger died"; rc=1; break; }
  kill -0 "${SERVER_PID:-1}" 2>/dev/null || { echo "FATAL: server died mid-run"; rc=1; break; }
  sleep 10
done
if [ "$rc" -ne 0 ]; then kill -TERM "$CTRL_PID" 2>/dev/null || true; fi
wait "$CTRL_PID" || rc=1

sleep 5
kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true

tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"' || \
  { echo "FATAL: energy logger wrote no footer"; rc=1; }
grep -q P5_DONE "$OUT/ctrl.$SLURM_JOB_ID.log" 2>/dev/null || \
  { echo "INCOMPLETE: controller did not finish all arms"; rc=1; }

python - "$OUT/energy.$SLURM_JOB_ID.jsonl" <<'PYEOF' | tee "$OUT/throttle.$SLURM_JOB_ID.txt"
import json, sys
from collections import Counter
thr, plim, n = Counter(), set(), 0
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("type") != "sample":
        continue
    n += 1
    g = r["gpus"][0]
    if "throttle" in g:
        thr[g["throttle"]] += 1
    if "plim_w" in g:
        plim.add(g["plim_w"])
print(f"samples={n} plim_w={sorted(plim)} throttle_hist={dict(thr)}")
print("nonbenign=", {k: v for k, v in thr.items() if k not in (0, 1)})
PYEOF

python scripts/p5_summary.py \
  --serve "$OUT/serve.$SLURM_JOB_ID.jsonl" \
  --energy "$OUT/energy.$SLURM_JOB_ID.jsonl" \
  --gpu-uuid "$MY_UUID" \
  > "$OUT/summary.$SLURM_JOB_ID.log" 2>&1 || rc=1
cat "$OUT/summary.$SLURM_JOB_ID.log"

echo "DONE p5_four_1gpu rc=$rc"
exit "$rc"
