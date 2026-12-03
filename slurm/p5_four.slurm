#!/bin/bash
#SBATCH --job-name=p5-four
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=03:30:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# FOUR-ARM serving experiment. Closes an audit finding: the reported run's
# policy table was built on math500.accmatrix.json (35 configs, L<=8192),
# while Table 1, both figures, the boundary analysis and the adaptive analysis
# all use math500.accmatrix_16k.json (42 configs, L<=16384). The two surfaces
# select DIFFERENT static configs, because acc(32,4096) straddles the hard
# 0.92 accuracy gate:
#
#     accmatrix.json      acc(32,4096)=0.9188  ->  table = (8,8192) everywhere
#                                                   except b=32 -> (64,4096)
#     accmatrix_16k.json  acc(32,4096)=0.9201  ->  table = (32,4096) at EVERY
#                                                   bucket b in {0,1,2,4,8,
#                                                   16,32,64}
#
# 0.13 accuracy points, against a surface whose own draw noise is 0.2-0.5
# points. So "the map's calibrated static choice beats the reactive
# controller" was resting on a coin flip, and the arm labelled the map's
# product was not what the paper's current surface recommends. Rather than
# re-scope the claim in prose we measure the other side of the coin.
#
# ARMS (all four on identical seeded Poisson draws and identical
# absolute-deadline schedules, so every contrast is paired per query):
#   static     (16,8192)  the default/unconsidered choice
#   static8    ( 8,8192)  the 8k surface's table choice  (the reported arm)
#   static32   (32,4096)  the 16k surface's table choice (NEW)
#   controller            reactive, on the 8k table, i.e. bit-identical to
#                         the controller already reported. NOTE we do not run
#                         a 16k-table controller: that table is (32,4096) at
#                         every bucket, so such a controller is by
#                         construction static32 and would burn a GPU-hour to
#                         re-measure an arm we already have. That degeneracy
#                         is itself the finding -- on the paper's current
#                         surface the map says do not condition on load.
#
# 4 GPUs x 4 replicates x 4 positions = a complete Latin square, so every arm
# occupies every position exactly once. The prior 3-arm run left one GPU idle
# for node power headroom; this one uses all four, so the energy logger's
# throttle/enforced-limit telemetry is CHECKED below rather than assumed --
# if the chassis capped anybody, the run says so instead of quietly
# reporting depressed Joules. Arms run sequentially WITHIN a replicate on one
# GPU, so the arm comparison stays internally controlled either way.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
OUT=runs/p5_four
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

export CUDA_DEVICE_ORDER=PCI_BUS_ID
sha256sum harness/controller.py slurm/p5_four.slurm \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" 2>/dev/null || true
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME" >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq 4 ] || { echo "FATAL: expected 4 GPUs"; exit 1; }

# Cyclic Latin square on 4 arms: each arm hits each position exactly once.
#   pos1: static     static8    static32   controller
#   pos2: static8    static32   controller static
#   pos3: static32   controller static     static8
#   pos4: controller static     static8    static32
ORDERS=("static,static8,static32,controller" \
        "static8,static32,controller,static" \
        "static32,controller,static,static8" \
        "controller,static,static8,static32")
SEEDS=(7 7 7 7)   # identical workload across replicates: only order changes

PORTS=(); SERVER_PIDS=()
for i in 0 1 2 3; do
  P=$((24000 + (SLURM_JOB_ID % 10000) + i * 37))
  PORTS+=("$P")
  TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.gpu$i" \
  TRITON_CACHE_DIR="$TMPDIR/triton.gpu$i" \
  CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" \
    python -m sglang.launch_server --model-path "$MODEL" --tp 1 \
      --mem-fraction-static 0.85 --cuda-graph-max-bs "${CUDA_GRAPH_BS:-64}" \
      --port "$P" --enable-metrics \
      > "$OUT/server.rep$i.$SLURM_JOB_ID.log" 2>&1 &
  SERVER_PIDS+=($!)
  echo "launched server rep=$i uuid=${GPU_UUIDS[$i]} port=$P pid=${SERVER_PIDS[$i]}"
done

REP_PIDS=()
cleanup() {
  for pid in "${REP_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  kill -TERM "${ENERGY_PID:-}" 2>/dev/null || true
  wait "${ENERGY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

for i in 0 1 2 3; do
  P="${PORTS[$i]}"; LOG="$OUT/server.rep$i.$SLURM_JOB_ID.log"; ok=0
  for t in $(seq 1 360); do
    if curl -sf "http://127.0.0.1:$P/health" >/dev/null 2>&1; then
      grep -q "address already in use" "$LOG" && { echo "FATAL: port $P bind failure"; exit 1; }
      curl -s "http://127.0.0.1:$P/get_server_info" | grep -q "$MODEL" || \
        { echo "FATAL: server on :$P is not serving $MODEL"; exit 1; }
      ok=1; break
    fi
    kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server rep=$i died"; tail -40 "$LOG"; exit 1; }
    sleep 5
  done
  [ "$ok" = 1 ] || { echo "FATAL: server rep=$i never healthy"; tail -40 "$LOG"; exit 1; }
  echo "server rep=$i healthy on :$P"
done

python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!
sleep 15

for i in 0 1 2 3; do
  P="${PORTS[$i]}"
  timeout --signal=TERM --kill-after=30s 150m \
    python -m harness.controller --port "$P" \
    --matrix-cache runs/h100_7b/math500.accmatrix.json \
    --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
    --rate "${RATE:-0.15}" --queries "${QUERIES:-120}" --arm all4 \
    --arm-order "${ORDERS[$i]}" --seed "${SEEDS[$i]}" \
    --gpu-uuid "${GPU_UUIDS[$i]}" \
    --out "$OUT/serve.rep$i.$SLURM_JOB_ID.jsonl" \
    > "$OUT/rep$i.$SLURM_JOB_ID.log" 2>&1 &
  REP_PIDS+=($!)
  echo "launched replicate $i order=${ORDERS[$i]} on gpu=$i port=$P"
done

# supervise so a dead server or logger cannot leave replicates measuring noise
alive=1; rc=0
while [ "$alive" = 1 ]; do
  alive=0
  for pid in "${REP_PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
  [ "$alive" = 0 ] && break
  kill -0 "$ENERGY_PID" 2>/dev/null || { echo "FATAL: energy logger died"; rc=1; break; }
  for i in 0 1 2 3; do
    kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server rep=$i died mid-run"; rc=1; break 2; }
  done
  sleep 10
done
if [ "$rc" -ne 0 ]; then
  for pid in "${REP_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
fi
for pid in "${REP_PIDS[@]}"; do wait "$pid" || rc=1; done

sleep 5
kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true

tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"' || \
  { echo "FATAL: energy logger wrote no footer"; rc=1; }
for i in 0 1 2 3; do
  grep -q P5_DONE "$OUT/rep$i.$SLURM_JOB_ID.log" 2>/dev/null || \
    { echo "INCOMPLETE: replicate $i"; rc=1; }
done

# Power-headroom check. Running all 4 GPUs can hit a chassis cap; a capped run
# reports LOWER Joules for reasons that have nothing to do with the arm. Report
# any nonzero throttle bitmask and the min enforced limit so the analysis knows
# whether absolute energy is trustworthy (arm CONTRASTS survive either way --
# arms are sequential within a GPU).
python - "$OUT/energy.$SLURM_JOB_ID.jsonl" <<'PYEOF' | tee "$OUT/throttle.$SLURM_JOB_ID.txt"
import json, sys
from collections import Counter
thr = [Counter() for _ in range(8)]
plim = [set() for _ in range(8)]
n = 0
for line in open(sys.argv[1]):
    r = json.loads(line)
    if r.get("type") != "sample":
        continue
    n += 1
    for i, g in enumerate(r["gpus"]):
        if "throttle" in g:
            thr[i][g["throttle"]] += 1
        if "plim_w" in g:
            plim[i].add(g["plim_w"])
print(f"samples={n}")
for i in range(8):
    if not thr[i] and not plim[i]:
        continue
    # bit 0 (GpuIdle) and bit 1 (SwPowerCap on some builds) are benign at idle;
    # print the raw histogram and let the analysis judge rather than filtering.
    nz = {k: v for k, v in thr[i].items() if k not in (0, 1)}
    print(f"gpu{i}: plim_w={sorted(plim[i])} throttle_hist={dict(thr[i])} "
          f"nonbenign={nz}")
PYEOF

for i in 0 1 2 3; do
  echo "=== replicate $i (order ${ORDERS[$i]}) ==="
  python scripts/p5_summary.py \
    --serve "$OUT/serve.rep$i.$SLURM_JOB_ID.jsonl" \
    --energy "$OUT/energy.$SLURM_JOB_ID.jsonl" \
    --gpu-uuid "${GPU_UUIDS[$i]}" \
    > "$OUT/summary.rep$i.$SLURM_JOB_ID.log" 2>&1 || rc=1
  tail -12 "$OUT/summary.rep$i.$SLURM_JOB_ID.log"
done

echo "DONE p5_four rc=$rc"
exit "$rc"
