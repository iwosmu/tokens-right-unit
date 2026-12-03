#!/bin/bash
#SBATCH --job-name=p5-sched
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:45:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Independent-schedule serving replicates (Dec 2026, camera-ready;
# BUGS.md bug 4). The four-arm Latin square of job 5562514
# (slurm/p5_four.slurm) replayed ONE arrival schedule (seed 7) in all four
# replicates, so its replicate spread carries no schedule-to-schedule
# variance. This job runs TWO more complete 4x4 Latin squares in which every
# replicate has its own arrival seed and problem sequence (seeds 8-15);
# within a replicate all four arms replay the same schedule, exactly as
# before. harness/controller.py, the policy inputs (8k accuracy matrix,
# shipped 7B calibration grid, KV budget), rate, query count, SLO and server
# flags are those of job 5562514. Pre-registered in
# runs/p5_four_sched/PREANALYSIS.md before submission.
#
# Square s in {0,1}, GPU i in {0..3}: replicate 4s+i, seed 8+4s+i, arm order
# ORDERS[(i+2s) mod 4]. Square 1 shifts the order-to-GPU map by two, so each
# GPU sees two different orders. Servers are restarted between squares, so
# every replicate starts on a fresh server, as in job 5562514.
#
# SMOKE=1 (via slurm/smoke_1gpu.slurm): one GPU, one replicate, 6 queries,
# seed 99, output in runs/p5_four_sched_smoke. Not used in any analysis.
#
# Split layout (deviation note of 2026-12-01 in the pre-analysis): with
# SPLIT_REP=r (0..7) and slurm/split_1gpu.slurm the script runs replicate r
# alone on one GPU of a non-exclusive node: square r div 4, position r mod 4,
# so seed 8+r and arm order ORDERS[(r mod 4 + 2 (r div 4)) mod 4] are those
# of the whole-node layout. Eight such jobs replace this job.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

# Fail fast before the servers start (jobs 6167479, 6168811).
"${CUDA_HOME:-/nonexistent}/bin/nvcc" --version | tail -2 || { echo "FATAL: no nvcc at CUDA_HOME=${CUDA_HOME:-unset}"; exit 1; }
python -c "import deep_gemm" || { echo "FATAL: import deep_gemm failed"; exit 1; }
python -c "import sglang, httpx; print('sglang', sglang.__version__, 'httpx', httpx.__version__)" || { echo "FATAL: import sglang failed"; exit 1; }
echo "preflight ok: CUDA_HOME=$CUDA_HOME"

MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = 1 ]; then
  RUN=p5_four_sched_smoke; NGPU=1; SQUARES=(0); QUERIES="${QUERIES:-6}"; SEED_BASE=99
  REP_TIMEOUT=25m
else
  RUN=p5_four_sched; NGPU=4; SQUARES=(0 1); QUERIES=120; SEED_BASE=8
  REP_TIMEOUT=70m
fi
SPLIT_REP="${SPLIT_REP:-}"; I0=0
if [ -n "$SPLIT_REP" ]; then   # one replicate on one GPU
  NGPU=1; SQUARES=($((SPLIT_REP / 4))); I0=$((SPLIT_REP % 4))
  echo "split layout: replicate $SPLIT_REP (square ${SQUARES[0]}, position $I0)"
fi
RATE=0.15
OUT=runs/$RUN
mkdir -p "$OUT" logs
record_gpu_state "$OUT/gpu_state.$SLURM_JOB_ID.txt"
try_lock_clocks
ulimit -n 65536 || true

export CUDA_DEVICE_ORDER=PCI_BUS_ID

# --- provenance, recorded before any data exists --------------------------
PRE=runs/p5_four_sched/PREANALYSIS.md
[ -f "$PRE" ] || { echo "FATAL: $PRE missing"; exit 1; }
sha256sum "$PRE" harness/controller.py harness/datasets_io.py harness/extract.py \
  harness/energy_logger.py harness/__init__.py scripts/costmodel.py \
  scripts/rank_reversal_load.py scripts/p5_summary.py scripts/p5_schedule_level.py \
  slurm/p5_four_sched.slurm slurm/split_1gpu.slurm slurm/_common.sh \
  runs/h100_7b/math500.accmatrix.json runs/calib_h100_7b/calib.jsonl \
  > "$OUT/code_sha256.$SLURM_JOB_ID.txt" || { echo "FATAL: a file the job executes is missing"; exit 1; }
if [ -n "${EXPECT_PRE_SHA:-}" ]; then
  GOT="$(sha256sum "$PRE" | cut -d' ' -f1)"
  [ "$GOT" = "$EXPECT_PRE_SHA" ] || { echo "FATAL: PREANALYSIS sha256 $GOT != expected $EXPECT_PRE_SHA"; exit 1; }
  echo "pre-analysis sha256 verified: $GOT"
fi
echo "${GIT_COMMIT:-unknown}" > "$OUT/git.$SLURM_JOB_ID.txt"
python - > "$OUT/environment.$SLURM_JOB_ID.txt" <<'PYEOF'
import importlib.metadata as m
for d in sorted(m.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
    print(f'{d.metadata["Name"]}=={d.version}')
PYEOF
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit,driver_version \
  --format=csv > "$OUT/gpu_map.$SLURM_JOB_ID.csv"
echo "job=$SLURM_JOB_ID node=$SLURMD_NODENAME" >> "$OUT/gpu_map.$SLURM_JOB_ID.csv"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq "$NGPU" ] || { echo "FATAL: expected $NGPU GPUs, saw ${#GPU_UUIDS[@]}"; exit 1; }

# Cyclic Latin square on 4 arms, as in slurm/p5_four.slurm.
ORDERS=("static,static8,static32,controller" \
        "static8,static32,controller,static" \
        "static32,controller,static,static8" \
        "controller,static,static8,static32")

record_tenants() {   # how many jobs and GPUs the node holds (no user names)
  squeue -h -w "$SLURMD_NODENAME" -o "%T %b" 2>/dev/null | sort | uniq -c > "$1" || true
}
record_tenants "$OUT/node_tenants.start.$SLURM_JOB_ID.txt"

SERVER_PIDS=(); REP_PIDS=(); ENERGY_PID=""
cleanup() {
  for pid in "${REP_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  kill -TERM "${ENERGY_PID:-}" 2>/dev/null || true
  wait "${ENERGY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

python harness/energy_logger.py --out "$OUT/energy.$SLURM_JOB_ID.jsonl" &
ENERGY_PID=$!

run_square() {   # $1 = square index
  local s=$1 i P LOG ok t
  local -a PORTS=()
  SERVER_PIDS=(); REP_PIDS=()
  for ((i = 0; i < NGPU; i++)); do
    P=$((24000 + (SLURM_JOB_ID % 10000) + i * 37 + s * 151))
    PORTS+=("$P")
    TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.s$s.gpu$i" \
    TRITON_CACHE_DIR="$TMPDIR/triton.s$s.gpu$i" \
    CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" \
      python -m sglang.launch_server --model-path "$MODEL" --tp 1 \
        --mem-fraction-static 0.85 --cuda-graph-max-bs "${CUDA_GRAPH_BS:-64}" \
        --port "$P" --enable-metrics \
        > "$OUT/server.rep$((4 * s + i + I0)).$SLURM_JOB_ID.log" 2>&1 &
    SERVER_PIDS+=($!)
    echo "square $s: launched server gpu=$i uuid=${GPU_UUIDS[$i]} port=$P pid=${SERVER_PIDS[$i]}"
  done
  for ((i = 0; i < NGPU; i++)); do
    P="${PORTS[$i]}"; LOG="$OUT/server.rep$((4 * s + i + I0)).$SLURM_JOB_ID.log"; ok=0
    for t in $(seq 1 360); do
      if curl -sf "http://127.0.0.1:$P/health" >/dev/null 2>&1; then
        grep -q "address already in use" "$LOG" && { echo "FATAL: port $P bind failure"; return 1; }
        curl -s "http://127.0.0.1:$P/get_server_info" | grep -q "$MODEL" || \
          { echo "FATAL: server on :$P is not serving $MODEL"; return 1; }
        ok=1; break
      fi
      kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server gpu=$i died"; tail -40 "$LOG"; return 1; }
      sleep 5
    done
    [ "$ok" = 1 ] || { echo "FATAL: server gpu=$i never healthy"; tail -40 "$LOG"; return 1; }
    echo "square $s: server gpu=$i healthy on :$P"
  done
  sleep 15   # idle baseline on every GPU before the first arm

  for ((i = 0; i < NGPU; i++)); do
    local rep=$((4 * s + i + I0)) seed=$((SEED_BASE + 4 * s + i + I0))
    local order="${ORDERS[$(((i + I0 + 2 * s) % 4))]}"
    timeout --signal=TERM --kill-after=30s "$REP_TIMEOUT" \
      python -m harness.controller --port "${PORTS[$i]}" \
      --matrix-cache runs/h100_7b/math500.accmatrix.json \
      --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 \
      --rate "$RATE" --queries "$QUERIES" --arm all4 \
      --arm-order "$order" --seed "$seed" \
      --gpu-uuid "${GPU_UUIDS[$i]}" \
      --out "$OUT/serve.rep$rep.$SLURM_JOB_ID.jsonl" \
      > "$OUT/rep$rep.$SLURM_JOB_ID.log" 2>&1 &
    REP_PIDS+=($!)
    echo "square $s: launched replicate $rep seed=$seed order=$order on gpu=$i port=${PORTS[$i]}"
  done

  # supervise: a dead server or logger must not leave replicates measuring noise
  local alive=1 r=0 pid
  while [ "$alive" = 1 ]; do
    alive=0
    for pid in "${REP_PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    kill -0 "$ENERGY_PID" 2>/dev/null || { echo "FATAL: energy logger died"; r=1; break; }
    for ((i = 0; i < NGPU; i++)); do
      kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server gpu=$i died mid-run"; r=1; break 2; }
    done
    sleep 10
  done
  if [ "$r" -ne 0 ]; then
    for pid in "${REP_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  fi
  for pid in "${REP_PIDS[@]}"; do wait "$pid" || r=1; done
  sleep 5
  for pid in "${SERVER_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  SERVER_PIDS=(); REP_PIDS=()
  echo "square $s done rc=$r"
  return $r
}

rc=0
for s in "${SQUARES[@]}"; do
  if [ "$rc" = 0 ]; then
    run_square "$s" || rc=1
    sleep 30   # every GPU back to idle (and memory released) between squares
  else
    echo "skipping square $s: an earlier square failed"
  fi
done

kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true

tail -5 "$OUT/energy.$SLURM_JOB_ID.jsonl" | grep -q '"joules"' || \
  { echo "FATAL: energy logger wrote no footer"; rc=1; }
REPS=()
for s in "${SQUARES[@]}"; do for ((i = 0; i < NGPU; i++)); do REPS+=($((4 * s + i + I0))); done; done
for rep in "${REPS[@]}"; do
  grep -q P5_DONE "$OUT/rep$rep.$SLURM_JOB_ID.log" 2>/dev/null || \
    { echo "INCOMPLETE: replicate $rep"; rc=1; }
done

# Power-headroom check, as in slurm/p5_four.slurm.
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
    nz = {k: v for k, v in thr[i].items() if k not in (0, 1)}
    print(f"gpu{i}: plim_w={sorted(plim[i])} throttle_hist={dict(thr[i])} "
          f"nonbenign={nz}")
PYEOF

for rep in "${REPS[@]}"; do
  echo "=== replicate $rep ==="
  python scripts/p5_summary.py \
    --serve "$OUT/serve.rep$rep.$SLURM_JOB_ID.jsonl" \
    --energy "$OUT/energy.$SLURM_JOB_ID.jsonl" \
    > "$OUT/summary.rep$rep.$SLURM_JOB_ID.log" 2>&1 || rc=1
  tail -12 "$OUT/summary.rep$rep.$SLURM_JOB_ID.log"
done

record_tenants "$OUT/node_tenants.end.$SLURM_JOB_ID.txt"
echo "DONE $RUN rc=$rc reps=${REPS[*]} job=$SLURM_JOB_ID node=$SLURMD_NODENAME $(date +%FT%T%z)" \
  > "$OUT/DONE.rep$(IFS=_; echo "${REPS[*]}").$SLURM_JOB_ID.txt"
echo "DONE $RUN rc=$rc"
exit "$rc"
