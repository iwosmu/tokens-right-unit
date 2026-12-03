#!/bin/bash
#SBATCH --job-name=calib-tail
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --account=YOUR_SLURM_ACCOUNT
#SBATCH --gres=gpu:hopper:4
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=02:30:00
#SBATCH --extra=FORCE_RM_TMPDIR
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

# Calibration tail (J1) and mixed-context batch power (J2), one exclusive
# 4xH100 node, two rounds (Dec 2026, camera-ready). Pre-registered in
# runs/calib_tail/PREANALYSIS.md and runs/mixed_context/PREANALYSIS.md.
#
# J1: the shipped H100 grids ran nominal batch >= 128 in waves of 100
#     requests (httpx pool cap, fixed in b962d8a) and their mean_w spans the
#     prefill. harness/calibrate_tail.py re-measures those rows for the 7B
#     and the 1.5B with the fixed client, with the old power window and a
#     decode-only window, plus anchor cells at batch 16 and 64.
# J2: harness/mixed_context.py measures step time and board power of
#     half-c1 / half-c2 batches against matched batches at the mean context.
#
# One role per GPU; round 1 rotates the roles by two GPUs, so every
# measurement exists on two physical GPUs:
#     round 0   gpu0 cal7   gpu1 cal15+mix15   gpu2 mix7   gpu3 mix7
#     round 1   gpu0 mix7   gpu1 mix7          gpu2 cal7   gpu3 cal15+mix15
# cal7/mix7 serve DeepSeek-R1-Distill-Qwen-7B, cal15/mix15 the 1.5B. Server
# flags are those of the shipped calibration (slurm/calibrate.slurm).
# Difference from the shipped calibration: there one GPU worked and three
# idled; here all four work. Board power is read per GPU by UUID, and the
# node-level energy log records throttle reasons and enforced limits.
#
# SMOKE=1 (via slurm/smoke_1gpu.slurm): one GPU, tiny cells, both models in
# turn, output in runs/{calib_tail,mixed_context}_smoke. Never analysed.

WORKDIR="${WORKDIR:-$HOME/aaai27/repo}"
source "$WORKDIR/slurm/_common.sh"

"${CUDA_HOME:-/nonexistent}/bin/nvcc" --version | tail -2 || { echo "FATAL: no nvcc at CUDA_HOME=${CUDA_HOME:-unset}"; exit 1; }
python -c "import deep_gemm" || { echo "FATAL: import deep_gemm failed"; exit 1; }
python -c "import sglang, httpx, transformers; print('sglang', sglang.__version__, 'httpx', httpx.__version__)" || { echo "FATAL: import sglang failed"; exit 1; }
python -c "import harness.calibrate_tail, harness.mixed_context" || { echo "FATAL: harness import failed"; exit 1; }
echo "preflight ok: CUDA_HOME=$CUDA_HOME"

M7=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
M15=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B
SMOKE="${SMOKE:-0}"
SFX=""; [ "$SMOKE" = 1 ] && SFX="_smoke"
OUT1=runs/calib_tail$SFX
OUT2=runs/mixed_context$SFX
mkdir -p "$OUT1" "$OUT2" logs
J=$SLURM_JOB_ID

if [ "$SMOKE" = 1 ]; then
  NGPU=1
  ROUNDS=("cal7" "mix7" "cal15")   # one GPU: three passes, every role once
  # SMOKE_CELLS_* / SMOKE_MIX_ARGS: a smoke may be pointed at cells with long
  # prefill passes and high concurrency (the transport defect of job 6481135)
  CELLS_7B="${SMOKE_CELLS_7B:-16:512:anchor 128:512:tail}"
  CELLS_15B="${SMOKE_CELLS_15B:-128:512:tail}"
  CAL_REPS=2; MIX_ARGS="${SMOKE_MIX_ARGS:---batches 8 --mean-ctx 2048 --spreads 1024:3072 --gen 512 --reps 2}"
  SHARD_TIMEOUT=12m
else
  NGPU=4
  ROUNDS=("cal7 cal15 mix7 mix7" "mix7 mix7 cal7 cal15")
  # every shipped-grid cell with batch >= 128 that the pipeline's KV filter
  # admits (batch*(ctx+gen) <= kv_budget, scripts/rank_reversal_load.py),
  # anchors at batch 16 and 64, and for the two 7B cells whose nominal batch
  # does not fit the KV pool at the prompts' real token count a feasible
  # batch (416 at 2048, 112 at 8192). Order: ctx ascending, batch ascending.
  CELLS_7B="16:512:anchor 64:512:anchor 128:512:tail 256:512:tail 512:512:tail \
16:2048:anchor 64:2048:anchor 128:2048:tail 256:2048:tail 416:2048:feasible 512:2048:tail \
16:8192:anchor 64:8192:anchor 112:8192:feasible 128:8192:tail"
  CELLS_15B="16:512:anchor 64:512:anchor 128:512:tail 256:512:tail 512:512:tail \
16:2048:anchor 64:2048:anchor 128:2048:tail 256:2048:tail 512:2048:tail \
16:8192:anchor 64:8192:anchor 128:8192:tail 256:8192:tail"
  CAL_REPS=5; MIX_ARGS="--batches 8 32 64 --mean-ctx 8192 --spreads 4096:12288 1024:15360 --gen 1024 --reps 10"
  SHARD_TIMEOUT="${SHARD_TIMEOUT:-65m}"   # per harness command; a split job may raise it
fi

# Split layout (deviation notes of 2026-12-01 in both pre-analyses): with
# SPLIT_ROLE, SPLIT_RND and SPLIT_GIDX and slurm/split_1gpu.slurm the script
# runs ONE shard of the whole-node layout alone on one GPU of a non-exclusive
# node. Round and GPU position keep the shard's seed and file label
# (r<rnd>.g<gidx>); the physical GPU is whichever SLURM allocates.
SPLIT_ROLE="${SPLIT_ROLE:-}"; G0=0
if [ -n "$SPLIT_ROLE" ]; then
  : "${SPLIT_RND:?set SPLIT_RND}" "${SPLIT_GIDX:?set SPLIT_GIDX}"
  NGPU=1; G0=$SPLIT_GIDX
  echo "split layout: role $SPLIT_ROLE round $SPLIT_RND position $SPLIT_GIDX"
fi

record_gpu_state "$OUT1/gpu_state.$J.txt"
try_lock_clocks
ulimit -n 65536 || true
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# --- provenance, recorded before any data exists --------------------------
PRE1=runs/calib_tail/PREANALYSIS.md
PRE2=runs/mixed_context/PREANALYSIS.md
sha256sum "$PRE1" "$PRE2" runs/calib_tail/predictions.insitu.json harness/calibrate_tail.py harness/mixed_context.py \
  harness/gpu_power.py harness/calibrate.py harness/occupancy_validate.py \
  harness/datasets_io.py harness/energy_logger.py harness/__init__.py \
  scripts/calib_tail_summary.py scripts/mixed_context_summary.py scripts/sglang_log.py \
  slurm/calib_tail_mixed.slurm slurm/split_1gpu.slurm slurm/_common.sh \
  > "$OUT1/code_sha256.$J.txt" || { echo "FATAL: a file the job executes is missing"; exit 1; }
for pair in "$PRE1:${EXPECT_PRE1_SHA:-}" "$PRE2:${EXPECT_PRE2_SHA:-}"; do
  f="${pair%%:*}"; want="${pair#*:}"
  if [ -n "$want" ]; then
    got="$(sha256sum "$f" | cut -d' ' -f1)"
    [ "$got" = "$want" ] || { echo "FATAL: $f sha256 $got != expected $want"; exit 1; }
    echo "pre-analysis sha256 verified: $f $got"
  fi
done
echo "${GIT_COMMIT:-unknown}" > "$OUT1/git.$J.txt"
date +"%Y-%m-%d %H:%M:%S %z" > "$OUT1/node_clock.$J.txt"
python - > "$OUT1/environment.$J.txt" <<'PYEOF'
import importlib.metadata as m
for d in sorted(m.distributions(), key=lambda d: (d.metadata["Name"] or "").lower()):
    print(f'{d.metadata["Name"]}=={d.version}')
PYEOF
nvidia-smi --query-gpu=index,uuid,pci.bus_id,name,power.limit,driver_version \
  --format=csv > "$OUT1/gpu_map.$J.csv"
echo "job=$J node=$SLURMD_NODENAME" >> "$OUT1/gpu_map.$J.csv"
cp "$OUT1/code_sha256.$J.txt" "$OUT1/git.$J.txt" "$OUT1/gpu_map.$J.csv" \
   "$OUT1/environment.$J.txt" "$OUT1/gpu_state.$J.txt" "$OUT1/node_clock.$J.txt" "$OUT2/"

mapfile -t GPU_UUIDS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
[ "${#GPU_UUIDS[@]}" -eq "$NGPU" ] || { echo "FATAL: expected $NGPU GPUs, saw ${#GPU_UUIDS[@]}"; exit 1; }

record_tenants() {   # how many jobs and GPUs the node holds (no user names)
  squeue -h -w "$SLURMD_NODENAME" -o "%T %b" 2>/dev/null | sort | uniq -c > "$1" || true
}
record_tenants "$OUT1/node_tenants.start.$J.txt"

SERVER_PIDS=(); SHARD_PIDS=(); ENERGY_PID=""
cleanup() {
  for pid in "${SHARD_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]:-}"; do kill -TERM "$pid" 2>/dev/null || true; done
  kill -TERM "${ENERGY_PID:-}" 2>/dev/null || true
  wait "${ENERGY_PID:-}" 2>/dev/null || true
}
trap cleanup EXIT

python harness/energy_logger.py --out "$OUT1/energy.$J.jsonl" &
ENERGY_PID=$!

shard() {   # $1=role $2=round $3=gpu index $4=port ; called in a background subshell
  local role=$1 rnd=$2 i=$3 P=$4 U="${GPU_UUIDS[$3]}" g=$(($3 + G0))
  local TMO="timeout --signal=TERM --kill-after=30s $SHARD_TIMEOUT"
  case "$role" in
    cal7)
      $TMO python -m harness.calibrate_tail --port "$P" --gpu-uuid "$U" \
        --cells $CELLS_7B --gen 256 --repeats "$CAL_REPS" --seed "$rnd" \
        --out "$OUT1/calib.7b.r$rnd.$J.jsonl" --power "$OUT1/power.7b.r$rnd.$J.jsonl" \
        --trace "$OUT1/metrics.7b.r$rnd.$J.jsonl" ;;
    cal15)
      $TMO python -m harness.calibrate_tail --port "$P" --gpu-uuid "$U" \
        --cells $CELLS_15B --gen 256 --repeats "$CAL_REPS" --seed "$rnd" \
        --out "$OUT1/calib.1p5b.r$rnd.$J.jsonl" --power "$OUT1/power.1p5b.r$rnd.$J.jsonl" \
        --trace "$OUT1/metrics.1p5b.r$rnd.$J.jsonl" \
      && $TMO python -m harness.mixed_context --port "$P" --gpu-uuid "$U" --model "$M15" \
        $MIX_ARGS --seed "$((100 + rnd))" \
        --out "$OUT2/mixed.1p5b.r$rnd.g$g.$J.jsonl" --power "$OUT2/power.1p5b.r$rnd.g$g.$J.jsonl" \
        --trace "$OUT2/metrics.1p5b.r$rnd.g$g.$J.jsonl" ;;
    mix7)
      $TMO python -m harness.mixed_context --port "$P" --gpu-uuid "$U" --model "$M7" \
        $MIX_ARGS --seed "$((10 * rnd + g))" \
        --out "$OUT2/mixed.7b.r$rnd.g$g.$J.jsonl" --power "$OUT2/power.7b.r$rnd.g$g.$J.jsonl" \
        --trace "$OUT2/metrics.7b.r$rnd.g$g.$J.jsonl" ;;
    *) echo "FATAL: unknown role $role"; return 1 ;;
  esac
}

run_round() {   # $1 = round index, $2.. = role per GPU
  local rnd=$1; shift
  local -a ROLES=("$@") PORTS=()
  local i P LOG ok t model
  SERVER_PIDS=(); SHARD_PIDS=()
  for ((i = 0; i < NGPU; i++)); do
    model="$M7"; [ "${ROLES[$i]}" = cal15 ] && model="$M15"
    P=$((22000 + (J % 10000) + i * 37 + rnd * 151))
    PORTS+=("$P")
    TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor.r$rnd.gpu$i" \
    TRITON_CACHE_DIR="$TMPDIR/triton.r$rnd.gpu$i" \
    CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" \
      python -m sglang.launch_server --model-path "$model" --tp 1 \
        --mem-fraction-static 0.85 --cuda-graph-max-bs "${CUDA_GRAPH_BS:-64}" \
        --port "$P" --enable-metrics \
        > "$OUT1/server.${ROLES[$i]}.r$rnd.g$((i + G0)).$J.log" 2>&1 &
    SERVER_PIDS+=($!)
    echo "round $rnd: launched ${ROLES[$i]} server gpu=$i uuid=${GPU_UUIDS[$i]} port=$P model=$model"
  done
  for ((i = 0; i < NGPU; i++)); do
    model="$M7"; [ "${ROLES[$i]}" = cal15 ] && model="$M15"
    P="${PORTS[$i]}"; LOG="$OUT1/server.${ROLES[$i]}.r$rnd.g$((i + G0)).$J.log"; ok=0
    for t in $(seq 1 360); do
      if curl -sf "http://127.0.0.1:$P/health" >/dev/null 2>&1; then
        grep -q "address already in use" "$LOG" && { echo "FATAL: port $P bind failure"; return 1; }
        curl -s "http://127.0.0.1:$P/get_server_info" | grep -q "$model" || \
          { echo "FATAL: server on :$P is not serving $model"; return 1; }
        ok=1; break
      fi
      kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server gpu=$i died"; tail -40 "$LOG"; return 1; }
      sleep 5
    done
    [ "$ok" = 1 ] || { echo "FATAL: server gpu=$i never healthy"; tail -40 "$LOG"; return 1; }
    echo "round $rnd: server gpu=$i healthy on :$P"
  done
  sleep 15
  for ((i = 0; i < NGPU; i++)); do
    ( shard "${ROLES[$i]}" "$rnd" "$i" "${PORTS[$i]}" ) \
      > "$OUT1/shard.${ROLES[$i]}.r$rnd.g$((i + G0)).$J.log" 2>&1 &
    SHARD_PIDS+=($!)
    echo "round $rnd: shard ${ROLES[$i]} on gpu=$i port=${PORTS[$i]}"
  done
  local alive=1 r=0 pid
  while [ "$alive" = 1 ]; do
    alive=0
    for pid in "${SHARD_PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && alive=1; done
    [ "$alive" = 0 ] && break
    kill -0 "$ENERGY_PID" 2>/dev/null || { echo "FATAL: energy logger died"; r=1; break; }
    for ((i = 0; i < NGPU; i++)); do
      kill -0 "${SERVER_PIDS[$i]}" 2>/dev/null || { echo "FATAL: server gpu=$i died mid-round"; r=1; break 2; }
    done
    sleep 10
  done
  if [ "$r" -ne 0 ]; then
    for pid in "${SHARD_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  fi
  for pid in "${SHARD_PIDS[@]}"; do wait "$pid" || r=1; done
  sleep 5
  for pid in "${SERVER_PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for pid in "${SERVER_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  SERVER_PIDS=(); SHARD_PIDS=()
  echo "round $rnd done rc=$r"
  return $r
}

rc=0
if [ -n "$SPLIT_ROLE" ]; then
  run_round "$SPLIT_RND" "$SPLIT_ROLE" || rc=1
else
  for rnd in "${!ROUNDS[@]}"; do
    read -r -a R <<< "${ROUNDS[$rnd]}"
    run_round "$rnd" "${R[@]}" || rc=1     # a failed round does not cancel the other
    sleep 30
  done
fi

kill -TERM "$ENERGY_PID" 2>/dev/null || true
wait "$ENERGY_PID" 2>/dev/null || true
tail -5 "$OUT1/energy.$J.jsonl" | grep -q '"joules"' || { echo "FATAL: energy logger wrote no footer"; rc=1; }
shopt -s nullglob
RESULT_FILES=("$OUT1"/calib.*."$J".jsonl "$OUT2"/mixed.*."$J".jsonl)
shopt -u nullglob
[ "${#RESULT_FILES[@]}" -gt 0 ] || { echo "MISSING: no result file of job $J"; rc=1; }
for f in "${RESULT_FILES[@]}"; do
  grep -q SHARD_DONE "$f" || { echo "INCOMPLETE: $f"; rc=1; }
done

# in-job copies of the pre-registered summaries (rerun locally after the pull)
python scripts/calib_tail_summary.py --dir "$OUT1" --job "$J" > "$OUT1/summary.$J.txt" 2>&1 || echo "WARN: calib_tail_summary failed"
python scripts/mixed_context_summary.py --dir "$OUT2" --job "$J" --server-dirs "$OUT2" "$OUT1" > "$OUT2/summary.$J.txt" 2>&1 || echo "WARN: mixed_context_summary failed"
tail -30 "$OUT2/summary.$J.txt" || true

record_tenants "$OUT1/node_tenants.end.$J.txt"
echo "DONE calib_tail_mixed rc=$rc role=${SPLIT_ROLE:-all} round=${SPLIT_RND:-all} position=${SPLIT_GIDX:-all} job=$J node=$SLURMD_NODENAME $(date +%FT%T%z)" \
  > "$OUT1/DONE.${SPLIT_ROLE:-all}.r${SPLIT_RND:-all}.g${SPLIT_GIDX:-all}.$J.txt"
echo "DONE calib_tail_mixed rc=$rc"
exit "$rc"
