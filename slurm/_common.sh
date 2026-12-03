#!/usr/bin/env bash
# Shared logic for WCSS lem-gpu jobs. Source from .slurm scripts:
#   WORKDIR=/home/$USER/aaai27/repo source "$WORKDIR/slurm/_common.sh"
set -euo pipefail

: "${WORKDIR:?set WORKDIR to the repo path before sourcing}"
VENV="${VENV:-$HOME/aaai27/.venv}"

# --- validation before anything expensive ---
[ -d "$WORKDIR/harness" ] || { echo "FATAL: $WORKDIR/harness missing (rsync the repo?)"; exit 1; }
[ -x "$VENV/bin/python" ] || { echo "FATAL: venv missing at $VENV (run slurm/setup_env.sh on login node)"; exit 1; }

# --- cache isolation (WCSS shares $HOME across nodes/jobs) ---
# Models/datasets: shared READ-ONLY prefetched cache (setup_env.sh downloads once).
# Volatile caches (pip, torch inductor, triton): per-job in $TMPDIR.
export HF_HOME=${SHARED_SCRATCH:?set to a shared scratch path}/aaai27/hf_cache  # hard-set: --export=ALL must not override
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PIP_CACHE_DIR="$TMPDIR/pip" XDG_CACHE_HOME="$TMPDIR/cache"
export TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor" TRITON_CACHE_DIR="$TMPDIR/triton"
mkdir -p "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

source "$VENV/bin/activate"
cd "$WORKDIR"

# sgl-kernel JIT compiles against the node's system CUDA (13) but dlopen can't
# find libcudart.so.13 without this (killed the second wave of gen jobs, Jul 10).
# tvm-ffi also ignores XDG_CACHE_HOME → stale cross-env .so poison in shared
# $HOME; purge is handled at submit time, belt here for the loader path.
for d in /usr/local/cuda/lib64 /usr/local/cuda-13*/lib64 /usr/lib/x86_64-linux-gnu \
         "$VENV"/lib/python3.12/site-packages/nvidia/cuda_runtime/lib; do
  [ -d "$d" ] && export LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
done

# sglang imports deep_gemm at startup, and deep_gemm asserts a CUDA_HOME: env,
# else `which nvcc`, else /usr/local/cuda. Node r14-4 had none of them and all
# four servers died at import (job 6167479, Oct 26). Set it when we can.
# Since Oct 2026 the Lem nodes (AlmaLinux 9.8) have no /usr/local/cuda; CUDA
# comes from environment modules (probe job 6170053). SGLang's JIT kernels
# call $CUDA_HOME/bin/nvcc during CUDA-graph capture (job 6168811), so load
# the toolkit that matches torch/sgl-kernel (cu128).
if [ -z "${CUDA_HOME:-}" ] && [ -f /etc/profile.d/modules.sh ]; then
  set +u; source /etc/profile.d/modules.sh
  module load CUDA/12.8.0 >/dev/null 2>&1 || echo "WARN: module load CUDA/12.8.0 failed"
  set -u
  NVCC="$(command -v nvcc || true)"
  [ -n "$NVCC" ] && export CUDA_HOME="$(dirname "$(dirname "$NVCC")")"
fi
if [ -z "${CUDA_HOME:-}" ]; then
  # last resort: the venv's pip CUDA runtime; enough for the import (bf16
  # models never JIT a DeepGEMM kernel)
  for d in /usr/local/cuda /usr/local/cuda-13* \
           "$VENV"/lib/python3.12/site-packages/nvidia/cuda_runtime; do
    [ -d "$d" ] && { export CUDA_HOME="$d"; break; }
  done
fi
echo "CUDA_HOME=${CUDA_HOME:-<unset>} node=${SLURMD_NODENAME:-?}"

# UNIQUE port per job: compute nodes are SHARED and jobs see one network
# namespace — fixed port 30000 caused cross-job server collisions on Jul 11
# (h100_1p5b actually served by the 7B server, h100_qwen8b by 14B, the L-regrid
# by llama8b). Never use a fixed port on this cluster.
PORT="${PORT:-$((20000 + ${SLURM_JOB_ID:-$$} % 20000))}"

launch_server() {  # $1=model $2=tp $3=mem_frac $4=logfile
  # cuda-graph-max-bs: default 256 OOMs during capture with a large KV pool
  # (~11GB headroom insufficient — killed all 5 gen jobs on Jul 10). 64 suffices.
  python -m sglang.launch_server --model-path "$1" --tp "$2" \
    --mem-fraction-static "$3" --cuda-graph-max-bs "${CUDA_GRAPH_BS:-64}" \
    --port "$PORT" --enable-metrics > "$4" 2>&1 &
  SERVER_PID=$!
  trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
  for i in $(seq 1 240); do
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
      # a failed bind leaves our engine alive while a FOREIGN server owns the
      # port — PID liveness is insufficient. Assert no bind error + identity.
      grep -q "address already in use" "$4" && \
        { echo "FATAL: port $PORT bind failure (foreign server owns it)"; exit 1; }
      curl -s "http://127.0.0.1:$PORT/get_server_info" | grep -q "$1" || \
        { echo "FATAL: server on :$PORT is not serving $1"; exit 1; }
      return 0
    fi
    kill -0 $SERVER_PID 2>/dev/null || { echo "FATAL: server died"; tail -40 "$4"; exit 1; }
    sleep 5
  done
  echo "FATAL: server never became healthy"; tail -40 "$4"; exit 1
}

record_gpu_state() {  # $1=outfile — provenance for every measurement job
  { nvidia-smi --query-gpu=name,driver_version,power.max_limit,clocks.sm,clocks.mem --format=csv
    nvidia-smi -q -d CLOCK | grep -A2 "Clocks Event Reasons" || true
  } > "$1" 2>&1
}

try_lock_clocks() {  # best-effort; usually needs root on shared clusters
  if nvidia-smi -lgc 1980,1980 >/dev/null 2>&1; then
    echo "clocks locked to 1980 MHz"
  else
    echo "WARN: cannot lock clocks (no root) — recording actual clocks instead; report in paper"
  fi
}
