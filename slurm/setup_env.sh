#!/usr/bin/env bash
# One-time setup on the cluster login node. Run from ~/aaai27/repo:
#   bash slurm/setup_env.sh
# Prereqs: HF token in ~/.cache/huggingface/token (GPQA is gated),
#          repo copied to ~/aaai27/repo.
set -euo pipefail

cd ~/aaai27
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install "sglang[all]" pynvml datasets httpx orjson transformers math-verify

# Prefetch models + datasets into the shared read-only cache (jobs run HF-offline)
# Cache lives on grant Lustre storage — home quota is 50GB, models are ~130GB
export HF_HOME=${SHARED_SCRATCH:?set to a shared scratch path}/aaai27/hf_cache
# xet backend hangs silently on the WCSS login node (observed Jul 10) — force plain HTTPS
export HF_HUB_DISABLE_XET=1
# relocating HF_HOME moves the expected token path with it (GPQA is gated)
mkdir -p "$HF_HOME"
[ -f ~/.cache/huggingface/token ] && cp -n ~/.cache/huggingface/token "$HF_HOME/token"
python - <<'EOF'
from huggingface_hub import snapshot_download
from datasets import load_dataset
for m in [
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-14B",
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "Qwen/Qwen3-8B",
    "deepseek-ai/DeepSeek-R1-Distill-Llama-8B",  # cross-family control (Llama base, same distill data)
    "Qwen/Qwen2.5-Math-PRM-7B",  # P4 BoN anti-strawman re-scoring (harness/rm_score.py)
]:
    print("model:", m); snapshot_download(m)
for d, cfg, split in [("HuggingFaceH4/MATH-500", None, "test"),
                      ("HuggingFaceH4/aime_2024", None, "train"),
                      ("yentinglin/aime_2025", None, "train"),
                      ("Idavidrein/gpqa", "gpqa_diamond", "train")]:
    print("dataset:", d); load_dataset(d, cfg, split=split)
print("PREFETCH OK")
EOF
mkdir -p ~/aaai27/repo/logs ~/aaai27/repo/runs
echo "SETUP COMPLETE — submit with: sbatch --export=ALL,MODEL=...,RUN=...,DATASETS=... slurm/gen_pass.slurm"
