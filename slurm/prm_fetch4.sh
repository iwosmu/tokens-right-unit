#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -J prm-fetch4
#SBATCH -t 12:00:00
#SBATCH -c 8
#SBATCH --mem=16G
#SBATCH -o logs/prm-fetch4-%j.out
#SBATCH --chdir=${REPO_DIR:?set to your clone}
export HF_HOME=${SHARED_SCRATCH:?set to a shared scratch path}/aaai27/hf_cache
export PYTHONUNBUFFERED=1
export HF_HUB_DOWNLOAD_TIMEOUT=30
echo "=== egress diagnostics $(date) ==="
curl -sS -m 20 -o /dev/null -w "hf api: %{http_code} in %{time_total}s\n" https://huggingface.co/api/models/Qwen/Qwen2.5-Math-PRM-7B || echo "hf api FAILED"
curl -sS -m 60 -o /dev/null -w "cdn 10MB: %{http_code} at %{speed_download} B/s\n" -r 0-10485760 https://huggingface.co/Qwen/Qwen2.5-Math-PRM-7B/resolve/main/model-00001-of-00004.safetensors || echo "cdn FAILED"
echo "=== snapshot_download $(date) ==="
source ~/aaai27/.venv/bin/activate
python -u -c "
from huggingface_hub import snapshot_download
snapshot_download(\"Qwen/Qwen2.5-Math-PRM-7B\", max_workers=8)
print(\"ok\")
" && echo PRM_PREFETCH_DONE >> ~/aaai27/prm_prefetch.log && echo PRM_FETCH4_OK
echo "=== end $(date) rc=$? ==="
