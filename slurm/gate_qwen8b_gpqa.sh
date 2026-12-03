#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -J gate-qwen8b-gpqa
#SBATCH -t 2:00:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -o logs/gate-qwen8b-gpqa-%j.out
#SBATCH --chdir=${REPO_DIR:?set to your clone}
export HF_HOME=${SHARED_SCRATCH:?set to a shared scratch path}/aaai27/hf_cache
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
source ~/aaai27/.venv/bin/activate
echo "=== gpqa gate ==="
python scripts/validity_gate.py --samples runs/h100_qwen8b/gpqa_diamond.samples.jsonl --dataset gpqa_diamond
echo "=== end rc=$? ==="
