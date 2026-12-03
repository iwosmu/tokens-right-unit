#!/bin/bash
#SBATCH -A YOUR_SLURM_ACCOUNT
#SBATCH -J gate-qwen8b-2
#SBATCH -t 2:00:00
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -o logs/gate-qwen8b-2-%j.out
#SBATCH --chdir=${REPO_DIR:?set to your clone}
export HF_HOME=${SHARED_SCRATCH:?set to a shared scratch path}/aaai27/hf_cache
export PYTHONUNBUFFERED=1
source ~/aaai27/.venv/bin/activate
echo "=== math500 gate ==="
python scripts/validity_gate.py --samples runs/h100_qwen8b/math500.samples.jsonl --dataset math500
echo "=== aime gate ==="
python scripts/validity_gate.py --samples runs/h100_qwen8b/aime.samples.jsonl --dataset aime
echo "=== end rc=$? ==="
