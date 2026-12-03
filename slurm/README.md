# Running the jobs on a SLURM cluster (H100, 4 per node)

We ran on the WCSS Lem cluster. Partition, account and paths in the job
scripts are placeholders; set them for your cluster.

## Order
1. `rsync -az --exclude .git --exclude runs --exclude .venv ./ USER@LOGIN_NODE:~/aaai27/repo/`
2. Copy HF token: `ssh USER@LOGIN_NODE 'mkdir -p ~/.cache/huggingface'` then scp the token file.
3. On login node: `cd ~/aaai27/repo && bash slurm/setup_env.sh` (~30 min, downloads ~130GB models).
4. Submit P1 (each its own GPU; queue all at once, 7B first):
   ```
   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=h100_7b,DATASETS="math500 aime gpqa_diamond",N=64,MAXTOK=16384 slurm/gen_pass.slurm
   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B,RUN=h100_1p5b,DATASETS="math500 aime gpqa_diamond",N=64,MAXTOK=16384 slurm/gen_pass.slurm
   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-14B,RUN=h100_14b,DATASETS="math500 aime gpqa_diamond",N=64,MAXTOK=16384 slurm/gen_pass.slurm
   sbatch --export=ALL,MODEL=Qwen/Qwen3-8B,RUN=h100_qwen8b,DATASETS="math500 aime gpqa_diamond",N=64,MAXTOK=16384 slurm/gen_pass.slurm
   sbatch --gres=gpu:hopper:2 --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-32B,TP=2,RUN=h100_32b,DATASETS="math500 aime gpqa_diamond",N=64,MAXTOK=16384 slurm/gen_pass.slurm
   ```
5. Submit P2 calibration (exclusive node, one model at a time):
   ```
   sbatch --export=ALL,MODEL=deepseek-ai/DeepSeek-R1-Distill-Qwen-7B,RUN=calib_h100_7b slurm/calibrate.slurm
   ```
6. Pull results: `rsync -az USER@LOGIN_NODE:~/aaai27/repo/runs/ runs/`

## Notes
- `--gres=gpu:hopper:N` — WCSS requires the `hopper` type qualifier; adapt to your cluster.
- `squeue -u $USER --start` shows the queue estimate.
- Jobs run HF-offline against the prefetched cache — a missing model = rerun setup_env.sh,
  don't let jobs download concurrently (shared-cache corruption).
- Clock locking usually needs root → `try_lock_clocks` degrades to *recording* clocks;
  the paper reports measured clocks either way (gpu_state.*.txt per job).
- Debugging: read BOTH logs/%x-%j.out and .err; `sacct -j <id> --format=JobID,State,ExitCode,Reason`.
- Generation jobs are resumable: resubmitting with the same RUN skips completed samples.
