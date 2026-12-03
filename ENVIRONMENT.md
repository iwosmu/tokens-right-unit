# Environment and Hardware Inventory

## Serving / generation hardware

| Device | Details | Role |
|---|---|---|
| NVIDIA H100 (SXM) | HPC cluster node (4 GPUs/node; jobs used 1 GPU except the exclusive-node calibration, cost-validation, and serving runs); driver 595.71.05; 700 W board power limit; measured idle board power 128 W. Snapshot: `hardware/gpu_state_h100.txt`. | all headline numbers (generation, calibration, live serving) |
| NVIDIA RTX 4090 (desktop, 450 W limit) | single cloud-rented instance (vast.ai); measured idle 44 W | consumer device point (§5) |
| NVIDIA A100-SXM4-40GB | single cloud-rented instance (vast.ai); measured idle 43.6 W | third device point (§5) |

GPU clocks ran under the default driver governor on all devices; per-run
clocks were recorded (see the snapshot format above). The calibration
jitter analysis propagates the observed rep-to-rep spread.

## Serving software

- **SGLang 0.5.9** (`--enable-metrics`; defaults otherwise unless noted in
  the job scripts) on **Python 3.12.13**, **PyTorch 2.9.1+cu128 (CUDA
  12.8)**, flashinfer 0.6.3; cluster OS AlmaLinux 9.8, kernel
  5.14.0-687.26.1.el9_8.x86_64.
- The complete serving environment is frozen in
  `requirements-serving.txt` (195 packages, exact versions from the
  cluster venv). It was installed by `slurm/setup_env.sh`
  (`sglang[all] pynvml datasets httpx orjson transformers math-verify`).
- Per-(device, model) KV budgets (`max_total_num_tokens`) with their
  server-log provenance: `hardware/kv_budgets.txt`.
- Power: NVML board power, polled at 20 Hz during calibration windows and
  10 Hz for run-level energy logging (`harness/energy_logger.py`).

## Analysis software

All offline analyses (everything in `scripts/`) ran on an Apple-silicon
macOS laptop, Python 3.14, with the exact package set frozen in
`requirements-analysis.txt` (key pins: numpy 2.5.1, matplotlib 3.11.0,
datasets 5.0.0, transformers 5.13.0). No GPU is required for any analysis.

## Models

| Model | Hugging Face id |
|---|---|
| R1-Distill-Qwen-1.5B / 7B / 14B / 32B | `deepseek-ai/DeepSeek-R1-Distill-Qwen-{1.5B,7B,14B,32B}` |
| R1-Distill-Llama-8B | `deepseek-ai/DeepSeek-R1-Distill-Llama-8B` |
| Qwen3-8B | `Qwen/Qwen3-8B` |
| PRM (re-scoring) | `Qwen/Qwen2.5-Math-PRM-7B` |

Generation: temperature 0.6, top-p 0.95, N=64 samples/problem, 16k-token
generation cap (see the paper's Setup section).

## Datasets

| Dataset | Source |
|---|---|
| MATH-500 | `HuggingFaceH4/MATH-500` (split `test`) |
| AIME 2024 | `HuggingFaceH4/aime_2024` (split `train`) |
| AIME 2025 | `yentinglin/aime_2025` (split `train`) |
| GPQA-diamond | `Idavidrein/gpqa`, config `gpqa_diamond` (gated — accept terms on Hugging Face) |

Loaders and prompt templates: `harness/datasets_io.py`.

## KV budgets (per device × model)

`max_total_num_tokens` from each calibration server log; used by every
shell-cost analysis. See the table in `README.md`.

## Compute

The full campaign consumed ~450 H100 GPU-hours — 449.7 measured across the
66 SLURM jobs with nonzero GPU time (`hardware/gpu_hours_sacct.txt`): ~395
for the generation/calibration campaign, ~10 for the end-to-end validation
and three-arm serving runs, ~7 for the occupancy measurement, ~13 for the
1.5B boundary and serving replicates, and ~25 for the dedicated-corner
expansion (nine 7B pairs, the 16k cost-validation pass, and the 1.5B
replication) — plus ~$1.2 of cloud-GPU rental (device study).
