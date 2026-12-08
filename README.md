# When Are Tokens the Right Unit? Code and data

Code and measurements for

> Iwo Smura and Tomasz Jan Kajdanowicz. **Compute-Optimal Test-Time Scaling:
> When Are Tokens the Right Unit?** AAAI 2027. arXiv link to follow.

The paper prices test-time-scaling allocations (width `w` samples, length
cap `L` tokens, majority vote) in wall-clock seconds and GPU-board energy
on a production serving stack (SGLang on H100), and compares the picks with
the token-optimal ones. This repository holds the harness that ran the
measurements, the frozen artifacts behind every table and figure, and the
analysis scripts that turn them into the paper's numbers.

## Layout

```
harness/   generation sweep, calibration, energy logging, answer extraction,
           PRM scoring, occupancy and serving experiments, live controller
scripts/   analyses and figures
slurm/     job scripts (set YOUR_SLURM_ACCOUNT, YOUR_GPU_PARTITION and
           SHARED_SCRATCH for your cluster)
runs/      frozen artifacts: accuracy matrices, calibration grids, per-job
           energy and request logs, pre-registrations and results
results/   analysis outputs quoted in the paper
hardware/  GPU state snapshots, KV budgets, GPU-hour accounting
BUGS.md    known pipeline defects, what each affects, how it was measured
ENVIRONMENT.md  hardware and software inventory
```

The raw generation traces for MATH-500 and AIME (`*.samples.jsonl`) are on
Zenodo (DOI to follow; until then, on request). The GPQA-diamond traces are available on
request: the completions restate the questions, and the GPQA authors ask
that examples not be posted in plain text. No analysis below needs the
traces. They are
needed only to rebuild the accuracy matrices, to re-run the validity gates
(`scripts/validity_gate.py`) and to re-score with the PRM
(`harness/rm_score.py`, `scripts/prm_cost_check.py`). Unpack them into
the same paths under `runs/` (`zstd -d`).

The traces also cover four models the paper does not analyse:
R1-Distill-Qwen-14B and 32B, R1-Distill-Llama-8B and Qwen3-8B. They were
used only for the validity gates, which compare each model's majority-vote
accuracy with published results. The cost model and every result in the
paper use R1-Distill-Qwen-1.5B and 7B.

## Setup

```sh
python3.12 -m venv .venv && . .venv/bin/activate
pip install -r requirements-analysis.txt
```

No GPU is needed for the analyses. Run every command from the repository
root. `requirements-serving.txt` is the frozen environment of the GPU jobs.

## Reproducing the paper

Each command below was run on 2026-12-03 in a fresh environment built from
`requirements-analysis.txt`. "Matches" means the output equals the shipped
file, or the stated paper numbers.

| Paper item | Command | Check |
|---|---|---|
| Table 2, MATH-500 7B panel | `python scripts/reversal_ci.py --samples runs/h100_7b/math500.samples.jsonl --dataset math500 --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 --matrix-cache runs/h100_7b/math500.accmatrix_16k.json --widths 1 2 4 8 16 32 64 --lengths 512 1024 2048 4096 8192 16384 --costmodel shell --attribution marginal --backgrounds 0 --boot 2000 --out out.csv` | 4/6 energy and 8/11 latency reversals; +16.4 [+14.1, +18.7] and +20.4 [+17.8, +23.2] |
| Fig. 1 | `python scripts/figures.py --outdir figs_out` | `fig1_divergence.png` byte-identical to the paper's Fig. 1 source |
| Fig. 2, whole-instance counts (Table 1) | `python runs/calib_tail/whole_instance/whole_instance.py`, then `python runs/calib_tail/whole_instance/regen_fig2.py` | report ends "ALL SHIPPED BASELINE VALUES REPRODUCE"; `fig/fig3_regime.b_m1.worktree.png` byte-identical to the paper's Fig. 2 source |
| Cost-model validation (§5) | `python scripts/costval_summary.py --results runs/cost_validate/results.5554099.jsonl --energy runs/cost_validate/energy.5554099.jsonl --calib runs/calib_h100_7b/calib.jsonl --kv-budget 1201907 --matrix-cache runs/h100_7b/math500.accmatrix_16k.json` | wall-clock error 8.0% mean, energy over-charge +27% mean |
| Occupancy boundary, measured (§6) | `python scripts/occ_validate_summary.py --dir runs/occ_validate --job 5558286` | slot-share energy ratios per occupancy |
| Headline pair on 450 problems (§6) | `python scripts/occ_b0_summary.py --dir runs/headline_pair_full/wcss --job 6170083 --preset hl3` | matches `wcss/summary.6170083.txt`: R = 0.981 [0.957, 1.009]; 0.754 [0.735, 0.775] of the wall-clock |
| Second engine, vLLM (§6) | `python scripts/occ_b0_summary.py --dir runs/vllm_pair/wcss --job 6200739 --preset hl3` and `python scripts/vllm_pair_secondary.py --vllm-dir runs/vllm_pair/wcss --vllm-job 6200739 --sglang-dir runs/headline_pair_full/wcss --sglang-job 6170083` | match `wcss/analysis.6200739.txt` and `wcss/secondary.6200739.txt` (except one local cache path) |
| Mixed-context batches (§5) | `python scripts/mixed_context_summary.py --dir runs/mixed_context --job 6481198 6481199 6481200 6481201 6481202 6481204 --server-dirs runs/mixed_context runs/calib_tail` | matches `runs/mixed_context/summary.txt` |
| Calibration tail, measured | `python scripts/calib_tail_summary.py --dir runs/calib_tail --job 6481197 6481198 6481203 6481204 --pred runs/calib_tail/predictions.insitu.json` | matches `runs/calib_tail/summary.txt` |
| Serving, one schedule (§8) | `python scripts/p5_summary.py --serve runs/p5/serve.5554100.jsonl --energy runs/p5/energy.5554100.jsonl` | per-arm accuracy, SLO, latency, energy |
| Serving, nine schedules (§8) | `python scripts/p5_schedule_level.py --old-dir runs/p5_four_ls --old-job 5562514 --new-dir runs/p5_four_sched --new-job 6481160 6481161 6481162 6481163 6481164 6481165 6481166 6481167` | matches `runs/p5_four_sched/schedule_level.txt` |
| Multiplicity (§4) | `python scripts/holm_check.py` | Holm-retained counts per panel (a few minutes) |

Other analyses, same artifacts: `scripts/device_swap.py` (§7; the commands
and outputs are in `results/device_transfer_{7b,1p5b}.txt`),
`scripts/p5_four_intervals.py` and `scripts/p5_ls_pool.py` (§8 four-arm
intervals), `scripts/bon_surface.py` (§9), `scripts/adaptive/` (per-prompt
adaptive policies), `scripts/power_decomp.py`, `scripts/robustness_checks.py`,
`scripts/validate_truncation.py`, `scripts/perquery_sensitivity.py` and
`runs/rebuttal_checks/` (checks run during the review period).

`reversal_ci.py` takes the other Table 2 panels with the matching
`--matrix-cache`, `--calib` and `--kv-budget` (see
`hardware/kv_budgets.txt`). Give an explicit `--lengths` list that matches
the panel's grid: AIME uses `1024 2048 4096 8192 16384`, GPQA uses
`512 1024 2048 4096 8192 16384 --dataset gpqa_diamond --prompt-tokens 244`.
A length that is not in the cache forces a rebuild from the raw traces. Use
`--attribution propshare --backgrounds 0 1 2 4 8 16 32 64 --reselect` for
the slot-share counts by occupancy. The shipped `runs/*/*.reversal_ci*.csv`
files are the outputs used in the paper.

`scripts/calib_tail_predict.py` and `scripts/p5_sched_predict.py` made
predictions before two of the runs. They need an in-situ cost-field package
from a follow-up project that is not part of this release. Their outputs
are recorded in the pre-registrations.

## Run records

Most GPU runs from late July 2026 on have a `PREANALYSIS.md` (written and
committed before the job ran; the job checks its sha256 before it starts)
and a `RESULT.md` (written after the run). Both are kept as written at
the time. Job ids in file names are SLURM job ids; `hardware/gpu_hours_sacct.txt`
lists the GPU-hours per job. Server, shard and SLURM logs are raw and
unedited. They contain cluster paths.

Section numbers in `BUGS.md`, `ENVIRONMENT.md`, the run records and code comments refer to
the submitted version of the paper. In the camera-ready:

| Submitted | Camera-ready |
|---|---|
| §2 Cost anatomy | §2 |
| §3 Measured cost model | §5 |
| §4 Regime map | §6 |
| §5 Device transferability | §7 |
| §6 Live serving | §8 |
| §7.1 Setup (statistics) | §4 |
| §7.2 Selection rules | §9 |
| Table 1 (reversals) | Table 2 |
| Fig. 3 (regime map) | Fig. 2 |

## Running the GPU experiments

`slurm/` holds the full pipeline: generation (`gen_pass.slurm`),
calibration (`calibrate.slurm`, `calib_tail_mixed.slurm`), cost
validation, occupancy, serving and PRM scoring. `slurm/setup_env.sh`
builds the environment and `slurm/README.md` gives the order of jobs.
`scripts/vast_calibrate.sh` calibrates a single GPU without SLURM (used for
the RTX 4090 and A100). The campaign to the submission used 449.7 H100
GPU-hours (`hardware/gpu_hours_sacct.txt`). Each later run states its own
GPU-hours in its `RESULT.md`.

Generation sampling was not seeded. The frozen accuracy matrices and the
seeds in the analysis scripts make every downstream number exactly
reproducible.

GPQA-diamond is gated on Hugging Face. This repository holds no GPQA gold
labels; accept the dataset terms to get them.

## License

Code: MIT (`LICENSE`). Data, measurements and documentation: CC BY 4.0
(`LICENSE-CC-BY-4.0`). The paper itself is not in this repository; see the
arXiv link above.

## Citation

See `CITATION.cff`.

```bibtex
@inproceedings{smura2027tokens,
  title     = {Compute-Optimal Test-Time Scaling: When Are Tokens the Right Unit?},
  author    = {Smura, Iwo and Kajdanowicz, Tomasz Jan},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
