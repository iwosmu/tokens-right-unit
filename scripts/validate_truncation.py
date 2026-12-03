"""Truncation-emulation validation: real-budget runs vs emulated surfaces.

Once the regrid jobs land (RUN=h100_7b_L2048 / h100_7b_L8192 -- REAL
max_tokens budgets, N=16), build a surface from each with subsample.py at
the single matching length, and one from the 16k-budget h100_7b traces
truncation-emulated to the same lengths:

  python -m harness.subsample --samples runs/h100_7b_L2048/math500.samples.jsonl \
      --dataset math500 --widths 1 2 4 8 16 --lengths 2048 \
      --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --boot 300 \
      --out runs/h100_7b_L2048/math500.surface.csv        # real
  python -m harness.subsample --samples runs/h100_7b/math500.samples.jsonl \
      --dataset math500 --widths 1 2 4 8 16 --lengths 2048 8192 \
      --tokenizer deepseek-ai/DeepSeek-R1-Distill-Qwen-7B --boot 300 \
      --out runs/h100_7b/math500.surface_val.csv          # emulated

Then compare:
  python scripts/validate_truncation.py \
      --real runs/h100_7b_L2048/math500.surface.csv \
      --real runs/h100_7b_L8192/math500.surface.csv \
      --emulated runs/h100_7b/math500.surface_val.csv --tol 0.02

Passes if |acc_real - acc_emul| <= tol at every shared (w, L). The binomial
noise floor at ~500 problems is ~2pts, so tol=0.02 is "indistinguishable".
"""
import argparse
import csv


def load(path):
    return {(int(r["width"]), int(r["length"])): r
            for r in csv.DictReader(open(path))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="append", required=True,
                    help="surface CSV from a real-budget run (repeatable)")
    ap.add_argument("--emulated", required=True,
                    help="surface CSV truncation-emulated from 16k traces")
    ap.add_argument("--tol", type=float, default=0.02)
    args = ap.parse_args()

    emul = load(args.emulated)
    real = {}
    for p in args.real:
        real.update(load(p))

    shared = sorted(set(real) & set(emul))
    if not shared:
        raise SystemExit("no shared (width, length) points between surfaces")

    print(f"{'(w, L)':<14}{'acc_real':>10}{'acc_emul':>10}{'diff':>8}"
          f"{'tok_real':>10}{'tok_emul':>10}  verdict")
    worst = 0.0
    fails = 0
    for k in shared:
        ar, ae = float(real[k]["acc"]), float(emul[k]["acc"])
        tr = float(real[k]["mean_gen_tokens"])
        te = float(emul[k]["mean_gen_tokens"])
        d = ar - ae
        worst = max(worst, abs(d))
        ok = abs(d) <= args.tol
        fails += not ok
        print(f"{str(k):<14}{ar:>10.3f}{ae:>10.3f}{d:>+8.3f}"
              f"{tr:>10.0f}{te:>10.0f}  {'ok' if ok else 'FAIL'}")
    print(f"\n{len(shared)} points, worst |diff| = {worst:.3f}, "
          f"tol = {args.tol}: {'PASS' if fails == 0 else f'{fails} FAIL'}")


if __name__ == "__main__":
    main()
