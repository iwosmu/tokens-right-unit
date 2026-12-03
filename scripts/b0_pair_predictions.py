"""Shell-model predictions for the b=0 expansion run (pre-registration).

For each candidate pair (frontier row x, challenger y) prices both configs at
b=0 with the paper's exact shell model (scripts/costmodel.profile_costs, the
16k accuracy-matrix length profiles, the canonical H100 calibration) and
prints predicted seconds/Joules and the challenger/frontier ratios. These are
the numbers the measured run is compared against; they are computed and
committed BEFORE the run executes.

    .venv/bin/python scripts/b0_pair_predictions.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import costmodel as cm                              # noqa: E402
import rank_reversal_load as rrl                    # noqa: E402

PAIRS = [
    # (frontier row, challenger, why it is in the set)
    ((1, 2048), (32, 1024), "energy headline (+16.4 acc pts at b=0)"),
    ((1, 1024), (32, 512), "energy (+12.8 pts)"),
    ((1, 4096), (16, 2048), "third pair, unresolved at n=15 (+9.4 pts)"),
    ((1, 4096), (64, 1024), "joules frontier pick at this row (n.s. acc)"),
    ((1, 8192), (64, 2048), "seconds pick at the 8k row (+5.7 pts)"),
    ((1, 16384), (8, 4096), "seconds pick at the 16k row (+3.8 pts)"),
    ((2, 16384), (4, 8192), "joules deep-cap reversal (+4.3 pts)"),
    ((2, 16384), (32, 4096), "seconds deep-cap pick; the Sec-6 config"),
    ((4, 16384), (8, 8192), "both units pick it (+1.0 pts)"),
]

KV_BUDGET_7B_H100 = 1201907


def main():
    d = json.load(open("runs/h100_7b/math500.accmatrix_16k.json"))
    keys = list(map(tuple, d["configs"]))
    profs = dict(zip(keys, d["profiles"]))
    accs = {k: sum(a) / len(a) for k, a in zip(keys, d["acc"])}

    Ptab, Rtab, batches, ctxs, noise = rrl.load_calib(
        "runs/calib_h100_7b/calib.jsonl", KV_BUDGET_7B_H100)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    feas = cm.make_feasibility(Ptab, ctxs)

    def price(cfg):
        c = cm.profile_costs(profs[cfg], 0, P, R, feas)
        if c is None:
            raise SystemExit(f"KV-infeasible at b=0: {cfg}")
        return c

    print(f"{'frontier':>12} {'challenger':>12} | {'T_x':>7} {'T_y':>7} "
          f"{'T_y/T_x':>7} | {'E_x':>8} {'E_y':>8} {'E_y/E_x':>7} | "
          f"{'acc_x':>6} {'acc_y':>6}")
    for x, y, why in PAIRS:
        cx, cy = price(x), price(y)
        print(f"{str(x):>12} {str(y):>12} | {cx['seconds']:7.1f} "
              f"{cy['seconds']:7.1f} {cy['seconds']/cx['seconds']:7.3f} | "
              f"{cx['joules_total']:8.0f} {cy['joules_total']:8.0f} "
              f"{cy['joules_total']/cx['joules_total']:7.3f} | "
              f"{accs[x]:6.3f} {accs[y]:6.3f}   # {why}")


if __name__ == "__main__":
    main()
