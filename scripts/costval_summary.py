"""Summarize end-to-end shell cost-model validation.

Each validation row's realized completion lengths are its shell profile.  The
matrix cache supplies the matching offline profiles as a compatibility fallback
and verifies that every measured configuration belongs to the priced surface.

Usage:
    python scripts/costval_summary.py \
        --results runs/cost_validate/results.jsonl \
        --energy runs/cost_validate/energy.jsonl \
        --calib runs/calib_h100_7b/calib.jsonl \
        --kv-budget 1201907 \
        --matrix-cache runs/h100_7b/math500.accmatrix.json
"""
import argparse
import bisect
import importlib.util
import json
import statistics
from collections import defaultdict
from pathlib import Path


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rrl = _load("rrl", Path(__file__).parent / "rank_reversal_load.py")
cm = _load("costmodel", Path(__file__).parent / "costmodel.py")


def read_jsonl(path):
    rows = []
    for lineno, line in enumerate(open(path), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def load_energy(path):
    samples = []
    for row in read_jsonl(path):
        if row.get("type") == "sample":
            samples.append((float(row["t"]), float(row["gpus"][0]["w"])))
    if len(samples) < 2:
        raise ValueError(f"{path}: need at least two GPU power samples")
    samples.sort()
    return samples, [sample[0] for sample in samples]


def window_joules(samples, times, t0, t1):
    """Match the paper analysis: trapezoids wholly inside [t0, t1]."""
    lo = bisect.bisect_left(times, t0)
    hi = bisect.bisect_right(times, t1)
    window = samples[lo:hi]
    if len(window) < 2:
        raise ValueError(f"energy trace has fewer than two samples in [{t0}, {t1}]")
    return sum(
        (right[0] - left[0]) * (left[1] + right[1]) / 2
        for left, right in zip(window, window[1:])
    )


def rel_stats(rows, measured_key, predicted_key):
    errors = [
        row[predicted_key] / row[measured_key] - 1.0
        for row in rows
    ]
    return (
        statistics.fmean(abs(error) for error in errors),
        max(abs(error) for error in errors),
        statistics.fmean(errors),
    )


def print_group(label, rows):
    wall = rel_stats(rows, "wall_measured", "wall_predicted")
    energy = rel_stats(rows, "energy_measured", "energy_predicted")
    wall_measured = statistics.fmean(row["wall_measured"] for row in rows)
    wall_predicted = statistics.fmean(row["wall_predicted"] for row in rows)
    energy_measured = statistics.fmean(row["energy_measured"] for row in rows) / 1000
    energy_predicted = statistics.fmean(row["energy_predicted"] for row in rows) / 1000
    print(
        f"{label:<18} n={len(rows):>3} | "
        f"wall {wall_measured:7.3f}/{wall_predicted:7.3f} s "
        f"err {100 * wall[0]:6.3f}%/{100 * wall[1]:5.1f}% "
        f"bias {100 * wall[2]:+5.1f}% | "
        f"energy {energy_measured:7.3f}/{energy_predicted:7.3f} kJ "
        f"err {100 * energy[0]:6.3f}%/{100 * energy[1]:5.1f}% "
        f"bias {100 * energy[2]:+5.1f}%"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--energy", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--kv-budget", type=int, default=None)
    ap.add_argument("--matrix-cache", required=True,
                    help="acc-matrix cache containing per-config profiles")
    args = ap.parse_args()

    matrix = json.load(open(args.matrix_cache))
    profiles = {
        tuple(config): profile
        for config, profile in zip(matrix["configs"], matrix["profiles"])
    }
    Ptab, Rtab, batches, ctxs, _noise = rrl.load_calib(
        args.calib, args.kv_budget)
    P = rrl.make_grid_fn(Ptab, batches, ctxs)
    R = rrl.make_grid_fn(Rtab, batches, ctxs)
    feasible = cm.make_feasibility(Ptab, ctxs)
    samples, times = load_energy(args.energy)

    priced = []
    grouped = defaultdict(list)
    for row in read_jsonl(args.results):
        key = (int(row["w"]), int(row["L"]))
        if key not in profiles:
            raise ValueError(f"{key}: missing from matrix cache")
        lens = row.get("lens")
        if lens is not None:
            if len(lens) != key[0] or any(length is None for length in lens):
                raise ValueError(f"{key}, problem {row.get('problem')}: invalid lens")
            profile = sorted(float(length) for length in lens)
        else:
            profile = profiles[key]
        shell = cm.profile_costs(profile, 0, P, R, feasible)
        if shell is None:
            raise ValueError(f"{key}: shell profile is KV-infeasible")
        item = {
            "wall_measured": float(row.get("wall_s", row["t1"] - row["t0"])),
            "wall_predicted": shell["seconds"],
            "energy_measured": window_joules(
                samples, times, float(row["t0"]), float(row["t1"])),
            "energy_predicted": shell["joules_total"],
        }
        priced.append(item)
        grouped[key].append(item)

    if not priced:
        raise ValueError(f"{args.results}: no result rows")

    print("Per-config means: measured/shell-predicted; err = mean/max relative error")
    for (w, L), rows in grouped.items():
        print_group(f"(w={w:>2}, L={L:>4})", rows)
    print()
    print_group("OVERALL", priced)


if __name__ == "__main__":
    main()
