#!/usr/bin/env python3
"""Paired query bootstrap intervals for the P5 FOUR-arm serving run.

Generalizes runs/p5_intervals.py (which hard-coded the three-arm run and the
single static8-vs-static contrast) to an arbitrary arm set with arbitrary
contrasts. Every contrast is paired on the query index: all arms replay the
identical seeded problem sequence on identical absolute-deadline schedules, so
per-query differencing removes problem difficulty and arrival phase.

Usage:
    python runs/p5_four_intervals.py --input runs/p5_four/serve.rep0.<job>.jsonl
    python runs/p5_four_intervals.py --input ... --contrast static32:static8
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import NormalDist

import numpy as np


# Fixed-config arms must be exactly what their name promises; the controller is
# free to vary, so it carries no expected config. A silent config drift here
# would mean the arm labelled (32,4096) served something else.
EXPECTED_CONFIGS = {
    "static": (16, 8192),
    "static8": (8, 8192),
    "static32": (32, 4096),
}
DEFAULT_ARMS = ("static", "static8", "static32", "controller")
# left:right means "left minus right", i.e. what left buys over right.
DEFAULT_CONTRASTS = (
    ("static8", "static"),
    ("static32", "static"),
    ("controller", "static"),
    ("static32", "static8"),
    ("controller", "static32"),
    ("controller", "static8"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20_260_727)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument(
        "--arms", default=",".join(DEFAULT_ARMS),
        help="comma-separated arms that must all be present and paired")
    parser.add_argument(
        "--contrast", action="append", default=None,
        help="'left:right' meaning left-minus-right; repeatable. "
             "Defaults to every comparison the paper reports.")
    return parser.parse_args()


def load_paired_rows(path: Path, arms: tuple[str, ...]):
    records = [json.loads(line) for line in path.read_text().splitlines()
               if line.strip()]
    headers = [row for row in records if row.get("marker") == "RUN_HEADER"]
    if len(headers) != 1:
        raise ValueError(f"expected one RUN_HEADER, found {len(headers)}")
    header = headers[0]

    by_arm: dict[str, dict[int, dict]] = {arm: {} for arm in arms}
    for row in records:
        arm = row.get("arm")
        if arm not in by_arm or "qi" not in row:
            continue
        qi = int(row["qi"])
        if qi in by_arm[arm]:
            raise ValueError(f"duplicate query index {qi} for arm {arm}")
        by_arm[arm][qi] = row

    missing = [arm for arm in arms if not by_arm[arm]]
    if missing:
        raise ValueError(f"{path}: no rows for arms {missing}")

    common = sorted(set.intersection(*(set(by_arm[arm]) for arm in arms)))
    if len(common) != int(header["queries"]):
        counts = {arm: len(by_arm[arm]) for arm in arms}
        raise ValueError(
            f"expected {header['queries']} common queries, found "
            f"{len(common)}; arm counts={counts}")

    # Pairing is only meaningful if the same qi is the same problem in every
    # arm; assert it rather than trust the seeding.
    for qi in common:
        ids = {by_arm[arm][qi]["id"] for arm in arms}
        if len(ids) != 1:
            raise ValueError(f"query identity mismatch at qi={qi}: {sorted(ids)}")

    for arm in arms:
        expected = EXPECTED_CONFIGS.get(arm)
        if expected is None:
            continue
        configs = {(int(row["w"]), int(row["L"]))
                   for row in by_arm[arm].values()}
        if configs != {expected}:
            raise ValueError(f"unexpected {arm} configurations: {sorted(configs)}")

    return header, by_arm, common


def percentile_interval(values: np.ndarray, confidence: float):
    alpha = 1.0 - confidence
    lo, hi = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0],
                         method="linear")
    return float(lo), float(hi)


def wilson_interval(successes: int, trials: int, confidence: float):
    alpha = 1.0 - confidence
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = (z * math.sqrt(p * (1.0 - p) / trials
                            + z * z / (4.0 * trials * trials)) / denominator)
    return center - radius, center + radius


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}"


def main() -> None:
    args = parse_args()
    if args.resamples < 20_000:
        raise ValueError("--resamples must be at least 20000")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must lie strictly between 0 and 1")

    arms = tuple(a.strip() for a in args.arms.split(",") if a.strip())
    if args.contrast:
        contrasts = []
        for spec in args.contrast:
            left, _, right = spec.partition(":")
            if not left or not right:
                raise ValueError(f"--contrast {spec!r} must be 'left:right'")
            for side in (left, right):
                if side not in arms:
                    raise ValueError(f"--contrast {spec!r} names unknown arm "
                                     f"{side!r}; arms are {arms}")
            contrasts.append((left, right))
    else:
        contrasts = [(a, b) for a, b in DEFAULT_CONTRASTS
                     if a in arms and b in arms]

    header, by_arm, common = load_paired_rows(args.input, arms)
    slo_s = float(header["slo_s"])
    target = float(header["acc_target"])
    n = len(common)

    latency = {arm: np.array([float(by_arm[arm][qi]["latency_s"])
                              for qi in common], dtype=float) for arm in arms}
    correct = {arm: np.array([bool(by_arm[arm][qi]["correct"])
                              for qi in common], dtype=float) for arm in arms}
    slo = {arm: (latency[arm] <= slo_s).astype(float) for arm in arms}

    # One shared index matrix per bootstrap batch, reused across all arms and
    # contrasts: resampling each contrast independently would break the
    # comparability of the intervals against one another.
    rng = np.random.default_rng(args.seed)
    boot = {c: {"slo": np.empty(args.resamples), "lat": np.empty(args.resamples),
                "acc": np.empty(args.resamples)} for c in contrasts}
    for start in range(0, args.resamples, args.batch_size):
        stop = min(start + args.batch_size, args.resamples)
        idx = rng.integers(0, n, size=(stop - start, n))
        med = {arm: np.median(latency[arm][idx], axis=1) for arm in arms}
        for c in contrasts:
            left, right = c
            boot[c]["slo"][start:stop] = 100.0 * np.mean(
                slo[left][idx] - slo[right][idx], axis=1)
            boot[c]["lat"][start:stop] = med[left] - med[right]
            boot[c]["acc"][start:stop] = 100.0 * np.mean(
                correct[left][idx] - correct[right][idx], axis=1)

    conf_pct = 100.0 * args.confidence
    print("P5 four-arm serving paired intervals")
    print(f"command: .venv/bin/python runs/p5_four_intervals.py "
          f"--input {args.input} --resamples {args.resamples} "
          f"--seed {args.seed}")
    print(f"seed: {args.seed}   resamples: {args.resamples}")
    print("bootstrap: paired percentile over common query indices; NumPy PCG64")
    print(f"confidence: {conf_pct:.1f}%   "
          f"quantiles: numpy.quantile(method=\"linear\")")
    print(f"python: {platform.python_version()}   numpy: {np.__version__}")
    print(f"input: {args.input}")
    print(f"arm order as run: {header.get('arm_order')}")
    print(f"policy table: {header.get('policy')}")
    print(f"common queries across {', '.join(arms)}: {n}")
    print(f"SLO threshold: {slo_s:.1f} s   accuracy target: "
          f"{100.0 * target:.1f}%")
    print()

    print("Observed arms")
    for arm in arms:
        succ = int(correct[arm].sum())
        lo, hi = wilson_interval(succ, n, args.confidence)
        flag = "above" if lo > target else "below"
        print(f"  {arm:<11} accuracy {succ}/{n} "
              f"({100.0 * correct[arm].mean():.3f}%), Wilson "
              f"[{100.0 * lo:.1f},{100.0 * hi:.1f}] ({flag} target), "
              f"SLO {int(slo[arm].sum())}/{n} "
              f"({100.0 * slo[arm].mean():.3f}%), "
              f"median latency {np.median(latency[arm]):.3f} s")
    print()

    print("Paired contrasts (left minus right)")
    for c in contrasts:
        left, right = c
        p_slo = 100.0 * (slo[left].mean() - slo[right].mean())
        p_lat = float(np.median(latency[left]) - np.median(latency[right]))
        p_acc = 100.0 * (correct[left].mean() - correct[right].mean())
        ci_slo = percentile_interval(boot[c]["slo"], args.confidence)
        ci_lat = percentile_interval(boot[c]["lat"], args.confidence)
        ci_acc = percentile_interval(boot[c]["acc"], args.confidence)
        print(f"  {left} - {right}:")
        print(f"      SLO (pp)            {signed(p_slo)} "
              f"[{signed(ci_slo[0])}, {signed(ci_slo[1])}]")
        print(f"      median latency (s)  {signed(p_lat)} "
              f"[{signed(ci_lat[0])}, {signed(ci_lat[1])}]")
        print(f"      accuracy (pp)       {signed(p_acc)} "
              f"[{signed(ci_acc[0])}, {signed(ci_acc[1])}]")


if __name__ == "__main__":
    main()
