#!/usr/bin/env python3
"""Paired query bootstrap intervals for the P5 three-arm serving run."""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import NormalDist

import numpy as np


EXPECTED_CONFIGS = {
    "static": (16, 8192),
    "static8": (8, 8192),
}
REQUIRED_ARMS = ("static", "static8", "controller")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=20_260_726)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument("--batch-size", type=int, default=5_000)
    return parser.parse_args()


def load_paired_rows(path: Path) -> tuple[dict, dict[str, dict[int, dict]], list[int]]:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    headers = [row for row in records if row.get("marker") == "RUN_HEADER"]
    if len(headers) != 1:
        raise ValueError(f"expected one RUN_HEADER, found {len(headers)}")
    header = headers[0]

    by_arm: dict[str, dict[int, dict]] = {arm: {} for arm in REQUIRED_ARMS}
    for row in records:
        arm = row.get("arm")
        if arm not in by_arm or "qi" not in row:
            continue
        qi = int(row["qi"])
        if qi in by_arm[arm]:
            raise ValueError(f"duplicate query index {qi} for arm {arm}")
        by_arm[arm][qi] = row

    common = sorted(set.intersection(*(set(by_arm[arm]) for arm in REQUIRED_ARMS)))
    if len(common) != int(header["queries"]):
        counts = {arm: len(by_arm[arm]) for arm in REQUIRED_ARMS}
        raise ValueError(
            f"expected {header['queries']} common queries, found {len(common)}; "
            f"arm counts={counts}"
        )

    for qi in common:
        ids = {by_arm[arm][qi]["id"] for arm in REQUIRED_ARMS}
        if len(ids) != 1:
            raise ValueError(f"query identity mismatch at qi={qi}: {sorted(ids)}")

    for arm, expected in EXPECTED_CONFIGS.items():
        configs = {(int(row["w"]), int(row["L"])) for row in by_arm[arm].values()}
        if configs != {expected}:
            raise ValueError(f"unexpected {arm} configurations: {sorted(configs)}")

    return header, by_arm, common


def percentile_interval(
    values: np.ndarray, confidence: float
) -> tuple[float, float]:
    alpha = 1.0 - confidence
    lo, hi = np.quantile(
        values, [alpha / 2.0, 1.0 - alpha / 2.0], method="linear"
    )
    return float(lo), float(hi)


def wilson_interval(
    successes: int, trials: int, confidence: float
) -> tuple[float, float]:
    alpha = 1.0 - confidence
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    p = successes / trials
    denominator = 1.0 + z * z / trials
    center = (p + z * z / (2.0 * trials)) / denominator
    radius = (
        z
        * math.sqrt(p * (1.0 - p) / trials + z * z / (4.0 * trials * trials))
        / denominator
    )
    return center - radius, center + radius


def signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}"


def main() -> None:
    args = parse_args()
    if args.resamples < 20_000:
        raise ValueError("--resamples must be at least 20000")
    if not 0.0 < args.confidence < 1.0:
        raise ValueError("--confidence must lie strictly between 0 and 1")

    header, by_arm, common = load_paired_rows(args.input)
    slo_s = float(header["slo_s"])
    target = float(header["acc_target"])
    n = len(common)

    latency = {
        arm: np.array(
            [float(by_arm[arm][qi]["latency_s"]) for qi in common], dtype=float
        )
        for arm in REQUIRED_ARMS
    }
    correct = {
        arm: np.array(
            [bool(by_arm[arm][qi]["correct"]) for qi in common], dtype=float
        )
        for arm in REQUIRED_ARMS
    }
    slo = {arm: (latency[arm] <= slo_s).astype(float) for arm in REQUIRED_ARMS}

    point_slo_diff = 100.0 * (slo["static8"].mean() - slo["static"].mean())
    point_latency_diff = float(
        np.median(latency["static8"]) - np.median(latency["static"])
    )
    point_latency_ratio = float(
        np.median(latency["static8"]) / np.median(latency["static"])
    )
    point_accuracy_diff = 100.0 * (
        correct["static8"].mean() - correct["static"].mean()
    )

    rng = np.random.default_rng(args.seed)
    boot_slo_diff = np.empty(args.resamples, dtype=float)
    boot_latency_diff = np.empty(args.resamples, dtype=float)
    boot_latency_ratio = np.empty(args.resamples, dtype=float)
    boot_accuracy_diff = np.empty(args.resamples, dtype=float)

    for start in range(0, args.resamples, args.batch_size):
        stop = min(start + args.batch_size, args.resamples)
        indices = rng.integers(0, n, size=(stop - start, n))
        med_static8 = np.median(latency["static8"][indices], axis=1)
        med_static = np.median(latency["static"][indices], axis=1)
        boot_slo_diff[start:stop] = 100.0 * np.mean(
            slo["static8"][indices] - slo["static"][indices], axis=1
        )
        boot_latency_diff[start:stop] = med_static8 - med_static
        boot_latency_ratio[start:stop] = med_static8 / med_static
        boot_accuracy_diff[start:stop] = 100.0 * np.mean(
            correct["static8"][indices] - correct["static"][indices], axis=1
        )

    slo_ci = percentile_interval(boot_slo_diff, args.confidence)
    latency_diff_ci = percentile_interval(boot_latency_diff, args.confidence)
    latency_ratio_ci = percentile_interval(boot_latency_ratio, args.confidence)
    accuracy_diff_ci = percentile_interval(boot_accuracy_diff, args.confidence)

    static8_successes = int(correct["static8"].sum())
    static_successes = int(correct["static"].sum())
    wilson = wilson_interval(static8_successes, n, args.confidence)

    confidence_pct = 100.0 * args.confidence
    command = (
        f".venv/bin/python runs/p5_intervals.py --input {args.input} "
        f"--resamples {args.resamples} --seed {args.seed}"
    )

    print("P5 serving paired intervals")
    print(f"command: {command}")
    print(f"seed: {args.seed}")
    print(f"resamples: {args.resamples}")
    print(f"bootstrap: paired percentile over common query indices; NumPy PCG64")
    print(f"confidence: {confidence_pct:.1f}%")
    print(f"quantiles: numpy.quantile(method=\"linear\")")
    print(f"python: {platform.python_version()}")
    print(f"numpy: {np.__version__}")
    print(f"input: {args.input}")
    print(f"common queries across static, static8, controller: {n}")
    print(f"SLO threshold: {slo_s:.1f} s")
    print()
    print("Observed arm checks")
    print(
        f"static: accuracy {static_successes}/{n} "
        f"({100.0 * correct['static'].mean():.3f}%), "
        f"SLO {int(slo['static'].sum())}/{n} ({100.0 * slo['static'].mean():.3f}%), "
        f"median latency {np.median(latency['static']):.3f} s"
    )
    print(
        f"static8: accuracy {static8_successes}/{n} "
        f"({100.0 * correct['static8'].mean():.3f}%), "
        f"SLO {int(slo['static8'].sum())}/{n} ({100.0 * slo['static8'].mean():.3f}%), "
        f"median latency {np.median(latency['static8']):.3f} s"
    )
    print()
    print("Paper-ready estimates: static8 - static")
    print(
        f"SLO attainment difference (pp): {signed(point_slo_diff)} "
        f"[{signed(slo_ci[0])}, {signed(slo_ci[1])}]"
    )
    print(
        f"Median latency difference (s): {signed(point_latency_diff)} "
        f"[{signed(latency_diff_ci[0])}, {signed(latency_diff_ci[1])}]"
    )
    print(
        f"Median latency ratio (static8/static): {point_latency_ratio:.3f} "
        f"[{latency_ratio_ci[0]:.3f}, {latency_ratio_ci[1]:.3f}]"
    )
    print(
        f"Accuracy difference (pp): {signed(point_accuracy_diff)} "
        f"[{signed(accuracy_diff_ci[0])}, {signed(accuracy_diff_ci[1])}]"
    )
    print()
    print(
        f"Static8 accuracy Wilson {confidence_pct:.1f}% CI: "
        f"{100.0 * correct['static8'].mean():.1f}% "
        f"[{100.0 * wilson[0]:.1f}%, {100.0 * wilson[1]:.1f}%] "
        f"({static8_successes}/{n})"
    )
    relation = "above" if wilson[0] > target else "below"
    print(
        f"Wilson lower bound ({100.0 * wilson[0]:.3f}%) is {relation} "
        f"the {100.0 * target:.1f}% target."
    )


if __name__ == "__main__":
    main()
