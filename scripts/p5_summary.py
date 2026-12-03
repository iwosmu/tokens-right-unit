"""Summarize live-controller serving arms and their board energy.

Usage:
    python scripts/p5_summary.py \
        --serve runs/p5/serve.jsonl --energy runs/p5/energy.jsonl
"""
import argparse
import bisect
import itertools
import json
import statistics
from collections import Counter, defaultdict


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


def load_energy(path, gpu_uuid=""):
    """Board-power series for ONE GPU.

    The index must be resolved by UUID whenever more than one run shares a
    node: the log stores a series per GPU in a fixed array, so defaulting to
    element 0 would silently charge every replicate the first GPU's power.
    """
    rows = list(read_jsonl(path))
    header = next((r for r in rows if r.get("type") == "header"), {})
    uuids = header.get("uuids") or []
    idx = 0
    if gpu_uuid:
        if gpu_uuid not in uuids:
            raise ValueError(
                f"{path}: gpu {gpu_uuid} not in energy-log header {uuids}. "
                "Refusing to guess an index — that would charge this run the "
                "wrong GPU's power.")
        idx = uuids.index(gpu_uuid)
    elif len(uuids) > 1:
        # a multi-GPU log with no UUID to select by: index 0 would silently
        # charge this run whichever GPU happens to be first
        raise ValueError(
            f"{path}: energy log covers {len(uuids)} GPUs but no gpu_uuid was "
            "given. Pass --gpu-uuid, or record it in the serve log's "
            "RUN_HEADER; guessing index 0 would misattribute the energy.")
    samples = [
        (float(row["t"]), float(row["gpus"][idx]["w"]))
        for row in rows
        if row.get("type") == "sample"
    ]
    if len(samples) < 2:
        raise ValueError(f"{path}: need at least two GPU power samples")
    samples.sort()
    return samples, [sample[0] for sample in samples]


def window_joules(samples, times, t0, t1):
    """Integrate the recorded 10 Hz trapezoids wholly inside the arm window."""
    lo = bisect.bisect_left(times, t0)
    hi = bisect.bisect_right(times, t1)
    window = samples[lo:hi]
    if len(window) < 2:
        raise ValueError(f"energy trace has fewer than two samples in [{t0}, {t1}]")
    return sum(
        (right[0] - left[0]) * (left[1] + right[1]) / 2
        for left, right in zip(window, window[1:])
    )


def action_text(actions):
    ordered = sorted(actions.items(), key=lambda item: (-item[1], item[0]))
    return " + ".join(
        f"{count}\N{MULTIPLICATION SIGN}({w},{L})"
        for (w, L), count in ordered
    )


def arm_stats(rows, marker, samples, times, slo_s):
    n = len(rows)
    if n == 0:
        raise ValueError("arm has no query rows")
    arrivals = sorted(float(row["t0"]) for row in rows)
    span = arrivals[-1] - arrivals[0]
    # n arrivals expose n-1 inter-arrival gaps; this is the realized Poisson rate.
    rate = (n - 1) / span if n > 1 and span > 0 else 0.0
    occupancies = [int(row["b_seen"]) for row in rows]
    return {
        "n": n,
        "accuracy": sum(bool(row["correct"]) for row in rows) / n,
        "slo": sum(float(row["latency_s"]) <= slo_s for row in rows) / n,
        "latency": statistics.median(float(row["latency_s"]) for row in rows),
        "rate": rate,
        "b_median": statistics.median(occupancies),
        "b_max": max(occupancies),
        "actions": Counter((int(row["w"]), int(row["L"])) for row in rows),
        "energy": window_joules(
            samples, times, float(marker["t_start"]), float(marker["t_end"])),
    }


def print_arm(arm, stats):
    print(f"{arm}:")
    print(
        f"  n={stats['n']}  accuracy={stats['accuracy']:.1%}  "
        f"SLO={stats['slo']:.1%}  median_latency={stats['latency']:.1f} s"
    )
    print(
        f"  realized_rate={stats['rate']:.3f}/s  "
        f"b_seen median/max={stats['b_median']:g}/{stats['b_max']}"
    )
    print(f"  actions: {action_text(stats['actions'])}")
    print(f"  board_energy={stats['energy'] / 1e6:.3f} MJ")


def print_delta(left_name, left, right_name, right):
    latency_pct = right["latency"] / left["latency"] - 1
    energy_pct = right["energy"] / left["energy"] - 1
    print(
        f"{right_name} - {left_name}: "
        f"accuracy {100 * (right['accuracy'] - left['accuracy']):+.1f} pp; "
        f"SLO {100 * (right['slo'] - left['slo']):+.1f} pp; "
        f"median latency {right['latency'] - left['latency']:+.1f} s "
        f"({latency_pct:+.1%}); rate {right['rate'] - left['rate']:+.3f}/s; "
        f"energy {(right['energy'] - left['energy']) / 1e6:+.3f} MJ "
        f"({energy_pct:+.1%})"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--serve", required=True)
    ap.add_argument("--energy", required=True)
    ap.add_argument("--slo-s", type=float, default=90.0)
    ap.add_argument("--gpu-uuid", default="",
                    help="NVML UUID of the GPU this run occupied; required "
                         "when several runs shared a node. Read it from the "
                         "serve log's RUN_HEADER.")
    args = ap.parse_args()

    records = read_jsonl(args.serve)
    # prefer the UUID the run itself recorded; the CLI may confirm but not
    # contradict it
    headers = [r for r in records if r.get("marker") == "RUN_HEADER"]
    if len(headers) != 1:
        raise ValueError(f"{args.serve}: expected exactly one RUN_HEADER, "
                         f"found {len(headers)}")
    logged = headers[0].get("gpu_uuid")
    if args.gpu_uuid and logged and args.gpu_uuid != logged:
        raise ValueError(f"--gpu-uuid {args.gpu_uuid} disagrees with the "
                         f"RUN_HEADER's {logged}")
    samples, times = load_energy(args.energy, args.gpu_uuid or logged or "")
    by_arm = defaultdict(list)
    markers = {}
    arm_order = []
    for row in records:
        arm = row.get("arm")
        if not arm:
            continue
        if "qi" in row:
            if arm not in by_arm:
                arm_order.append(arm)
            by_arm[arm].append(row)
        elif row.get("marker") == "ARM_DONE":
            markers[arm] = row

    summaries = {}
    for arm in arm_order:
        if arm not in markers:
            raise ValueError(f"{arm}: missing ARM_DONE marker")
        summaries[arm] = arm_stats(
            by_arm[arm], markers[arm], samples, times, args.slo_s)
        print_arm(arm, summaries[arm])

    if len(arm_order) > 1:
        print("\nPairwise deltas:")
        for left, right in itertools.combinations(arm_order, 2):
            print_delta(left, summaries[left], right, summaries[right])


if __name__ == "__main__":
    main()
