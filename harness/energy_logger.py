"""NVML power/utilization sampler.

Runs as a standalone process alongside a sweep; samples every GPU at a fixed
rate and appends JSONL. On SIGINT/SIGTERM it writes a footer record with the
trapezoid-integrated energy per GPU (Joules) and exits.

Usage:
    python energy_logger.py --out runs/<run_id>/energy.jsonl [--hz 10]

Boundary note (state in the paper): this measures GPU *board* power via NVML,
excluding CPU/host/cooling — same methodology as TokenPowerBench (2512.03024)
and 2505.14733.
"""

import argparse
import json
import signal
import sys
import time
from pathlib import Path

import pynvml


def _throttle(h):
    """Clock-event/throttle reason bitmask, or None if unsupported.

    The API was renamed across pynvml versions, so probe both names rather
    than crashing a measurement job over telemetry.
    """
    for name in ("nvmlDeviceGetCurrentClocksEventReasons",
                 "nvmlDeviceGetCurrentClocksThrottleReasons"):
        fn = getattr(pynvml, name, None)
        if fn is not None:
            try:
                return int(fn(h))
            except Exception:
                return None
    return None


def _enforced(h):
    """Enforced power limit in W (effective cap after all limiters)."""
    fn = getattr(pynvml, "nvmlDeviceGetEnforcedPowerLimit", None)
    if fn is None:
        return None
    try:
        return round(fn(h) / 1000.0, 1)
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--hz", type=float, default=10.0)
    args = ap.parse_args()

    pynvml.nvmlInit()
    n = pynvml.nvmlDeviceGetCount()
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(n)]
    names = [pynvml.nvmlDeviceGetName(h) for h in handles]
    # UUIDs, not names: on a multi-GPU node every name is identical, and a
    # consumer that pins work by UUID cannot otherwise tell which entry of
    # each sample's "gpus" array is its own power series.
    def _s(v):  # some pynvml builds return bytes; JSON needs str
        return v.decode() if isinstance(v, bytes) else v

    uuids = [_s(pynvml.nvmlDeviceGetUUID(h)) for h in handles]
    names = [_s(x) for x in names]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    f = out.open("a", buffering=1)

    # trapezoid integration state per GPU
    prev_t: float | None = None
    prev_w = [0.0] * n
    joules = [0.0] * n
    stop = False

    def on_signal(_sig, _frm):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    f.write(json.dumps({"type": "header", "t": time.time(), "gpus": names,
                        "uuids": uuids, "hz": args.hz}) + "\n")

    period = 1.0 / args.hz
    while not stop:
        t = time.time()
        rec = {"type": "sample", "t": t, "gpus": []}
        for i, h in enumerate(handles):
            w = pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0  # mW -> W
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            clk = pynvml.nvmlDeviceGetClockInfo(h, pynvml.NVML_CLOCK_SM)
            temp = pynvml.nvmlDeviceGetTemperature(h, pynvml.NVML_TEMPERATURE_GPU)
            # Throttle reasons and the ENFORCED limit (the effective cap after
            # every limiter) are what distinguish "this run drew less power"
            # from "the node capped it" — essential when several runs share a
            # chassis, and cheap enough to always record.
            g = {"w": round(w, 2), "sm": util.gpu, "mem_used": mem.used,
                 "sm_clk": clk, "temp": temp}
            for key, fn in (("throttle", _throttle), ("plim_w", _enforced)):
                v = fn(h)
                if v is not None:
                    g[key] = v
            rec["gpus"].append(g)
            if prev_t is not None:
                joules[i] += 0.5 * (w + prev_w[i]) * (t - prev_t)
            prev_w[i] = w
        prev_t = t
        f.write(json.dumps(rec) + "\n")
        time.sleep(max(0.0, period - (time.time() - t)))

    f.write(json.dumps({"type": "footer", "t": time.time(),
                        "joules": [round(j, 1) for j in joules]}) + "\n")
    f.close()
    pynvml.nvmlShutdown()


if __name__ == "__main__":
    sys.exit(main())
