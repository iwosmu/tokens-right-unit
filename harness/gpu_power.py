"""Board-power sampler for ONE GPU, addressed by NVML UUID.

harness/calibrate.py's PowerWindow reads NVML index 0. With one shard per
GPU on a shared node (CUDA_VISIBLE_DEVICES does not renumber NVML), that
would charge every shard the first GPU's power. This sampler takes the
UUID, runs in its own thread (the asyncio loop is busy with hundreds of
in-flight requests) and keeps the whole series, so every window definition
(old: prefill + decode; decode-only; trimmed) is computed from one series
and the raw series ships with the run.

Two readings per sample: 'w' = nvmlDeviceGetPowerUsage (what every earlier
run in this repository recorded; on recent drivers a ~1 s average) and
'wi' = NVML_FI_DEV_POWER_INSTANT when the driver exposes it (else None).
"""
import json
import threading
import time

import pynvml


class GpuPower:
    def __init__(self, uuid, out_path, hz=20.0):
        pynvml.nvmlInit()
        self.h = pynvml.nvmlDeviceGetHandleByUUID(uuid)
        self.uuid, self.dt = uuid, 1.0 / hz
        self.t, self.w, self.wi = [], [], []
        self.out = open(out_path, "a", buffering=1)
        self.out.write(json.dumps({"type": "header", "uuid": uuid, "hz": hz,
                                   "t": time.time()}) + "\n")
        self._stop = threading.Event()
        self._fid = getattr(pynvml, "NVML_FI_DEV_POWER_INSTANT", 186)
        self._inst_ok = True
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _instant(self):
        if not self._inst_ok:
            return None
        try:
            v = pynvml.nvmlDeviceGetFieldValues(self.h, [self._fid])[0]
            if v.nvmlReturn != 0:
                self._inst_ok = False
                return None
            return v.value.uiVal / 1000.0
        except Exception:
            self._inst_ok = False
            return None

    def _run(self):
        nxt = time.time()
        while not self._stop.is_set():
            t = time.time()
            w = pynvml.nvmlDeviceGetPowerUsage(self.h) / 1000.0
            wi = self._instant()
            self.t.append(t)
            self.w.append(w)
            self.wi.append(wi)
            self.out.write(json.dumps({"t": round(t, 4), "w": w, "wi": wi}) + "\n")
            nxt += self.dt
            time.sleep(max(0.0, nxt - time.time()))

    def start(self):
        self.thread.start()

    def stop(self):
        self._stop.set()
        self.thread.join(timeout=5)
        self.out.close()

    def window(self, t0, t1):
        """-> dict(mean_w, joules, n, mean_wi) over samples with t0 <= t <= t1.
        Linear scan from the end: windows are always recent."""
        ts, ws, wis = [], [], []
        i = len(self.t) - 1
        while i >= 0 and self.t[i] > t1:
            i -= 1
        while i >= 0 and self.t[i] >= t0:
            ts.append(self.t[i]); ws.append(self.w[i]); wis.append(self.wi[i])
            i -= 1
        ts.reverse(); ws.reverse(); wis.reverse()
        if len(ws) < 2:
            return dict(mean_w=None, joules=None, n=len(ws), mean_wi=None)
        joules = sum(0.5 * (ws[k] + ws[k + 1]) * (ts[k + 1] - ts[k])
                     for k in range(len(ws) - 1))
        inst = [x for x in wis if x is not None]
        return dict(mean_w=sum(ws) / len(ws), joules=joules, n=len(ws),
                    mean_wi=(sum(inst) / len(inst)) if inst else None)
