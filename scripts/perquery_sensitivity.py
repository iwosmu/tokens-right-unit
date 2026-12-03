"""Check (2026-10-25): sensitivity of b=0
dedicated-total Table 1 picks to per-query shell integration (cost each drawn
query on its own sorted lengths, then average) versus the shipped
mean-ascending-profile costing. Offline; shipped lengths + calibration only.
Configs KV-infeasible on any drawn query keep their shipped profile cost.
Usage: python scripts/perquery_sensitivity.py CACHE SAMPLES CALIB KV PROMPT DRAWS
Outputs: runs/rebuttal_checks/perquery_*.txt"""
import sys, json, random, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import datasets_io
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rrl = _load("rrl", ROOT/"scripts/rank_reversal_load.py")
cm = _load("cm", ROOT/"scripts/costmodel.py")

cache, samples, calib, kv, prompt, D = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
d = json.load(open(ROOT/cache))
keys = list(map(tuple, d["configs"]))
acc = {k: sum(v)/len(v) for k, v in zip(keys, d["acc"])}
toks = dict(zip(keys, d["toks"])); profs = dict(zip(keys, d["profiles"]))
pids = d["pids"]
Ptab, Rtab, batches, ctxs, _ = rrl.load_calib(ROOT/calib, kv)
from functools import lru_cache
P0 = rrl.make_grid_fn(Ptab, batches, ctxs); R0 = rrl.make_grid_fn(Rtab, batches, ctxs)
P = lru_cache(None)(P0); R = lru_cache(None)(R0)
feas = lru_cache(None)(cm.make_feasibility(Ptab, ctxs))
byp = datasets_io.load_samples_clean(str(ROOT/samples))
lens = {pid: [s["completion_tokens"] or 0 for s in byp[pid]] for pid in pids}
rng = random.Random(12345)
prof_cost, pq_cost, infeas = {}, {}, {}
for k in keys:
    w, L = k
    sc = cm.profile_costs(profs[k], 0, P, R, feas, prompt=prompt)
    if sc is None: continue
    prof_cost[k] = (sc["seconds"], sc["joules_total"])
    T = E = 0.0; n = bad = 0
    for pid in pids:
        pool = lens[pid]
        for _ in range(D):
            prof = sorted(min(x, L) for x in rng.sample(pool, w))
            c = cm.profile_costs(prof, 0, P, R, feas, prompt=prompt)
            if c is None: bad += 1; continue
            T += c["seconds"]; E += c["joules_total"]; n += 1
    pq_cost[k] = (T/n, E/n) if bad == 0 else prof_cost[k]; infeas[k] = bad/(bad+n)
cfgs = [k for k in keys if k in prof_cost]
front = sorted((k for k in cfgs if not any(toks[o] <= toks[k] and acc[o] > acc[k] for o in cfgs)), key=lambda k: toks[k])
def pick(costs, ui, x):
    f = [k for k in cfgs if costs[k][ui] <= costs[x][ui]]
    return max(f, key=lambda k: acc[k])
print("config  T_prof T_pq  ratio | E_prof E_pq ratio | infeas")
for k in cfgs:
    a, b = prof_cost[k], pq_cost[k]
    print(f"{str(k):12s} {a[0]:7.2f} {b[0]:7.2f} {b[0]/a[0]:.3f} | {a[1]/1e3:7.2f} {b[1]/1e3:7.2f} {b[1]/a[1]:.3f} | {infeas[k]:.3f}")
ch = 0; tot = 0
for x in front:
    for ui, u in ((1, "J"), (0, "S")):
        y0, y1 = pick(prof_cost, ui, x), pick(pq_cost, ui, x)
        if y0 == x and y1 == x: continue
        tot += 1; ch += (y0 != y1)
        r0 = prof_cost[y0][ui]/prof_cost[x][ui]; r1 = pq_cost[y0][ui]/pq_cost[x][ui]
        print(f"[{u}] row {x}: profile pick {y0} (d={acc[y0]-acc[x]:+.3f}, ratio {r0:.3f}) | per-query pick {y1} (d={acc[y1]-acc[x]:+.3f}); pair ratio per-query {r1:.3f} {'CHANGED' if y0!=y1 else ''}")
print(f"picks changed: {ch}/{tot}")
accv = dict(zip(keys, d["acc"])); n = len(pids)
br = random.Random(1); idx = [[br.randrange(n) for _ in range(n)] for _ in range(2000)]
def ci(x, y):
    ds = sorted(sum(accv[y][i]-accv[x][i] for i in ii)/n for ii in idx); return ds[50], ds[1949]
for x in front:
    for ui, u in ((1, "J"), (0, "S")):
        y0, y1 = pick(prof_cost, ui, x), pick(pq_cost, ui, x)
        if y0 == y1: continue
        m = lambda c, y: c[y][ui]/c[x][ui]
        print(f"  [{u}] {x}: old {y0} cost/budget prof {m(prof_cost,y0):.4f} pq {m(pq_cost,y0):.4f} CI {ci(x,y0) if y0!=x else '-'}; new {y1} prof {m(prof_cost,y1):.4f} pq {m(pq_cost,y1):.4f} CI {ci(x,y1)}")
