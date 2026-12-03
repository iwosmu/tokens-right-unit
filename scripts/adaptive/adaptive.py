"""Oracle per-problem adaptive allocation under tokens / seconds / Joules,
matched to the paper's fixed token-optimal (1,2048) budget.

Cost model: the paper's own (scripts/costmodel.py profile_costs + the
rank_reversal_load calibration grid), applied PER PROBLEM using that
problem's expected ascending length profile.
"""
import gzip, importlib.util, json, math, pickle, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SCRATCH = Path(__file__).resolve().parent

def _load(name, p):
    s = importlib.util.spec_from_file_location(name, ROOT/p)
    m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rrl = _load('rrl', 'scripts/rank_reversal_load.py')
cm  = _load('cm',  'scripts/costmodel.py')

PROMPT = 120
B_BG   = 0
KV     = 1201907

# ---------------------------------------------------------------- calibration
Ptab, Rtab, batches, ctxs, noise = rrl.load_calib(
    str(ROOT/'runs/calib_h100_7b/calib.jsonl'), KV)
P = rrl.make_grid_fn(Ptab, batches, ctxs)
R = rrl.make_grid_fn(Rtab, batches, ctxs)
feas = cm.make_feasibility(Ptab, ctxs)

# ---------------------------------------------------------------- acc matrix
d = json.load(open(ROOT/'runs/h100_7b/math500.accmatrix_16k.json'))
pids = d['pids']; n = len(pids)
CFG  = [tuple(k) for k in d['configs']]
ACC  = np.array(d['acc'], dtype=float)                 # [ncfg, npid]
TOKS_G = dict(zip(CFG, d['toks']))
PROF_G = dict(zip(CFG, d['profiles']))
pid_ix = {p: i for i, p in enumerate(pids)}

# per-problem sample lengths, derived from the raw traces (which are not
# shipped); this small intermediate makes the analysis reproducible here.
_ml = Path(__file__).resolve().parent.parent.parent / 'runs/h100_7b/math500.sample_lengths.json.gz'
meta = json.load(gzip.open(_ml, 'rt')) if _ml.exists() else pickle.load(open(SCRATCH/'samples_meta.pkl','rb'))
CT   = {p: np.sort(np.array(meta['ct'][p], dtype=float)) for p in pids}
PRED = meta['pred']
N = len(CT[pids[0]])
assert all(len(v) == N for v in CT.values())

WIDTHS  = sorted({w for w, _ in CFG})
LENGTHS = sorted({L for _, L in CFG})

# ------------------------------------- exact expected order statistics, E[l_(k)]
# For a uniformly random w-subset of N sorted values y_1..y_N,
#   P(k-th smallest of the subset == y_i) = C(i-1,k-1) C(N-i,w-k) / C(N,w).
def order_stat_weights(N, w):
    W = np.zeros((w, N))
    tot = math.comb(N, w)
    for k in range(1, w+1):
        for i in range(1, N+1):
            a, b = i-1, N-i
            if a >= k-1 and b >= w-k:
                W[k-1, i-1] = math.comb(a, k-1) * math.comb(b, w-k) / tot
    return W
OSW = {w: order_stat_weights(N, w) for w in WIDTHS}

# per-problem, per-config expected profile + expected total tokens
prof_pp = {}   # (w,L) -> [npid, w]
toks_pp = {}   # (w,L) -> [npid]
for L in LENGTHS:
    Y = np.stack([np.minimum(CT[p], L) for p in pids])          # [npid, N]
    for w in WIDTHS:
        prof_pp[(w, L)] = Y @ OSW[w].T                          # [npid, w]
        toks_pp[(w, L)] = w * Y.mean(axis=1)                    # E[sum]=w*mean

# ---- validation of the analytic expectation against the paper's MC estimates
print('=== validation: analytic E[profile]/E[tokens] vs paper 200-draw MC ===')
mx_t = mx_p = 0.0
for c in CFG:
    rt = abs(toks_pp[c].mean() - TOKS_G[c]) / TOKS_G[c]
    pa = prof_pp[c].mean(axis=0); pg = np.array(PROF_G[c])
    rp = float(np.max(np.abs(pa-pg)/np.maximum(pg, 1e-9)))
    mx_t = max(mx_t, rt); mx_p = max(mx_p, rp)
print(f'max |rel err| mean tokens = {mx_t:.2e};  max |rel err| profile entry = {mx_p:.2e}')

# --------------------------------------------------------------- per-prob cost
UNITS = ['tokens', 'seconds', 'J_ded', 'J_slot']
ncfg = len(CFG)
COST = {u: np.full((ncfg, n), np.nan) for u in UNITS}
infeas = np.zeros((ncfg, n), dtype=bool)
for ci, (w, L) in enumerate(CFG):
    if B_BG + w > batches[-1]:
        infeas[ci, :] = True; continue
    pr = prof_pp[(w, L)]; tk = toks_pp[(w, L)]
    for pi in range(n):
        sc = cm.profile_costs(list(pr[pi]), B_BG, P, R, feas, prompt=PROMPT)
        if sc is None:
            infeas[ci, pi] = True; continue
        per_sample = tk[pi]/w; ctx = PROMPT + per_sample/2
        COST['tokens'][ci, pi]  = tk[pi]
        COST['seconds'][ci, pi] = sc['seconds']
        COST['J_ded'][ci, pi]   = sc['joules_total']
        COST['J_slot'][ci, pi]  = P(B_BG+w, ctx)*(per_sample/R(B_BG+w, ctx))*w/(B_BG+w)
ADM = ~infeas
print(f'\nadmissible (cfg,problem) cells: {ADM.sum()}/{ADM.size} '
      f'({100*ADM.sum()/ADM.size:.2f}%)')
bad = [(CFG[i], int(infeas[i].sum())) for i in range(ncfg) if infeas[i].any()]
print('configs with any KV-infeasible problem:', bad if bad else 'none')
allfeas = [i for i in range(ncfg) if ADM[i].all()]
print(f'configs feasible for ALL 500 problems: {len(allfeas)}/{ncfg}')

# ----------------------------------------------------- paper-level (global) cost
glob = {}
for ci, (w, L) in enumerate(CFG):
    sc = cm.profile_costs(PROF_G[(w, L)], B_BG, P, R, feas, prompt=PROMPT)
    per_sample = TOKS_G[(w, L)]/w; ctx = PROMPT + per_sample/2
    glob[CFG[ci]] = dict(tokens=TOKS_G[(w,L)], seconds=sc['seconds'],
                         J_ded=sc['joules_total'],
                         J_slot=P(w,ctx)*(per_sample/R(w,ctx)))
X = (1, 2048); xi = CFG.index(X)
accg = ACC.mean(axis=1)
print('\n=== paper-level reproduction (cost from the GLOBAL mean profile) ===')
print(f'(1,2048) acc={100*accg[xi]:.1f}')
for u in UNITS:
    bud = glob[X][u]
    k = max(range(ncfg), key=lambda i: (accg[i] if glob[CFG[i]][u] <= bud else -1))
    print(f'  {u:8s} B={bud:12.3f}  best fixed {CFG[k]}  acc={100*accg[k]:.1f}  '
          f'delta={100*(accg[k]-accg[xi]):+.1f}')

print('\n=== per-problem-summed cost of (1,2048) vs paper-level x 500 ===')
for u in UNITS:
    pp = COST[u][xi].sum(); gl = glob[X][u]*n
    print(f'  {u:8s} sum_pid = {pp:14.3f}   500 x global = {gl:14.3f}   '
          f'ratio = {pp/gl:.5f}')

np.save(SCRATCH/'ACC.npy', ACC)
pickle.dump(dict(CFG=CFG, COST=COST, ADM=ADM, pids=pids, glob=glob,
                 CTmed={p: float(np.median(CT[p])) for p in pids},
                 PRED=PRED),
            open(SCRATCH/'costs.pkl','wb'))
print('\nsaved costs.pkl')
