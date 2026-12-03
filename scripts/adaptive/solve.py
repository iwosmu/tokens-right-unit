"""Matched-budget allocation: fixed vs oracle-adaptive vs proxy-adaptive."""
import itertools, pickle, collections
from pathlib import Path
import numpy as np

SCRATCH = Path(__file__).resolve().parent
ACC = np.load(SCRATCH/'ACC.npy')                        # [ncfg, npid]
D   = pickle.load(open(SCRATCH/'costs.pkl','rb'))
CFG, COST, ADM, pids = D['CFG'], D['COST'], D['ADM'], D['pids']
ncfg, n = ACC.shape
UNITS = ['tokens', 'seconds', 'J_ded', 'J_slot']
UNAME = {'tokens':'tokens', 'seconds':'seconds',
         'J_ded':'Joules (dedicated-total)', 'J_slot':'Joules (slot-share)'}
C = {u: np.where(ADM, np.nan_to_num(COST[u], nan=np.inf), np.inf) for u in UNITS}
X  = (1, 2048); xi = CFG.index(X)

# ------------------------------------------------------------------ solvers
def fixed_best(u, B, subset=None):
    """best uniform config whose 500-problem total cost <= B (must be
    feasible for every problem)."""
    idx = subset if subset is not None else range(ncfg)
    best = None
    for i in idx:
        if not ADM[i].all():
            continue
        tot = C[u][i].sum()
        if tot <= B + 1e-9:
            a = ACC[i].mean()
            if best is None or a > best[1]:
                best = (i, a, tot)
    return best

def lagrangian(u, B, subset=None):
    """smallest lambda >= 0 with total cost <= B; returns choice, acc, cost,
    dual (LP) upper bound."""
    idx = np.array(sorted(subset) if subset is not None else range(ncfg))
    a = ACC[idx]; c = C[u][idx]
    def solve(lam):
        s = a - lam*c
        # tie-break toward cheaper config
        j = np.lexsort((c, -s), axis=0)[0]
        return j, c[j, np.arange(n)].sum(), a[j, np.arange(n)].sum()/n, s[j, np.arange(n)].sum()
    j0, c0, a0, _ = solve(0.0)
    if c0 <= B + 1e-9:
        return idx[j0], a0, c0, a0, 0.0
    lo, hi = 0.0, 1e-12
    while True:
        j, cc, aa, _ = solve(hi)
        if cc <= B: break
        hi *= 4
        if hi > 1e12: raise RuntimeError('no lambda fits')
    for _ in range(200):
        mid = 0.5*(lo+hi)
        j, cc, aa, _ = solve(mid)
        if cc <= B: hi = mid
        else:       lo = mid
    lam = hi
    j, cc, aa, sdual = solve(lam)
    dual = (sdual + lam*B)/n            # LP upper bound on mean accuracy
    return idx[j], aa, cc, dual, lam

def greedy_fill(u, B, choice, subset=None):
    """spend residual slack: repeatedly take the best dAcc/dCost upgrade
    that fits."""
    idx = np.array(sorted(subset) if subset is not None else range(ncfg))
    a = ACC[idx]; c = C[u][idx]
    pos = {int(g): k for k, g in enumerate(idx)}
    cur = np.array([pos[int(g)] for g in choice])
    used = c[cur, np.arange(n)].sum()
    nsw = 0
    while True:
        slack = B - used
        if slack <= 1e-12: break
        da = a - a[cur, np.arange(n)][None, :]
        dc = c - c[cur, np.arange(n)][None, :]
        ok = (da > 1e-12) & (dc > 1e-12) & (dc <= slack) & np.isfinite(dc)
        if not ok.any(): break
        ratio = np.where(ok, da/np.where(dc == 0, 1e-18, dc), -np.inf)
        k = np.unravel_index(np.argmax(ratio), ratio.shape)
        used += dc[k]; cur[k[1]] = k[0]; nsw += 1
        if nsw > 5000: break
    return idx[cur], a[cur, np.arange(n)].mean(), used, nsw

def summarize(name, u, B, gsel, acc, cost):
    mix = collections.Counter(CFG[int(i)] for i in gsel)
    top = ', '.join(f'{k}x{v/n:.0%}' for k, v in mix.most_common(5))
    ws = np.array([CFG[int(i)][0] for i in gsel], dtype=float)
    Ls = np.array([CFG[int(i)][1] for i in gsel], dtype=float)
    print(f'  {name:34s} acc={100*acc:6.2f}  spent={100*cost/B:6.2f}% of B  '
          f'slack={100*(1-cost/B):5.2f}%  |mix|={len(mix):2d}  '
          f'w:med={np.median(ws):.0f} mean={ws.mean():.1f}  '
          f'L:med={Ls.median() if hasattr(Ls,"median") else np.median(Ls):.0f}')
    print(f'      mix: {top}')
    return mix

# --------------------------------------------------------------------- run
W1  = [i for i, c in enumerate(CFG) if c[0] == 1]              # length-only
L2K = [i for i, c in enumerate(CFG) if c[1] == 2048]           # width-only

# label-free difficulty proxies
med_len = np.array([D['CTmed'][p] for p in pids])
agree   = np.array([max(collections.Counter(D['PRED'][p]).values())/len(D['PRED'][p])
                    for p in pids])

def bins_of(v, k):
    q = np.quantile(v, np.linspace(0, 1, k+1)[1:-1])
    return np.digitize(v, q)

def proxy_best(u, B, bins, nb):
    """exhaustive: one config per bin, subject to total budget."""
    masks = [bins == g for g in range(nb)]
    SA = np.stack([ACC[:, m].sum(axis=1) for m in masks])       # [nb, ncfg]
    SC = np.stack([np.where(ADM[:, m].all(axis=1), C[u][:, m].sum(axis=1), np.inf)
                   for m in masks])
    best = (-1, None)
    for combo in itertools.product(range(ncfg), repeat=nb):
        cc = sum(SC[g, combo[g]] for g in range(nb))
        if cc <= B + 1e-9:
            aa = sum(SA[g, combo[g]] for g in range(nb))/n
            if aa > best[0]: best = (aa, combo, cc)
    return best

rows = {}
for u in UNITS:
    B = C[u][xi].sum()
    print(f'\n================ unit: {UNAME[u]}   B = {B:.4g} (total over 500 problems) ================')
    fixed_tok_acc = ACC[xi].mean()
    print(f'  {"fixed (1,2048) [token-optimal]":34s} acc={100*fixed_tok_acc:6.2f}  '
          f'spent={100*C[u][xi].sum()/B:6.2f}% of B')
    fb = fixed_best(u, B)
    print(f'  {"BEST FIXED (difficulty-blind)":34s} acc={100*fb[1]:6.2f}  '
          f'spent={100*fb[2]/B:6.2f}% of B  slack={100*(1-fb[2]/B):5.2f}%  '
          f'cfg={CFG[fb[0]]}')
    sel, a1, c1, dual, lam = lagrangian(u, B)
    sel2, a2, c2, nsw = greedy_fill(u, B, sel)
    m = summarize('ORACLE adaptive (Lagrangian)', u, B, sel, a1, c1)
    m2 = summarize(f'ORACLE adaptive (+greedy fill, {nsw} sw)', u, B, sel2, a2, c2)
    print(f'      LP/dual upper bound on oracle mean acc = {100*dual:.2f}  (lambda*={lam:.4g})')
    # restricted oracle classes
    selL, aL, cL, dL, lamL = lagrangian(u, B, W1)
    selL2, aL2, cL2, _ = greedy_fill(u, B, selL, W1)
    print(f'  {"ORACLE length-only (w=1)":34s} acc={100*aL2:6.2f}  spent={100*cL2/B:6.2f}% of B')
    selW, aW, cW, dW, lamW = lagrangian(u, B, L2K)
    selW2, aW2, cW2, _ = greedy_fill(u, B, selW, L2K)
    print(f'  {"ORACLE width-only (L=2048)":34s} acc={100*aW2:6.2f}  spent={100*cW2/B:6.2f}% of B')
    # proxies
    prox = {}
    for pname, v in (('median gen length', med_len), ('modal agreement', agree)):
        for nb in (2, 3):
            aa, combo, cc = proxy_best(u, B, bins_of(v, nb), nb)
            prox[(pname, nb)] = aa
            print(f'  proxy[{pname}, {nb} bins]            acc={100*aa:6.2f}  '
                  f'spent={100*cc/B:6.2f}%  cfgs={[CFG[i] for i in combo]}')
    rows[u] = dict(B=B, tok_fixed=fixed_tok_acc, fixed=fb, oracle=a2,
                   oracle_lag=a1, dual=dual, lenonly=aL2, widthonly=aW2,
                   prox=prox, mix=m2, spent=c2/B)

print('\n\n================ SUMMARY TABLE (accuracy %, matched budget) ================')
hdr = f'{"policy class":38s}' + ''.join(f'{UNAME[u][:14]:>16s}' for u in UNITS)
print(hdr)
def line(name, f):
    print(f'{name:38s}' + ''.join(f'{f(rows[u]):>16.2f}' for u in UNITS))
line('fixed (1,2048) token-optimal', lambda r: 100*r['tok_fixed'])
line('BEST FIXED (blind)',           lambda r: 100*r['fixed'][1])
line('ORACLE adaptive (full grid)',  lambda r: 100*r['oracle'])
line('  LP upper bound',             lambda r: 100*r['dual'])
line('ORACLE length-only (w=1)',     lambda r: 100*r['lenonly'])
line('ORACLE width-only (L=2k)',     lambda r: 100*r['widthonly'])
for key in [('median gen length',2),('median gen length',3),('modal agreement',2),('modal agreement',3)]:
    line(f'proxy {key[0]} ({key[1]} bins)', lambda r, k=key: 100*r['prox'][k])

print('\n---- unit gaps vs the tokens column (accuracy points) ----')
for nm, f in (('best fixed', lambda r: r['fixed'][1]),
              ('oracle adaptive', lambda r: r['oracle']),
              ('oracle length-only', lambda r: r['lenonly'])):
    base = f(rows['tokens'])
    print(f'{nm:24s}' + ''.join(f'{100*(f(rows[u])-base):>+16.2f}' for u in UNITS))
print('\n---- paper-style contrast: token-optimal FIXED (1,2048) baseline ----')
for u in UNITS:
    r = rows[u]
    print(f'{UNAME[u]:26s} fixed {100*(r["fixed"][1]-rows["tokens"]["fixed"][1]):+6.2f}   '
          f'oracle {100*(r["oracle"]-rows["tokens"]["oracle"]):+6.2f}')
pickle.dump(rows, open(SCRATCH/'rows.pkl','wb'))
