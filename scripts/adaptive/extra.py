"""(a) budget-exhausting difficulty-BLIND baseline (randomised mixture of two
fixed configs -> upper concave envelope), (b) paired bootstrap CIs,
(c) finer proxy bins, (d) width-sandwich detail."""
import collections, pickle, random
from pathlib import Path
import numpy as np

SCRATCH = Path(__file__).resolve().parent
ACC = np.load(SCRATCH/'ACC.npy'); D = pickle.load(open(SCRATCH/'costs.pkl','rb'))
CFG, COST, ADM, pids = D['CFG'], D['COST'], D['ADM'], D['pids']
ncfg, n = ACC.shape
UNITS = ['tokens','seconds','J_ded','J_slot']
UNAME = {'tokens':'tokens','seconds':'seconds','J_ded':'J (dedicated)','J_slot':'J (slot-share)'}
C = {u: np.where(ADM, np.nan_to_num(COST[u], nan=np.inf), np.inf) for u in UNITS}
X = (1,2048); xi = CFG.index(X)
accg = ACC.mean(axis=1)

def lagrangian(u, B, subset=None):
    idx = np.array(sorted(subset) if subset is not None else range(ncfg))
    a, c = ACC[idx], C[u][idx]
    ar = np.arange(n)
    def solve(lam):
        s = a - lam*c
        j = np.lexsort((c, -s), axis=0)[0]
        return j, c[j,ar].sum(), a[j,ar].sum()/n
    j,c0,a0 = solve(0.0)
    if c0 <= B: return idx[j], a0, c0
    lo,hi = 0.0,1e-12
    while solve(hi)[1] > B: hi *= 4
    for _ in range(200):
        mid = .5*(lo+hi)
        if solve(mid)[1] <= B: hi = mid
        else: lo = mid
    j,cc,aa = solve(hi)
    return idx[j], aa, cc

def greedy_fill(u, B, choice, subset=None):
    idx = np.array(sorted(subset) if subset is not None else range(ncfg))
    a,c = ACC[idx], C[u][idx]; ar = np.arange(n)
    pos = {int(g):k for k,g in enumerate(idx)}
    cur = np.array([pos[int(g)] for g in choice]); used = c[cur,ar].sum()
    for _ in range(5000):
        slack = B-used
        if slack <= 1e-12: break
        da = a - a[cur,ar][None,:]; dc = c - c[cur,ar][None,:]
        ok = (da>1e-12)&(dc>1e-12)&(dc<=slack)&np.isfinite(dc)
        if not ok.any(): break
        r = np.where(ok, da/dc, -np.inf); k = np.unravel_index(np.argmax(r), r.shape)
        used += dc[k]; cur[k[1]] = k[0]
    return idx[cur], a[cur,ar].mean(), used

# ---------- difficulty-blind but budget-exhausting: randomised 2-config mix
def blind_mix(u, B):
    """Best difficulty-BLIND policy that exhausts B: randomise each problem
    (independently of its identity) between two fixed configs. Achievable set
    is the upper concave envelope of the (total cost, mean acc) points."""
    pts = sorted((C[u][i].sum(), accg[i], i) for i in range(ncfg) if ADM[i].all())
    par, best = [], -1.0                      # cost-ascending Pareto staircase
    for x,y,i in pts:
        if y > best: par.append((x,y,i)); best = y
    hull = []                                 # upper concave hull (monotone chain)
    for p in par:
        while len(hull) >= 2:
            (x0,y0,_),(x1,y1,_) = hull[-2], hull[-1]
            if (y1-y0)*(p[0]-x0) <= (p[1]-y0)*(x1-x0):
                hull.pop()                    # hull[-1] under the chord
            else:
                break
        hull.append(p)
    lo = max((p for p in hull if p[0] <= B+1e-9), key=lambda p: p[0])
    hi = min((p for p in hull if p[0] > B+1e-9), key=lambda p: p[0], default=None)
    if hi is None:
        return lo[1], (CFG[lo[2]],1.0), None, lo[0]/B
    t = (B-lo[0])/(hi[0]-lo[0])
    return (1-t)*lo[1]+t*hi[1], (CFG[lo[2]],1-t), (CFG[hi[2]],t), 1.0

# ---------- proxies with more bins
med_len = np.array([D['CTmed'][p] for p in pids])
agree = np.array([max(collections.Counter(D['PRED'][p]).values())/len(D['PRED'][p]) for p in pids])
def bins_of(v,k):
    q = np.quantile(v, np.linspace(0,1,k+1)[1:-1]); return np.digitize(v,q)

def proxy_lagr(u,B,bins,nb):
    """Lagrangian over bins (exact for large nb): per bin choose cfg maximising
    sum(acc)-lam*sum(cost); bisect lam."""
    masks = [bins==g for g in range(nb)]
    SA = np.stack([ACC[:,m].sum(axis=1) for m in masks])
    SC = np.stack([np.where(ADM[:,m].all(axis=1), C[u][:,m].sum(axis=1), np.inf) for m in masks])
    def solve(lam):
        s = SA - lam*SC
        j = np.lexsort((SC.T, -s.T), axis=0)[0]
        return j, SC[np.arange(nb),j].sum(), SA[np.arange(nb),j].sum()/n
    j,c0,a0 = solve(0.0)
    if c0 <= B: return a0, c0, [CFG[i] for i in j]
    lo,hi = 0.0,1e-12
    while solve(hi)[1] > B: hi*=4
    for _ in range(200):
        mid=.5*(lo+hi)
        if solve(mid)[1] <= B: hi=mid
        else: lo=mid
    j,cc,aa = solve(hi)
    # greedy top-up across bins
    used = cc; cur = j.copy()
    for _ in range(500):
        slack = B-used
        da = SA - SA[np.arange(nb),cur][:,None]; dc = SC - SC[np.arange(nb),cur][:,None]
        ok = (da>1e-12)&(dc>1e-12)&(dc<=slack)&np.isfinite(dc)
        if not ok.any(): break
        r = np.where(ok, da/dc, -np.inf); k = np.unravel_index(np.argmax(r), r.shape)
        used += dc[k]; cur[k[0]] = k[1]
    return SA[np.arange(nb),cur].sum()/n, used, [CFG[i] for i in cur]

# ---------------------------------------------------------------- run
res = {}
print('=== budget-exhausting difficulty-BLIND mixture (fair blind reference) ===')
for u in UNITS:
    B = C[u][xi].sum()
    a, p1, p2, spent = blind_mix(u, B)
    mixtxt = f'{p1[0]} x {p1[1]:.0%}' + (f' + {p2[0]} x {p2[1]:.0%}' if p2 else '')
    print(f'  {UNAME[u]:16s} B={B:.4g}  blind-mixture acc={100*a:6.2f}  ({mixtxt})')
    res[u] = dict(blind_mix=a)

print('\n=== proxy-adaptive with finer label-free difficulty bins ===')
print(f'  {"proxy":24s}' + ''.join(f'{UNAME[u]:>16s}' for u in UNITS))
for pname, v in (('median gen length', med_len), ('modal agreement', agree)):
    for nb in (2,3,5,10,20):
        out = []
        for u in UNITS:
            B = C[u][xi].sum()
            aa,cc,cfgs = proxy_lagr(u,B,bins_of(v,nb),nb)
            out.append(aa)
        print(f'  {pname+f" ({nb} bins)":24s}' + ''.join(f'{100*a:>16.2f}' for a in out))

print('\n=== oracle allocations: width/length distribution per unit ===')
sel_by_unit = {}
for u in UNITS:
    B = C[u][xi].sum()
    s,_ ,_ = lagrangian(u,B); s2,a2,c2 = greedy_fill(u,B,s)
    sel_by_unit[u] = s2
    ws = np.array([CFG[int(i)][0] for i in s2]); Ls = np.array([CFG[int(i)][1] for i in s2])
    q = lambda x,p: np.quantile(x,p)
    print(f'  {UNAME[u]:16s} acc={100*a2:6.2f}  w: p10={q(ws,.1):.0f} p25={q(ws,.25):.0f} '
          f'med={np.median(ws):.0f} p75={q(ws,.75):.0f} p90={q(ws,.9):.0f} mean={ws.mean():5.1f} | '
          f'L: med={np.median(Ls):.0f} mean={Ls.mean():6.0f} | '
          f'tok-weighted mean w={np.average(ws, weights=C["tokens"][s2,np.arange(n)]):5.1f}')
    mix = collections.Counter(CFG[int(i)] for i in s2)
    print(f'      full mix: ' + ', '.join(f'{k}:{v}' for k,v in mix.most_common()))

# ---------------------------------------------------------------- bootstrap
print('\n=== paired bootstrap over problems (B=2000, allocations fixed at point estimate) ===')
rng = random.Random(1)
idx_draws = [np.array([rng.randrange(n) for _ in range(n)]) for _ in range(2000)]
ar = np.arange(n)
def ci(delta_pp):
    ds = np.sort(np.array([delta_pp[i].mean() for i in idx_draws]))
    return ds[int(0.025*2000)], ds[int(0.975*2000)-1]

# fixed arm: paper's canonical pairs
print('  -- FIXED class (reproduces the paper) --')
tokfix = ACC[xi]
for u in UNITS:
    B = C[u][xi].sum()
    best = max((i for i in range(ncfg) if ADM[i].all() and C[u][i].sum() <= B),
               key=lambda i: accg[i])
    dpp = ACC[best]-tokfix
    lo,hi = ci(dpp)
    print(f'    {UNAME[u]:16s} (1,2048)->{str(CFG[best]):11s} d={100*dpp.mean():+6.2f} '
          f'95% CI [{100*lo:+.2f},{100*hi:+.2f}]')

print('  -- ORACLE-ADAPTIVE class: unit gap vs the token-budget oracle --')
base = ACC[sel_by_unit['tokens'], ar]
for u in UNITS:
    dpp = ACC[sel_by_unit[u], ar] - base
    lo,hi = ci(dpp)
    print(f'    {UNAME[u]:16s} d={100*dpp.mean():+6.2f} 95% CI [{100*lo:+.2f},{100*hi:+.2f}]')

print('  -- ORACLE-ADAPTIVE vs the paper-headline fixed (1,2048) --')
for u in UNITS:
    dpp = ACC[sel_by_unit[u], ar] - tokfix
    lo,hi = ci(dpp)
    print(f'    {UNAME[u]:16s} d={100*dpp.mean():+6.2f} 95% CI [{100*lo:+.2f},{100*hi:+.2f}]')

print('  -- how much is ORACLE ACCESS? oracle-adaptive minus best FIXED, same unit/budget --')
for u in UNITS:
    B = C[u][xi].sum()
    best = max((i for i in range(ncfg) if ADM[i].all() and C[u][i].sum() <= B),
               key=lambda i: accg[i])
    dpp = ACC[sel_by_unit[u], ar] - ACC[best]
    lo,hi = ci(dpp)
    print(f'    {UNAME[u]:16s} oracle-vs-bestfixed d={100*dpp.mean():+6.2f} '
          f'CI [{100*lo:+.2f},{100*hi:+.2f}]   oracle-vs-blindmix={100*(ACC[sel_by_unit[u],ar].mean()-res[u]["blind_mix"]):+6.2f}')
