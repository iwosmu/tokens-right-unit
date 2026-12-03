"""Robustness: does the adaptive-class unit gap hold at every token-frontier
anchor, not just (1,2048)?  Plus the blind-mixture class unit gaps."""
import collections, pickle
from pathlib import Path
import numpy as np

SCRATCH = Path(__file__).resolve().parent
ACC = np.load(SCRATCH/'ACC.npy'); D = pickle.load(open(SCRATCH/'costs.pkl','rb'))
CFG, COST, ADM = D['CFG'], D['COST'], D['ADM']
ncfg, n = ACC.shape; ar = np.arange(n)
UNITS = ['tokens','seconds','J_ded','J_slot']
C = {u: np.where(ADM, np.nan_to_num(COST[u], nan=np.inf), np.inf) for u in UNITS}
accg = ACC.mean(axis=1)
TOT = {u: np.array([C[u][i].sum() for i in range(ncfg)]) for u in UNITS}
FULL = np.array([ADM[i].all() for i in range(ncfg)])

def lagr(u,B,subset=None):
    idx = np.array(sorted(subset) if subset is not None else range(ncfg))
    a,c = ACC[idx], C[u][idx]
    def solve(lam):
        s = a-lam*c; j = np.lexsort((c,-s),axis=0)[0]
        return j, c[j,ar].sum()
    j,c0 = solve(0.0)
    if c0<=B: cur=j
    else:
        lo,hi=0.0,1e-12
        while solve(hi)[1]>B: hi*=4
        for _ in range(200):
            mid=.5*(lo+hi)
            if solve(mid)[1]<=B: hi=mid
            else: lo=mid
        cur,_=solve(hi)
    used = c[cur,ar].sum()
    for _ in range(5000):
        slack=B-used
        if slack<=1e-12: break
        da=a-a[cur,ar][None,:]; dc=c-c[cur,ar][None,:]
        ok=(da>1e-12)&(dc>1e-12)&(dc<=slack)&np.isfinite(dc)
        if not ok.any(): break
        with np.errstate(all='ignore'):
            r=np.where(ok,da/dc,-np.inf)
        k=np.unravel_index(np.argmax(r),r.shape); used+=dc[k]; cur[k[1]]=k[0]
    return idx[cur], a[cur,ar].mean(), used/B

def bestfixed(u,B):
    cand=[i for i in range(ncfg) if FULL[i] and TOT[u][i]<=B+1e-9]
    i=max(cand,key=lambda i:accg[i]); return i, accg[i], TOT[u][i]/B

def blindmix(u,B):
    pts=sorted((TOT[u][i],accg[i],i) for i in range(ncfg) if FULL[i])
    par,b=[],-1
    for x,y,i in pts:
        if y>b: par.append((x,y,i)); b=y
    h=[]
    for p in par:
        while len(h)>=2 and (h[-1][1]-h[-2][1])*(p[0]-h[-2][0]) <= (p[1]-h[-2][1])*(h[-1][0]-h[-2][0]):
            h.pop()
        h.append(p)
    lo=max((p for p in h if p[0]<=B+1e-9),key=lambda p:p[0])
    hi=min((p for p in h if p[0]>B+1e-9),key=lambda p:p[0],default=None)
    if hi is None: return lo[1]
    t=(B-lo[0])/(hi[0]-lo[0]); return (1-t)*lo[1]+t*hi[1]

# token-optimal frontier under per-problem-summed token cost
front=[i for i in range(ncfg) if FULL[i] and not any(
    FULL[o] and TOT['tokens'][o]<=TOT['tokens'][i] and accg[o]>accg[i] for o in range(ncfg))]
front.sort(key=lambda i: TOT['tokens'][i])

print('token-optimal frontier anchors (per-problem-summed token cost):')
print(f'{"anchor":12s}{"acc":>7s} |' + ''.join(f'{u+" fx/or":>18s}' for u in UNITS[1:]))
for i in front:
    Bt=TOT['tokens'][i]
    _,a_ft,_ = bestfixed('tokens',Bt); _,a_ot,_ = lagr('tokens',Bt)
    row=f'{str(CFG[i]):12s}{100*accg[i]:7.2f} |'
    for u in UNITS[1:]:
        B=TOT[u][i]
        _,a_f,sf = bestfixed(u,B); _,a_o,so = lagr(u,B)
        row+=f'  {100*(a_f-a_ft):+6.2f}/{100*(a_o-a_ot):+6.2f}'
    print(row)

print('\nblind-MIXTURE class (budget-exhausting, difficulty-blind) unit gaps at (1,2048):')
xi=CFG.index((1,2048))
b0=blindmix('tokens',TOT['tokens'][xi])
for u in UNITS:
    a=blindmix(u,TOT[u][xi])
    print(f'  {u:8s} acc={100*a:6.2f}  gap vs tokens = {100*(a-b0):+6.2f}')
