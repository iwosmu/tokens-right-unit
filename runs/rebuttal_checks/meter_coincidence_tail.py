"""Review-period check (2026-10-25): instance-meter (dedicated-total)
energy pick vs latency pick per token-frontier row at b=0..64, shipped vs tail-patched
grid. Point picks only (no bootstrap). Usage: ... MATRIX KV CALIB..."""
import sys, json, importlib.util
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
def _load(n,p):
    s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
rrl=_load("rrl",ROOT/"scripts/rank_reversal_load.py");cm=_load("cm",ROOT/"scripts/costmodel.py")
matrix,kv=sys.argv[1],int(sys.argv[2])
d=json.load(open(matrix));n=len(d["pids"]);keys=list(map(tuple,d["configs"]))
accm,toks,profs=(dict(zip(keys,d[k])) for k in ("acc","toks","profiles"))
for calib in sys.argv[3:]:
    Pt,Rt,B,C,_=rrl.load_calib(Path(calib),kv);P=rrl.make_grid_fn(Pt,B,C);R=rrl.make_grid_fn(Rt,B,C);feas=cm.make_feasibility(Pt,C);maxb=B[-1]
    print("==",Path(calib).name)
    for b in [0,8,16,32,64]:
        cf={}
        for k in keys:
            if b+k[0]>maxb: continue
            sc=cm.profile_costs(profs[k],b,P,R,feas,prompt=120)
            if sc is None: continue
            cf[k]=(sum(accm[k])/n,toks[k],sc["joules_total"],sc["seconds"])
        fr=sorted([k for k in cf if not any(cf[o][1]<=cf[k][1] and cf[o][0]>cf[k][0] for o in cf)],key=lambda k:cf[k][1])
        diff=[];rows=0;picks=[]
        for x in fr:
            yj=max((k for k in cf if cf[k][2]<=cf[x][2]),key=lambda k:cf[k][0])
            ys=max((k for k in cf if cf[k][3]<=cf[x][3]),key=lambda k:cf[k][0])
            if yj==x and ys==x: continue
            rows+=1
            if yj!=ys: diff.append((x,yj,ys))
        print(f" b={b:2d} rows with a reversal {rows}, J-pick != S-pick on {len(diff)}: {diff}")
