"""Review-period check (2026-10-25): headline-row cost ratios, b=0 dedicated-total,
on the shipped 7B grid and the post-deadline patched grids (../next/runs/insitu/).
Usage: .venv/bin/python runs/rebuttal_checks/headline_ratio_grids.py CALIB..."""
import sys, json, importlib.util
from pathlib import Path
from functools import lru_cache
ROOT = Path(__file__).resolve().parents[2]
def _load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
rrl = _load("rrl", ROOT/"scripts/rank_reversal_load.py"); cm = _load("cm", ROOT/"scripts/costmodel.py")
d = json.load(open(ROOT/"runs/h100_7b/math500.accmatrix_16k.json"))
keys = list(map(tuple, d["configs"])); profs = dict(zip(keys, d["profiles"]))
for calib in sys.argv[1:]:
    Pt, Rt, B, C, _ = rrl.load_calib(Path(calib), 1201907)
    P = lru_cache(None)(rrl.make_grid_fn(Pt, B, C)); R = lru_cache(None)(rrl.make_grid_fn(Rt, B, C))
    feas = cm.make_feasibility(Pt, C)
    c = {k: cm.profile_costs(profs[k], 0, P, R, feas, prompt=120) for k in [(1,2048),(32,1024),(64,1024)]}
    for a, b in [((64,1024),(1,2048)), ((32,1024),(1,2048)), ((64,1024),(32,1024))]:
        print(Path(calib).name, a, b, "T %.3f J %.3f" % (c[a]["seconds"]/c[b]["seconds"], c[a]["joules_total"]/c[b]["joules_total"]))
