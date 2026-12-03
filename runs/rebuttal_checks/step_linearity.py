"""Review-period check (2026-10-25): is calibrated decode step time 1/r(B,c)
linear in context c at fixed batch B? If so, a mixed-context batch prices to
first order like a matched batch at its mean context. Shipped 7B H100 grid.
Usage: .venv/bin/python runs/rebuttal_checks/step_linearity.py"""
import importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
s = importlib.util.spec_from_file_location("rrl", ROOT/"scripts/rank_reversal_load.py")
rrl = importlib.util.module_from_spec(s); s.loader.exec_module(rrl)
P, R, B, C, _ = rrl.load_calib(ROOT/"runs/calib_h100_7b/calib.jsonl", 1201907)
for b in B:
    cs = [c for c in C if (b, c) in R]
    if len(cs) < 3 or b >= 128:  # batch>=128 rows are wave-executed (BUGS.md post-deadline)
        continue
    st = np.array([1/R[(b, c)] for c in cs]); x = np.array(cs, float)
    A = np.vstack([np.ones_like(x), x]).T; co = np.linalg.lstsq(A, st, rcond=None)[0]
    print(f"B={b:3d} ctx {cs[0]}-{cs[-1]} step {1e3*st.min():.1f}-{1e3*st.max():.1f} ms  "
          f"linear fit max rel err {np.max(np.abs(A@co - st)/st):.3f}")
