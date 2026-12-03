"""In-situ field predictions for the calibration-tail cells, written BEFORE
the re-measurement (runs/calib_tail/PREANALYSIS.md).

For every cell of slurm/calib_tail_mixed.slurm it evaluates the in-situ cost
field of the companion repository (../next/insitu, InsituField) at the cell's
batch and at the resident token count the shipped calibration had for that
ctx label (label_tokens: prompt tokens plus mid-window generated tokens):
per-stream and aggregate decode rate (calibration-only rate fit = primary,
all-source fit = secondary) and steady-state decode board power. It also
stores the model rows in harness/calibrate.py's row format, so the analysis
can fill a cell the engine cannot hold without touching ../next again.

    AAAI27_ROOT=. PYTHONPATH=../next .venv/bin/python scripts/calib_tail_predict.py \
        --out runs/calib_tail/predictions.insitu.json
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT.parent / "next"))
from insitu.field import InsituField  # noqa: E402

CELLS = {
    "7b": [(16, 512, "anchor"), (64, 512, "anchor"), (128, 512, "tail"), (256, 512, "tail"),
           (512, 512, "tail"), (16, 2048, "anchor"), (64, 2048, "anchor"), (128, 2048, "tail"),
           (256, 2048, "tail"), (416, 2048, "feasible"), (512, 2048, "tail"),
           (16, 8192, "anchor"), (64, 8192, "anchor"), (112, 8192, "feasible"),
           (128, 8192, "tail")],
    "1p5b": [(16, 512, "anchor"), (64, 512, "anchor"), (128, 512, "tail"), (256, 512, "tail"),
             (512, 512, "tail"), (16, 2048, "anchor"), (64, 2048, "anchor"), (128, 2048, "tail"),
             (256, 2048, "tail"), (512, 2048, "tail"), (16, 8192, "anchor"), (64, 8192, "anchor"),
             (128, 8192, "tail"), (256, 8192, "tail")],
}
TAG = {"7b": "r1-7b", "1p5b": "r1-1.5b"}
GRID = {"7b": "runs/calib_h100_7b/calib.jsonl", "1p5b": "runs/calib_h100_1p5b/calib.jsonl"}
GEN = 256
# the fit the September patched grids (../next/runs/insitu/*_tailpatched.jsonl,
# the grids behind runs/insitu_audit) used for each model's tail rows
REF_FIT = {"7b": "calib_only", "1p5b": "all"}


def shipped(path):
    cells = {}
    for line in open(path):
        r = json.loads(line)
        cells.setdefault((r["batch"], r["ctx"]), []).append(r)
    med = statistics.median
    return {k: dict(decode_tok_s=med(r["decode_tok_s"] for r in v),
                    mean_w=med(r["mean_w"] for r in v),
                    prefill_s=med(r["prefill_s"] for r in v),
                    decode_s=med(r["decode_s"] for r in v)) for k, v in cells.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = {}
    for m, cells in CELLS.items():
        fc = InsituField(TAG[m], "calib_only")
        fa = InsituField(TAG[m], "all")
        ship = shipped(ROOT / GRID[m])
        kv = fc.kv_budget
        res = []
        print(f"== {m}: kv_budget {kv}, label_tokens {fc.label_tokens}, reference fit {REF_FIT[m]}")
        print("  B   ctx   role     | resident tok | prompt+gen fits KV | shipped tok/s, W |"
              " in-situ tok/s (calib-only / all), W | reference-fit / shipped rate")
        for b, c, role in cells:
            tok = fc.label_tokens[str(c)]
            prompt = tok - GEN / 2          # label_tokens is the mid-window resident count
            need = b * (prompt + GEN)
            fits = need <= kv
            b_max = int(kv // (prompt + GEN))
            rc = fc.rate(b, tok)[0]
            ra = fa.rate(b, tok)[0]
            p = fc.power(b, tok)
            s = ship.get((b, c))
            ref = fc if REF_FIT[m] == "calib_only" else fa
            rr = ref.rate(b, tok)[0]
            row = dict(batch=b, ctx=c, role=role, resident_tokens=tok, prompt_tokens=prompt,
                       ref_fit=REF_FIT[m], insitu_ref_tok_s=rr * b,
                       kv_need=need, kv_fits=fits, kv_max_batch=b_max,
                       insitu_stream_tok_s=rc, insitu_tok_s=rc * b,
                       insitu_all_tok_s=ra * b, insitu_w=p,
                       shipped_tok_s=s["decode_tok_s"] if s else None,
                       shipped_w=s["mean_w"] if s else None,
                       model_rows=ref._model_rows(b, c, GEN, 5))
            if not fits:
                # the engine holds at most b_max of these requests: predict there too
                row.update(insitu_at_kv_max=dict(batch=b_max, tok_s=ref.rate(b_max, tok)[0] * b_max,
                                                 w=ref.power(b_max, tok)))
            res.append(row)
            ratio = (rr * b / s["decode_tok_s"]) if s else float("nan")
            sw = f"{s['decode_tok_s']:8.1f} {s['mean_w']:6.1f}" if s else "       -      -"
            print(f"{b:4d} {c:5d} {role:9s}| {tok:9.0f}    | {'yes' if fits else f'NO (max {b_max})':14s} | {sw} |"
                  f" {rc*b:8.1f} / {ra*b:8.1f}  {p:6.1f} | {ratio:5.2f}")
        out[m] = dict(kv_budget=kv, label_tokens=fc.label_tokens, cells=res)
    json.dump(out, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
