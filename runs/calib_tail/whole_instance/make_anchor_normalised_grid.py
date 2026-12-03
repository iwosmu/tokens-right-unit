"""Post hoc sensitivity grid (c): the M1 grid with its measured tail rows scaled
to the level of the shipped low-batch rows.

M1 = runs/calib_tail/calib_h100_{7b,1p5b}.tailmeasured.jsonl (shipped grid, tail
rows replaced by measured rows; registered primary). The anchors of the same
run read above the shipped anchors (runs/calib_tail/summary.txt, column
"R_old/shipped"), so the measured tail rows sit at a higher level than the
shipped batch <= 64 rows they are interpolated against. Here every measured
row's rate is divided by the anchor ratio of its context (mean of the two
anchor cells, batch 16 and 64, three decimals as printed in summary.txt).
Power is unchanged; decode_s, joules and j_per_decode_tok follow the rate.

Not registered. Same grids as the first post hoc audit
(runs/calib_tail/audit.posthoc_anchor_normalised.txt).

    python runs/calib_tail/whole_instance/make_anchor_normalised_grid.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "runs" / "calib_tail" / "posthoc_anchor_normalised"
# R_old(measured) / R_old(shipped) at the anchor cells (batch 16, batch 64), per ctx
ANCHOR = {
    "7b": {512: (1.061, 1.043), 2048: (1.049, 1.035), 8192: (1.044, 1.022)},
    "1p5b": {512: (1.178, 1.145), 2048: (1.145, 1.077), 8192: (1.106, 1.044)},
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for m, by_ctx in ANCHOR.items():
        src = ROOT / "runs" / "calib_tail" / f"calib_h100_{m}.tailmeasured.jsonl"
        rows = [json.loads(l) for l in open(src)]
        n = 0
        for r in rows:
            if str(r.get("source", "")).startswith("measured:"):
                k = sum(by_ctx[r["ctx"]]) / 2
                r["decode_tok_s"] = r["decode_tok_s"] / k
                r["decode_s"] = r["decode_s"] * k
                r["joules"] = r["joules"] * k
                r["j_per_decode_tok"] = r["j_per_decode_tok"] * k
                r["source"] += ":anchor-normalised"
                n += 1
        dst = OUT / f"calib_h100_{m}.tailmeasured.jsonl"
        dst.write_text("".join(json.dumps(r) + "\n" for r in rows))
        ratios = {c: round(sum(v) / 2, 4) for c, v in by_ctx.items()}
        print(f"{m}: {n} measured rows scaled of {len(rows)} -> {dst.relative_to(ROOT)}; "
              f"anchor ratio per ctx {ratios}")


if __name__ == "__main__":
    main()
