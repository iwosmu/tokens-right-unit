"""Pool the Latin-square serving replicates for p5_four_intervals.py.

Each replicate file is self-contained (its own RUN_HEADER and query indices
0..119). Pairing must stay within-replicate, so query indices are offset by
rep*1000 before concatenation; the merged header carries the total count.

    python scripts/p5_ls_pool.py runs/p5_four_ls/serve.rep{0,1,2,3}.5562514.jsonl \
        > /tmp/serve.ls_pooled.jsonl
    python runs/p5_four_intervals.py --input /tmp/serve.ls_pooled.jsonl
"""
import json
import sys


def main():
    files = sys.argv[1:]
    if len(files) < 2:
        raise SystemExit("usage: p5_ls_pool.py serve.rep0.jsonl serve.rep1.jsonl ...")
    header, total = None, 0
    for rep, path in enumerate(files):
        for line in open(path):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("marker") == "RUN_HEADER":
                total += int(d["queries"])
                if header is None:
                    header = d
                continue
            if "qi" in d:
                d["qi"] = int(d["qi"]) + rep * 1000
            print(json.dumps(d))
    header["queries"] = total
    header["note"] = f"pooled {len(files)} replicates, qi offset rep*1000"
    print(json.dumps(header))


if __name__ == "__main__":
    main()
