"""SGLang scheduler-log reader shared by the calibration-tail and
mixed-context summaries: "Decode batch" / "Prefill batch" lines with epoch
times. Log stamps are local wall-clock seconds; the node's UTC offset comes
from the job's node_clock.<job>.txt ("%Y-%m-%d %H:%M:%S %z")."""
import re
import statistics
from datetime import datetime, timedelta, timezone

TS = re.compile(r"^\[(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?: TP\d+)?\] (.*)$")
DEC = re.compile(r"Decode batch, #running-req: (\d+), #token: (\d+), token usage: ([\d.]+), "
                 r"cuda graph: (True|False), gen throughput \(token/s\): ([\d.]+), "
                 r"#queue-req: (\d+)")
PRE = re.compile(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")


def utc_offset(node_clock_path):
    txt = open(node_clock_path).read().split()
    z = txt[-1]
    sign = -1 if z[0] == "-" else 1
    return sign * (int(z[1:3]) * 3600 + int(z[3:5]) * 60)


def parse(path, offset_s):
    """-> (meta, events). event = dict(t, kind='dec'|'pre', B, K, thr, queue,
    graph, pure) ; pure = previous event was a decode line with the same B."""
    tz = timezone(timedelta(seconds=offset_s))
    text = open(path, errors="replace").read()
    meta = {}
    for key, pat in (("kv_budget", r"max_total_num_tokens=(\d+)"),
                     ("cuda_graph_max_bs", r"cuda_graph_max_bs=(\d+)"),
                     ("model", r"model_path='([^']+)'")):
        m = re.search(pat, text)
        meta[key] = (int(m.group(1)) if key != "model" else m.group(1)) if m else None
    events, prev = [], None
    for line in text.splitlines():
        m = TS.match(line)
        if not m:
            continue
        t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz).timestamp()
        body = m.group(2)
        d = DEC.search(body)
        if d:
            B = int(d.group(1))
            ev = dict(t=t, kind="dec", B=B, K=int(d.group(2)), thr=float(d.group(5)),
                      queue=int(d.group(6)), graph=d.group(4) == "True",
                      pure=(prev is not None and prev["kind"] == "dec" and prev["B"] == B))
            events.append(ev)
            prev = ev
            continue
        p = PRE.search(body)
        if p:
            ev = dict(t=t, kind="pre", new_seq=int(p.group(1)), new_tok=int(p.group(2)),
                      cached_tok=int(p.group(3)))
            events.append(ev)
            prev = ev
    return meta, events


def window(events, ta, tb, nominal):
    """Engine view of [ta, tb]. A stamp s covers real time [s, s+1), so the
    lines of the window are those with ta-1 < s <= tb."""
    dec = [e for e in events if e["kind"] == "dec" and ta - 1 < e["t"] <= tb]
    pre = [e for e in events if e["kind"] == "pre" and ta - 1 < e["t"] <= tb]
    if not dec:
        return dict(n_dec=0, b_max=None, at_nominal=None, queue_max=None, thr=None,
                    n_pure=0, k_med=None, n_pre=len(pre), graph=None)
    nom = [e for e in dec if e["B"] == nominal]
    pure = [e for e in nom if e["pure"] and e["thr"] > 0]
    return dict(n_dec=len(dec), b_max=max(e["B"] for e in dec),
                at_nominal=round(len(nom) / len(dec), 3),
                queue_max=max(e["queue"] for e in dec),
                thr=statistics.median(e["thr"] for e in pure) if pure else None,
                n_pure=len(pure),
                k_med=statistics.median(e["K"] for e in nom) if nom else None,
                n_pre=len(pre),
                graph=(all(e["graph"] for e in nom) if nom else None))
