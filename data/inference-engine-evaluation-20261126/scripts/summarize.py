#!/usr/bin/env python3
"""runs.jsonl → Markdown-Tabelle: Median (min–max) je Engine × Workload, nur kind=rep.
   summarize.py runs.jsonl [runs2.jsonl ...]"""
import json, sys, statistics as st
from collections import defaultdict
rows = defaultdict(list); ptoks = defaultdict(set); texts = defaultdict(list); fails = defaultdict(int)
for fn in sys.argv[1:]:
    for l in open(fn):
        r = json.loads(l)
        if r["kind"] != "rep": continue
        k = (r["engine"], r["id"])
        if r["status"] != 200 or not r["summary"]: fails[k] += 1; continue
        rows[k].append(r["summary"]); ptoks[k].add(r["summary"].get("prompt_tokens")); texts[k].append(r["text"])
def m(v):
    v = [x for x in v if x is not None]
    if not v: return "–"
    return f"{st.median(v):.1f} ({min(v):.1f}–{max(v):.1f})" if len(v) > 1 else f"{v[0]:.1f}"
ids = sorted({k[1] for k in rows}); engs = sorted({k[0] for k in rows})
print("| Workload | Engine | n | Prompt-Tok | TTFT s | Prefill t/s | Decode t/s | ITL p50 ms | ITL p95 ms | ITL p99 ms | Out-Tok | Läufe identisch |")
print("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|---|")
for i in ids:
    for e in engs:
        v = rows.get((e, i))
        if not v:
            if fails.get((e, i)): print(f"| {i} | {e} | 0 | FAIL {fails[(e,i)]} |");
            continue
        g = lambda key: [s.get(key) for s in v]
        same = "ja" if len(set(texts[(e, i)])) == 1 else f"nein ({len(set(texts[(e, i)]))} Varianten)"
        print(f"| {i} | {e} | {len(v)} | {','.join(map(str, ptoks[(e, i)]))} | {m(g('ttft_s'))} | {m(g('prefill_tps_wall'))} | "
              f"{m(g('decode_tps_wall'))} | {m(g('itl_p50_ms'))} | {m(g('itl_p95_ms'))} | {m(g('itl_p99_ms'))} | {m(g('completion_tokens'))} | {same} |")
