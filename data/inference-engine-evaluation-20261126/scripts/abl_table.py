#!/usr/bin/env python3
"""Ablations-Tabelle: abl_table.py PREFIX VARIANTE... → Median Decode je Workload + Prefill 22K/77K (aus raw/PREFIX-VARIANTE/runs.jsonl)."""
import json, statistics as st, sys
prefix, vs = sys.argv[1], sys.argv[2:]
ids = ["chat", "code", "json", "ctx4k", "ctx16k", "ctx64k"]
data = {}
for v in vs:
    rows = {}
    try:
        for l in open(f"raw/{prefix}-{v}/runs.jsonl"):
            r = json.loads(l)
            if r["kind"] == "rep" and r["summary"]:
                rows.setdefault(r["id"], []).append(r["summary"])
    except FileNotFoundError:
        pass
    data[v] = rows
used = [i for i in ids if any(i in d for d in data.values())]
def med(rows, i, k):
    x = [s[k] for s in rows.get(i, []) if s.get(k)]
    return st.median(x) if x else None
fmt = lambda x, n=1: "–" if x is None else f"{x:.{n}f}"
print("| Variante | " + " | ".join(f"{i} Decode" for i in used) + " | " + " | ".join(f"{i} Prefill" for i in used if i.startswith("ctx")) + " |")
print("|---|" + "--:|" * (len(used) + sum(i.startswith("ctx") for i in used)))
for v in vs:
    d = data[v]
    print(f"| {v} | " + " | ".join(fmt(med(d, i, "decode_tps_wall")) for i in used) + " | "
          + " | ".join(fmt(med(d, i, "prefill_tps_wall"), 0) for i in used if i.startswith("ctx")) + " |")
