#!/usr/bin/env python3
"""llama-bench-JSONL -> Markdown-Tabelle (t/s Mittel ± Stdabw).
usage: bench-table.py file.jsonl [file2.jsonl ...]
Zeilen: n_cpu_moe x KV-Typ x ubatch; Spalten: pp512 pp4096 pp16384 tg128."""
import json, sys, collections
rows = collections.OrderedDict()
cols = []
for path in sys.argv[1:]:
    for line in open(path):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        key = (r.get("n_cpu_moe"), r["type_k"], r.get("n_ubatch"))
        test = f"pp{r['n_prompt']}" if r["n_gen"] == 0 else f"tg{r['n_gen']}"
        if test not in cols:
            cols.append(test)
        rows.setdefault(key, {})[test] = f"{r['avg_ts']:.1f} ± {r['stddev_ts']:.1f}"
cols.sort(key=lambda c: (c.startswith("tg"), int(c[2:])))
print("| n-cpu-moe | KV | ubatch | " + " | ".join(cols) + " |")
print("|---|---|---|" + "---|" * len(cols))
for (nc, kv, ub), v in rows.items():
    print(f"| {nc} | {kv} | {ub} | " + " | ".join(v.get(c, "OOM/–") for c in cols) + " |")
