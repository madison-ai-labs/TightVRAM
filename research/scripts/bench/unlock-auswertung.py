#!/usr/bin/env python3
"""gpu-unlock A/B: Tabellen aus ~/bench/gpu-unlock/<arm>/. Je Test und Modell die avg_ts jedes llama-bench-Prozesses.
usage: unlock-auswertung.py <basis> <arm> [<arm> ...]"""
import json, os, statistics as st, sys

base, arms = sys.argv[1], sys.argv[2:]


def rows(arm, name):
    p = os.path.join(base, arm, name)
    if not os.path.exists(p):
        return {}
    res = {}
    for line in open(p):
        line = line.strip()
        if not line.startswith("{"):
            continue
        r = json.loads(line)
        k = (f"tg{r['n_gen']}" if r["n_gen"] else f"pp{r['n_prompt']}") + (f"@d{r['n_depth']}" if r.get("n_depth") else "")
        res.setdefault(k, []).append(r["avg_ts"])
    return res


for arm in arms:
    print(f"## {arm}: {open(os.path.join(base, arm, 'zustand.txt')).readline().strip()[-60:]}")
    for line in open(os.path.join(base, arm, "gemm.txt")):
        if line.startswith("{"):
            print("  gemm", line.strip())

for name in ("35b-flach.jsonl", "9b.jsonl", "35b-tiefe.jsonl"):
    print(f"\n### {name}")
    data = {a: rows(a, name) for a in arms}
    keys = sorted({k for d in data.values() for k in d})
    print("| Test | " + " | ".join(arms) + " | Median Δ zur ersten Spalte |")
    print("|---|" + "---|" * (len(arms) + 1))
    for k in keys:
        cells, meds = [], []
        for a in arms:
            v = data[a].get(k, [])
            cells.append(" / ".join(f"{x:.1f}" for x in v) or "–")
            meds.append(st.median(v) if v else None)
        d = []
        for m in meds[1:]:
            d.append(f"{(m / meds[0] - 1) * 100:+.1f} %" if m and meds[0] else "–")
        print(f"| {k} | " + " | ".join(cells) + " | " + ", ".join(d) + " |")
