#!/usr/bin/env python3
"""Phase F3: Validierung – Messung (raw/phaseF-val/rs-runs.jsonl) gegen phase-f-predictions.json. val_compare.py"""
import json, statistics as st
from collections import defaultdict
pred = json.load(open("phase-f-predictions.json"))["punkte"]
m = defaultdict(list)
for l in open("raw/phaseF-val/rs-runs.jsonl"):
    r = json.loads(l); s = r["summary"]
    m[(int(r["arm"][1:]), r["id"])].append((r["ab"]["dec_hit_rate"], s["decode_tps_wall"], s["completion_tokens"], s["prompt_tokens"], r.get("finish_reason")))
print("| Kontext | Prompt | n Token | Treffer gemessen | vorhergesagt | Δ Pkt | t/s gemessen | vorhergesagt (alle / robust) | Δ % (alle) | ok? |")
print("|---|---|--:|--:|--:|--:|--:|--:|--:|---|")
ok = 0; tot = 0
for (ctx, pid), xs in sorted(m.items()):
    h = st.median(x[0] for x in xs); t = st.median(x[1] for x in xs)
    p = pred.get(f"{ctx}:{pid}")
    if not p: continue
    dh = (h - p["alle"]["hit"]) * 100; dt = (t / p["alle"]["tps"] - 1) * 100
    good = abs(dh) <= 3 and abs(dt) <= 7; ok += good; tot += 1
    print(f"| {ctx//1024}K | {pid} | {'/'.join(str(x[2]) for x in xs)} | {h*100:.1f} | {p['alle']['hit']*100:.1f} | {dh:+.1f} | {t:.1f} | "
          f"{p['alle']['tps']:.1f} / {p['robust']['tps']:.1f} | {dt:+.1f} | {'ja' if good else 'nein'} |")
print(f"\n{ok}/{tot} Punkte innerhalb ±3 Pkt und ±7 %")
