#!/usr/bin/env python3
"""Phase F3b: Holdout – Messung (raw/phaseF-holdout/rs-runs.jsonl) gegen phase-f-predictions-holdout.json (v2.1 und v2)."""
import json, statistics as st
from collections import defaultdict
pred = json.load(open("phase-f-predictions-holdout.json"))["punkte"]
m = defaultdict(list)
for l in open("raw/phaseF-holdout/rs-runs.jsonl"):
    r = json.loads(l); m[(int(r["arm"][1:]), r["id"])].append((r["ab"]["dec_hit_rate"], r["summary"]["decode_tps_wall"], r["ab"]["dec_misses"] / (r["summary"]["completion_tokens"] - 1)))
print("| Kontext | Prompt | Treffer gemessen (Werte) | v2.1 | Δ Pkt | v2 | t/s gemessen (Werte) | v2.1 | Δ % | Treffer ok / t/s ok |")
print("|---|---|--:|--:|--:|--:|--:|--:|--:|---|")
for (c, p), xs in sorted(m.items()):
    h = st.median(x[0] for x in xs); t = st.median(x[1] for x in xs); v = pred[f"{c}:{p}"]
    dh = (h - v["v21"]["hit"]) * 100; dt = (t / v["v21"]["tps"] - 1) * 100
    print(f"| {c//1024}K | {p} | {h*100:.1f} ({'/'.join(f'{x[0]*100:.1f}' for x in xs)}) | {v['v21']['hit']*100:.1f} | {dh:+.1f} | {v['v2']['hit']*100:.1f} | "
          f"{t:.1f} ({'/'.join(f'{x[1]:.1f}' for x in xs)}) | {v['v21']['tps']:.1f} | {dt:+.1f} | {'ja' if abs(dh)<=3 else 'nein'} / {'ja' if abs(dt)<=7 else 'nein'} |")
