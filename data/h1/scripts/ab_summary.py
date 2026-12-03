#!/usr/bin/env python3
"""Auswertung Phase E A/B: ab_summary.py raw/phaseE-ab/runs.jsonl [ARM_REF ARM_TEST ...]"""
import json, sys, statistics as st
from collections import defaultdict
recs = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
arms = sys.argv[2:] or ["A", "B"]
ids = ["chat", "code", "json", "ctx16k"]
d = defaultdict(list)
for r in recs:
    s, ab = r["summary"], r["ab"]
    d[(r["arm"], r["id"])].append((r["block"], s.get("decode_tps_wall"), s.get("prefill_tps_wall"), ab["dec_hit_rate"],
                                   s.get("itl_p50_ms"), s.get("itl_p99_ms"), r["status"], r.get("finish_reason")))
med = lambda xs: st.median(xs)
print("| Workload | Arm | Decode t/s Median (min–max) | Decode-Treffer % Median (min–max) | Prefill t/s Median | ITL p50/p99 ms | Blöcke |")
print("|---|---|--:|--:|--:|--:|---|")
for w in ids:
    for a in arms:
        v = d[(a, w)]
        if not v: continue
        dec = [x[1] for x in v]; hit = [100 * x[3] for x in v]; pre = [x[2] for x in v]
        print(f"| {w} | {a} | {med(dec):.2f} ({min(dec):.2f}–{max(dec):.2f}) | {med(hit):.1f} ({min(hit):.1f}–{max(hit):.1f}) | "
              f"{med(pre):.0f} | {med([x[4] for x in v]):.1f} / {med([x[5] for x in v]):.1f} | {','.join(str(x[0]) for x in v)} |")
ref = arms[0]
for t in arms[1:]:
    print(f"\n**{t} gegen {ref}**\n")
    print("| Workload | Decode-Verhältnis (Median) | min(T) > max(R) | Gewinn (≥1,10 und Trennung) | Δ Treffer (Pkt.) | Prefill-Verhältnis |")
    print("|---|--:|---|---|--:|--:|")
    ratios, wins, losses = [], 0, 0
    for w in ids:
        R, T = d[(ref, w)], d[(t, w)]
        if not R or not T: continue
        rd, td = [x[1] for x in R], [x[1] for x in T]
        q = med(td) / med(rd); ratios.append(q)
        sep = min(td) > max(rd); win = q >= 1.10 and sep; wins += win; losses += q < 0.97
        dh = med([100 * x[3] for x in T]) - med([100 * x[3] for x in R])
        pq = med([x[2] for x in T]) / med([x[2] for x in R])
        print(f"| {w} | {q:.3f} | {'ja' if sep else 'nein'} | {'ja' if win else 'nein'} | {dh:+.1f} | {pq:.3f} |")
    if ratios:
        print(f"\nMedian der Verhältnisse: {med(ratios):.3f}; Gewinne {wins}/{len(ratios)}, Verluste (<0,97) {losses}")
bad = [r for r in recs if r["status"] != 200 or r.get("finish_reason") not in ("length", "stop") or r["probe"]["status"] != 200]
print(f"\nfehlerhafte Requests: {len(bad)}")
