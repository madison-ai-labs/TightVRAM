#!/usr/bin/env python3
"""Phase F4: Decode-gewichtetes Mittel je Kontext/Slots und Politik aus sim2-JSON. f4_table.py sim2-f4.json"""
import json, sys
from collections import defaultdict
s = json.load(open(sys.argv[1])); g = defaultdict(list)
for k, r in s.items(): g[(r["ctx"], r["slots"])].append(r)
pols = [p for p in next(iter(s.values())) if isinstance(next(iter(s.values()))[p], dict)]
print("| Kontext (Slots) | Politik | Treffer % | t/s σ0 | t/s σ1 | Uploads/Token | PCIe-Auslastung |")
print("|---|---|--:|--:|--:|--:|--:|")
for (ctx, sl) in sorted(g):
    rs = g[(ctx, sl)]; W = sum(r["decode"] for r in rs)
    for p in pols:
        f = lambda key: sum(r[p][key] * r["decode"] for r in rs) / W
        # t/s: harmonisch über Token-Zeit gewichtet
        t0 = sum(r["decode"] / r[p]["tps_s0"] for r in rs) / W; t1 = sum(r["decode"] / r[p]["tps_s1"] for r in rs) / W
        print(f"| {ctx//1024}K ({sl}) | {p} | {f('hit')*100:.1f} | {1/t0:.1f} | {1/t1:.1f} | {f('ups_tok'):.1f} | {f('pcie_util')*100:.0f} % |")
