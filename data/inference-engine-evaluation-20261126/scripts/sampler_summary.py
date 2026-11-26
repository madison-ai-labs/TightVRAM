#!/usr/bin/env python3
"""runs.jsonl.sampler.jsonl → je Engine (über die Zeitfenster der Requests): Peak VRAM, Peak RSS, VmLck/VmPin, min MemAvailable,
Swap-in/out-Delta, Major-Fault-Delta, GPU-Util Mittel während Requests, max Temp, Leistung Mittel.
   sampler_summary.py runs.jsonl"""
import json, sys
from collections import defaultdict
runs = [json.loads(l) for l in open(sys.argv[1])]
win = defaultdict(list)
for r in runs: win[r["engine"]].append((r["t_send"], r.get("t_end", r["t_send"])))
S = [json.loads(l) for l in open(sys.argv[1] + ".sampler.jsonl")]
print("| Engine | Peak VRAM MiB | Peak RSS GiB | VmLck/VmPin GiB | min MemAvail GiB | Swap in/out MiB | Major Faults | GPU-Util % (Mittel) | max GPU °C | GPU W (Mittel) |")
print("|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
for e, ws in win.items():
    lo, hi = min(w[0] for w in ws), max(w[1] for w in ws)
    s = [x for x in S if lo <= x["t"] <= hi and x.get("gpu") and len(x["gpu"]) >= 6]
    if not s: continue
    vram = max(float(x["gpu"][0]) for x in s)
    util = sum(float(x["gpu"][1]) for x in s) / len(s)
    temp = max(float(x["gpu"][5]) for x in s); pw = sum(float(x["gpu"][4]) for x in s) / len(s)
    pr = [x["proc"] for x in s if "proc" in x and "VmRSS" in x["proc"]]
    rss = max(p["VmRSS"] for p in pr) / 2**20 if pr else float("nan")
    lck = max(p.get("VmLck", 0) + p.get("VmPin", 0) for p in pr) / 2**20 if pr else float("nan")
    maj = (pr[-1]["majflt"] - pr[0]["majflt"]) if pr else "–"
    ma = min(x["vm"]["MemAvailable"] for x in s) / 2**20
    si = (s[-1]["vm"]["pswpin"] - s[0]["vm"]["pswpin"]) * 4 / 1024; so = (s[-1]["vm"]["pswpout"] - s[0]["vm"]["pswpout"]) * 4 / 1024
    print(f"| {e} | {vram:.0f} | {rss:.2f} | {lck:.2f} | {ma:.2f} | {si:.0f}/{so:.0f} | {maj} | {util:.0f} | {temp:.0f} | {pw:.0f} |")
