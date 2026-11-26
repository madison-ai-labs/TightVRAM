#!/usr/bin/env python3
"""Tabelle aus memfd-roh/*.json (lifecycle.py). Aufruf: python3 auswerten.py <roh-verzeichnis>"""
import json, sys, statistics
from pathlib import Path

D = Path(sys.argv[1] if len(sys.argv) > 1 else "raw/memfd-lauf3")
REIHE = ["p0-alt-start", "p1-erster-start", "p2-warmer-neustart", "p2-warmer-neustart-2", "p3-profil-coding-fast",
         "p3-profil-zurueck-coding-pf", "p5-absturz-sigkill", "p4-modell-heretic-dio", "p4-heretic-dio-neustart",
         "p4-modell-heretic-auto", "p4-zurueck-coding-pf", "p0-alt-stop", "p6-stopp"]

print("| Schritt | bis /health | memfd laut Log | Store danach | min MemAvailable | max Shmem | max Cache ohne Shmem | MemAvailable danach |")
print("|---|---|---|---|---|---|---|---|")
for n in REIHE:
    f = D / f"{n}.json"
    if not f.exists():
        continue
    r = json.loads(f.read_text())
    mf = [l.split("llama-memfd: ", 1)[1] for l in r["journal"] if "llama-memfd: " in l and "erhalten" not in l]
    kurz = "; ".join(m.split(",")[0] if m.startswith(("wiederhergestellt", "veroeffentlicht")) else m for m in mf)
    s = r["speicher_waehrend"]
    h = f"{r['bis_health_s']} s" if r["bis_health_s"] is not None else "–"
    print(f"| {n} | {h} | {kurz or '–'} | {r['unit'].get('NFileDescriptorStore')} | {s['min_MemAvailable_GB']} GB | "
          f"{s['max_Shmem_GB']} GB | {s['max_Cached_ohne_Shmem_GB']} GB | {r['mem_nach']['MemAvailable']} GB |")

print()
print("| Build/Zustand | pp t/s (je Lauf) | tg t/s (je Lauf) | pp Median | tg Median |")
print("|---|---|---|---|---|")
for n in ("alt", "neu-frisch", "neu-wiederhergestellt"):
    f = D / f"bench-{n}.json"
    if not f.exists():
        continue
    b = json.loads(f.read_text())
    pp = [x["pp_tps"] for x in b]
    tg = [x["tg_tps"] for x in b]
    print(f"| {n} | {' / '.join(map(str, pp))} | {' / '.join(map(str, tg))} | {statistics.median(pp)} | {statistics.median(tg)} |")
