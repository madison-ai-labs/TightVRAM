#!/usr/bin/env python3
# Anzahl und Dauer der GPU-Fenster aus ~/.the-box/audit.jsonl (Agent schreibt "fenster auf" / "fenster zu" mit Fenster-ID).
# Aufruf auf der Box: python3 fenster-stats.py [seit YYYY-MM-DD] [--liste]
import json, sys, collections, datetime as dt, os

seit = next((a for a in sys.argv[1:] if not a.startswith("-")), "2026-11-01")
liste = "--liste" in sys.argv
auf, zu = {}, {}
for l in open(os.path.expanduser("~/.the-box/audit.jsonl")):
    try:
        e = json.loads(l)
    except Exception:
        continue
    if e.get("tool") != "agent" or str(e.get("ts", ""))[:10] < seit:
        continue
    fid = e.get("fenster")
    if not fid or e.get("exit") not in (0, None):
        continue
    if e.get("script") == "fenster auf":
        auf[fid] = e
    elif e.get("script") == "fenster zu":
        zu[fid] = e

ts = lambda s: dt.datetime.strptime(s, "%Y-%m-%dT%H:%M:%S%z")
rows = []
for fid, a in sorted(auf.items(), key=lambda kv: kv[1]["ts"]):
    z = zu.get(fid)
    dauer = (ts(z["ts"]) - ts(a["ts"])).total_seconds() if z else None
    rows.append((a["ts"][:16], dauer, a.get("minuten"), (z or {}).get("grund", "offen/ohne zu"), a.get("grund", "")))

tage = collections.defaultdict(list)
for r in rows:
    tage[r[0][:10]].append(r[1] or 0)
print(f"GPU-Fenster seit {seit}: {len(rows)}, davon geschlossen {sum(1 for r in rows if r[1] is not None)}")
d = sorted(r[1] for r in rows if r[1] is not None)
if d:
    print(f"Dauer: Median {d[len(d)//2]/60:.1f} min, Summe {sum(d)/3600:.1f} h, max {d[-1]/60:.1f} min")
for t in sorted(tage):
    print(f"  {t}: {len(tage[t]):3d} Fenster, {sum(tage[t])/60:6.1f} min")
if liste:
    for r in rows:
        dd = f"{r[1]/60:6.1f}" if r[1] is not None else "     -"
        print(f"{r[0]} {dd} min (frist {r[2]}) | {r[3][:30]:30s} | {r[4][:90]}")
