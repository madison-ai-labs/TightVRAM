#!/usr/bin/env python3
"""Fasst perf-stat-Ausgaben von uncore_imc zusammen (CSV, -x,).
- Zeitreihe (-I): Rate pro Intervall; "Plateau" = Median der Intervalle mit > 50 % der Spitzenrate.
- Gesamtzählung (ohne -I): Summe / Laufzeit aus der perf-Kopfzeile ist nicht enthalten → nur MiB.
usage: imc-summary.py <datei.imc|csv> [...]"""
import sys, statistics

def parse(path):
    rows = {}   # t -> {event: MiB}
    for line in open(path):
        if not line.strip() or line.startswith('#'):
            continue
        f = line.strip().split(',')
        try:
            if len(f) >= 4 and f[0].replace('.', '').isdigit() and 'uncore_imc' in f[3]:
                t, v, ev = float(f[0]), float(f[1]), f[3]
            elif 'uncore_imc' in f[2]:
                t, v, ev = None, float(f[0]), f[2]
            else:
                continue
        except (ValueError, IndexError):
            continue
        rows.setdefault(t, {})[ev.split('/')[1]] = v
    return rows

for p in [a for a in sys.argv[1:] if a != "-v"]:
    rows = parse(p)
    if None in rows:
        r = rows[None]
        print(f"{p}: reads {r.get('data_reads', 0)/1024:.2f} GiB, writes {r.get('data_writes', 0)/1024:.2f} GiB (gesamt)")
        continue
    ts = sorted(rows); prev = 0.0; rates = []
    for t in ts:
        dt = t - prev; prev = t
        rd = rows[t].get('data_reads', 0) * 2**20 / dt / 1e9
        wr = rows[t].get('data_writes', 0) * 2**20 / dt / 1e9
        rates.append((t, rd, wr))
    peak = max(r + w for _, r, w in rates)
    pl = [(r, w) for _, r, w in rates if r + w > 0.5 * peak]
    print(f"{p}: {len(rates)} Intervalle, Spitze {peak:.1f} GB/s, Plateau ({len(pl)} Int.): "
          f"read {statistics.median(r for r, _ in pl):.1f} write {statistics.median(w for _, w in pl):.1f} "
          f"sum {statistics.median(r + w for r, w in pl):.1f} GB/s")
    if '-v' in sys.argv:
        for t, r, w in rates:
            print(f"  {t:7.2f}  r {r:5.1f}  w {w:5.1f}")
