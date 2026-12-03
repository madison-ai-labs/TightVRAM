#!/usr/bin/env python3
"""Vergleicht Varianten (MoE-Cache, ngram-mod) je Schritt: tg, TTFT, Gesamtzeit, Draft-Akzeptanz, Checkpoints, Ausgabegleichheit, Speicher.
usage: option-auswertung.py <label-dir> [> auswertung.txt]"""
import csv, glob, json, os, re, statistics as st, sys

R = sys.argv[1]
runs = sorted(glob.glob(f"{R}/*.jsonl"), key=lambda p: int(os.path.basename(p).split("-")[0]))
data = {}
for f in runs:
    run = os.path.basename(f)[:-6]
    var = run.split("-", 1)[1]
    for line in open(f):
        r = json.loads(line)
        step = r["label"][len(run) + 1:]
        data.setdefault(step, {}).setdefault(var, {}).setdefault(run, []).append(r)


def med(v):
    v = [x for x in v if x is not None]
    return st.median(v) if v else float("nan")


def span(v):
    v = [x for x in v if x is not None]
    return f"{min(v):.2f}–{max(v):.2f}" if v else "-"


print("# Je Schritt und Variante, Spanne über die Instanzen: Wandzeit-Summe, tg (Summe Token / Summe Zeit), TTFT med, Draft angenommen/erzeugt")
sigs = {}
for step in data:
    print(f"\n## {step}")
    for var in sorted(data[step]):
        walls, tgs, ttfts, dr, da, gen, bad = [], [], [], 0, 0, [], 0
        for run, rows in data[step][var].items():
            q = [r for r in rows if not r.get("summary")]
            walls.append(sum(r["wall"] for r in q))
            n, ms = sum(r["predicted_n"] or 0 for r in q), sum(r["predicted_ms"] or 0 for r in q)
            tgs.append(n / ms * 1000 if ms else None)
            ttfts.append(med([r["ttft"] for r in q[1:] or q]))
            dr += sum(r.get("draft_n") or 0 for r in q)
            da += sum(r.get("draft_n_accepted") or 0 for r in q)
            gen.append(n)
            bad += sum(1 for r in q if r.get("tool_ok") is False or r.get("error"))
            for i, r in enumerate(q):
                sigs.setdefault((step, i), {}).setdefault(var, set()).add(r.get("text_sha"))
        print(f"{var:22} n={len(walls)} wall {med(walls):7.2f} [{span(walls)}] tg {med(tgs):6.2f} [{span(tgs)}] ttft {med(ttfts):5.2f} [{span(ttfts)}] Token {gen} Draft {da}/{dr}"
              f"{f' ({100 * da / dr:.0f} %)' if dr else ''} Fehler/ungültig {bad}")

print("\n# Ausgabe gleich? Volle Antwort (sha256) je Request")
abw = [(k, v) for k, v in sigs.items() if len(set().union(*v.values())) > 1]
print(f"{len(sigs)} Requests, {len(abw)} mit abweichendem Text")
for k, v in abw[:20]:
    print(" ", k, {a: sorted(b) for a, b in v.items()})

print("\n# Speicher und Logs je Instanz")
for f in runs:
    run = os.path.basename(f)[:-6]
    c = f"{R}/{run}-verlauf.csv"
    z = [r for r in csv.DictReader(open(c)) if r["step"] != "laden"]
    iv = lambda k: [int(r[k]) for r in z if r[k].lstrip("-").isdigit()]
    t = open(f"{R}/{run}-server.log", errors="replace").read() if os.path.exists(f"{R}/{run}-server.log") else ""
    ck = re.findall(r"created context checkpoint.*?size = ([\d.]+) MiB", t)
    print(f"{run:26} VRAM max {max(iv('vram'))} anon max {max(iv('anon'))} avail min {min(iv('avail'))} swap-out {(iv('pswpout')[-1] - iv('pswpout')[0]) / 256:.1f} MiB PSI full {(iv('psi_full_us')[-1] - iv('psi_full_us')[0]) // 1000} ms"
          f" Checkpoints {len(ck)} ({sum(map(float, ck)):.0f} MiB)")
    for x in t.splitlines():
        if re.search(r"llama_moe_cache: .*(hits|slots|size =|copied)|MoE cache|draft acceptance", x):
            print("   ", x.split(" ", 2)[-1][:150])
