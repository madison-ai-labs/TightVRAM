#!/usr/bin/env python3
"""Erzeugt workload-*.jsonl aus echtem Repo-Text (deterministisch, gleiche Bytes für alle Engines).

Kontextstufen werden über Zeichen grob angesteuert (~3,3 Zeichen/Token bei gemischtem DE/Code-Text);
die tatsächliche Tokenzahl meldet jede Engine in usage.prompt_tokens, der Harness protokolliert sie.
Aufruf (im Repo-Root): python3 make_workload.py OUTDIR
"""
import json, sys, pathlib, glob

root = pathlib.Path(__file__).resolve().parents[3]
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)

def corpus():
    files = [# our own docs (German Markdown) and Python sources; substitute your own text
             "BENCHMARKS.md", "SERVER.md",
             "data/prefill-ueberlappung-20261125/ubatch-und-prefetch.md",
             "data/prefill-ueberlappung-20261125/fremde-implementierungen.md"]
    files += sorted(glob.glob(str(root / "tools/**/*.py"), recursive=True))
    files += sorted(glob.glob(str(root / "scripts/linux/**/*.py"), recursive=True))
    parts = []
    for f in files:
        p = root / f if not f.startswith("/") else pathlib.Path(f)
        if p.exists():
            parts.append(f"\n\n===== Datei: {p.relative_to(root)} =====\n" + p.read_text(errors="replace"))
    return "".join(parts)

C = corpus()
SYS = "Du bist ein präziser technischer Assistent. Antworte auf Deutsch."
Q_LONG = ("\n\n---\nAufgabe: Fasse die obigen Dateien strukturiert zusammen. Nenne für jede Datei Zweck, die wichtigsten "
          "Messwerte oder Funktionen und offene Punkte. Schreibe ausführlich, mindestens 400 Wörter.")

def ctx(n_chars):
    assert len(C) >= n_chars, (len(C), n_chars)
    return C[:n_chars]

W = []
W.append({"id": "smoke", "max_tokens": 128, "messages": [{"role": "system", "content": SYS},
          {"role": "user", "content": ctx(1500) + "\n\nWorum geht es in diesem Text? Antworte in fünf Sätzen."}]})
W.append({"id": "chat", "max_tokens": 256, "messages": [{"role": "system", "content": SYS},
          {"role": "user", "content": "Erkläre ausführlich, warum Mixture-of-Experts-Modelle beim Decodieren auf Consumer-Hardware oft durch die Speicherbandbreite begrenzt sind. Gehe auf CPU-RAM, PCIe und VRAM ein."}]})
W.append({"id": "code", "max_tokens": 512, "messages": [{"role": "system", "content": SYS},
          {"role": "user", "content": "Schreibe ein vollständiges Python-Modul mit Typannotationen und Docstrings, das eine LRU-Cache-Klasse mit TTL, Thread-Sicherheit und Statistik (Hits/Misses) implementiert, dazu pytest-Tests."}]})
W.append({"id": "json", "max_tokens": 256, "messages": [{"role": "system", "content": SYS + " Gib ausschließlich gültiges JSON aus, ohne Markdown."},
          {"role": "user", "content": ctx(6000) + "\n\nExtrahiere aus dem Text bis zu 8 Messwerte als JSON-Array von Objekten mit den Schlüsseln \"groesse\", \"wert\", \"einheit\", \"kontext\"."}]})
for name, chars in (("ctx4k", 13000), ("ctx16k", 52000), ("ctx64k", 210000), ("ctx128k", 415000), ("ctx120k", 360000)):
    W.append({"id": name, "max_tokens": 256, "messages": [{"role": "system", "content": SYS},
              {"role": "user", "content": ctx(chars) + Q_LONG}]})

with open(out / "workload-a.jsonl", "w") as f:
    for w in W:
        f.write(json.dumps(w, ensure_ascii=False) + "\n")
print(len(C), "Zeichen Korpus;", [(w["id"], sum(len(m["content"]) for m in w["messages"])) for w in W])
