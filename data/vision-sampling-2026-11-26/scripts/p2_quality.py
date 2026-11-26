"""P2 (und Qualitaetsteil P5): Transkription bzw. Inhaltsfrage je Bild.
Aufruf: p2_quality.py <variante> <plan> [outfile]"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from blib import *

variant = sys.argv[1]
plan = sys.argv[2]
out = os.path.join(RAW, sys.argv[3] if len(sys.argv) > 3 else "p2_quality.jsonl")

PT = "Transkribiere den gesamten sichtbaren Text exakt, Zeile für Zeile, ohne Kommentar."
PF = "Beschreibe das Bild: Was ist zu sehen, welche Formen und Farben, gibt es Text?"
PD = "Welche Kästen gibt es und welcher zeigt auf welchen? Beschreibe danach kurz das Liniendiagramm (Titel, Achsen, Serien)."

SIZES = ["2560.png", "1280.jpg", "1024.jpg", "768.jpg", "512.jpg"]
TEXT_TYPES = ["leiter", "code", "tabelle", "fehler", "webseite", "diagramm"]

if plan == "p2":
    jobs = []
    for s in SIZES:
        for t in TEXT_TYPES:
            jobs.append(("%s-%s" % (t, s), "transkript", PT))
        jobs.append(("foto-%s" % s, "inhalt", PF))
        jobs.append(("diagramm-%s" % s, "inhalt", PD))
    jobs += [("code-crop-1024.jpg", "transkript", PT), ("tabelle-crop-1024.jpg", "transkript", PT),
             ("leiter-1280.png", "transkript", PT), ("code-1280.png", "transkript", PT)]
elif plan == "p5":      # Varianten: Leiter, code, tabelle bei 1280 und 2560
    jobs = [("%s-%s" % (t, s), "transkript", PT) for s in ("1280.jpg", "2560.png") for t in ("leiter", "code", "tabelle")]
elif plan == "p5_q8":   # Q8-Projektor: 1280 und 768
    jobs = [("%s-%s" % (t, s), "transkript", PT) for s in ("1280.jpg", "768.jpg") for t in ("leiter", "code", "tabelle")]
else:
    jobs = [(f, "transkript", PT) for f in plan.split(",")]

for fname, kind, prompt in jobs:
    data, tag = uniq_bytes(fname)
    msgs = [{"role": "user", "content": [img_part(data, fname), text_part(prompt)]}]
    rec = measure(out, {"exp": "p2" if plan == "p2" else plan, "variant": variant, "file": fname, "kind": kind,
                        "prompt": prompt, "rep": 0, "tag": tag}, msgs, max_tokens=3000)
    print(short(rec), "| pred", (rec.get("timings") or {}).get("predicted_n"), rec.get("finish_reason"), flush=True)
