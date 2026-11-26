"""Auswertung der Rohdaten (laeuft auf dem Mac): erzeugt Markdown-Tabellen in ../auswertung/.
Aufruf: python3 -I auswerten.py <basisverzeichnis/>"""
import json, os, sys, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qual

BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(BASE, "raw")
OUT = os.path.join(BASE, "auswertung")
os.makedirs(OUT, exist_ok=True)
MAN = json.load(open(os.path.join(BASE, "..", "bilder", "manifest.json")))
BY = {i["file"]: i for i in MAN["images"]}


def load(name):
    p = os.path.join(RAW, name)
    if not os.path.exists(p):
        return []
    return [json.loads(l) for l in open(p) if l.strip()]


def ok(r):
    return not r.get("verworfen") and r.get("timings")


def de(x, nd=1):
    if x is None:
        return "–"
    return ("%.*f" % (nd, x)).replace(".", ",")


def med_span(xs, nd=1, scale=1.0):
    xs = [x * scale for x in xs if x is not None]
    if not xs:
        return "–"
    if len(xs) == 1:
        return de(xs[0], nd)
    return "%s (%s–%s)" % (de(st.median(xs), nd), de(min(xs), nd), de(max(xs), nd))


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else None


def group(rows, key):
    g = {}
    for r in rows:
        g.setdefault(key(r), []).append(r)
    return g


def img_tokens(fname):
    i = BY.get(fname)
    if not i:
        return None
    import math
    return math.ceil(i["width"] / 32) * math.ceil(i["height"] / 32)


def split_table(rows, title, order=None):
    lines = ["### " + title, "",
             "| Variante · Bild | n | Bild-Token (rechn.) | prompt_n | Encoder s | LLM-Prefill Bild s | Rest s | prompt_ms s | Wanduhr s | Encoder ms/Token |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    g = group([r for r in rows if ok(r)], lambda r: (r["variant"], r["file"]))
    keys = order or sorted(g)
    for k in keys:
        if k not in g:
            continue
        rs = g[k]
        enc = [r["split"].get("enc_ms_lv4", r["split"].get("enc_ms_log")) for r in rs]
        llm = [r["split"].get("llm_img_ms_lv4", r["split"].get("llm_img_ms_log")) for r in rs]
        pm = [r["timings"]["prompt_ms"] for r in rs]
        rest = [p - (e or 0) - (l or 0) for p, e, l in zip(pm, enc, llm)]
        nimg = rs[0]["split"].get("n_img_ubatch") or img_tokens(k[1])
        cold = all(r["timings"].get("cache_n", 0) == 0 for r in rs)
        lines.append("| %s%s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
            ("%s · %s" % (k[0], k[1])), "" if cold else " (nicht kalt!)", len(rs), nimg, rs[0]["timings"]["prompt_n"],
            med_span(enc, 2, 1e-3), med_span(llm, 2, 1e-3), med_span(rest, 2, 1e-3), med_span(pm, 2, 1e-3),
            med_span([r["wall_s"] for r in rs], 2), de(med(enc) / nimg if nimg and med(enc) else None, 2)))
    return "\n".join(lines) + "\n"


def p1():
    rows = load("p1_split.jsonl")
    order = [("coding", f) for f in ["code-512.jpg", "code-768.jpg", "code-1024.jpg", "code-1280.jpg",
                                     "code-1280.png", "code-2560.png", "foto-768.jpg", "foto-1280.jpg",
                                     "tabelle-1280.jpg"]]
    s = split_table(rows, "P1 Aufteilung, Profil coding (Rohdaten raw/p1_split.jsonl)", order)
    # Skalierung
    g = group([r for r in rows if ok(r) and r["file"].startswith("code-") and r["file"] != "code-1280.png"],
              lambda r: r["file"])
    pts = []
    for f, rs in g.items():
        n = rs[0]["split"].get("n_img_ubatch")
        e = med([r["split"].get("enc_ms_log") for r in rs])
        l = med([r["split"].get("llm_img_ms_log") for r in rs])
        pts.append((n, e, l))
    pts.sort()
    s += "\n### Skalierung Encoder (code, JPEG/PNG)\n\n| Bild-Token | Encoder ms | ms je Token | Faktor Token ggü. 160 | Faktor Zeit ggü. 160 | LLM ms | LLM ms je Token |\n|---|---|---|---|---|---|---|\n"
    n0, e0 = pts[0][0], pts[0][1]
    for n, e, l in pts:
        s += "| %d | %s | %s | %s | %s | %s | %s |\n" % (n, de(e, 0), de(e / n, 2), de(n / n0, 2), de(e / e0, 2),
                                                        de(l, 0), de(l / n, 2))
    # Potenzfit
    import math
    xs = [math.log(p[0]) for p in pts]
    ys = [math.log(p[1]) for p in pts]
    mx, my = st.mean(xs), st.mean(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    s += "\nPotenzgesetz über alle Punkte: Encoder-Zeit ~ Token^%s.\n" % de(b, 2)
    # quadratischer Fit e = a*n + c*n^2
    import itertools
    sxx = sum(n * n for n, _, _ in pts); sx3 = sum(n ** 3 for n, _, _ in pts); sx4 = sum(n ** 4 for n, _, _ in pts)
    sy1 = sum(n * e for n, e, _ in pts); sy2 = sum(n * n * e for n, e, _ in pts)
    det = sxx * sx4 - sx3 * sx3
    a = (sy1 * sx4 - sy2 * sx3) / det
    c = (sxx * sy2 - sx3 * sy1) / det
    s += "Fit Encoder-ms = a·n + c·n² (n = Bild-Token): a = %s ms, c = %s ms. Anteil quadratisch bei 1000 Token: %s %%, bei 4000: %s %%.\n" % (
        de(a, 3), de(c * 1000, 4) + "·10⁻³", de(100 * c * 1e6 / (a * 1000 + c * 1e6), 0), de(100 * c * 16e6 / (a * 4000 + c * 16e6), 0))
    s += "\nResiduen des Fits:\n\n| Token | gemessen ms | Fit ms |\n|---|---|---|\n"
    for n, e, l in pts:
        s += "| %d | %s | %s |\n" % (n, de(e, 0), de(a * n + c * n * n, 0))
    open(os.path.join(OUT, "p1.md"), "w").write(s)
    return s


def quality_rows(fname_jsonl, exp=None):
    out = []
    for r in load(fname_jsonl):
        if not ok(r):
            continue
        if exp and r.get("exp") != exp:
            continue
        if r.get("kind") != "transkript":
            continue
        e = BY[r["file"]]
        q = qual.evaluate(e, r.get("content") or "")
        out.append((r, q))
    return out


def p2():
    rows = quality_rows("p2_quality.jsonl")
    s = "### P2 Transkription je Typ und Größe (raw/p2_quality.jsonl)\n\n"
    s += "| Bild | Bild-Token | prompt_ms s | Antwort-Token | Probes | CER global | CER Zeile | finish |\n|---|---|---|---|---|---|---|---|\n"
    order = ["2560-png", "1280-png", "1280-jpg", "1024-jpg", "crop-1024", "768-jpg", "512-jpg"]
    rows.sort(key=lambda x: (BY[x[0]["file"]]["type"], order.index(BY[x[0]["file"]]["variant"])))
    for r, q in rows:
        s += "| %s | %s | %s | %s | %s | %s | %s | %s |\n" % (
            r["file"], (r["split"] or {}).get("n_img_ubatch"), de(r["timings"]["prompt_ms"] / 1000, 1),
            r["timings"]["predicted_n"], q.get("probes", "–"), de(q["cer"] * 100, 1) + " %" if q.get("cer") is not None else "–",
            de(q["cer_zeile"] * 100, 1) + " %" if q.get("cer_zeile") is not None else "–",
            r.get("finish_reason"))
    s += "\nCER global = Levenshtein auf Zeichenebene über den ganzen Text in Reihenfolge gegen gt_lines (Leerzeichen normalisiert, Codezäune entfernt, bei code führende Zeilennummern entfernt, bei tabelle alle Spaltenstriche entfernt), geteilt durch die Länge der Vorlage. Über 100 % heißt: viel zusätzlicher oder wiederholter Text. Zusatztext wie Fenstertitel zählt als Fehler. CER Zeile = reihenfolgefrei, je Soll-Zeile die kleinste Editierdistanz zu einer Ausgabezeile; Zusatztext wird nicht bestraft. Für diagramm und webseite ist nur CER Zeile sinnvoll, weil die Lesereihenfolge nicht festgelegt ist.\n"
    s += "\n### P2 Leiter: kleinste fehlerfrei gelesene Schriftgröße (font_px_effective, von oben zusammenhängend richtig)\n\n"
    s += "| Bild | A SF Pro hell | B SF Pro dunkel | C SF Mono hell | D SF Mono dunkel | Token richtig gesamt |\n|---|---|---|---|---|---|\n"
    for r, q in rows:
        if BY[r["file"]]["type"] != "leiter":
            continue
        b = q["leiter_bloecke"]
        cells = []
        for k in "ABCD":
            x = b[k]
            cells.append("%s px (%d/%d; einzeln bis %s)" % (de(x["kleinste_fehlerfrei_px"], 1) if x["kleinste_fehlerfrei_px"] else "keine",
                                                          x["n_ok"], x["n"], de(x["kleinste_gelesen_px"], 1) if x["kleinste_gelesen_px"] else "–"))
        tot = sum(1 for v in q["leiter_zeilen"].values() if v)
        s += "| %s | %s | %d/48 |\n" % (r["file"], " | ".join(cells), tot)
    # fehlende Probes je Bild
    s += "\n### Fehlende Probes\n\n"
    for r, q in rows:
        if q.get("probes_fehlend") and BY[r["file"]]["type"] != "leiter":
            s += "- %s: %s\n" % (r["file"], "; ".join("`%s`" % p for p in q["probes_fehlend"]))
    open(os.path.join(OUT, "p2.md"), "w").write(s)
    # Inhaltsantworten zum Beurteilen
    c = "### P2 Inhaltsfragen (foto, diagramm), Antworttexte zum Beurteilen\n\n"
    for r in load("p2_quality.jsonl"):
        if r.get("kind") == "inhalt" and ok(r):
            c += "#### %s\n\nprompt_ms %s s, %s Antwort-Token\n\n```\n%s\n```\n\n" % (
                r["file"], de(r["timings"]["prompt_ms"] / 1000, 1), r["timings"]["predicted_n"], r.get("content"))
    open(os.path.join(OUT, "p2_inhalt.md"), "w").write(c)
    return s


def p3():
    rows = [r for r in load("p3_prewarm.jsonl") if r.get("scenario")]
    s = "### P3 Vorwärmen (raw/p3_prewarm.jsonl)\n\n| Szenario | Schritt | n | prompt_n | cache_n | prompt_ms s | Wanduhr s | ttft s | Bemerkung |\n|---|---|---|---|---|---|---|---|---|\n"
    g = group([r for r in rows if not r.get("verworfen") and not r.get("fehler")], lambda r: (r["scenario"], r["step"]))
    seen = []
    for r in rows:
        k = (r.get("scenario"), r.get("step"))
        if k in g and k not in seen:
            seen.append(k)
    for k in seen:
        rs = g[k]
        tm = [r.get("timings") or {} for r in rs]
        rem = ""
        if k[1] == "vorab_abbruch":
            rem = "Abbruch nach %s s, Slot frei nach %s s" % (med_span([r.get("t_closed_s") for r in rs], 2),
                                                           med_span([r.get("t_slot_free_s") for r in rs], 2))
        if k[1] == "fremd":
            rem = "Fremdanfrage ~%s Token" % rs[0].get("foreign_tokens_target")
        s += "| %s | %s | %d | %s | %s | %s | %s | %s | %s |\n" % (
            k[0], k[1], len(rs), med_span([t.get("prompt_n") for t in tm], 0), med_span([t.get("cache_n") for t in tm], 0),
            med_span([t.get("prompt_ms") for t in tm], 2, 1e-3), med_span([r.get("wall_s") for r in rs], 2),
            med_span([r.get("ttft_s") for r in rs], 2), rem)
    open(os.path.join(OUT, "p3.md"), "w").write(s)
    return s


def p4():
    rows = [r for r in load("p4_textpath.jsonl") if ok(r)]
    s = "### P4 Textpfad (raw/p4_textpath.jsonl)\n\n| Typ | Modus | n | prompt_n | prompt_ms s | Zeit bis erstes Token s (prompt_ms + 1 Token) | Wanduhr s |\n|---|---|---|---|---|---|---|\n"
    g = group(rows, lambda r: (r["type"], r["mode"]))
    for k in sorted(g):
        rs = g[k]
        tt = [r["timings"]["prompt_ms"] + r["timings"]["predicted_ms"] / max(1, r["timings"]["predicted_n"]) for r in rs]
        s += "| %s | %s | %d | %s | %s | %s | %s |\n" % (k[0], k[1], len(rs), med_span([r["timings"]["prompt_n"] for r in rs], 0),
                                                       med_span([r["timings"]["prompt_ms"] for r in rs], 2, 1e-3),
                                                       med_span(tt, 2, 1e-3), med_span([r["wall_s"] for r in rs], 2))
    open(os.path.join(OUT, "p4.md"), "w").write(s)
    return s


def lv4():
    rows = [r for r in load("lv4.jsonl") if ok(r)]
    s = "### Kontrolle der Aufteilung mit -lv 4 (raw/lv4.jsonl)\n\n"
    s += "| Bild | n | Encoder s (lv4: 'encoding mtmd batch' bis 'decoding image batch') | Encoder s (Logdifferenz-Methode) | LLM-Bild s (lv4: 'image decoded in') | LLM-Bild s (Logdifferenz) | prompt_ms s |\n|---|---|---|---|---|---|---|\n"
    g = group(rows, lambda r: r["file"])
    for f in ["code-512.jpg", "code-768.jpg", "code-1024.jpg", "code-1280.jpg", "code-2560.png"]:
        rs = g.get(f, [])
        if not rs:
            continue
        s += "| %s | %d | %s | %s | %s | %s | %s |\n" % (
            f, len(rs), med_span([r["split"].get("enc_ms_lv4") for r in rs], 2, 1e-3),
            med_span([r["split"].get("enc_ms_log") for r in rs], 2, 1e-3),
            med_span([r["split"].get("llm_img_ms_lv4") for r in rs], 2, 1e-3),
            med_span([r["split"].get("llm_img_ms_log") for r in rs], 2, 1e-3),
            med_span([r["timings"]["prompt_ms"] for r in rs], 2, 1e-3))
    open(os.path.join(OUT, "lv4.md"), "w").write(s)
    return s


def p5():
    s = ""
    rows = [r for r in load("p5.jsonl") if ok(r)]
    order = [(v, f) for v in ["imt256", "imt512", "imt768"] for f in ["code-1280.jpg", "code-2560.png"]]
    s += split_table(rows, "P5a --image-max-tokens (raw/p5.jsonl)", order)
    rows = [r for r in load("p5_q8.jsonl") if ok(r)]
    order = [(v, f) for v in ["q8", "gpu-q8-64k"] for f in ["code-512.jpg", "code-768.jpg", "code-1280.jpg", "code-2560.png"]]
    s += "\n" + split_table(rows, "P5c/e Projektor Q8_0 CPU und GPU (raw/p5_q8.jsonl)", order)
    rows = [r for r in load("p5_1280.jsonl") if ok(r)]
    order = [(v, "code-1280.jpg") for v in ["t6", "t10", "t16", "t20"]]
    s += "\n" + split_table(rows, "P5b Threads, code-1280.jpg (raw/p5_1280.jsonl)", order)
    tg = [r for r in load("tg.jsonl") if ok(r)]
    s += "\n### Text-Kontrolllauf je Variante (raw/tg.jsonl, 200 Token Antwort)\n\n| Variante | n | tg t/s | prompt_ms s (~40 Token) |\n|---|---|---|---|\n"
    for v, rs in group(tg, lambda r: r["variant"]).items():
        s += "| %s | %d | %s | %s |\n" % (v, len(rs), med_span([r["timings"]["predicted_per_second"] for r in rs], 1),
                                         med_span([r["timings"]["prompt_ms"] for r in rs], 2, 1e-3))
    # Qualitaet
    q = []
    for r in load("p5_quality.jsonl"):
        if ok(r) and r.get("kind") == "transkript":
            q.append((r, qual.evaluate(BY[r["file"]], r.get("content") or "")))
    # Vergleich coding aus P2
    for r, e in quality_rows("p2_quality.jsonl"):
        if r["file"] in ("leiter-1280.jpg", "code-1280.jpg", "tabelle-1280.jpg", "leiter-2560.png", "code-2560.png",
                         "tabelle-2560.png", "leiter-768.jpg", "code-768.jpg", "tabelle-768.jpg"):
            q.append((r, e))
    s += "\n### P5 Qualität je Variante (raw/p5_quality.jsonl, Vergleich coding aus raw/p2_quality.jsonl)\n\n"
    s += "| Variante | Bild | Bild-Token | Leiter-Token richtig | kleinste fehlerfrei A/B/C/D px | Probes | CER global |\n|---|---|---|---|---|---|---|\n"
    vorder = ["coding", "imt256", "imt512", "imt768", "q8", "gpu-q8-64k"]
    q.sort(key=lambda x: (vorder.index(x[0]["variant"]), x[0]["file"]))
    for r, e in q:
        lt, mins = "–", "–"
        if "leiter_bloecke" in e:
            lt = "%d/48" % sum(1 for v in e["leiter_zeilen"].values() if v)
            mins = " / ".join(de(e["leiter_bloecke"][k]["kleinste_fehlerfrei_px"], 1) if e["leiter_bloecke"][k]["kleinste_fehlerfrei_px"] else "keine" for k in "ABCD")
        s += "| %s | %s | %s | %s | %s | %s | %s |\n" % (r["variant"], r["file"], (r["split"] or {}).get("n_img_ubatch"), lt, mins,
                                                         e.get("probes", "–"), de(e["cer"] * 100, 1) + " %" if e.get("cer") is not None else "–")
    open(os.path.join(OUT, "p5.md"), "w").write(s)
    return s


# Urteil (von mir beurteilt) je Frage und Modus: 1 richtig, 0 falsch
URTEIL = {
    "c1": (0, 0, 0), "c2": (1, 1, 1), "c3": (0, 0, 0), "c4": (1, 1, 1),
    "f1": (1, 1, 1), "f2": (1, 1, 1), "f3": (0, 0, 0), "f4": (1, 1, 1),
    "t1": (1, 1, 1), "t2": (1, 0, 0), "t3": (1, 1, 1), "t4": (1, 0, 0),
    "w1": (1, 1, 1), "w2": (1, 1, 1), "w3": (1, 1, 1), "w4": (1, 1, 1),
    "d1": (1, 0, 1), "d2": (1, 0, 1), "d3": (1, 0, 1), "d4": (1, 0, 0),
}
MODES = ["a_bild1280", "b_ocr", "c_ocr_bild512"]


def ocr():
    rows = [r for r in load("p4_ocrfragen.jsonl") if ok(r)]
    s = "### Zusatz P4: Antwortqualität mit OCR-Text statt Bild (raw/p4_ocrfragen.jsonl)\n\n"
    s += "Urteil richtig/falsch von mir gegen das Manifest beurteilt (**Urteil**). Zeit bis zur ersten Antwort = prompt_ms + Zeit für das erste Antwort-Token, jede Anfrage kalt.\n\n"
    s += "| Frage | erwartet (Manifest) | OCR-Schwachstelle | (a) Bild 1280 | (b) nur OCR-Text | (c) OCR-Text + Bild 512 |\n|---|---|---|---|---|---|\n"
    g = {(r["qid"], r["mode"]): r for r in rows}
    tt = {m: [] for m in MODES}
    tot = {m: 0 for m in MODES}
    for qid in URTEIL:
        cells = []
        r0 = g[(qid, MODES[0])]
        for i, m in enumerate(MODES):
            r = g[(qid, m)]
            t = r["timings"]
            ttft = t["prompt_ms"] + t["predicted_ms"] / max(1, t["predicted_n"])
            tt[m].append(ttft)
            tot[m] += URTEIL[qid][i]
            ans = (r.get("content") or "").replace("\n", " ").replace("|", "/").strip()
            if len(ans) > 70:
                ans = ans[:67] + "…"
            cells.append("%s `%s` (%s s)" % ("richtig" if URTEIL[qid][i] else "**falsch**", ans.replace("`", "'"), de(ttft / 1000, 1)))
        s += "| %s: %s | %s | %s | %s |\n" % (qid, r0["frage"], r0["erwartet"], r0["ocr_schwachstelle"], " | ".join(cells))
    s += "| **Summe richtig** | | | **%d/20** | **%d/20** | **%d/20** |\n" % tuple(tot[m] for m in MODES)
    s += "| **Zeit bis zur ersten Antwort, Median (Spanne)** | | | %s s | %s s | %s s |\n" % tuple(med_span(tt[m], 1, 1e-3) for m in MODES)
    per = {}
    for qid, u in URTEIL.items():
        per.setdefault(qid[0], [0, 0, 0])
        for i in range(3):
            per[qid[0]][i] += u[i]
    s += "\nJe Typ richtig (a / b / c): " + ", ".join("%s %d/%d/%d von 4" % ({"c": "code", "f": "fehler", "t": "tabelle", "w": "webseite", "d": "diagramm"}[k], *v) for k, v in per.items()) + ".\n"
    open(os.path.join(OUT, "p4_ocrfragen.md"), "w").write(s)
    return s


if __name__ == "__main__":
    which = sys.argv[2:] or ["p1", "p2", "p3", "p4", "lv4", "p5", "ocr"]
    for w in which:
        try:
            print(globals()[w]())
        except Exception as e:
            import traceback; traceback.print_exc()
