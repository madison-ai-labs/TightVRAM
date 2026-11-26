"""Qualitaetsauswertung einer Transkription gegen das Manifest (laeuft auf dem Mac oder der Box)."""
import re, unicodedata


def norm_line(s):
    s = unicodedata.normalize("NFC", s)
    s = s.replace(" ", " ").replace(" ", " ").replace(" ", " ")
    s = s.strip()
    # Markdown-Tabellen: Randstriche weg, Zellen mit " | " trennen
    if s.startswith("|") or s.endswith("|"):
        s = s.strip("|").strip()
    s = re.sub(r"\s*\|\s*", " | ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def is_junk(s):
    return (s == "" or s.startswith("```") or re.fullmatch(r"[\s|:\-]+", s) is not None)


def lines_of(text, strip_numbers=False):
    out = []
    for l in (text or "").splitlines():
        if l.strip().startswith("```"):
            continue
        n = norm_line(l)
        if strip_numbers:
            n = re.sub(r"^\d{1,3}\s+", "", n)
            if re.fullmatch(r"\d{1,3}", n):
                continue
        if is_junk(n):
            continue
        out.append(n)
    return out


def lev(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(gt_lines, text, strip_numbers=False):
    g = "\n".join(norm_line(x) for x in gt_lines)
    h = "\n".join(lines_of(text, strip_numbers))
    if not g:
        return None
    return lev(g, h) / len(g)


def flat(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or ""))


def probes(gt_probes, text):
    f = flat(text)
    hit = [p for p in gt_probes if flat(p) in f]
    return len(hit), len(gt_probes), [p for p in gt_probes if p not in hit]


def leiter(gt_content, text):
    """Je Zeile: Token exakt gefunden? Kleinste fehlerfrei gelesene Groesse je Block (von oben zusammenhaengend)."""
    f = flat(text)
    res = {}
    for ln in gt_content["lines"]:
        res[ln["id"]] = ln["token"] in f
    blocks = {}
    for b in gt_content["blocks"]:
        ls = [ln for ln in gt_content["lines"] if ln["block"] == b["id"]]
        ls.sort(key=lambda x: -x["font_px_effective"])
        smallest_contig = None
        for ln in ls:
            if res[ln["id"]]:
                smallest_contig = ln["font_px_effective"]
            else:
                break
        ok_any = [ln["font_px_effective"] for ln in ls if res[ln["id"]]]
        blocks[b["id"]] = {"font": b["font"], "theme": b["theme"], "n_ok": sum(res[l["id"]] for l in ls),
                           "n": len(ls), "kleinste_fehlerfrei_px": smallest_contig,
                           "kleinste_gelesen_px": min(ok_any) if ok_any else None}
    return res, blocks


def nopipe(s):
    return re.sub(r"\s+", " ", s.replace("|", " ")).strip()


def cer_line(gt_lines, text, strip_numbers=False, pipes=True):
    """Reihenfolgefrei: je Soll-Zeile die kleinste Editierdistanz zu einer Ausgabezeile, Summe durch Soll-Laenge."""
    hyp = lines_of(text, strip_numbers)
    if not pipes:
        hyp = [nopipe(h) for h in hyp]
    tot = 0
    err = 0
    for g in gt_lines:
        g = norm_line(g)
        if not pipes:
            g = nopipe(g)
        tot += len(g)
        err += min([lev(g, h) for h in hyp] or [len(g)]) if hyp else len(g)
    return err / tot if tot else None


def evaluate(entry, text):
    t = entry["type"]
    out = {}
    if entry.get("gt_lines"):
        if t == "tabelle":
            g = [nopipe(x) for x in entry["gt_lines"]]
            h = "\n".join(nopipe(x) for x in lines_of(text))
            out["cer"] = lev("\n".join(g), h) / len("\n".join(g))
        else:
            out["cer"] = cer(entry["gt_lines"], text, strip_numbers=(t == "code"))
        out["cer_zeile"] = cer_line(entry["gt_lines"], text, strip_numbers=(t == "code"), pipes=(t != "tabelle"))
        if t == "code":
            out["cer_roh"] = cer(entry["gt_lines"], text)
    if entry.get("gt_probes"):
        h, n, miss = probes(entry["gt_probes"], text)
        out["probes"] = "%d/%d" % (h, n)
        out["probes_anteil"] = h / n
        out["probes_fehlend"] = miss
    if t == "leiter":
        res, blocks = leiter(entry["gt_content"], text)
        out["leiter_zeilen"] = res
        out["leiter_bloecke"] = blocks
    return out
