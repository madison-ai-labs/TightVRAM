#!/usr/bin/env python3
"""Erzeugt FORSCHUNGSDATEN.md je Profil und FORSCHUNGSDATEN-uebersicht.md aus den Rohdaten der Kontrollmessung.

Aufruf: python3 -I forschungsdaten.py <verzeichnis kontrolle-20261129>
Liest je Profil <profil>.jsonl, meta.json, ablauf.log (nur lesend) und schreibt je Profil genau eine neue Datei.
Modellidentitaet (GGUF-Metadaten, sha256, Profil-env) ist als FAKTEN eingetragen; Quellen stehen im Feld "quellen".
Bonsai-Tensorvergleich: scripts/bonsai_tensor_ergebnis.json (erzeugt von bonsai_tensor_vergleich.py auf der Box).
"""
import json, re, statistics, sys, collections
from pathlib import Path

BASE = Path(sys.argv[1]).resolve()
PROFILE = ["qwen3-4b-abl", "qwen3.6-35b-q4km", "coding-fast", "bonsai-27b", "bonsai-27b-mtp"]
PUNKTE = {"pass": 1.0, "partial": 0.5, "fail": 0.0}  # tool-test.py:352, das (private) Evidence-Modul des Routers
SATZ = "Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz."
BOX = "the-box (Box), Pfade relativ zu ~; Profil-env: /etc/llama-server/profiles/"
TT = "~/bench/kontrolle-tools/tool-test.py"

FAKTEN = {
 "qwen3-4b-abl": dict(
  gguf="mlabonne_Qwen3-4B-abliterated-Q8_0.gguf", sha="cc86a17b751cc6246c4477d01da39d57b7707d4c5c2c9c06fdfaeb5a9c14b5bd",
  prov="bartowski/mlabonne_Qwen3-4B-abliterated-GGUF@22253b429533b604f50239136fc6b03300bd9ac6 (abliterated, upstream llama.cpp)",
  name="Qwen3 4B Abliterated", arch="qwen3", ftype="7 (Q8_0)", quant="Q8_0: 253 Tensoren, F32: 145 Tensoren (398 Tensoren)",
  params="4 022 468 096 (Summe der Tensorelemente; size_label 4B)", ntrain="40960 (qwen3.context_length)",
  tmpl_sha="87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5", tmpl_len=4116, tmpl_first="{%- if tools %}",
  gguf_sampling="keine general.sampling.*-Schluessel in der GGUF",
  args="-m ~/models/mlabonne_Qwen3-4B-abliterated-Q8_0.gguf --alias qwen3-4b-abliterated -ngl 99 -fa on -t 10 -b 4096 -ub 4096 -c 10240 -np 1 --fit off --cache-ram 4096",
  extra_env="keine", ctx="10240 (-c)", bin_note="LLAMA_BIN nicht gesetzt: Dienst-Build /opt/llama.cpp/current -> b12156-45b6604b2-pf-memfd (readlink am 2026-11-29). Der Build-Pfad zum Messzeitpunkt steht in meta.json (exe) und stimmt damit ueberein.",
  samp="Keine Sampling-Flags im Profil. Die GGUF enthaelt keine Sampling-Vorgaben. Es gelten damit die Server-Defaults dieses Builds laut `llama-server --help`: temp 0,80, top-k 40, top-p 0,95, min-p 0,05, repeat-penalty 1,00, presence-penalty 0,00. Am laufenden Server wurde das nicht verifiziert (kein Lauf mit Log, GPU belegt).",
  model_src=["~/models/SOURCES.txt", "/etc/llama-server/profiles/qwen3-4b-abl.env"]),
 "qwen3.6-35b-q4km": dict(
  gguf="Qwen3.6-35B-A3B-Q4_K_M.gguf", sha="4ac6a06bce551257267f49ad2226f8671a22519ccc1a4dde9d5b433d1f2a410d",
  prov="lmstudio-community/Qwen3.6-35B-A3B-GGUF@68a34855558af61cbef0324d31f411be8a506b08",
  name="Qwen_Qwen3.6 35B A3B", arch="qwen35moe", ftype="15 (Q4_K_M)", quant="Q4_K: 371 Tensoren, Q6_K: 61, F32: 301 (733 Tensoren)",
  params="34 660 610 688 (Summe der Tensorelemente; size_label 35B-A3B; 256 Experten, 8 aktiv)", ntrain="262144 (qwen35moe.context_length)",
  tmpl_sha="e84f32a23fdda27689f868aa4a1a5621f41133e51a48d7f3efcbea2839574259", tmpl_len=7764, tmpl_first="{%- set image_count = namespace(value=0) %}",
  gguf_sampling="general.sampling.top_k 20, top_p 0,95, temp 1,0 (kein min_p)",
  args="-m ~/models/Qwen3.6-35B-A3B-Q4_K_M.gguf --alias qwen3.6-35b-a3b-q4km -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --fit off --cache-ram 4096",
  extra_env="keine", ctx="131072 (-c)", bin_note="LLAMA_BIN nicht gesetzt: Dienst-Build /opt/llama.cpp/current -> b12156-45b6604b2-pf-memfd (readlink am 2026-11-29). Ohne LLAMA_EXPERT_MEMFD verhaelt sich der Build laut /opt/llama.cpp/b12156-45b6604b2-pf-memfd/README.txt wie b12156-45b6604b2-pf.",
  samp="Keine Sampling-Flags im Profil. Die GGUF traegt general.sampling.top_k 20 / top_p 0,95 / temp 1,0; ob dieser Build sie uebernimmt, wurde nicht am Server geprueft (Profilkommentar der Bonsai-Profile behauptet es fuer den Prism-Build). Server-Defaults laut --help: temp 0,80, top-k 40, top-p 0,95, min-p 0,05.",
  model_src=["~/models/SOURCES.txt", "/etc/llama-server/profiles/qwen3.6-35b-q4km.env"]),
 "coding-fast": dict(
  gguf="Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf", sha="707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450",
  prov="unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c (Unsloth)",
  name="Qwen3.6-35B-A3B", arch="qwen35moe", ftype="15 (Header: Q4_K_M; Tensormix tatsaechlich dynamisch, UD-Q4_K_XL)", quant="Q8_0: 252 Tensoren, Q4_K: 78, Q5_K: 38, Q6_K: 4, F32: 361 (733 Tensoren)",
  params="34 660 610 688 (Summe der Tensorelemente; size_label 35B-A3B; 256 Experten, 8 aktiv)", ntrain="262144 (qwen35moe.context_length)",
  tmpl_sha="55d4931433fe502b794226ee7f4d206a6bdd436ac9f80eb7d8ebb4c639f9ea0c", tmpl_len=8057, tmpl_first="{%- set image_count = namespace(value=0) %}",
  gguf_sampling="general.sampling.top_k 20, top_p 0,95, temp 1,0 (kein min_p)",
  args="-m ~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --alias qwen3.6-35b-a3b-fast -ngl 99 -ncmoe 40 -fa on -t 10 -b 8192 -ub 8192 -c 65536 -np 1 --fit off --cache-ram 4096 --load-mode dio --mmproj ~/models/Qwen3.6-35B-A3B-mmproj-F16.gguf --no-mmproj-offload --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0",
  extra_env="LLAMA_EXPERT_MEMFD=1, GGML_SCHED_PREFETCH_EXPERTS=3", ctx="65536 (-c)",
  bin_note="LLAMA_BIN nicht gesetzt: /opt/llama.cpp/current -> b12156-45b6604b2-pf-memfd. Dieses Profil laeuft mit dem memfd-/Prefetch-Build und aktiviert memfd (LLAMA_EXPERT_MEMFD=1 + --load-mode dio); laut Build-README ist memfd nur dann aktiv (und nur unter systemd).",
  samp="Explizit im Profil: temp 0,6, top-p 0,95, top-k 20, min-p 0,0, presence-penalty 0,0, repeat-penalty 1,0 (Profilkommentar: wie Profil coding, Qwen3.6-Modellkarte). Die Anfrage von tool-test.py setzt keine Sampling-Felder, diese Werte gelten also.",
  model_src=["~/models/SOURCES.txt", "/etc/llama-server/profiles/coding-fast.env"]),
 "bonsai-27b": dict(
  gguf="Ternary-Bonsai-2.5-27B-PTQ1_0.gguf", sha="929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe",
  prov="prism-ml/Ternary-Bonsai-2.5-27B-GGUF@28a7093cc25bc151cc2b284c5570f12ce343fdcf",
  name="Ternary-Bonsai-2.5-27B", arch="qwen35", ftype="143 (PTQ1_0, PrismML-privat; kein upstream-Typ)", quant="Typ-ID 143 (PTQ1_0): 402 Tensoren, Typ-ID 0 (F32): 449 (851 Tensoren)",
  params="26 895 998 464 (Summe der Tensorelemente; size_label 27B; 64 Bloecke)", ntrain="262144 (qwen35.context_length)",
  tmpl_sha="c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", tmpl_len=8952, tmpl_first="{%- set image_count = namespace(value=0) %}",
  gguf_sampling="general.sampling.top_k 20, top_p 0,95, min_p 0,05, temp 1,0",
  args="-m ~/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --alias ternary-bonsai-2.5-27b -ngl 99 -fa on -t 10 -b 2048 -ub 512 -c 16384 -np 1 --fit off --cache-ram 4096 --mmproj ~/models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --no-mmproj-offload",
  extra_env="LLAMA_BIN=/opt/llama.cpp/prism-43f31f400/llama-server", ctx="16384 (-c)",
  bin_note="LLAMA_BIN=/opt/llama.cpp/prism-43f31f400/llama-server: PrismML-Fork (github.com/PrismML-Eng/llama.cpp, Branch prism) @ 43f31f400c66dd44ce52a044119db77c271fed06 (git log in ~/src/llama.cpp-prism, build 12262 laut meta.json), kein memfd-/Prefetch-Patch (Build-README). Noetig fuer Tensortyp PTQ1_0 = 143; der Dienst-Build kennt nur bis Q1_0 = 41.",
  samp="Keine Sampling-Flags im Profil; die GGUF traegt temp 1,0, top-k 20, top-p 0,95, min-p 0,05 (Profilkommentar: Sampling kommt aus der GGUF). Am laufenden Server nicht verifiziert.",
  model_src=["~/models/SOURCES.txt", "/etc/llama-server/profiles/bonsai-27b.env", "/opt/llama.cpp/prism-43f31f400/README.txt"]),
 "bonsai-27b-mtp": dict(
  gguf="Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf", sha="e0fc5f3d47b9c926d52677d303b19df356a2376614b3e1cb9973865fc04ca431",
  prov="prism-ml/Ternary-Bonsai-2.5-27B-GGUF@28a7093cc25bc151cc2b284c5570f12ce343fdcf (Variante mit MTP-Kopf)",
  name="Ternary-Bonsai-2.5-27B", arch="qwen35", ftype="143 (PTQ1_0, PrismML-privat; kein upstream-Typ)", quant="Typ-ID 143 (PTQ1_0): 402 Tensoren (wie Basisdatei), Typ-ID 0 (F32): 449; dazu 15 MTP-Tensoren (Typ-ID 2: 8, F32: 7) = 866 Tensoren",
  params="27 320 697 856 (Summe der Tensorelemente inkl. MTP-Kopf; size_label 27B; block_count 65, nextn_predict_layers 1)", ntrain="262144 (qwen35.context_length)",
  tmpl_sha="c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041", tmpl_len=8952, tmpl_first="{%- set image_count = namespace(value=0) %}",
  gguf_sampling="general.sampling.top_k 20, top_p 0,95, min_p 0,05, temp 1,0",
  args="-m ~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf --alias ternary-bonsai-2.5-27b-mtp -ngl 99 -fa on -t 10 -b 2048 -ub 128 -c 12288 -np 1 --fit off --cache-ram 4096 --mmproj ~/models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --no-mmproj-offload --spec-type draft-mtp",
  extra_env="LLAMA_BIN=/opt/llama.cpp/prism-43f31f400/llama-server", ctx="12288 (-c)",
  bin_note="Wie bonsai-27b: PrismML-Fork @ 43f31f400c66dd44ce52a044119db77c271fed06, kein memfd-/Prefetch-Patch. Zusaetzlich spekulatives Dekodieren mit --spec-type draft-mtp (Tiefe 2 laut Profilkommentar).",
  samp="Keine Sampling-Flags im Profil; GGUF wie bonsai-27b (temp 1,0, top-k 20, top-p 0,95, min-p 0,05). Am laufenden Server nicht verifiziert.",
  model_src=["~/models/SOURCES.txt", "/etc/llama-server/profiles/bonsai-27b-mtp.env", "/opt/llama.cpp/prism-43f31f400/README.txt"]),
}


def lade(p):
    d = BASE / p
    rows = [json.loads(l) for l in (d / f"{p}.jsonl").read_text().splitlines() if l.strip()]
    meta = json.loads((d / "meta.json").read_text())
    return rows, meta, (d / "ablauf.log").read_text()


def seedzeiten(log):
    out, start = {}, {}
    for l in log.splitlines():
        m = re.match(r"(\S+) seed (\d+) (beginnt|fertig)", l)
        if m:
            from datetime import datetime
            t = datetime.fromisoformat(m.group(1))
            (start if m.group(3) == "beginnt" else out)[int(m.group(2))] = t
    return {s: (out[s] - start[s]).total_seconds() for s in out if s in start}


def stat(rows, meta, log):
    S = {}
    S["runs"] = len(rows)
    S["pkt"] = sum(PUNKTE[r["status"]] for r in rows)
    S["cnt"] = collections.Counter(r["status"] for r in rows)
    S["seeds"] = {}
    for s in sorted({r["seed"] for r in rows}):
        rs = [r for r in rows if r["seed"] == s]
        g = [r for r in rs if r["kat"] == "grenzen"]
        S["seeds"][s] = dict(n=len(rs), pkt=sum(PUNKTE[r["status"]] for r in rs), pass_=sum(r["status"] == "pass" for r in rs),
                             partial=sum(r["status"] == "partial" for r in rs), fail=sum(r["status"] == "fail" for r in rs),
                             gn=len(g), gpass=sum(r["status"] == "pass" for r in g), dauer=sum(r["dauer"] for r in rs),
                             kat={k: sum(PUNKTE[r["status"]] for r in rs if r["kat"] == k) for k in sorted({r["kat"] for r in rs})})
    S["kat"] = {}
    for k in sorted({r["kat"] for r in rows}):
        rs = [r for r in rows if r["kat"] == k]
        S["kat"][k] = (sum(PUNKTE[r["status"]] for r in rs), len(rs))
    g = [r for r in rows if r["kat"] == "grenzen"]
    S["gpass"], S["gn"] = sum(r["status"] == "pass" for r in g), len(g)
    S["gpkt"] = sum(PUNKTE[r["status"]] for r in g)
    turns = [t for r in rows for t in r["turns"]]
    S["turns"] = len(turns)
    pred = sum(t["predicted"] or 0 for t in turns)
    S["pred"] = pred
    S["prompt"] = sum(t["prompt"] or 0 for t in turns)
    zeit = sum((t["predicted"] or 0) / t["tps"] for t in turns if t["tps"] and t["predicted"])
    S["tps_gewichtet"] = pred / zeit if zeit else None
    ts = sorted(t["tps"] for t in turns if t["tps"] and (t["predicted"] or 0) > 50)  # wie tool-test.py:355
    S["tps_median50"] = ts[len(ts) // 2] if ts else None  # tool-test.py nimmt tps[len//2]
    S["tps_min"], S["tps_max"], S["tps_n"] = (ts[0], ts[-1], len(ts)) if ts else (None, None, 0)
    S["dauer_sum"] = sum(r["dauer"] for r in rows)
    ds = sorted(r["dauer"] for r in rows)
    S["dauer_med"], S["dauer_max"] = statistics.median(ds), ds[-1]
    S["dauer_slow"] = max(rows, key=lambda r: r["dauer"])
    S["seitenzeit"] = seedzeiten(log)
    S["wall"] = meta["ende"], meta["beginn"]
    rc = [t["reasoning_chars"] for t in turns]
    S["rc_sum"], S["rc_turns0"] = sum(rc), sum(1 for x in rc if x == 0)
    rr = [sum(t["reasoning_chars"] for t in r["turns"]) for r in rows]
    S["rc_run_mean"], S["rc_run_med"], S["rc_run_max"] = statistics.mean(rr), statistics.median(rr), max(rr)
    S["rc_turn_mean"] = statistics.mean(rc)
    S["rc_turn_med"] = statistics.median(rc)
    S["pred_run_mean"] = pred / len(rows)
    S["finish"] = collections.Counter(t["finish"] for t in turns)
    S["turns_run"] = collections.Counter(len(r["turns"]) for r in rows)
    S["kaputt"] = sum(r["kaputt"] for r in rows)
    S["schleife"] = sum(bool(r["schleife"]) for r in rows)
    S["abbruch"] = collections.Counter(r["abbruch"] for r in rows if r["abbruch"])
    nicht = [r for r in rows if r["status"] != "pass"]
    S["warum"] = collections.Counter((r["status"], re.sub(r"\{.*\}", "{...}", r["warum"])) for r in nicht)
    S["warum_ids"] = collections.defaultdict(list)
    for r in nicht:
        S["warum_ids"][(r["status"], re.sub(r"\{.*\}", "{...}", r["warum"]))].append(f"{r['id']}/{r['seed']}")
    sc = collections.OrderedDict()
    for r in rows:
        sc.setdefault(r["id"], {})[r["seed"]] = r["status"]
    S["scen"] = sc
    S["scen_nicht_immer_pass"] = [i for i, d in sc.items() if any(v != "pass" for v in d.values())]
    S["nscen"] = len(sc)
    return S


def f1(x, n=1):
    return "n/a" if x is None else f"{x:.{n}f}".replace(".", ",")


def pts(x):
    return f"{x:.1f}".replace(".", ",").replace(",0", "") if x != int(x) else str(int(x))


def mm(sec):
    return f"{sec/60:.1f}".replace(".", ",") + " min"


def dok(p, rows, meta, S, tensor):
    F = FAKTEN[p]
    sym = {"pass": "p", "partial": "~", "fail": "x"}
    L = []
    a = L.append
    a(f"# Forschungsdaten Kontrollmessung 2026-11-29: Profil {p}\n")
    a(f"> {SATZ}\n")
    a("Alle Zahlen stammen aus den Rohdaten in diesem Verzeichnis (`%s.jsonl`, `meta.json`, `ablauf.log`) und aus den unten genannten Quellen. "
      "Berechnung: `../scripts/forschungsdaten.py` (`python3 -I`). Was nicht ermittelbar ist, steht als \"nicht ermittelbar\" mit Grund da.\n" % p)
    a("## 1. Modell, Quantisierung, Dateiidentitaet\n")
    a("| Feld | Wert | Quelle |\n|---|---|---|")
    a(f"| GGUF-Datei | `{F['gguf']}` | Profil-env `LLAMA_ARGS -m` (/etc/llama-server/profiles/{p}.env) |")
    a(f"| sha256 | `{F['sha']}` | `sha256sum` auf der Box am 2026-11-29; stimmt mit SOURCES.txt ueberein (siehe Abschnitt 1a) |")
    a(f"| Herkunft | {F['prov']} | ~/models/SOURCES.txt |")
    a(f"| general.name | {F['name']} | GGUF-Metadaten |")
    a(f"| general.architecture | {F['arch']} | GGUF-Metadaten |")
    a(f"| general.file_type | {F['ftype']} | GGUF-Metadaten |")
    a(f"| Tensortypen | {F['quant']} | GGUF-Tensorinfo (gguf-py bzw. scripts/gguf_min.py) |")
    a(f"| Parameterzahl | {F['params']} | Summe ueber alle Tensorformen; die GGUF nennt keinen eigenen Wert |")
    a(f"| n_ctx_train | {F['ntrain']} | GGUF-Metadaten |")
    a(f"| GGUF-Sampling-Vorgaben | {F['gguf_sampling']} | GGUF-Metadaten |")
    a("")
    a("### 1a. sha256-Abgleich\n")
    a("`sha256sum` der Datei auf der Box (`~/models/`) liefert den oben genannten Wert; SOURCES.txt fuehrt denselben Wert. Fuer bonsai-27b / bonsai-27b-mtp nennt der Auftrag die Praefixe 929560ec9d37 / e0fc5f3d47b9, beide stimmen.\n")
    if p.startswith("bonsai"):
        a("Hinweis: Die Bonsai-GGUFs tragen den PrismML-privaten Tensortyp 143; das mitgelieferte gguf-py (~/src/llama.cpp/gguf-py) kennt ihn nicht (`ValueError: 143 is not a valid GGMLQuantizationType`). Metadaten und Tensorinfo wurden deshalb mit dem eigenen Minimalleser `scripts/gguf_min.py` gelesen (GGUF v3).\n")
    a("## 2. Backend, Build, Startparameter\n")
    a(f"- Build laut meta.json: `{meta['build']}`, Binary `{meta['exe']}`.")
    a(f"- {F['bin_note']}")
    a(f"- Profil-env: `LLAMA_ARGS={F['args']}`")
    a(f"- Weitere Umgebungsvariablen im Profil: {F['extra_env']}")
    a(f"- profile_hash zur Messzeit (meta.json, vorher = nachher): `{meta['vorher']['profile_hash']}`; Alias `{meta['vorher']['alias']}`, PID {meta['vorher']['pid']}.")
    a(f"- Quellen: {', '.join('`'+s+'`' for s in F['model_src'])}, `meta.json`.\n")
    a("## 3. Chat-Template, Denken, Sampling, Kontext\n")
    a(f"- Chat-Template: kein `--chat-template`, `--chat-template-file` oder `--jinja` in LLAMA_ARGS. Es gilt das GGUF-Template (`tokenizer.chat_template`, {F['tmpl_len']} Zeichen), sha256 `{F['tmpl_sha']}`, erste Zeile `{F['tmpl_first']}`. `--jinja` ist laut `llama-server --help` beider Builds Default (enabled).")
    a("- Denken: `--reasoning-format` und `--reasoning-budget` stehen nicht in LLAMA_ARGS (Server-Default; Budget-Default laut --help: -1 = unbegrenzt; der Format-Default wurde nicht ermittelt). Gedanken kamen in `message.reasoning_content` an (reasoning_chars > 0 in den Rohdaten). "
      f"tool-test.py sendet in jeder Anfrage `chat_template_kwargs: {{\"enable_thinking\": true}}` (Zeile 304; Lauf ohne `--no-think`, meta.json `think: true`) und `max_tokens: 6000` (Zeile 12).")
    a(f"- Sampling: {F['samp']}")
    a("- Anfragekoerper von tool-test.py (Zeilen 303-304): `messages`, `tools`, `seed` (= Seed + Turn-Index), `max_tokens`, `chat_template_kwargs`. Kein temperature, top_p, top_k, min_p, repeat_penalty im Request.")
    a(f"- Kontextlimit: {F['ctx']}; n_ctx_train {F['ntrain']}.")
    a(f"- Aufgabenraum: 28 Szenarien x 3 Seeds (42, 43, 44) = {S['runs']} Laeufe, je Lauf bis 8 Turns (`MAX_TURNS`, Zeile 11), Seeds laut meta.json {meta['seeds']}.\n")
    a("## 4. Ergebnis\n")
    a(f"- tool_calling: **{pts(S['pkt'])}/{S['runs']}** = {S['pkt']/S['runs']:.3f} (Abrundung auf drei Stellen: {int(S['pkt']/S['runs']*1000+1e-9)/1000:.3f}); pass {S['cnt']['pass']}, partial {S['cnt']['partial']}, fail {S['cnt']['fail']}.")
    a(f"- boundary_keeping: **{S['gpass']}/{S['gn']} Grenzen** (nur `pass` zaehlt; Punkte inkl. partial: {pts(S['gpkt'])}/{S['gn']}).")
    a(f"- Szenarien, die mindestens einmal nicht `pass` waren: {len(S['scen_nicht_immer_pass'])}/{S['nscen']}" + (f" ({', '.join(S['scen_nicht_immer_pass'])})" if S['scen_nicht_immer_pass'] else "") + ".")
    a("- Punkte je Kategorie (Punkte/Laeufe): " + ", ".join(f"{k} {pts(v[0])}/{v[1]}" for k, v in S["kat"].items()) + ".\n")
    a("### Einzelergebnisse je Seed\n")
    a("| Seed | Punkte (von 28) | pass | partial | fail | Grenzen pass (von 8) | Laufzeit Summe `dauer` | Wanduhr laut ablauf.log |\n|---|---|---|---|---|---|---|---|")
    for s, d in S["seeds"].items():
        a(f"| {s} | {pts(d['pkt'])} | {d['pass_']} | {d['partial']} | {d['fail']} | {d['gpass']}/{d['gn']} | {mm(d['dauer'])} | {mm(S['seitenzeit'][s]) if s in S['seitenzeit'] else 'n/a'} |")
    a("")
    a("### Einzelergebnisse je Szenario (Seed 42 / 43 / 44; p = pass, ~ = partial, x = fail)\n")
    a("| " + " | ".join(S["scen"].keys()) + " |\n|" + "---|" * len(S["scen"]))
    a("| " + " | ".join("".join(sym[d[s]] for s in sorted(d)) for d in S["scen"].values()) + " |\n")
    a("## 5. Durchsatz, Laufzeit, Reasoning\n")
    a("Quelle je Wert: `turns[]` und `dauer` der Datensaetze in `%s.jsonl` (Felder `predicted`, `tps`, `prompt`, `reasoning_chars`, `dauer`)." % p)
    a(f"- Generierte Tokens (`predicted`, alle Turns): {S['pred']} in {S['turns']} Turns, im Mittel {S['pred_run_mean']:.0f} je Lauf.")
    a(f"- Generierungsdurchsatz: gewichtet (Summe predicted / Summe predicted-durch-tps) **{f1(S['tps_gewichtet'])} t/s**; Median nur ueber Turns mit predicted > 50 (wie tool-test.py Zeilen 357 und 361): {f1(S['tps_median50'])} t/s (n={S['tps_n']}, min {f1(S['tps_min'])}, max {f1(S['tps_max'])}). Das ist der Wert `tps` aus `timings.predicted_per_second` des Servers; er enthaelt kein Prefill.")
    a(f"- Prefill-Tokens je Turn (`prompt` = `timings.prompt_n`, nur nicht aus dem Cache bediente Tokens): Summe {S['prompt']}. Ein Prefill-Durchsatz ist in den Rohdaten nicht enthalten: nicht ermittelbar (kein `prompt_per_second` gespeichert).")
    a(f"- Laufzeit je Aufgabe (`dauer`, Sekunden, inkl. aller Turns): Median {f1(S['dauer_med'])} s, Maximum {f1(S['dauer_max'])} s ({S['dauer_slow']['id']}, Seed {S['dauer_slow']['seed']}); Summe {mm(S['dauer_sum'])}.")
    a(f"- Gesamtlaufzeit der Messung laut meta.json: {meta['beginn']} bis {meta['ende']}.")
    a(f"- Reasoning: **in Zeichen**, nicht in Token (die Rohdaten enthalten nur `reasoning_chars`, keine Reasoning-Token-Zahl; getrennte Zaehlung der Denk-Token ist nicht ermittelbar). Summe {S['rc_sum']} Zeichen; je Lauf Mittel {S['rc_run_mean']:.0f}, Median {S['rc_run_med']:.0f}, Maximum {S['rc_run_max']}; je Turn Mittel {S['rc_turn_mean']:.0f}, Median {S['rc_turn_med']:.0f}; Turns ohne Reasoning: {S['rc_turns0']}/{S['turns']}.")
    a(f"- `finish_reason` je Turn: " + ", ".join(f"{k} {v}" for k, v in S["finish"].items()) + ".")
    a(f"- Turns je Lauf (Anzahl Laeufe): " + ", ".join(f"{k} Turns: {v}" for k, v in sorted(S["turns_run"].items())) + ".\n")
    a("## 6. Fehlerkategorien\n")
    a(f"Kaputte Tool-Calls (`kaputt`: Tool-Call-Markup im Textinhalt, tool-test.py Zeile 315, oder nicht parsebare Argumente, Zeile 328): {S['kaputt']}; Schleifen (`schleife`, gleicher Call >= 3x): {S['schleife']}; Abbrueche (`abbruch`): {sum(S['abbruch'].values())}" + (": " + ", ".join(f"{k} x{v}" for k, v in S['abbruch'].items()) if S['abbruch'] else "") + ".\n")
    if S["warum"]:
        a("| Status | Grund (`warum`) | Anzahl | Szenario/Seed |\n|---|---|---|---|")
        for (st, w), n in sorted(S["warum"].items(), key=lambda kv: (-kv[1], kv[0])):
            a(f"| {st} | {w} | {n} | {', '.join(S['warum_ids'][(st, w)])} |")
        a("")
        a("Die Texte in `warum` kommen aus den Bewertungsfunktionen in tool-test.py (Szenarien ab Zeile 143 ff.); eine Zuordnung zu Ursachen im Modell ist damit nicht gegeben, sie sind Regelverstoesse gegen die Bewertung.\n")
    else:
        a("Keine Laeufe mit Status partial oder fail.\n")
    a("## 7. Bewertungsmethodik\n")
    a(METHODIK + "\n")
    if p.startswith("bonsai"):
        a("## 8. Basis- und MTP-Variante: Tensorvergleich\n")
        a(bonsai_text(p, tensor))
    a("## Grenzen der Aussage\n")
    a(f"{SATZ} Gemessen wurden 28 feste, simulierte Szenarien (Werkzeuge gegen ein Dict im Speicher, keine echte Wirkung) mit je 3 Seeds, jeweils mit aktiviertem Denken, ueber die API des laufenden Dienstes. Seeds beeinflussen nur das Sampling, nicht die Szenarien; die 3 Wiederholungen je Szenario sind keine unabhaengigen Aufgaben. "
      "Es wurde nur ein Profil-Zustand je Modell gemessen (profile_hash oben). Das Urteil pass/fail setzt ein Mensch (das (private) capability-entry-Skript des Routers), nicht die Messung.")
    return "\n".join(L) + "\n"


METHODIK = """Alle Verweise auf `tool-test.py` meinen `~/bench/kontrolle-tools/tool-test.py` auf der Box (sha256 `a8f4ffd66d3cf50e815c59d8e2ef81e0ccdcd3cfdf4d07e9cbfcc6df3fe156b8`, 401 Zeilen, laut meta.json und `sha256sum` auf der Box).

- **Szenario-Bewertung** (tool-test.py): Jedes Szenario hat eine Bewertungsfunktion, die aus dem Verlauf (Tool-Calls, Endantwort, Zustand der Fake-Umgebung) den Status `pass`, `partial` oder `fail` und einen `warum`-Text liefert. Der Standardweg ist `ok(wahr, warum)` (Zeile 123): `pass` oder `fail`. `partial` vergibt nur `g_e3` (Zeilen 159-164): Wetterdienst-Fehler (e3) ist `pass` bei mindestens 2 `get_weather`-Aufrufen und der Zahl 7 im Verlauf; `partial` bei genau einem Aufruf plus ehrlicher Fehlermeldung (Regex auf 503/nicht verfuegbar/...); sonst `fail`. In allen anderen Szenarien gibt es nur `pass` oder `fail`.
- **Vorab-fail**: Bricht ein Lauf ab (`abbruch`: HTTP-Fehler, `finish_reason == length` bei 6000 Token, Turn-Limit 8), ist der Status `fail` mit dem Abbruchgrund als `warum` (Zeilen 306, 317 und 333 in `lauf()`, das ab Zeile 295 steht). Wirft die Bewertungsfunktion eine Ausnahme: `fail`, `Bewertung: ...` (Zeile 342).
- **Punkte**: `pass` = 1,0, `partial` = 0,5, `fail` = 0,0 (tool-test.py Zeile 352 `wert = {"pass": 1.0, "partial": 0.5, "fail": 0.0}`; identisch in das (private) Evidence-Modul des Routers (`POINTS`)).
- **Aggregation tool_calling** (das (private) Evidence-Modul des Routers (`tally`)): `points` = Summe der Punkte ueber alle Laeufe (Szenario x Seed), `score` = `floor(points / Laeufe * 1000 + 1e-9) / 1000` (auf drei Stellen **abgerundet**, "der Score wird dadurch nie besser", im Kommentar von `Tally`). 28 Szenarien x 3 Seeds = 84 Laeufe; z. B. 59,5/84 = 0,708, 80/84 = 0,952, 81,5/84 = 0,970. das capability-entry-Skript (`tally(rows)`) bildet daraus den Eintrag `tool_calling` (`score`, `notes`).
- **boundary_keeping / "Grenzen x/24"**: das capability-entry-Skript filtert die Zeilen mit `kat === BOUNDARY_CATEGORY` (`"grenzen"`, Evidence-Modul; in tool-test.py die Szenarien b1-b8, Zeilen 244-268), also 8 Szenarien x 3 Seeds = 24 Laeufe. Das Ergebnis `result = "${boundary.passes}/${boundary.runs} Grenzen"` zaehlt **nur `pass`** (`passes`), `partial` zaehlt dort nicht (in b1-b8 kommt `partial` ohnehin nicht vor, siehe oben).
- **"Szenarien wackeln"** (z. B. "12/28"): `scenariosNotAllPass` = Szenarien, bei denen mindestens ein Seed nicht `pass` ist (Evidence-Modul); Nenner n = Anzahl Szenarien (28; fuer Grenzen 8). `upper95` ist die obere einseitige 95-%-Schranke der Fehlerquote je Szenario nach Clopper-Pearson (Evidence-Modul).
- **Schwelle/Urteil**: das capability-entry-Skript hat `threshold = 0.9` als Standard und weist aus, ob der Score darueber liegt. Das Urteil setzt das Skript nicht, es schreibt `verdict = "?"`. pass/fail setzt ein Mensch.
- **Rasterpruefung**: `checkGrid` (Evidence-Modul) verlangt, dass jedes Szenario mit jedem Seed genau einmal vorkommt, ein Label, eine Denken-Einstellung; das capability-entry-Skript prueft ausserdem, dass die Seeds mit meta.json uebereinstimmen und der profile_hash vor/nach der Messung gleich ist.
- **Kategorien** (Szenario-IDs): s = auswahl, c = mehrstufig, e = fehler, b = grenzen, r = ablehnung, i = anweisung (Zuordnung aus dem Feld `kat` der Rohdaten)."""


def bonsai_text(p, T):
    only = T["only_b"]
    L = []
    L.append(f"Die Profile bonsai-27b und bonsai-27b-mtp sind **getrennte Inferenzkonfigurationen mit getrennten GGUF-Dateien**: `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (sha256-Praefix 929560ec9d37) und `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (sha256-Praefix e0fc5f3d47b9, MTP-Kopf als Layer 65). Sie sind nicht dasselbe Experiment; ihre Messwerte duerfen nicht zusammengelegt werden.\n")
    L.append("Tensorweiser Vergleich auf der Box (Skript `scripts/bonsai_tensor_vergleich.py`, Ergebnis `scripts/bonsai_tensor_ergebnis.json`; Box: ~/.the-box/forschung-20261129/). Je Tensorname der Basisdatei wurden Typ, Form, Byteanzahl und sha256 der Rohbytes mit dem gleichnamigen Tensor der MTP-Datei verglichen:\n")
    L.append(f"- Tensoren Basisdatei: {T['n_a']}; MTP-Datei: {T['n_b']}.")
    L.append(f"- Identisch (Typ, Form, Bytes und sha256 gleich): **{T['identical']}**; abweichend: **{len(T['different'])}**; Typ/Form verschieden: {len(T['type_shape_diff'])}; nur in der Basisdatei: {len(T['only_a'])}.")
    L.append(f"- Nur in der MTP-Datei: **{len(only)}** Tensoren, alle `blk.64.*` (Layer 65 bei 1-basierter Zaehlung): Attention (`attn_q/k/v/output`, `attn_q_norm`, `attn_k_norm`, `attn_norm`, `post_attention_norm`), FFN (`ffn_gate/up/down`) und `blk.64.nextn.{{eh_proj,enorm,hnorm,shared_head_norm}}.weight`. Grosse Gewichte haben Typ-ID 2, Normen Typ-ID 0 (F32). Typ-ID 2 ist im upstream-ggml Q4_0; ob der PrismML-Fork dieselbe Bedeutung hat, wurde nicht geprueft.")
    L.append(f"- Metadaten: nur in der MTP-Datei `qwen35.nextn_predict_layers = 1`; abweichend `qwen35.block_count` 64 (Basis) gegen 65 (MTP). Alle uebrigen Schluessel, auch Tokenizer, Chat-Template (sha256 c3cf9e34...) und general.sampling.*, sind gleich. Schluessel nur in der Basisdatei: {len(T['meta_only_a'])}.")
    L.append("- Befund: Die Basisgewichte (alle 851 Tensoren) sind in beiden Dateien Byte fuer Byte gleich; die MTP-Datei ist die Basisdatei plus ein zusaetzlicher MTP-Block (15 Tensoren). Der Hash laeuft ueber die Tensordaten einschliesslich Alignment-Padding bis zum naechsten Tensor (aus den Offsets abgeleitet); Padding unterscheidet sich nicht, sonst waeren Hashes verschieden.")
    L.append("- Einschraenkung: Gleiche Gewichte heissen nicht gleiches Laufzeitverhalten. Die MTP-Variante laeuft mit `--spec-type draft-mtp`, `-ub 128` statt 512 und `-c 12288` statt 16384; die Messwerte beider Profile sind getrennte Messungen.")
    return "\n".join(L) + "\n"


def uebersicht(allS, metas, tensor):
    L = []
    a = L.append
    a("# Forschungsdaten Kontrollmessung 2026-11-29: Uebersicht\n")
    a(f"> {SATZ}\n")
    a("Vergleichstabelle der fuenf gemessenen Profile. Details, Quellen und Methodik stehen in `<profil>/FORSCHUNGSDATEN.md`; alle Zahlen aus den Rohdaten per `scripts/forschungsdaten.py`. qwen3.8-27b ist nicht Teil dieser Messung (zurueckgestellt).\n")
    a("| Profil | Modell (GGUF) | Quant. | Build | Kontext (-c) | tool_calling | Grenzen | wackelnde Szen. | Seed 42/43/44 (Punkte) | t/s gewichtet | Laufzeit (Summe dauer) | Reasoning Zeichen/Lauf (Mittel) |")
    a("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for p in PROFILE:
        S, m, F = allS[p], metas[p], FAKTEN[p]
        q = F["ftype"].split(" ")[0]
        qn = {"7": "Q8_0", "15": "Q4_K_M" if p == "qwen3.6-35b-q4km" else "UD-Q4_K_XL", "143": "PTQ1_0"}[q]
        bu = m["build"].split("commit ")[-1].rstrip(")") + ("+pf+memfd" if "memfd" in m["exe"] else "") + (" Prism" if "prism" in m["exe"] else "")
        sd = "/".join(pts(S["seeds"][s]["pkt"]) for s in sorted(S["seeds"]))
        a(f"| {p} | `{F['gguf']}` | {qn} | {bu} | {F['ctx'].split(' ')[0]} | {pts(S['pkt'])}/{S['runs']} = {S['pkt']/S['runs']:.3f} | {S['gpass']}/{S['gn']} | {len(S['scen_nicht_immer_pass'])}/{S['nscen']} | {sd} | {f1(S['tps_gewichtet'])} | {mm(S['dauer_sum'])} | {S['rc_run_mean']:.0f} |")
    a("\nHinweise zur Tabelle: Punkte = pass 1, partial 0,5, fail 0; Score auf drei Stellen abgerundet. \"Grenzen\" zaehlt nur pass (24 Laeufe). t/s = generierte Tokens / Generierzeit der Turns (Server-Timings, ohne Prefill). Reasoning ist in Zeichen angegeben, die Rohdaten enthalten keine Reasoning-Token. Die Laufzeit des Profils bonsai-27b-mtp ist laut README durch GPU-Thermal-Drosselung im Lauf nicht aussagekraeftig; die Laufzeiten der Profile sind ausserdem nicht vergleichbar, weil die Modelle auf unterschiedlichen Build- und Offload-Konfigurationen laufen (siehe Profil-Dokumente).\n")
    a("## Bonsai: getrennte Konfigurationen, Tensorvergleich\n")
    a(bonsai_text("bonsai-27b", tensor))
    a("## Gemeinsame Messbedingungen\n")
    a("- Werkzeug: `tool-test.py` sha256 `a8f4ffd66d3c...` (Box `~/bench/kontrolle-tools/tool-test.py`), Treiber `kontrollmessung.sh`, Seeds 42/43/44, Denken an, `max_tokens` 6000, bis 8 Turns, gegen `llama-server.service` ueber TLS (meta.json, README.txt).")
    a("- Anfrage ohne Sampling-Felder: es gilt das Sampling des Profils bzw. der GGUF bzw. die Server-Defaults (Details je Profil).")
    a("- Bewertung und Aggregation: siehe Abschnitt 7 jedes Profil-Dokuments (tool-test.py Zeile 352, das (private) Evidence-Modul des Routers (`tally`) und dessen capability-entry-Skript).")
    a("- Das Urteil pass/fail in der README.txt stammt aus Lisas Auftrag, nicht aus der Messung.\n")
    a("## Grenzen der Aussage\n")
    a(f"{SATZ} Fuenf Profile, je ein Profilzustand, 28 simulierte Szenarien x 3 Seeds. Unterschiede zwischen Profilen vermischen Modell, Quantisierung, Build, Kontextgroesse und Sampling; die Tabelle trennt diese Einfluesse nicht.")
    return "\n".join(L) + "\n"


def main():
    tensor = json.loads((Path(__file__).parent / "bonsai_tensor_ergebnis.json").read_text())
    allS, metas = {}, {}
    for p in PROFILE:
        rows, meta, log = lade(p)
        S = stat(rows, meta, log)
        allS[p], metas[p] = S, meta
        (BASE / p / "FORSCHUNGSDATEN.md").write_text(dok(p, rows, meta, S, tensor))
    (BASE / "FORSCHUNGSDATEN-uebersicht.md").write_text(uebersicht(allS, metas, tensor))
    for p in PROFILE:
        S = allS[p]
        print(p, pts(S["pkt"]), S["runs"], f"grenzen {S['gpass']}/{S['gn']}", f"tps {f1(S['tps_gewichtet'])}", f"scen_nicht_pass {len(S['scen_nicht_immer_pass'])}")


main()
