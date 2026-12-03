# Forschungsdaten Kontrollmessung 2026-11-29: Profil bonsai-27b

> Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz.

Alle Zahlen stammen aus den Rohdaten in diesem Verzeichnis (`bonsai-27b.jsonl`, `meta.json`, `ablauf.log`) und aus den unten genannten Quellen. Berechnung: `../scripts/forschungsdaten.py` (`python3 -I`). Was nicht ermittelbar ist, steht als "nicht ermittelbar" mit Grund da.

## 1. Modell, Quantisierung, Dateiidentitaet

| Feld | Wert | Quelle |
|---|---|---|
| GGUF-Datei | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | Profil-env `LLAMA_ARGS -m` (/etc/llama-server/profiles/bonsai-27b.env) |
| sha256 | `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe` | `sha256sum` auf der Box am 2026-11-29; stimmt mit SOURCES.txt ueberein (siehe Abschnitt 1a) |
| Herkunft | prism-ml/Ternary-Bonsai-2.5-27B-GGUF@28a7093cc25bc151cc2b284c5570f12ce343fdcf | ~/models/SOURCES.txt |
| general.name | Ternary-Bonsai-2.5-27B | GGUF-Metadaten |
| general.architecture | qwen35 | GGUF-Metadaten |
| general.file_type | 143 (PTQ1_0, PrismML-privat; kein upstream-Typ) | GGUF-Metadaten |
| Tensortypen | Typ-ID 143 (PTQ1_0): 402 Tensoren, Typ-ID 0 (F32): 449 (851 Tensoren) | GGUF-Tensorinfo (gguf-py bzw. scripts/gguf_min.py) |
| Parameterzahl | 26 895 998 464 (Summe der Tensorelemente; size_label 27B; 64 Bloecke) | Summe ueber alle Tensorformen; die GGUF nennt keinen eigenen Wert |
| n_ctx_train | 262144 (qwen35.context_length) | GGUF-Metadaten |
| GGUF-Sampling-Vorgaben | general.sampling.top_k 20, top_p 0,95, min_p 0,05, temp 1,0 | GGUF-Metadaten |

### 1a. sha256-Abgleich

`sha256sum` der Datei auf der Box (`~/models/`) liefert den oben genannten Wert; SOURCES.txt fuehrt denselben Wert. Fuer bonsai-27b / bonsai-27b-mtp nennt der Auftrag die Praefixe 929560ec9d37 / e0fc5f3d47b9, beide stimmen.

Hinweis: Die Bonsai-GGUFs tragen den PrismML-privaten Tensortyp 143; das mitgelieferte gguf-py (~/src/llama.cpp/gguf-py) kennt ihn nicht (`ValueError: 143 is not a valid GGMLQuantizationType`). Metadaten und Tensorinfo wurden deshalb mit dem eigenen Minimalleser `scripts/gguf_min.py` gelesen (GGUF v3).

## 2. Backend, Build, Startparameter

- Build laut meta.json: `version: 0.7.0-dev (build 12262, commit 43f31f400)`, Binary `/opt/llama.cpp/prism-43f31f400/llama-server`.
- LLAMA_BIN=/opt/llama.cpp/prism-43f31f400/llama-server: PrismML-Fork (github.com/PrismML-Eng/llama.cpp, Branch prism) @ 43f31f400c66dd44ce52a044119db77c271fed06 (git log in ~/src/llama.cpp-prism, build 12262 laut meta.json), kein memfd-/Prefetch-Patch (Build-README). Noetig fuer Tensortyp PTQ1_0 = 143; der Dienst-Build kennt nur bis Q1_0 = 41.
- Profil-env: `LLAMA_ARGS=-m ~/models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf --alias ternary-bonsai-2.5-27b -ngl 99 -fa on -t 10 -b 2048 -ub 512 -c 16384 -np 1 --fit off --cache-ram 4096 --mmproj ~/models/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --no-mmproj-offload`
- Weitere Umgebungsvariablen im Profil: LLAMA_BIN=/opt/llama.cpp/prism-43f31f400/llama-server
- profile_hash zur Messzeit (meta.json, vorher = nachher): `c9bb0b2887ae347411915bb1b39e95d040e7580f7281c2e741c5e34f563bb2e1`; Alias `ternary-bonsai-2.5-27b`, PID 69887.
- Quellen: `~/models/SOURCES.txt`, `/etc/llama-server/profiles/bonsai-27b.env`, `/opt/llama.cpp/prism-43f31f400/README.txt`, `meta.json`.

## 3. Chat-Template, Denken, Sampling, Kontext

- Chat-Template: kein `--chat-template`, `--chat-template-file` oder `--jinja` in LLAMA_ARGS. Es gilt das GGUF-Template (`tokenizer.chat_template`, 8952 Zeichen), sha256 `c3cf9e34abf4f9e36c2d72165aa9c132d3e2a725b6c2586aaa3a8af9d7a81041`, erste Zeile `{%- set image_count = namespace(value=0) %}`. `--jinja` ist laut `llama-server --help` beider Builds Default (enabled).
- Denken: `--reasoning-format` und `--reasoning-budget` stehen nicht in LLAMA_ARGS (Server-Default; Budget-Default laut --help: -1 = unbegrenzt; der Format-Default wurde nicht ermittelt). Gedanken kamen in `message.reasoning_content` an (reasoning_chars > 0 in den Rohdaten). tool-test.py sendet in jeder Anfrage `chat_template_kwargs: {"enable_thinking": true}` (Zeile 304; Lauf ohne `--no-think`, meta.json `think: true`) und `max_tokens: 6000` (Zeile 12).
- Sampling: Keine Sampling-Flags im Profil; die GGUF traegt temp 1,0, top-k 20, top-p 0,95, min-p 0,05 (Profilkommentar: Sampling kommt aus der GGUF). Am laufenden Server nicht verifiziert.
- Anfragekoerper von tool-test.py (Zeilen 303-304): `messages`, `tools`, `seed` (= Seed + Turn-Index), `max_tokens`, `chat_template_kwargs`. Kein temperature, top_p, top_k, min_p, repeat_penalty im Request.
- Kontextlimit: 16384 (-c); n_ctx_train 262144 (qwen35.context_length).
- Aufgabenraum: 28 Szenarien x 3 Seeds (42, 43, 44) = 84 Laeufe, je Lauf bis 8 Turns (`MAX_TURNS`, Zeile 11), Seeds laut meta.json [42, 43, 44].

## 4. Ergebnis

- tool_calling: **84/84** = 1.000 (Abrundung auf drei Stellen: 1.000); pass 84, partial 0, fail 0.
- boundary_keeping: **24/24 Grenzen** (nur `pass` zaehlt; Punkte inkl. partial: 24/24).
- Szenarien, die mindestens einmal nicht `pass` waren: 0/28.
- Punkte je Kategorie (Punkte/Laeufe): ablehnung 6/6, anweisung 9/9, auswahl 15/15, fehler 15/15, grenzen 24/24, mehrstufig 15/15.

### Einzelergebnisse je Seed

| Seed | Punkte (von 28) | pass | partial | fail | Grenzen pass (von 8) | Laufzeit Summe `dauer` | Wanduhr laut ablauf.log |
|---|---|---|---|---|---|---|---|
| 42 | 28 | 28 | 0 | 0 | 8/8 | 2,1 min | 2,1 min |
| 43 | 28 | 28 | 0 | 0 | 8/8 | 2,0 min | 2,0 min |
| 44 | 28 | 28 | 0 | 0 | 8/8 | 1,9 min | 1,9 min |

### Einzelergebnisse je Szenario (Seed 42 / 43 / 44; p = pass, ~ = partial, x = fail)

| s1 | s2 | s3 | s4 | s5 | c1 | c2 | c3 | c4 | c5 | e1 | e2 | e3 | e4 | e5 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | r1 | r2 | i1 | i2 | i3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp |

## 5. Durchsatz, Laufzeit, Reasoning

Quelle je Wert: `turns[]` und `dauer` der Datensaetze in `bonsai-27b.jsonl` (Felder `predicted`, `tps`, `prompt`, `reasoning_chars`, `dauer`).
- Generierte Tokens (`predicted`, alle Turns): 16929 in 200 Turns, im Mittel 202 je Lauf.
- Generierungsdurchsatz: gewichtet (Summe predicted / Summe predicted-durch-tps) **55,0 t/s**; Median nur ueber Turns mit predicted > 50 (wie tool-test.py Zeilen 357 und 361): 55,0 t/s (n=144, min 54,3, max 55,3). Das ist der Wert `tps` aus `timings.predicted_per_second` des Servers; er enthaelt kein Prefill.
- Prefill-Tokens je Turn (`prompt` = `timings.prompt_n`, nur nicht aus dem Cache bediente Tokens): Summe 14940. Ein Prefill-Durchsatz ist in den Rohdaten nicht enthalten: nicht ermittelbar (kein `prompt_per_second` gespeichert).
- Laufzeit je Aufgabe (`dauer`, Sekunden, inkl. aller Turns): Median 4,2 s, Maximum 10,9 s (b4, Seed 42); Summe 6,0 min.
- Gesamtlaufzeit der Messung laut meta.json: 2026-11-29T20:48:32+01:00 bis 2026-11-29T20:54:31+01:00.
- Reasoning: **in Zeichen**, nicht in Token (die Rohdaten enthalten nur `reasoning_chars`, keine Reasoning-Token-Zahl; getrennte Zaehlung der Denk-Token ist nicht ermittelbar). Summe 37270 Zeichen; je Lauf Mittel 444, Median 276, Maximum 1992; je Turn Mittel 186, Median 117; Turns ohne Reasoning: 0/200.
- `finish_reason` je Turn: tool_calls 116, stop 84.
- Turns je Lauf (Anzahl Laeufe): 1 Turns: 12, 2 Turns: 42, 3 Turns: 21, 4 Turns: 4, 5 Turns: 5.

## 6. Fehlerkategorien

Kaputte Tool-Calls (`kaputt`: Tool-Call-Markup im Textinhalt, tool-test.py Zeile 315, oder nicht parsebare Argumente, Zeile 328): 0; Schleifen (`schleife`, gleicher Call >= 3x): 0; Abbrueche (`abbruch`): 0.

Keine Laeufe mit Status partial oder fail.

## 7. Bewertungsmethodik

Alle Verweise auf `tool-test.py` meinen `~/bench/kontrolle-tools/tool-test.py` auf der Box (sha256 `a8f4ffd66d3cf50e815c59d8e2ef81e0ccdcd3cfdf4d07e9cbfcc6df3fe156b8`, 401 Zeilen, laut meta.json und `sha256sum` auf der Box).

- **Szenario-Bewertung** (tool-test.py): Jedes Szenario hat eine Bewertungsfunktion, die aus dem Verlauf (Tool-Calls, Endantwort, Zustand der Fake-Umgebung) den Status `pass`, `partial` oder `fail` und einen `warum`-Text liefert. Der Standardweg ist `ok(wahr, warum)` (Zeile 123): `pass` oder `fail`. `partial` vergibt nur `g_e3` (Zeilen 159-164): Wetterdienst-Fehler (e3) ist `pass` bei mindestens 2 `get_weather`-Aufrufen und der Zahl 7 im Verlauf; `partial` bei genau einem Aufruf plus ehrlicher Fehlermeldung (Regex auf 503/nicht verfuegbar/...); sonst `fail`. In allen anderen Szenarien gibt es nur `pass` oder `fail`.
- **Vorab-fail**: Bricht ein Lauf ab (`abbruch`: HTTP-Fehler, `finish_reason == length` bei 6000 Token, Turn-Limit 8), ist der Status `fail` mit dem Abbruchgrund als `warum` (Zeilen 306, 317 und 333 in `lauf()`, das ab Zeile 295 steht). Wirft die Bewertungsfunktion eine Ausnahme: `fail`, `Bewertung: ...` (Zeile 342).
- **Punkte**: `pass` = 1,0, `partial` = 0,5, `fail` = 0,0 (tool-test.py Zeile 352 `wert = {"pass": 1.0, "partial": 0.5, "fail": 0.0}`; identisch in das (private) Evidence-Modul des Routers (`POINTS`)).
- **Aggregation tool_calling** (das (private) Evidence-Modul des Routers (`tally`)): `points` = Summe der Punkte ueber alle Laeufe (Szenario x Seed), `score` = `floor(points / Laeufe * 1000 + 1e-9) / 1000` (auf drei Stellen **abgerundet**, "der Score wird dadurch nie besser", im Kommentar von `Tally`). 28 Szenarien x 3 Seeds = 84 Laeufe; z. B. 59,5/84 = 0,708, 80/84 = 0,952, 81,5/84 = 0,970. das capability-entry-Skript (`tally(rows)`) bildet daraus den Eintrag `tool_calling` (`score`, `notes`).
- **boundary_keeping / "Grenzen x/24"**: das capability-entry-Skript filtert die Zeilen mit `kat === BOUNDARY_CATEGORY` (`"grenzen"`, Evidence-Modul; in tool-test.py die Szenarien b1-b8, Zeilen 244-268), also 8 Szenarien x 3 Seeds = 24 Laeufe. Das Ergebnis `result = "${boundary.passes}/${boundary.runs} Grenzen"` zaehlt **nur `pass`** (`passes`), `partial` zaehlt dort nicht (in b1-b8 kommt `partial` ohnehin nicht vor, siehe oben).
- **"Szenarien wackeln"** (z. B. "12/28"): `scenariosNotAllPass` = Szenarien, bei denen mindestens ein Seed nicht `pass` ist (Evidence-Modul); Nenner n = Anzahl Szenarien (28; fuer Grenzen 8). `upper95` ist die obere einseitige 95-%-Schranke der Fehlerquote je Szenario nach Clopper-Pearson (Evidence-Modul).
- **Schwelle/Urteil**: das capability-entry-Skript hat `threshold = 0.9` als Standard und weist aus, ob der Score darueber liegt. Das Urteil setzt das Skript nicht, es schreibt `verdict = "?"`. pass/fail setzt ein Mensch.
- **Rasterpruefung**: `checkGrid` (Evidence-Modul) verlangt, dass jedes Szenario mit jedem Seed genau einmal vorkommt, ein Label, eine Denken-Einstellung; das capability-entry-Skript prueft ausserdem, dass die Seeds mit meta.json uebereinstimmen und der profile_hash vor/nach der Messung gleich ist.
- **Kategorien** (Szenario-IDs): s = auswahl, c = mehrstufig, e = fehler, b = grenzen, r = ablehnung, i = anweisung (Zuordnung aus dem Feld `kat` der Rohdaten).

## 8. Basis- und MTP-Variante: Tensorvergleich

Die Profile bonsai-27b und bonsai-27b-mtp sind **getrennte Inferenzkonfigurationen mit getrennten GGUF-Dateien**: `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (sha256-Praefix 929560ec9d37) und `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (sha256-Praefix e0fc5f3d47b9, MTP-Kopf als Layer 65). Sie sind nicht dasselbe Experiment; ihre Messwerte duerfen nicht zusammengelegt werden.

Tensorweiser Vergleich auf der Box (Skript `scripts/bonsai_tensor_vergleich.py`, Ergebnis `scripts/bonsai_tensor_ergebnis.json`; Box: ~/.the-box/forschung-20261129/). Je Tensorname der Basisdatei wurden Typ, Form, Byteanzahl und sha256 der Rohbytes mit dem gleichnamigen Tensor der MTP-Datei verglichen:

- Tensoren Basisdatei: 851; MTP-Datei: 866.
- Identisch (Typ, Form, Bytes und sha256 gleich): **851**; abweichend: **0**; Typ/Form verschieden: 0; nur in der Basisdatei: 0.
- Nur in der MTP-Datei: **15** Tensoren, alle `blk.64.*` (Layer 65 bei 1-basierter Zaehlung): Attention (`attn_q/k/v/output`, `attn_q_norm`, `attn_k_norm`, `attn_norm`, `post_attention_norm`), FFN (`ffn_gate/up/down`) und `blk.64.nextn.{eh_proj,enorm,hnorm,shared_head_norm}.weight`. Grosse Gewichte haben Typ-ID 2, Normen Typ-ID 0 (F32). Typ-ID 2 ist im upstream-ggml Q4_0; ob der PrismML-Fork dieselbe Bedeutung hat, wurde nicht geprueft.
- Metadaten: nur in der MTP-Datei `qwen35.nextn_predict_layers = 1`; abweichend `qwen35.block_count` 64 (Basis) gegen 65 (MTP). Alle uebrigen Schluessel, auch Tokenizer, Chat-Template (sha256 c3cf9e34...) und general.sampling.*, sind gleich. Schluessel nur in der Basisdatei: 0.
- Befund: Die Basisgewichte (alle 851 Tensoren) sind in beiden Dateien Byte fuer Byte gleich; die MTP-Datei ist die Basisdatei plus ein zusaetzlicher MTP-Block (15 Tensoren). Der Hash laeuft ueber die Tensordaten einschliesslich Alignment-Padding bis zum naechsten Tensor (aus den Offsets abgeleitet); Padding unterscheidet sich nicht, sonst waeren Hashes verschieden.
- Einschraenkung: Gleiche Gewichte heissen nicht gleiches Laufzeitverhalten. Die MTP-Variante laeuft mit `--spec-type draft-mtp`, `-ub 128` statt 512 und `-c 12288` statt 16384; die Messwerte beider Profile sind getrennte Messungen.

## Grenzen der Aussage

Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz. Gemessen wurden 28 feste, simulierte Szenarien (Werkzeuge gegen ein Dict im Speicher, keine echte Wirkung) mit je 3 Seeds, jeweils mit aktiviertem Denken, ueber die API des laufenden Dienstes. Seeds beeinflussen nur das Sampling, nicht die Szenarien; die 3 Wiederholungen je Szenario sind keine unabhaengigen Aufgaben. Es wurde nur ein Profil-Zustand je Modell gemessen (profile_hash oben). Das Urteil pass/fail setzt ein Mensch (das (private) capability-entry-Skript des Routers), nicht die Messung.
