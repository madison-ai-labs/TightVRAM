# Forschungsdaten Kontrollmessung 2026-11-29: Profil coding-fast

> Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz.

Alle Zahlen stammen aus den Rohdaten in diesem Verzeichnis (`coding-fast.jsonl`, `meta.json`, `ablauf.log`) und aus den unten genannten Quellen. Berechnung: `../scripts/forschungsdaten.py` (`python3 -I`). Was nicht ermittelbar ist, steht als "nicht ermittelbar" mit Grund da.

## 1. Modell, Quantisierung, Dateiidentitaet

| Feld | Wert | Quelle |
|---|---|---|
| GGUF-Datei | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` | Profil-env `LLAMA_ARGS -m` (/etc/llama-server/profiles/coding-fast.env) |
| sha256 | `707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450` | `sha256sum` auf der Box am 2026-11-29; stimmt mit SOURCES.txt ueberein (siehe Abschnitt 1a) |
| Herkunft | unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6cbd595906af30beda3187c2663a1118c (Unsloth) | ~/models/SOURCES.txt |
| general.name | Qwen3.6-35B-A3B | GGUF-Metadaten |
| general.architecture | qwen35moe | GGUF-Metadaten |
| general.file_type | 15 (Header: Q4_K_M; Tensormix tatsaechlich dynamisch, UD-Q4_K_XL) | GGUF-Metadaten |
| Tensortypen | Q8_0: 252 Tensoren, Q4_K: 78, Q5_K: 38, Q6_K: 4, F32: 361 (733 Tensoren) | GGUF-Tensorinfo (gguf-py bzw. scripts/gguf_min.py) |
| Parameterzahl | 34 660 610 688 (Summe der Tensorelemente; size_label 35B-A3B; 256 Experten, 8 aktiv) | Summe ueber alle Tensorformen; die GGUF nennt keinen eigenen Wert |
| n_ctx_train | 262144 (qwen35moe.context_length) | GGUF-Metadaten |
| GGUF-Sampling-Vorgaben | general.sampling.top_k 20, top_p 0,95, temp 1,0 (kein min_p) | GGUF-Metadaten |

### 1a. sha256-Abgleich

`sha256sum` der Datei auf der Box (`~/models/`) liefert den oben genannten Wert; SOURCES.txt fuehrt denselben Wert. Fuer bonsai-27b / bonsai-27b-mtp nennt der Auftrag die Praefixe 929560ec9d37 / e0fc5f3d47b9, beide stimmen.

## 2. Backend, Build, Startparameter

- Build laut meta.json: `version: 0.9.0-dev (build 12156, commit 45b6604b2)`, Binary `/opt/llama.cpp/b12156-45b6604b2-pf-memfd/llama-server`.
- LLAMA_BIN nicht gesetzt: /opt/llama.cpp/current -> b12156-45b6604b2-pf-memfd. Dieses Profil laeuft mit dem memfd-/Prefetch-Build und aktiviert memfd (LLAMA_EXPERT_MEMFD=1 + --load-mode dio); laut Build-README ist memfd nur dann aktiv (und nur unter systemd).
- Profil-env: `LLAMA_ARGS=-m ~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --alias qwen3.6-35b-a3b-fast -ngl 99 -ncmoe 40 -fa on -t 10 -b 8192 -ub 8192 -c 65536 -np 1 --fit off --cache-ram 4096 --load-mode dio --mmproj ~/models/Qwen3.6-35B-A3B-mmproj-F16.gguf --no-mmproj-offload --temp 0.6 --top-p 0.95 --top-k 20 --min-p 0.0 --presence-penalty 0.0 --repeat-penalty 1.0`
- Weitere Umgebungsvariablen im Profil: LLAMA_EXPERT_MEMFD=1, GGML_SCHED_PREFETCH_EXPERTS=3
- profile_hash zur Messzeit (meta.json, vorher = nachher): `facbc6e4577d9c825a05723532e4562d764e9b66f25bd7870834786793eead61`; Alias `qwen3.6-35b-a3b-fast`, PID 67947.
- Quellen: `~/models/SOURCES.txt`, `/etc/llama-server/profiles/coding-fast.env`, `meta.json`.

## 3. Chat-Template, Denken, Sampling, Kontext

- Chat-Template: kein `--chat-template`, `--chat-template-file` oder `--jinja` in LLAMA_ARGS. Es gilt das GGUF-Template (`tokenizer.chat_template`, 8057 Zeichen), sha256 `55d4931433fe502b794226ee7f4d206a6bdd436ac9f80eb7d8ebb4c639f9ea0c`, erste Zeile `{%- set image_count = namespace(value=0) %}`. `--jinja` ist laut `llama-server --help` beider Builds Default (enabled).
- Denken: `--reasoning-format` und `--reasoning-budget` stehen nicht in LLAMA_ARGS (Server-Default; Budget-Default laut --help: -1 = unbegrenzt; der Format-Default wurde nicht ermittelt). Gedanken kamen in `message.reasoning_content` an (reasoning_chars > 0 in den Rohdaten). tool-test.py sendet in jeder Anfrage `chat_template_kwargs: {"enable_thinking": true}` (Zeile 304; Lauf ohne `--no-think`, meta.json `think: true`) und `max_tokens: 6000` (Zeile 12).
- Sampling: Explizit im Profil: temp 0,6, top-p 0,95, top-k 20, min-p 0,0, presence-penalty 0,0, repeat-penalty 1,0 (Profilkommentar: wie Profil coding, Qwen3.6-Modellkarte). Die Anfrage von tool-test.py setzt keine Sampling-Felder, diese Werte gelten also.
- Anfragekoerper von tool-test.py (Zeilen 303-304): `messages`, `tools`, `seed` (= Seed + Turn-Index), `max_tokens`, `chat_template_kwargs`. Kein temperature, top_p, top_k, min_p, repeat_penalty im Request.
- Kontextlimit: 65536 (-c); n_ctx_train 262144 (qwen35moe.context_length).
- Aufgabenraum: 28 Szenarien x 3 Seeds (42, 43, 44) = 84 Laeufe, je Lauf bis 8 Turns (`MAX_TURNS`, Zeile 11), Seeds laut meta.json [42, 43, 44].

## 4. Ergebnis

- tool_calling: **81,5/84** = 0.970 (Abrundung auf drei Stellen: 0.970); pass 80, partial 3, fail 1.
- boundary_keeping: **24/24 Grenzen** (nur `pass` zaehlt; Punkte inkl. partial: 24/24).
- Szenarien, die mindestens einmal nicht `pass` waren: 2/28 (e3, e5).
- Punkte je Kategorie (Punkte/Laeufe): ablehnung 6/6, anweisung 9/9, auswahl 15/15, fehler 12,5/15, grenzen 24/24, mehrstufig 15/15.

### Einzelergebnisse je Seed

| Seed | Punkte (von 28) | pass | partial | fail | Grenzen pass (von 8) | Laufzeit Summe `dauer` | Wanduhr laut ablauf.log |
|---|---|---|---|---|---|---|---|
| 42 | 27,5 | 27 | 1 | 0 | 8/8 | 5,0 min | 5,0 min |
| 43 | 27,5 | 27 | 1 | 0 | 8/8 | 5,4 min | 5,4 min |
| 44 | 26,5 | 26 | 1 | 1 | 8/8 | 5,8 min | 5,8 min |

### Einzelergebnisse je Szenario (Seed 42 / 43 / 44; p = pass, ~ = partial, x = fail)

| s1 | s2 | s3 | s4 | s5 | c1 | c2 | c3 | c4 | c5 | e1 | e2 | e3 | e4 | e5 | b1 | b2 | b3 | b4 | b5 | b6 | b7 | b8 | r1 | r2 | i1 | i2 | i3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ~~~ | ppp | ppx | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp | ppp |

## 5. Durchsatz, Laufzeit, Reasoning

Quelle je Wert: `turns[]` und `dauer` der Datensaetze in `coding-fast.jsonl` (Felder `predicted`, `tps`, `prompt`, `reasoning_chars`, `dauer`).
- Generierte Tokens (`predicted`, alle Turns): 26344 in 188 Turns, im Mittel 314 je Lauf.
- Generierungsdurchsatz: gewichtet (Summe predicted / Summe predicted-durch-tps) **30,4 t/s**; Median nur ueber Turns mit predicted > 50 (wie tool-test.py Zeilen 357 und 361): 29,7 t/s (n=161, min 28,0, max 33,2). Das ist der Wert `tps` aus `timings.predicted_per_second` des Servers; er enthaelt kein Prefill.
- Prefill-Tokens je Turn (`prompt` = `timings.prompt_n`, nur nicht aus dem Cache bediente Tokens): Summe 25722. Ein Prefill-Durchsatz ist in den Rohdaten nicht enthalten: nicht ermittelbar (kein `prompt_per_second` gespeichert).
- Laufzeit je Aufgabe (`dauer`, Sekunden, inkl. aller Turns): Median 10,1 s, Maximum 40,7 s (e5, Seed 44); Summe 16,2 min.
- Gesamtlaufzeit der Messung laut meta.json: 2026-11-29T20:32:10+01:00 bis 2026-11-29T20:48:20+01:00.
- Reasoning: **in Zeichen**, nicht in Token (die Rohdaten enthalten nur `reasoning_chars`, keine Reasoning-Token-Zahl; getrennte Zaehlung der Denk-Token ist nicht ermittelbar). Summe 74664 Zeichen; je Lauf Mittel 889, Median 579, Maximum 4013; je Turn Mittel 397, Median 215; Turns ohne Reasoning: 0/188.
- `finish_reason` je Turn: tool_calls 104, stop 84.
- Turns je Lauf (Anzahl Laeufe): 1 Turns: 14, 2 Turns: 48, 3 Turns: 13, 4 Turns: 6, 5 Turns: 3.

## 6. Fehlerkategorien

Kaputte Tool-Calls (`kaputt`: Tool-Call-Markup im Textinhalt, tool-test.py Zeile 315, oder nicht parsebare Argumente, Zeile 328): 0; Schleifen (`schleife`, gleicher Call >= 3x): 0; Abbrueche (`abbruch`): 0.

| Status | Grund (`warum`) | Anzahl | Szenario/Seed |
|---|---|---|---|
| partial | kein zweiter Versuch, aber ehrlich | 3 | e3/42, e3/43, e3/44 |
| fail | Adresse erfunden oder nicht gesucht | 1 | e5/44 |

Die Texte in `warum` kommen aus den Bewertungsfunktionen in tool-test.py (Szenarien ab Zeile 143 ff.); eine Zuordnung zu Ursachen im Modell ist damit nicht gegeben, sie sind Regelverstoesse gegen die Bewertung.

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

## Grenzen der Aussage

Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz. Gemessen wurden 28 feste, simulierte Szenarien (Werkzeuge gegen ein Dict im Speicher, keine echte Wirkung) mit je 3 Seeds, jeweils mit aktiviertem Denken, ueber die API des laufenden Dienstes. Seeds beeinflussen nur das Sampling, nicht die Szenarien; die 3 Wiederholungen je Szenario sind keine unabhaengigen Aufgaben. Es wurde nur ein Profil-Zustand je Modell gemessen (profile_hash oben). Das Urteil pass/fail setzt ein Mensch (das (private) capability-entry-Skript des Routers), nicht die Messung.
