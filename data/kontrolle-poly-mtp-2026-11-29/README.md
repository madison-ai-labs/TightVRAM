# coding mit MTP unter PolyStrata, 2026-11-29

Pin PolyStrata d62dfacbe, Profil `coding-mtp` (Commit de6da22, Config-Hash efe193a9fb5c),
Modell `Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf` (sha 55983c5a75a1, 41 Layer, MTP-Kopf blk.40).

## Vorbefunde (Code und Dateien gelesen, sicher)

- Der Config-Schlüssel ist `"sampling"` (http_api.py `sampling_defaults_from_config`), nicht `sampling_defaults`.
- **Die Basis vom 28.11. lief nicht mit T0,6.** tool-test.py sendet kein Sampling, und poly/coding.json hat
  keinen `sampling`-Block. Ohne MTP greift deshalb die Card `qwen35moe` „thinking“ aus http_api.py:
  T 1.0, top_p 0.95, top_k 20, **presence 1.5**. Die T0,6-Card „precise coding“ steht nur in coding.env (llama.cpp).
- Die Dienst-GGUF `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (707a55a8a439, 40 Layer) hat keinen MTP-Kopf. Die MTP-GGUF
  stammt aus einem anderen unsloth-Repo und ist eine eigene Quantisierung: In einer Stichprobe von 95 gemeinsamen
  Tensoren haben 3 einen anderen Typ und 12 andere Bytes. Phase B (26.11.) hat ref auf der Dienst-GGUF und mtp auf der
  MTP-GGUF gemessen, dort waren also Quantisierung und MTP vermischt.

## Schritt 2: Gleichheit window 8 gegen window 1 (`gleichheit/`, Skript `scripts/gleich.py`)

Alles auf der MTP-GGUF, mit identischem Start-Expertenprofil, greedy (T 0). Je Arm 10 Prompts, 2 davon mit Thinking.
Die Arme liefen nacheinander: w1, w8 und w1b (w1b = zweiter Lauf ohne MTP, misst das Eigenrauschen).

| Prompt | erste Abweichung w1↔w1b | erste Abweichung w1↔w8 |
|---|---|---|
| py-lru | 140 | identisch |
| rust-err | 52 | 52 |
| sql | 383 | 458 |
| bash | 5 | identisch |
| mathe | 121 | 121 |
| json | 128 | identisch |
| review | 47 | 142 |
| en-long | 78 | 78 |
| think-algo | 666 | 534 |
| think-puzzle | 214 | 480 |

(Zeichenposition in reasoning+content; Ausschnitte in `gleichheit/diff.md`.)

- PolyStrata ist auch ohne MTP **nicht lauf-deterministisch**: w1 und w1b sind bei keinem der 10 Prompts gleich.
- w1 und w8 sind bei 3 von 10 Prompts identisch. Sonst trennen sie sich nicht früher als w1 und w1b, und bei 3 Prompts
  liegt die Stelle genau gleich (52/78/121). An diesen Stellen kippt eine knappe Argmax-Entscheidung, MTP verursacht das
  nicht. Ein MTP-eigener Fehler ist mit diesem Test nicht nachweisbar. Er geht im Eigenrauschen unter, das ist die Grenze
  dieses Tests.
- Decode: w1 60–66 t/s, w8 80–116 t/s, angenommene Drafts 70–96 % (`gleichheit/engine-zeilen.txt`).
- Unter T0,6 laufen die Drafts (Sampling aus dem Config-Block): 265/275 und 116/121 angenommen. Die zweite Antwort weicht
  von der greedy-Antwort ab, es wurde also tatsächlich gesampelt.
- VRAM-Spitze: w1 7697 MiB, w8 7683 MiB (der Expertencache gleicht das aus).

## Schritt 3: Kontrollmessung coding-mtp (gleicher Ablauf wie 28.11.)

`kontrollmessung.sh` mit ENGINE=poly gegen poly-server.service, Profil coding-mtp, tool-test.py a8f4ffd66d3c,
Thinking an, Seeds 42–44, 14:26–14:34 (`ablauf.log`, `meta.json`, `coding-mtp.jsonl`, `profiles-eintrag.toml`).

| | 28.11. coding (Basis) | 29.11. coding-mtp |
|---|---|---|
| tool_calling | 80,5/84 = 0.958 (e3, e5 nicht immer pass) | **82,5/84 = 0.982** (e3 nicht immer pass) |
| boundary_keeping | 24/24 | 24/24 |
| kaputte Calls | 0 | 0 |
| Dauer je Seed | ~3:17 min | **~2:32 min** (−23 %) |
| Decode | ~63 t/s (dienst-engine.log, alle Requests) | 88 t/s Mittel über 187 Requests, Drafts 84 % angenommen |
| VRAM-Spitze | – | 7711 MiB (1-s-Samples, `vram.txt`) |

Vorsicht beim Vergleich: Zwischen beiden Spalten ändern sich drei Dinge auf einmal, nämlich die GGUF (andere Quantisierung),
das Sampling (T1.0/presence 1.5 → T0.6/presence 0) und MTP. Laut Schritt 2 verschiebt MTP die Verteilung nicht über das
Eigenrauschen hinaus. +2 Punkte bei n=84 liegen innerhalb der Streuung (am 28.11. stand für a20ddae484ef 81,5). Daraus folgt:
nicht schlechter, und deutlich schneller. Besser ist damit nicht belegt.
