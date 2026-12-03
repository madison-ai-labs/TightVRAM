# Phase H – GPU-Messplan (Entwurf 2026-11-26, nicht freigegeben)

Grundlage: `phase-h-hypothesen.md`, `phase-h0-union.md`, `phase-h1-cache-invalidierung.md`. Alle Blöcke laufen über
`gpu_fenster` (Dienst gestoppt, Box stellt das Profil danach selbst wieder her). Bestehende Builds und Profile bleiben
unverändert; neu sind nur `~/src/iee/llama.cpp-up-20261126/build-std` und `build-faq` (a866b4ade, gebaut).

Reihenfolge nach Erkenntnisgewinn je GPU-Minute. Zeiten geschätzt aus Phase A (kalter Prefill 128K ≈ 75 s,
Dienst-Neustart 6–18 s) und H0.

| Block | Frage | Inhalt | Engines | Dauer | Entscheidet |
|---|---|---|---|---|---|
| **G1** | Stimmt die H1-Simulation? | Session s1 als Replay über `/completion` mit dem gerenderten Prompt; nach jeder Anfrage die geskriptete Antwort per zweitem Request in den Cache legen (getrennt ausgewiesen). `timings.prompt_n`/`cache_n`, `-lv 4` für restore/forcing. 3 Varianten: Default, `preserve_thinking`, Thinking aus | upstream std, f16 | 20 min | „Prefill vermeiden“ vs. „Prefill beschleunigen“ – die Hauptfrage. Weicht `prompt_n` um > 5 % von der Simulation ab, wird die Simulation korrigiert, bevor etwas darauf aufbaut |
| **G2** | Was kostet ein notwendiges Delta? | Basis 16K/64K/128K (je einmal kalt), Deltas 128/512/2048 als neue User-Nachricht (Checkpoint am Start → Basis bleibt), 3 Wiederholungen; f16 | upstream std, hist -pf (Dienst-Build), Poly `--cpu-share -1` und `0`, RS | 45 min | H2.1–H2.3 und H0-Folgerung 4 (Pro-Experte gegen ganzen Tensor). Ergibt die Kosten je notwendigem Token als Kurve |
| G2b | Hilft die Offload-Schwelle? | upstream, 64K, Deltas 128/512: `GGML_OP_OFFLOAD_MIN_BATCH` = 32 (Default) / 256 / 1024 | upstream std | 10 min | ob kleine Deltas besser auf der CPU bleiben – ein Schalter ohne Code |
| **G3** | Kostet quantisiertes KV im Prefill? | Teilmatrix aus G2: Deltas 128 und 2048 auf 16K und 128K, q8_0 und q4_0 (K = V); dazu je ein Startlog (Compute-Buffer) | upstream std, Poly | 20 min | H2.4: Dequantisierung isoliert, getrennt von Expertenkosten |
| **G4** | Qualität bei langem Kontext | H3-Aufgaben (`h3_tasks_gen.py`, eval-Split): 32K/64K/128K gefüllt, f16 / q8_0 / q4_0, 18 Aufgaben je Tiefe, Thinking aus, Temperatur 0 | Poly (Engine des Reddit-Falls), upstream std | 55 min | H3.1/H3.2. Mit 18 Aufgaben je Zelle sind nur große Effekte sichtbar (≈ 20 Prozentpunkte); auffällige Zellen in G4b mit weiterem Seed |
| G4a | Machbarkeit 192K/256K | nur Start + eine Aufgabe, q8_0 und q4_0 | upstream std | 10 min | ob 192K/256K überhaupt in G4 gehören |
| G5 | Qualität mit `preserve_thinking` | Session s1 (und s2 mit anderem Seed) live generiert, Thinking an, Default gegen `preserve_thinking`: Tool-Call-Gültigkeit, Endantworten gegen Referenz aus der f16-Default-Variante | upstream std | 40 min | ob die präfixstabile Variante deploybar ist |
| G4b | Bestätigung | auffällige G4-Zellen mit Seed 2 und anderen Positionen | je nach G4 | 20–30 min | – |
| H4 | K≠V | nur wenn G4 bei q4_0 verliert: K q8_0/V q4_0 und umgekehrt | upstream **faq** | 30 min | H4.1 |

Summe G1–G4a: ≈ 2 h 40 min. Mit G5 und G4b ≈ 3 h 50 min. H4 nur bei Bedarf.

Vorschlag Fenster:
1. **Fenster 1 (≈ 1 h 20 min):** G1, G2, G2b. Danach Zwischenbericht: Anteil notwendig/vermeidbar mit gemessenen Zeiten.
2. **Fenster 2 (≈ 1 h 30 min):** G3, G4a, G4.
3. **Fenster 3 (≈ 1 h):** G5, G4b – nur wenn Fenster 1/2 sie rechtfertigen.

## Noch vorzubereiten (CPU, ohne Freigabe)

- G1-Replay-Skript (`/completion` mit Rohprompt, zweiter Request für die Antwort, Log-Auswertung `-lv 4`).
- G2-Treiber: Basis aufbauen, Deltas als User-Nachrichten, `cache_n`-Prüfung je Request (Warm-Treffer belegt, nicht angenommen).
- H3-Aufgaben erzeugen (Generator liegt vor, Lauf mit Tokenizer, Kalibrier-Split zum Prüfen des Antwortparsers) und `h3_score.py`.
- Klären, ob unser Agent-Client `reasoning_content` zurückschickt (entscheidet, welche Zeile der H1-Tabelle für den Dienst gilt).

## Regeln für die Auswertung

- Gemessene Zeiten und gerechnete getrennt ([M]/[R]); keine H0-Transferzeit als Messung.
- Je Session am Ende: Zeit für neue Token, Zeit für vermeidbar erneut verarbeitete Token, Decode.
- Kein Template- oder Profilwechsel im Dienst aus diesen Ergebnissen ohne G5.
