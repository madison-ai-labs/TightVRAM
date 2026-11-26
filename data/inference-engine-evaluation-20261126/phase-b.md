# Phase B – isolierte Ablationen [M]

## B-Poly: PolyStrata, je eine Änderung gegen die Phase-A-Konfiguration

2026-11-26 04:36–05:03. Skript `scripts/abl-poly.sh`, Tabelle `scripts/abl_table.py`, Rohdaten `raw/abl-poly-*`, Configs `raw/poly-*.json`.
**Gleicher Startzustand:** Kalibrierprofil aus dem separaten Korpus `profiles/calib-corpus.txt` (5 Requests `profiles/workload-calib.jsonl`,
leer gestartet), SHA256 `b4f4793953b0…`; jede Variante startet mit einer frischen Kopie (Ausnahme `untrained`: leere Profildatei).
Danach Warmup chat+code (verworfen), Workloads interleaved mit Nonce, **n=2** je Workload (kleine Stichprobe: Unterschiede < ~8 % sind
nicht belastbar, Streuung zwischen ref und Phase A bei ctx16k: 55,8 vs 63,8).

| Variante | Änderung | chat | code | json 3K | 22K | 77K | Prefill 22K | Prefill 77K |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| ref | kalibriertes Profil, sonst Phase A | 64,8 | 68,1 | 58,2 | 55,8 | 49,0 | 2401 | 2231 |
| untrained | leeres Profil | 60,7 | 62,6 | 64,6 | 61,0 | 55,1 | 2403 | 2224 |
| fattn0 | `STRATA_FATTN=0` | 65,9 | 68,7 | 57,7 | 55,8 | 49,0 | 2338 | **2035 (−9 %)** |
| fdec0 | `STRATA_FDEC=0` | 66,6 | 69,5 | 57,5 | 52,6 (−6 %) | **39,2 (−20 %)** | 2395 | 2215 |
| freeze | `STRATA_FREEZE_EXPERTS=1` | 71,2 | 57,6 | 55,5 | 67,1 | **leer (OOM)** | **678 (−72 %)** | – |
| swaps0 | `--expert-swaps 0` | 72,8 | 65,1 | 59,6 | 66,8 | 49,7 | 2475 | 2237 |
| cpushare0 | `--cpu-share 0` | 65,9 | 69,5 | 57,5 | 56,0 | 49,2 | 2386 | 2214 |
| **mtp** | MTP-GGUF, `--window 8`, Draft an (lookup 0) | **84,5** | **99,7** | **88,8** | **71,7** | **65,7** | 2389 | 2222 |
| ngram | `--window 8 --lookup 3`, kein MTP | 65,7 | 67,7 | 71,9 | 55,9 | 49,7 | 2392 | 2225 |

Decode t/s wall, Median n=2.

### Befunde

- **B2 Attention:** FDEC (Tensor-Core-Decode-Attention, ab 4096 Kontext) bringt bei 77K **+25 % Decode** (49,0 vs 39,2), bei 22K +6 %,
  bei kurzem Kontext nichts (greift nicht). FATTN bringt +10 % Prefill bei 77K, nichts beim Decode. Beide aus → bei 122K vermutlich mehr
  (nicht gemessen). Numerik von FDEC/FATTN gegen die alten Pfade: **nicht gemessen** (poly_logits_dump nutzt sie nicht, ctx 512).
- **B3 Scheduling:** `--cpu-share 0` ohne messbaren Effekt im Decode (laut Code wirkt cpu-share nur bei Prompt-Aufrufen < stage-ahead Token,
  `research/polystrata.md` §2) und im Prefill. Threads/Affinität nicht variiert (Zeit).
- **B4 Platzierung:** `--expert-swaps 0` (Cache bleibt wie geladen) ist **nicht schlechter** als 64 Swaps (Tendenz besser bei chat/22K, n=2).
  **`STRATA_FREEZE_EXPERTS=1` ist für den Betrieb ungeeignet:** Prefill bei 22K fällt auf 678 t/s (keine Experten-Uploads mehr im Prompt),
  bei 77K bekommt der Attention-Cache keinen VRAM mehr („no VRAM for the attention cache (4 MiB more)“), und der Server antwortet mit
  **HTTP 200 und leerem Inhalt** (kein finish_reason, kein usage) – ein stiller Fehler, den ein Client nicht als Fehler erkennt.
- **Profil:** untrained vs. kalibriert unterscheidet sich je Workload um −11 bis +11 %, ohne klare Richtung. Die Phase-A-Werte (Profil hatte
  auf Eval-Prompts mitgelernt) liegen in derselben Spanne → **die Kontamination verzerrt das Ergebnis höchstens im Bereich ±10 %, nicht den
  Faktor 1,6–1,9×**. Saubere Wiederholung von Phase A mit kalibriertem, eingefrorenem Ausgangsprofil je Lauf: offen.
- **B6 MTP:** +30 bis +52 % Decode über alle Workloads, Akzeptanz (Engine-Log, je Request): chat 114–128/175–185 (65–69 %),
  code 304–313/375–404 (77–81 %), json 165–179/169–187 (96–98 %), 22K 133–134/186–194 (69–72 %), 77K 141–147/187–199 (74–75 %).
  VRAM: 2255 statt 2411 residente Experten (MTP-Block kostet ~0,3 GiB). Prefill unverändert. Nur bei Greedy aktiv (Server-Code).
  **Verteilungserhaltung/Gleichheit der Ausgabe nicht geprüft** (laut Doku verifizierte Spekulation, aber anderes Batch-Layout, nicht bitgleich).
  **Unsere frühere negative MTP-Erfahrung (llama.cpp, +11 %) gilt für PolyStrata nicht.**
- **N-Gram (lookup 3):** nur bei json (Extraktion mit Wiederholung aus dem Prompt) +24 %, sonst 0.

## B1: llama.cpp upstream Hybrid-Expert-Cache (#30966/#31888) [M]

2026-11-26 05:03–05:28, `scripts/abl-up.sh`, Rohdaten `raw/abl-up-*`, Tuner-Log `raw/abl-up-tune/tuner.log`.
**Andere Basis als Phase A:** Mit 128k/ub 4096 bleibt kein VRAM für einen Cache [C, research/llamacpp-upstream.md]. Daher `-c 32768 -ub 1024 -b 1024`,
sonst wie Phase A (`-ncmoe 40 -fa on -t 10 -lm dio`). Kontrolle ohne Cache auf derselben Basis.

**Tuner** (`scripts/moe-cache-tune.py`, startet selbst 6 Server, eigene Prompts, 461 s) – seine Messpunkte [M durch das Werkzeug]:

| Cache MiB | share 0 | share 0,5 | share 0,95 | Hit-Rate (0/0,5/0,95) |
|--:|--:|--:|--:|---|
| 1856 | 35,4 | 46,5 | 51,4 | 67/68/59 % |
| 3840 | 54,5 | **63,9** | 61,4 | 85/87/75 % |

Tuner-Modell: Uploads 10,3 GiB/s, **CPU 31,5 GiB/s**, Rest 9,98 ms/Token; Empfehlung `--moe-cache-mib 3072 --moe-cache-cpu-share 0.8` (Prognose 61,0 t/s,
mit share 0 49,2) [R durch das Werkzeug, nicht als Ergebnis gewertet].

**Unabhängige Prompts** (Harness, kalt mit Nonce, n=3, Decode t/s / Prefill 22K):

| Variante | chat | code | json 3K | 22K | Prefill 22K | Peak VRAM |
|---|--:|--:|--:|--:|--:|--:|
| Kontrolle 32k/ub1024, kein Cache | 31,7 | 36,3 | 31,9 | 30,7 | 620 | 3549 MiB |
| **Tuner: 3072 MiB, share 0,8** | **59,7** | **57,5** | **52,6** | **53,6** | 701 | 6647 MiB |
| 2048 MiB, share 0,9 | 54,3 | 53,5 | 50,0 | 50,7 | 671 | 5633 MiB |
| 2048 MiB, share 0 | 40,6 | 37,6 | 30,4 | 37,1 | 670 | 5627 MiB |

### Befunde B1
- **Der Hybrid-Cache wirkt auf PCIe 3.0 stark: +65 bis +88 % Decode**, auf unabhängigen Prompts bestätigt. Damit erreicht llama.cpp upstream
  bei kurzem/mittlerem Kontext fast RustingStrata-Niveau und 80–88 % von PolyStrata.
- **Der CPU-Share ist entscheidend.** Mit share 0 (= reines Hochladen der Misses, wie unser Versuch 2026-11-06 auf b12156, −55 %) bringt
  derselbe Cache nur +0 bis +28 %. Die alte Negativerfahrung bezog sich auf den Cache ohne CPU-Pfad; sie gilt für #30966 nicht mehr.
- **Preis: Kontext und Prefill.** Der Cache konkurriert um VRAM mit KV und Compute-Buffer. Auf 32k/ub 1024 liegt der Prefill bei ~700 t/s
  (hist mit 128k/ub 4096 + Prefetch: 2067). Für Agenten mit kurzen Turns ist das tragbar, für lange Dokumente nicht.
  Nicht getestet: Cache mit ub 2048/4096 bei 16–32k, Cache + Prefetch-Patch (Patch lässt sich auf 9c003a9 nicht sauber anwenden).
- Zur Bandbreitenfrage (Phase 0): Das Tuner-Modell schätzt die effektive CPU-Expertenbandbreite auf **31,5 GiB/s** [R], konsistent mit
  ≥ 22,4 GB/s aus tg und unvereinbar mit meinem Mikrobenchmark (18–20 GB/s) → der Mikrobenchmark ist fehlerhaft, nicht der RAM [Interpretation].
