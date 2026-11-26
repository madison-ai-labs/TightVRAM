# Phase G – Vergleichendes Execution-Profiling PolyStrata / RustingStrata (2026-11-26)

Auftrag (nach Phase F): keine neue Engine, keine Runtime-Implementierung, keine produktive Änderung. Erst messen:
Token-Zeit beider Engines nach Komponenten zerlegen, CPU/GPU-Überlappung und kritischen Pfad messen (Worker-Zeiten nicht addieren),
klären, warum RS bei kurzen Kontexten trotz weniger Treffern schneller ist, Optimierungen nur einer Engine auf Übertragbarkeit prüfen,
Profiling-Overhead mit einem Kontrolllauf ohne Instrumentierung bestimmen. Dazu DRAM-Bandbreite und PCIe/DRAM-Konkurrenz (σ)
kontrolliert messen, nicht aus aggregierter Bandbreite ableiten. Separat: Forschungsfrage Wiederverwendungsdistanz-Prädiktor
(`research/predictor-reuse-distance.md`).

## Vorab festgelegt (vor der ersten Messung geschrieben)

### Werkzeuge (Messung, keine Engine-Änderung)

- **`scripts/cupti_trace.c`**: CUPTI-Activity-Tracer, geladen über `CUDA_INJECTION64_PATH` (offizieller Injection-Weg des Treibers,
  greift nur in Prozessen, die CUDA initialisieren, also nicht im Python-Server von Poly). Aktiv ab `cuInit`, damit auch Kernel in
  CUDA Graphs erfasst werden; geschrieben werden nur Datensätze in Fenstern, die der Harness über eine Steuerdatei öffnet/schließt.
  Modus `gpu`: Kernel (`CONCURRENT_KERNEL`, serialisiert nicht), Memcpy, Memset. Modus `full`: zusätzlich Runtime-/Driver-API und
  Synchronisation (Host-Wartezeiten mit Thread-ID).
- **Kritischer Pfad aus der GPU-Zeitachse**: Je Token wird die Wandzeit in disjunkte Intervalle zerlegt (Sweep-Line über alle Streams).
  Ein Intervall, in dem ein Rechenkernel läuft, gehört der Komponente dieses Kernels (bei Gleichzeitigkeit anteilig). Ein Intervall,
  in dem nur ein Warte-Kernel läuft (RS: Combine pollt auf das Mailbox-Flag) oder die GPU leer ist, ist **GPU wartet auf den Host**
  und wird nach der Host-Aktivität darin weiter zerlegt (CPU-Experten, Router-Sync-Roundtrip, Launch, Python). Summe = Wandzeit,
  nichts wird doppelt gezählt. Kernelname → Komponente aus der Code-Lektüre (`research/phase-g-rs-decode-path.md`,
  `research/phase-g-poly-decode-path.md`).
- **Kausale Probe des kritischen Pfads** (falls die Code-Lektüre einen vorhandenen Schalter bestätigt, z. B. RS
  `STRATA_TEST_WORKER_DELAY`): künstliche Verzögerung d der CPU-Seite in Stufen, Steigung dT/dd = Anteil der CPU-Seite auf dem
  kritischen Pfad. Das ist ein vorhandener Testschalter, keine Codeänderung.
- **`scripts/contend.cu`** (Lastgenerator, eigener Prozess): H2D-Kopien in Expertengröße (1,92 MB) aus gepinntem Host-Speicher mit
  vorgegebener Rate. Quelle groß (2 GiB, DRAM) oder klein (8 MiB, passt in L3) – der Unterschied trennt DRAM-Konkurrenz von
  PCIe-/Kopier-Engine-Effekten. Misst die eigene erreichte Rate und Latenz je Kopie.
- Thread-CPU-Zeiten aus `/proc/PID/task/*/stat` vor/nach jedem Fenster (ohne root).

### Messpunkte

Beide Engines mit derselben GGUF (`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, sha256 `707a55a8…`), Startbefehle wie Phase A/F (exakt,
ohne MTP/Spekulation/Skip), je Punkt frischer Serverstart (RS frisches `XDG_CACHE_HOME`, Poly frische Kopie des Kalibrierprofils),
Warmup verworfen, Greedy, Thinking aus.

| Punkt | Konfigurierter Kontext (RS `--ctx` = Poly `--max-context`) | Prompt (tatsächliche Länge) | Antwort |
|---|---|---|---|
| P1 kurz | 8192 | chat, code (Phase-A-Prompts, < 1K bzw. ~2K Token) | 256 Token |
| P2 mittel | 32768 | doku-deutsch (Holdout F, ~15,4K Token) | 256 Token |

**Identische Tokens:** Beide Server bekommen denselben Text mit `chat_template_kwargs.enable_thinking=false`. Geprüft wird, dass
`usage.prompt_tokens` gleich ist; die Ausgaben werden verglichen und die erste abweichende Position berichtet (Greedy mit
unterschiedlicher Rundung darf abweichen, Phase A: KLD 0,005). Weicht `prompt_tokens` ab, wird das berichtet und der Vergleich
nur mit Normierung je Token geführt. Zusätzlich Poly-One-Shot (`strata-poly --tokens`) mit den Token-IDs des Servers, um Poly
ohne Python-Server zu messen.

**Ablauf je Engine und Punkt:** (1) Kontrolle ohne Instrumentierung (kein Injection-Pfad gesetzt), n = 3 Requests; (2) CUPTI `gpu`,
n = 3; (3) CUPTI `full`, n = 2; (4) Kontrolle erneut, n = 2 (Drift). Profiling-Overhead = Decode t/s (2)/(3) gegen Median aus (1)+(4).

**Kriterien:**
- Overhead `gpu` ≤ 5 %: Komponentenzeiten in ms gültig. 5–15 %: nur Anteile. > 15 %: nur Rangfolge.
  `full` dient nur der Zerlegung der Host-Seite; seine Absolutzeiten gelten nur, wenn sein Overhead ≤ 10 % ist.
- Die Zerlegung muss die Wandzeit je Token schließen: Summe aller Posten = gemessene Token-Zeit ± 2 % (sonst fehlt etwas).
- Keine Kombination geschätzter Speedups.

### Hypothesen zu Frage 4 (vorab, mit Zahlen)

Phase F: RS chat 8K 79 t/s (12,6 ms/Token) bei 83 % Treffer, Poly 66 t/s (15,2 ms) bei 80–83 %; code RS 74 / Poly 69 trotz Poly 87 %
gegen RS 76 %. Geschätzt Poly ~12 ms, RS ~9,6 ms nicht-expertenbedingt.
- **H4a** (Host-Routing): Poly hat je Token ≥ 40 GPU-Leerlauf-Lücken (eine je MoE-Layer nach dem Router) mit zusammen ≥ 2 ms; RS hat
  keine solchen Lücken (< 0,5 ms GPU-Leerlauf je Token außerhalb von Warte-Kerneln).
- **H4b** (reine GPU-Rechenzeit): Die Summe der Rechenkernel ohne routed Experts (Attention + GDN + Router + Shared + Head + Norm)
  unterscheidet sich zwischen den Engines um < 1,5 ms/Token. Fällt sie bei Poly deutlich höher aus, liegt der Unterschied in den Kernels,
  nicht im Ablauf.
- **H4c** (Python-Server): Poly-One-Shot ohne Python ist bei gleichen Tokens ≤ 3 % schneller als der Server, Python liegt also nicht
  nennenswert auf dem kritischen Pfad.
- **H4d** (CPU-Experten): Bei RS liegt die CPU-Expertenzeit zu 60–90 % auf dem kritischen Pfad (Phase F: k = 51–53 µs je Miss gegen
  69 µs Worker-Zeit, also ~75 %).
Jede Hypothese wird mit gemessen/verfehlt bewertet, nicht nachträglich umformuliert.

### σ – PCIe/DRAM-Konkurrenz (kontrolliert)

Definition wie Phase F: σ = zusätzliche Token-Zeit je Upload eines Experten, in Einheiten der Kosten eines Misses (k = 53 µs).
- **S1 Transfers stören CPU-Rechnung:** RS P1 chat, Lastgenerator H2D mit 0, 1, 2, 4, 6, 8 GB/s und Maximum, Quelle groß (DRAM)
  und klein (L3). Gemessen: Decode-Token-Zeit, RS-Worker-busy je Token (Startlog-Ende), erreichte Lastgenerator-Rate.
  σ_DRAM = (ΔT_groß − ΔT_klein) / (Uploads je Token · k). ΔT_klein allein ist der PCIe-/Kopier-Engine-Effekt.
- **S2 CPU-Rechnung stört Transfers:** Lastgenerator allein gegen während RS-Decode: erreichte GB/s und Latenz je 1,92-MB-Kopie.
- **S3 Linearität:** σ wird nur als Zahl berichtet, wenn ΔT über die Raten näherungsweise linear ist (R² ≥ 0,9), sonst als Kurve.
- Die Phase-F-Orakelspanne (σ0/σ1) wird danach mit dem gemessenen σ neu eingeordnet, nicht neu simuliert.

### DRAM-Bandbreite (braucht Freigabe, siehe unten)

Phase 0 fand 17,6–19,9 GB/s Lesebandbreite (unplausibel gegen ≥ 22,4 GB/s, die llama.cpp mindestens liest). Mit IMC-Zählern
(`uncore_imc/data_reads,data_writes,io_requests`) während membw, während Decode beider Engines, während Lastgenerator allein und
gemeinsam wird gemessen, was der Speicher tatsächlich liefert und wie viel davon DMA ist. Vorhersage: Decode RS liest ≥ 20 GB/s nicht,
sondern deutlich weniger (Misses × 1,92 MB × t/s ≈ 54 × 1,92 MB × 79 ≈ 8,2 GB/s [R]); die Grenze von 18–20 GB/s in membw ist ein
Messartefakt oder die echte Grenze dieser Plattform – die Zähler entscheiden.

### Privilegierte Befehle (nur lesend, zur Freigabe vorgelegt, nicht ausgeführt)

Siehe Abschnitt „Freigabe“ am Ende; ohne Freigabe entfallen DRAM-Zähler und CPU-Sampling, σ wird dann nur über S1/S2 bestimmt.

## Freigabe (vorgelegt 2026-11-26, alle 4 freigegeben, Dienststopp freigegeben)

`perf_event_paranoid` ist 4; alle Zählerzugriffe brauchen root. Benötigt werden (alle nur lesend, keine Systemänderung):

1. `sudo dmidecode -t memory` – DIMM-Typ, Takt, Rank (einmalig).
2. `sudo perf stat -a -x, -I 200 -e uncore_imc/data_reads/,uncore_imc/data_writes/,uncore_imc/io_requests/,uncore_imc/ia_requests/ -o <datei> -- sleep <N>`
   – systemweite Speichercontroller-Zähler während der Läufe (N ≤ 120 s, mehrfach).
3. `sudo perf stat -x, --per-thread -p <PID> -e task-clock,cycles,instructions,cycle_activity.stalls_l3_miss,mem_load_retired.l3_miss -o <datei> -- sleep <N>`
   – Kernzähler je Thread des Engine-Prozesses (CPU-Experten-Worker, Host-Thread).
4. `sudo perf record -F 499 -g -p <PID> -o <datei> -- sleep 10` und `sudo perf report -i <datei> --stdio --no-children` –
   CPU-Sampling des Engine-Prozesses (Poly: Host-Thread, Python-Server; RS: Hauptthread).

Ausgeführt über `sudo -n` auf der Testmaschine, je Befehl mit festem Zeitlimit. Nicht benötigt: `sysctl`-Änderungen, MSR-Schreibzugriffe.

## Arbeitsstand (Übergabe, 2026-11-26 11:10)

- Dienst gestoppt 10:58 (heretic). **Nach der Messreihe heretic wieder starten**.
- Messreihe G1–G3 läuft als Job `20261126-110807-9001` (`bench/phaseg-batch.sh`, Log `~/src/iee/raw/phaseG/batch.log`, Daten `~/src/iee/raw/phaseG/g-*`).
- Smoke-Test RS (8K, chat, gpu-Modus, 1 Request, **kein Ergebnis, nur Funktionsprobe**): Zerlegung schließt (1,000), 714 Kernel/Token;
  krit. Pfad ≈ wait_cpu_experts 25 %, GDN 25 %, routed GPU 12 %, Output-Head 10 % (1,34 ms), Attention 7 %, GPU leer 6 %,
  nur Kopie 6 % (7,9 MB H2D/Token = synchrone Swaps zwischen Tokens, laut Code auf dem Hauptstream), Router 4 %, Shared 3 %.
- Damals offen, **inzwischen alles erledigt** (Ergebnisse unten; Poly-Zuordnung seit `6a0cd6e`): Poly-Kernelzuordnung (`research/phase-g-poly-decode-path.md`), `classify_poly` in `phaseg_analyze.py`,
  Poly-One-Shot `--tokens` (H4c), kausale Probe RS `STRATA_TEST_WORKER_DELAY` (ganze ms, 2–3 Layer/Token) und `STRATA_VK_PROF`,
  σ-Reihe S1/S2 mit `bench/contend`, perf-Befehle 1–4 (freigegeben), Optimierungsinventar, `research/predictor-reuse-distance.md`.

## Ergebnisse (2026-11-26, 11:55–12:20, Fortsetzung)

Alle Zahlen [M], wenn nicht anders markiert. Kleine Auswertungen in `raw/phaseG/`, Rohdaten und Traces nur auf der Testmaschine
(`~/src/iee/raw/phaseG/`). Skripte: `scripts/phaseg_full.py`, `phaseg-sigma.sh`, `phaseg_sigma.py`, `phaseg-probe.sh`, `phaseg-perf.sh`.
Danach `heretic` wieder gestartet (12:21, health ok).

### Hypothesen H4a–d (vorab festgelegt, hier nur bewertet)

| | Vorhersage | gemessen | Urteil |
|---|---|---|---|
| H4a | Poly ≥ 2 ms GPU-Leerlauf/Token in ≥ 40 Lücken, RS < 0,5 ms | Poly gpu_idle 0,62 + host_route 0,07 ms; RS gpu_idle 0,82 ms | **verfehlt** (beide Teile) |
| H4b | Rechenkernel ohne routed Experts unterscheiden sich < 1,5 ms | Kernelzeit Poly 7,54, RS 7,94 ms/Token (Δ 0,40) | **bestätigt** |
| H4c | Poly-One-Shot ≤ 3 % schneller als Server | One-Shot nicht schneller, sondern langsamer: 13,2 (Thinking aus, wie Server; vorher 14,6 mit Thinking) gegen 12,2 ms/Token | **bestätigt** (Python nicht auf dem krit. Pfad); Rest siehe unten |
| H4d | RS-CPU-Expertenzeit zu 60–90 % auf dem krit. Pfad | wait_cpu 3,47 / Worker busy 4,73 ms = 73 %; zusätzliche Worker-Latenz zu ~100 % | **bestätigt** |

Das Host-Routing von Poly kostet auf dem kritischen Pfad fast nichts, obwohl der Host-Thread 40-mal je Token in
`cudaEventSynchronize` wartet (7,7 ms/Token blockiert, siehe full-Modus). Die GPU hat in dieser Zeit Arbeit.

### 1. RS wait_cpu verdoppelt sich bei 32K – KV verdrängt Experten? Nur zu ~¼

Decode-Zähler aus `/metrics` (Hits+Misses ≈ 331 je erzeugtem Token in P1 und P2, Prefill zählt also kaum mit):

| | resident | Treffer | Misses/Token | wait_cpu ms | µs je Miss |
|---|--:|--:|--:|--:|--:|
| P1 (8K, chat+code) | 2320 | 81,2 % | 62,1 | 3,47 | 56 |
| P2 (32K, doku-deutsch 15,5K) | 2059 | 69,6 % | 101,0 | 7,16 | 71 |

Die Verdrängung ist da (−261 Slots, −11 %). Phase F zeigt aber bei *gleichem* Prompt (chat) für 8K → 32K nur 83 → 80 % Treffer.
Das sind ≈ 3 der 11,6 Punkte bzw. ≈ 10 der 39 zusätzlichen Misses/Token. Der Rest kommt vom Workload: der lange deutsche
Dokumentprompt, Phase F holdout 73 % bei 32K. Zusätzlich steigen die Kosten je Miss um 27 % (56 → 71 µs). Die Verdopplung ist also
1,63 × mehr Misses × 1,27 × teurer je Miss. **Hypothese nur zu ~¼ bestätigt; Hauptursache ist der Workload.**
**Warum der Miss bei P2 teurer ist** (Nacharbeit, ohne neue Messung; `worker busy` aus `g-rs-P*-gpu-server.log`):

| | worker busy µs/Token | busy je Miss | verdeckt = busy − wait_cpu | Bandbreite je Miss (1,83 MB/Experte) |
|---|--:|--:|--:|--:|
| P1 | 4541 | 73,1 µs | 1,07 ms | 25,0 GB/s |
| P2 | 8292 | 82,1 µs | 1,13 ms | 22,3 GB/s |

Die Wartezeit ist die Worker-Zeit minus einem fast konstanten Anteil (~1,1 ms/Token), den die GPU-Arbeit im selben Layer
(routed/shared) verdeckt. Daraus ergibt sich wait/Miss = c − H/m. Die +27 % zerlegen sich so:
- **×1,11 Überlappung**: Bei gleichem c verteilt sich das feste H auf mehr Misses (56 → 62 µs). Das ist kein Mehraufwand, sondern Arithmetik.
- **×1,15 echte CPU-Kosten je Miss**: busy je Miss steigt um 9 µs (73 → 82, +12 %). Auf die Basis 62 µs Wartezeit bezogen sind das +15 % (62 → 71 µs). Die Experten-Dots laufen bei 22–25 GB/s, also nahe an den
  gemessenen ≥ 27,7 GB/s der Plattform: Der CPU-Pfad ist speicherbandbreitengebunden. Ein Experte (1,83 MB) und ~62–101 Misses
  je Token (113–185 MB) liegen weit über dem L3 (20 MiB), L3-Wiederverwendung zwischen Tokens scheidet also aus. Kalte Seiten
  scheiden nach Code ebenfalls aus: `fits_ram()` ist bei 32 GB wahr, dann ist `cold()` ein No-op und `preload` liest die Datei
  (`weights.rs`, `fits_ram`/`cold`).
- **Offen bleibt nur**, warum die effektive Bandbreite je Miss um ~11 % sinkt. Mehr Misses je Layer (1,55 → 2,5) müssten feste
  Kosten je Layer eher verdünnen. Zur Klärung bräuchte es `busy_ns` und die Miss-Zahl **je Layer** aus dem Worker
  (`cpu_worker.rs`, Codeänderung in RS), dann eine Regression busy ~ a + b·m je Layer für P1/P2. Nicht gemacht; der Effekt ist ~0,9 ms/Token.

### 2. Modus full (Driver/Runtime-API, Syncs, Kopien je Decode-Token; `raw/phaseG/g-*-full-full-analysis.txt`)

| je Token | RS P1 | Poly P1 | RS P2 | Poly P2 |
|---|--:|--:|--:|--:|
| Graph-Launches | 1 | 121 | 1 | 121 |
| Kernel-Launches außerhalb Graphen | 2 | 281 | 2 | 304 |
| Host blockiert in Sync (Event/Stream) | 17 µs | 9,1 ms (40 EventSync + 3 StreamSync) | 23 µs | 10,3 ms |
| `cuEventQuery`-Polls | 1173 (351 µs) | 61 | 1509 | 67 |
| H2D | 11 Kopien, 7,1 MB, alle async/pinned | 22 Kopien, 42,4 MB | 14, 9,2 MB | 27, 52,9 MB |
| D2H | 4 B | 2,0 MB | 4 B | 3,0 MB |
| synchrone Memcpy | 0 | 0 | 0 | 0 |

- RS: der ganze Token ist **ein** Graph-Launch. Der Host pollt Events, statt zu blockieren; Routing über die Mailbox ohne Host-Sync.
  Host-API-Zeit 1,2 ms/Token auf einem Thread. Die 7 MB H2D sind die synchronen Cache-Swaps zwischen Tokens.
- Poly: 3 Graphen je Layer, Host-Routing mit einem `cudaEventSynchronize` je MoE-Layer. Der Hauptthread verbringt 11,4 ms/Token in
  CUDA-API-Aufrufen (davon 7,7 ms in EventSync). 42 MB H2D/Token = ~22 Experten-Uploads (`vram_ahead` + Miss-Uploads).
- Overhead full gegen gpu: RS 13,49 gegen 13,37 ms, Poly 13,04 gegen 12,96 ms (< 1 %).

### 3. σ-Reihe S1–S3 (RS P1 chat 8K, ohne Instrumentierung, n = 4 Requests je Bedingung in 2 Durchgängen, Reihenfolge umgekehrt)

Basis 12,17 ms/Token (4 Basisblöcke, Streuung 0,07 ms). Misses/Token in allen Bedingungen 51–57 (unverändert).
`raw/phaseG/g-sigma-analysis.txt`:

| Rate GB/s | Uploads/Token | ΔT groß (DRAM-Quelle 2 GiB) µs | ΔT klein (8 MiB, L3) µs |
|--:|--:|--:|--:|
| 1 | 6 | 3 | 42 |
| 2 | 13 | 441 | 188 |
| 4 | 27 | 535 | 780 |
| 6 | 41 | 697 | 942 |
| 8 | 56 | 1483 | 1253 |
| max (9,6) | 67 | 1375 | 1143 |

- **S3, Linearität:** ΔT über Uploads/Token, Quelle groß: 22,6 µs/Upload, R² = 0,91 → **σ = 0,43** (gilt als Zahl).
  Quelle klein: 19,6 µs/Upload, R² = 0,89 → σ ≈ 0,37 (knapp unter dem Kriterium, also eher als Kurve lesen).
- **σ_DRAM = (ΔT_groß − ΔT_klein)/(Uploads·k): Fit 0,06, R² 0,09, also nicht von 0 unterscheidbar.** Die Störung kommt von PCIe bzw.
  der Kopier-Engine (Konkurrenz mit RS' eigenen Swaps und der Mailbox auf dem Bus), nicht von der DRAM-Bandbreite.
- Phase-F-Orakelspanne σ0/σ1: gemessen σ ≈ 0,4, also bei 40 % der Spanne. Für Politiken mit vielen Uploads gilt
  eher das σ1-Ende; jeder Upload kostet ≈ 21 µs Token-Zeit, eine CPU-Rechnung (k) 53 µs.
- **S2:** Bis 8 GB/s erreicht der Lastgenerator während des Decodes seine Zielrate voll, die Latenz je 1,92-MB-Kopie bleibt
  0,157 → 0,159 ms. Ungebremst: allein 11,9 GB/s, während des Decodes 9,6 GB/s (−19 %).
- **CPU-Lesestrom als Kontrolle (ohne PCIe):** 2/4/8 Threads (19/23/27 GB/s) → +2,5/+5,5/+11,2 ms/Token. Das ist nicht rein DRAM,
  denn die Threads nehmen RS' 10 Worker-Kernen auch Rechenzeit weg; DRAM- und Kernkonkurrenz sind hier nicht getrennt.

### DRAM (Freigaben 1 und 2)

- `dmidecode`: 2 × 16 GB DDR4 (CM4X16GD3000C16K4D), Single-Rank, ein DIMM je Kanal, konfiguriert 3000 MT/s → Spitze 48 GB/s.
- IMC-Zähler: idle 0,03 GB/s; **RS-Decode allein liest 11,3 GB/s** und schreibt 2,5 GB/s (io_requests 2,55 GB/s). Vorhersage war
  ≈ 8,2 GB/s [R], die Richtung (weit unter 20 GB/s) stimmt, der Betrag liegt 38 % darüber (CPU-Expertenlesen plus Rest).
- Lastgenerator allein: IMC-Lesen = H2D-Rate (+3 %), also liest DMA aus dem DRAM, auch bei der 8-MiB-Quelle.
- **Höchste gemessene Lesebandbreite 27,7 GB/s** (RS + 4 CPU-Leser) = 58 % der Spitze. Die 17,6–19,9 GB/s aus Phase 0 sind eine
  Grenze des Messprogramms (ein Prozess), nicht der Plattform.

### 4. Poly One-Shot ohne Python (H4c)

`strata-poly` mit den Server-Argumenten, `--tokens` = Chat-Prompt (76 Token mit Polys Tokenizer und Template aus dem
Tokenizer-Verzeichnis; der Server meldet 90–94), `--max-new` 64 und 576, je 2 Wiederholungen.
**Differenz aufgeklärt (Nacharbeit):** (a) `phaseg_req.py` stellt jedem Request `Lauf-ID <engine>-<id>-<i>-<ms mod 100000>\n`
voran (Cache-Bust). Das sind 12–14 Token, je nach Ziffernzahl, und erklärt die Streuung 90–94. (b) Konstant +2 Token: Der Server
rendert mit Thinking aus (`<think>\n\n</think>\n\n`, 78 statt 76 Token), der One-Shot mit Thinking an (endet auf `<think>\n`).
Geprüft: Template-Render mit `enable_thinking=False` ergibt 78 Token, ohne den Schalter exakt die One-Shot-IDs. 76 + Präfix + 2 trifft
alle 4 Chat-Requests aus `g-poly-P1-gpu-runs.jsonl` genau. Woher der Server-Default „aus“ kommt (`effort_default()`, also geteilte
Settings oder `reasoning_effort` der Config), habe ich nicht weiter verfolgt.
**Folge für H4c:** Der One-Shot erzeugt einen Thinking-Text, der Server eine direkte Antwort. Das ist ein anderer Decode-Inhalt mit
anderem Routing. Der Vergleich 14,6 gegen 12,2 ms ist deshalb zusätzlich zum kalten Cache konfundiert. Die Aussage „Python nicht auf
dem krit. Pfad“ stützt sich weiter auf die Nähe zum kalten ersten Server-Request (14,2 ms); für einen sauberen Vergleich bräuchte es
einen One-Shot mit den Thinking-aus-IDs (78 Token) bzw. den exakten Server-IDs.
**Wiederholt mit Thinking aus (2026-11-26 12:28, Messfenster, sonst identisch zu `scripts/phaseg-probe.sh`):** IDs
`raw/phaseG/poly-chat-ids-nothink.txt` (Template mit `enable_thinking=False`, `parse_special`; das Rendern ohne den Schalter ergibt
exakt die alten 76 IDs). 576 Token 74,18/74,15 t/s, 64 Token 61,84/64,44 t/s → Δ = **13,2 ms/Token (75,8 t/s)** für Token 65–576.
Treffer 74,8 % (64 Token) bzw. 91,6 % (576), CPU-Experten 1,8 statt 3,1 ms/Token. Das Thinking erklärte also 1,4 ms der alten
Differenz. Der One-Shot liegt jetzt zwischen kaltem (14,2) und warmem Server (12,2), 8 % über dem warmen. Ohne Python ist er damit
weiterhin nicht schneller als der Server, H4c bleibt bestätigt; der Rest von ~1 ms ist der fehlende Cache-Zustand aus Warmup/`settle()`.
Nicht exakt gleich bleibt der Lauf-ID-Präfix des Servers (12–14 Token). Rohdaten `raw/phaseG/probe-nothink/`, IDs-Skript `scripts/phaseg-mkids-nothink.py`.
Die Wanduhr-Differenz ist unbrauchbar (Ladezeit 4,4–9,2 s schwankt), deshalb die Engine-Zeilen:
576 Token 66,4/66,5 t/s, 64 Token 54,9/52,3 t/s → Δ = **14,6 ms/Token (68,5 t/s) für Token 65–576**. Server (gleiche Engine,
warm): 12,2 ms/Token (81,6 t/s); erster Server-Request (kalter Cache) 14,2 ms. Der One-Shot ist also nicht schneller, sondern
so langsam wie der kalte erste Request: Treffer 66,7 % in den ersten 64 Token, 86 % über 576. Der Server profitiert vom Cache-Zustand
aus dem Warmup bzw. von `settle()` nach dem Prefill (Phase F). Python liegt nicht nennenswert auf dem kritischen Pfad.
perf record auf dem Python-Prozess: Samples verteilen sich auf 4 Threads (42/22/21/15 %), meist in `_PyEval_EvalFrameDefault`. Ob davon etwas im Token-Takt liegt, zeigt das nicht; der One-Shot-Vergleich oben ist der Beleg.

### 5. RS kausale Probe

- `STRATA_TEST_WORKER_DELAY` (schläft im Worker bei Layer/Seq mit (31·seq + il) mod 17 = 0, nur in Layern mit Miss, im Mittel
  2,35 × Anteil der Layer mit Miss je Token): 0 / 1 / 2 ms → 12,04 / 13,76 / 15,61 ms/Token, **+1,79 ms je ms Verzögerung, linear**.
  Worker busy 4,73 / 6,00 / 7,81 ms/Token, keine Stalls. Jede zusätzliche Worker-Latenz landet ganz auf dem kritischen Pfad;
  auf CUDA gibt die Combine nie auf (`backend.rs:159-161`).
- `STRATA_VK_PROF` auf CUDA: nur Host-Zeiten je Schritt (`greedy_prof`/`step_prof`, `gpu_model.rs:1440-1507`), keine Kernelzeiten.
  Median Decode: 11,37 ms total, davon 11,27 ms Warten auf GPU/DtoH, Embed-H2D 18 µs, Submit ≈ 70 µs, nach den Experten 10 µs.
  Der Host-Anteil von RS beträgt also ≈ 0,1 ms/Token.

### perf (Freigaben 3 und 4; `raw/phaseG/perf/`)

- RS (6 s Decode): 11 `strata-experts`-Threads 18,4 CPU-s (≈ 3,1 Kerne), IPC 0,88, 13 % Zyklen mit L3-Miss-Stall,
  64 M L3-Misses. Samples: Dot-Kernel q4K/q5K 38 %, Pool-Spin 10 %, Hauptthread in `Gpu::dtoh` (Warten) 20 %.
- Poly: 19 Threads 31,7 CPU-s (≈ 5,3 Kerne), IPC 0,46; 49 % der Samples im spinnenden `Workers::loop`, Dot-Kernel 18 %.
  Poly verbrennt mehr Kerne mit Warten, rechnet aber weniger auf der CPU (Treffer höher, Misses werden hochgeladen).

### 6. Optimierungsinventar und Übertragbarkeit

Siehe `research/phase-g-optimierungsinventar.md`.

### 7. Wiederverwendungsdistanz-Prädiktor

Siehe `research/predictor-reuse-distance.md`. Kurz: Bélády liegt 9–19 Punkte über LRU. Ein Online-Prädiktor aus Alter, Frequenz,
letzter Lücke und Router-Gewicht holt 7–38 % davon (≈ 1–3 % Token-Zeit). Chronologischer Split ist möglich und genutzt.
