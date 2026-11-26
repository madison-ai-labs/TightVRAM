# Phase A – reguläre Inferenz, exakt, gleiches GGUF [M]

2026-11-26 03:02–03:28, Testmaschine, Dienst gestoppt (Freigabe). Reihenfolge **poly → rs → up → hist**
(Pilot davor 02:31–02:41: hist → up → rs → poly). Konfigurationen: `engine-compatibility.md`. Alle mit **128k Kontext konfiguriert**,
1 Slot, KV f16, kein MTP/Draft/N-Gram/Skip/Cache-Bias. Harness `scripts/iee_bench.py`, Wall-Clock über Streaming, greedy
(temperature 0, top_k 1), Thinking aus, Warmup getrennt (chat+code, verworfen), danach jede Workload 3× interleaved,
**mit Nonce** (eindeutiges Präfix → kein Prefix-/Prompt-Cache-Treffer, jeder Request ist ein kalter Prompt bei geladenem Modell).
Rohdaten: `raw/phaseA/runs.jsonl` (+ `.sampler.jsonl`, Server-Logs, cmdline). Tabellen: `scripts/summarize.py`, `scripts/sampler_summary.py`.

Tatsächliche Prompt-Token (alle Engines gleich ±1 durch die Nonce): chat 92, code 94, json 3016, ctx4k 6282, ctx16k 22 213, ctx64k 77 136.
Die Stufen heißen im Harness „4k/16k/64k“, liegen tatsächlich bei **6,3K / 22K / 77K** (Zeichen/Token-Schätzung zu niedrig).
ctx128k (140 476 Token) passte in keine Engine (128k-Fenster, HTTP 400, korrekt abgelehnt); Very-Long wird mit `ctx120k` (~122K) nachgemessen.

## Decode t/s (Median, min–max, n=3)

| Workload | hist (Dienst-Build, coding-pf) | upstream 9c003a9 | PolyStrata | RustingStrata |
|---|--:|--:|--:|--:|
| chat (92 → 256) | 35,5 (35,5–35,8) | 31,0 (31,0–31,5) | **65,7** (64,5–69,5) | 62,5 (60,5–62,8) |
| code (94 → 512) | 35,8 (35,8–35,8) | 32,0 (31,9–32,9) | **68,0** (68,0–70,9) | 58,7 (57,3–58,9) |
| json (3016 → 256) | 35,4 (35,1–35,7) | 31,5 (31,2–32,5) | **57,6** (57,6–57,9) | 51,1 (50,9–51,2) |
| ctx 6,3K | 34,9 (34,6–35,3) | 30,8 (30,3–31,6) | **59,7** (59,4–59,8) | 54,5 (54,1–54,9) |
| ctx 22K | 34,6 (34,4–34,6) | 30,9 (30,2–31,8) | **63,8** (63,6–64,0) | 53,2 (51,5–53,3) |
| ctx 77K | 31,2 (31,2–31,3) | 28,7 (27,4–30,5) | **49,5** (49,1–49,6) | 42,8 (42,5–43,2) |

## Very-Long: 122 778 Token (ctx120k, n=2, `raw/phaseA-long`, Reihenfolge hist → up → rs → poly)

| | hist | upstream | RustingStrata | PolyStrata |
|---|--:|--:|--:|--:|
| Prefill t/s | 1680 / 1663 | 1260 / 1252 | 1058 / 1059 | **1913 / 1931** |
| TTFT | 73 s | 98 s | 116 s | **64 s** |
| Decode t/s | 26,6 / 26,6 | 28,7 / 28,8 | 38,5 / 38,6 | **40,7 / 41,7** |

GPU-Drosselung SW-Thermal (+15,4 s) und HW-Thermal (+59 ms) zwischen 03:33 und 03:43 (Monitoring) → rs- und poly-Werte bei 122K sind
eher zu niedrig. Alle Engines starteten und hielten 122K stabil, kein OOM.

## Prefill t/s (wall, = prompt_tokens / TTFT, inkl. HTTP/Template; n=3)

| Workload | hist | upstream | PolyStrata | RustingStrata |
|---|--:|--:|--:|--:|
| json 3K | **1284** | 1068 | 1269 | 923 |
| ctx 6,3K | 1590 | 1257 | **1776** | 1136 |
| ctx 22K | 2067 | 1486 | **2395** | 1365 |
| ctx 77K | 1924 | 1392 | **2219** | 1220 |
| TTFT chat (92 Tok) | 1,3 s | 1,3 s | **0,5 s** | 1,4 s |

## Inter-Token-Latenz (ms, Median über die 3 Läufe)

| Workload | | hist | up | poly | rs |
|---|---|--:|--:|--:|--:|
| ctx 22K | p50 / p95 / p99 | 28,7 / 30,8 / 31,9 | 32,8 / 34,2 / 36,1 | 15,5 / 19,0 / 32,8 | 18,1 / 23,8 / 47,0 |
| ctx 77K | p50 / p95 / p99 | 31,6 / 33,8 / 35,3 | 35,9 / 37,4 / 39,6 | 19,9 / 25,7 / 40,3 | 22,7 / 28,3 / 42,0 |

Die Strata-Engines haben eine breitere Verteilung (p99 ≈ 2× p50): einzelne Token mit vielen CPU-Experten bzw. Cache-Swaps. llama.cpp ist gleichmäßig.

## Speicher und Hardware (über alle Requests der Engine)

| Engine | Peak VRAM MiB | Peak RSS GiB | min MemAvailable GiB | Swap in/out MiB | Major Faults | GPU-Util Mittel | GPU W Mittel | max GPU °C |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| hist | 7775 | 25,6 | **3,5** | 1/25 | 187 | 66 % | 139 | 72 |
| up | 7143 | 24,7 | 4,5 | 2/0 | 173 | 67 % | 125 | 68 |
| poly | 7709 | 18,5 | 13,2 | 4/0 | 221 975 | 97 % | 196 | 79 |
| rs | 7453 | 22,4 | 27,7* | 1/0 | 0 | 98 % | 162 | 72 |

\* RustingStrata mappt die GGUF (Page-Cache zählt als „available“, ist aber unter Druck verdrängbar → dann SSD-Reads). PolyStrata hält die
nicht residenten Experten in 14,1 GiB gepinntem Host-Speicher (cudaHostAlloc, nicht in VmLck/VmPin sichtbar) und lässt **~10 GiB mehr RAM frei**
als llama.cpp mit dio (+ cache-ram 4 GiB + mmproj ~1 GiB bei hist). VmLck/VmPin war bei allen 0 – keine Engine stößt an `ulimit -l 8192`.
„drosselung: Leistungsgrenze“ meldete unser Monitoring kurzzeitig bei rs und hist; Power-Limit 270 W wurde im Mittel nie erreicht.
Energie: CPU-Leistung (RAPL) ohne root nicht messbar → keine J/Token-Angabe. GPU allein: poly ≈ 196 W / 60 t/s ≈ 3,3 J/Token,
hist ≈ 139 W / 35 t/s ≈ 4,0 J/Token [R, nur GPU, nicht aussagekräftig für das System].

## Expert-Management (Logs)

- PolyStrata: 2403/10240 Experten im VRAM (4,3 GiB) bei 128k-Konfiguration, 14 CPU-Threads (selbst gewählt), Profil adaptiv
  (`profile-run.txt` wurde während der Läufe geschrieben). Hit-Rate wird nicht als Zähler geloggt (poly_logits_dump im KLD-Lauf: 67–70 % der
  Expertenaufrufe aus VRAM bei 2575–2662 residenten Experten, ctx 512).
- RustingStrata: Pilot 4K: Hit-Rate 47,5 % (807 498 Treffer / 893 942 CPU), 10 383 Cache-Swaps, Worker busy 11,3 ms/Token.
  Smoke (1 Prompt wiederholt): 75,5 %. → Die Hit-Rate hängt stark davon ab, ob der Cache auf den aktuellen Text adaptiert ist.

## Bewertung

1. **Decode: PolyStrata 1,6–1,9× gegenüber unserem Dienst (hist), RustingStrata 1,4–1,75×**, bei gleichen Gewichten, exakter Konfiguration und
   numerischer Parität auf dem Niveau eines llama.cpp-Versionssprungs (`quality/kld-paritaet.md`). [M, Sicherheit hoch für diese Workloads]
2. **Prefill: PolyStrata ist auch ohne unseren Prefetch-Patch 12–16 % schneller als hist** (der Patch brachte hist +37–50 % über Stock).
   RustingStrata liegt bei Prefill unter hist (−29 bis −37 %). Upstream liegt unter hist, erwartbar ohne Prefetch-Patch (`coding-dio`-Äquivalent).
3. **Upstream decodierte in diesem Durchgang 31 statt 36,5 t/s (Pilot)**. Wiederholung 03:43–03:47 (`raw/phaseA-uprepeat`, gleiche
   Konfiguration, eigener Prozess): chat 35,6 · code 35,6 · json 35,3 · 6,3K 35,1 · 22K 34,1 t/s; Prefill 1072/1269/1498 (wie Phase A).
   **Der Phase-A-Decode von upstream war ein Ausreißer eines Prozesses** (Ursache ungeklärt; lief direkt nach RustingStrata; hist danach normal).
   Gültig: upstream-Decode ≈ hist (−0 bis −1 t/s), upstream-Prefill −16 bis −28 % unter hist (fehlender Prefetch-Patch).
4. Der Abstand wächst nicht mit dem Kontext: bei 77K poly 49,5 vs hist 31,2 (1,59×). Das Attention-Argument (FDEC) ist damit für ≤77K
   **nicht** der Haupthebel; der Haupthebel ist bei kurzen wie langen Prompts die Expertenberechnung (Hypothese, Ablation B2/B3 offen).
5. Warum ist llama.cpp so viel langsamer bei identischer Hardware? Kernbefund: llama.cpp rechnet mit `-ncmoe 40` **alle** 320 Experten/Token
   auf der CPU und nutzt den VRAM für Kontext/Compute-Buffer; GPU-Util 66 %. Die Strata-Engines halten 20–25 % der Experten resident
   (Treffer 47–75 %) und rechnen CPU- und GPU-Experten parallel (GPU-Util 97–98 %). Der CPU-MoE-Flaschenhals ist damit **zu einem großen
   Teil implementierungs- bzw. platzierungsbedingt**, nicht fundamental [M für das Ergebnis, Mechanismus-Zuordnung = Interpretation].
