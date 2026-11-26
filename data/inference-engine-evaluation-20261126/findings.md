# Befunde – Antworten auf die Forschungsfragen (Stand 2026-11-26 ~05:30)

Evidenzklassen wie in `methodology.md`: [M] gemessen heute, [M-alt] frühere Messung, [E] extern, [C] Code, [R] gerechnet, [H] Hypothese.
Alle Engine-Vergleiche: dasselbe GGUF (UD-Q4_K_XL, SHA256 `707a55a8…`), 128k konfiguriert, kalte Prompts, exakt (Phase A).

## Gewinner nach Ziel (kein Gesamtsieger erzwungen)

| Ziel | Gewinner | Wert | Zweiter | Quelle |
|---|---|---|---|---|
| Schnellster regulärer Decode | **PolyStrata** | 66–68 t/s kurz, 49,5 @77K, 41 @122K | RustingStrata 59–62 / 43 / 38,5 | phase-a [M] |
| Schnellster Prefill | **PolyStrata** | 1776 @6K, 2395 @22K, 2219 @77K, 1922 @122K | hist (Prefetch-Patch) 1590/2067/1924/1680 | phase-a [M] |
| Lange Kontexte (77K/122K) | **PolyStrata** | TTFT 122K 64 s vs 73 s (hist), Decode 1,55× | hist (Prefill), rs (Decode) | phase-a [M] |
| Agenten (tool-test, 28 Aufgaben) | **PolyStrata** | 27,5/28 in 3,2 min vs hist 27,5/28 in 4,4 min | hist | quality/funktional [M], n=1 Seed |
| Geringster RAM-Verbrauch | **PolyStrata** | ~10 GiB mehr MemAvailable als hist | RustingStrata (mmap, verdrängbar) | phase-a [M] |
| Geringster VRAM | upstream (7,1 GB) | | – alle nutzen fast die ganze Karte absichtlich | |
| Beste Qualität bei akzeptabler Geschwindigkeit | **alle gleichauf** (KLD 0,005–0,006 untereinander) → PolyStrata | | | quality/kld [M] |
| Beste approximative Konfiguration | **PolyStrata + MTP** (verifizierte Spekulation, greedy) | 84–100 t/s kurz, 66 @77K | PolyStrata + Tail-Skip 5 (80 t/s kurz, Qualität nur grob geprüft) | phase-b/-c [M]; Kombination nicht gemessen |
| Schnellster Weg ohne Engine-Wechsel | **llama.cpp upstream + Hybrid-Cache** (32k, 3072 MiB, share 0,8) | 53–60 t/s Decode, aber Prefill ~700 t/s | – | phase-b B1 [M] |
| Beste Forschungsplattform | offen zwischen RustingStrata und PolyStrata, siehe (interne Notiz, nicht veröffentlicht) | | | |

## 1. Wie weit liegen unsere 34,8 t/s vom regulär Erreichbaren?
Verifiziert: 34,8 t/s war Arm A, Profil `coding` (mmap), Stock-Build [M-alt]; heute tg128 36,5 ± 1,3 [M], Dienst-Build/coding-pf im Harness 35,5 [M].
Regulär (exakt, gleiche Gewichte) erreichbar: **65–68 t/s kurz (1,9×), 49,5 @77K (1,6×)** mit PolyStrata [M].
Mit MTP (verifizierte Spekulation): **84–100 t/s** [M, n=2, Ausgabe-Gleichheit nicht geprüft].

## 2. Bestes Verhältnis Qualität/Prefill/Decode/Speicher: PolyStrata [M]
Numerisch gleichwertig (KLD 0,0056 vs. upstream, Rauschen zwischen llama-Builds 0,0049), schnellster Prefill und Decode, meister freier RAM.
Lücken: keine logprobs, kein `/v1/completions`, JSON-Schema nur per Prompt, Python-Server vor der Engine, stiller Fehler bei OOM unter Freeze.

## 3. 64K/128K: PolyStrata [M]. Alle vier Engines liefen bei 122 778 Token stabil, kein OOM (außer PolyStrata mit Freeze bei 77K).
## 4. Agenten: PolyStrata (Zeit −27 % bei gleicher Punktzahl); Rangfolge der Punkte innerhalb Rauschen (1 Seed) [M].

## 5. Ist der CPU-MoE-Flaschenhals fundamental oder implementierungsbedingt?
**Überwiegend implementierungs- und platzierungsbedingt** [M für die Wirkung, Mechanismus = Interpretation, Sicherheit mittel-hoch].
llama.cpp mit `-ncmoe 40` rechnet alle 320 Experten/Token auf der CPU (GPU-Util 66 %) und füllt den VRAM mit Kontext/Compute-Buffer.
PolyStrata/RustingStrata halten 2060–2411 der 10 240 Experten im VRAM, rechnen Treffer auf der GPU parallel zu den CPU-Experten
(GPU-Util 97–98 %) und erreichen 1,4–1,9×. Fundamental bleibt die DRAM-Bandbreite für die CPU-seitigen Misses (~50 %).
**Offen:** die tatsächliche DRAM-Bandbreite – mein Mikrobenchmark misst 18–20 GB/s, was mit 36,5 t/s (≥ 22,4 GB/s nötig) unvereinbar ist;
Klärung braucht `sudo perf stat -e uncore_imc/…` (Freigabe). Thread-Skalierung von llama.cpp ist flach zwischen 6 und 20 Threads.

## 6. Wie effektiv ist parallele CPU/GPU-Expertenberechnung? Sehr: das ist der Hauptunterschied zwischen 35 und 60–68 t/s [M/Interpretation].
## 7. llama.cpp Hybrid Expert Cache auf PCIe 3.0: **wirksam, aber nur mit CPU-Share und auf Kosten von Kontext/Prefill** [M]
Bei 32k/ub 1024: Tuner-Empfehlung 3072 MiB / share 0,8 → 52,6–59,7 t/s statt 30,7–36,3 (+65–88 %), auf unabhängigen Prompts.
share 0 bringt fast nichts (das war unsere alte −55-%-Erfahrung). Prefill fällt auf ~700 t/s (kleines ub), bei 128k/ub 4096 passt kein Cache [C].
Damit ist ein Teil des Strata-Vorsprungs auch in llama.cpp verfügbar – für kurze Kontexte.

## 8. PolyStratas Attention-Kernels auf Ampere [M]
FDEC: +25 % Decode bei 77K, +6 % bei 22K, 0 bei kurzem Kontext. FATTN: +10 % Prefill bei 77K. Numerische Wirkung nicht gemessen.
Der große Abstand zu llama.cpp entsteht **nicht** durch Attention (er besteht schon bei 92-Token-Prompts).

## 9. Ist MTP auf alternativen Engines effizienter? Ja, bei PolyStrata [M]
+30 bis +52 % Decode, Akzeptanz 65–98 %; unsere llama.cpp-Messung (+11 %) [M-alt] ist nicht übertragbar. RustingStrata- und upstream-MTP nicht gemessen.

## 10. Tail-Skip / Weight-Skip [M, teilweise]
Tail-Skip 6/5 (PolyStrata): +9–13 % / +16–24 % Decode; tool-test (2 Seeds) identisch zu exakt. Teacher-forced KLD **nicht messbar** mit den
vorhandenen Werkzeugen (Dump-Tool ohne Skip-Pfad; PolyStratas eigener Rauschboden liegt bei KL 0,005). Weight-Skip nicht gemessen. `phase-c.md`.
## 11. Cache-Aware Routing: **nicht gemessen**. Prior Art: Skliar et al. 2412.00099 [A/H]. Erwartung: auf 8 GB relevant, da ~50 % Misses [H].

## 12. Lohnt pfadabhängige Expert-Präzision weiterhin?
Auf llama.cpp-Basis **nein** (+6 % [R] gegen +90 % durch Engine-Wechsel [M]). Auf einer parallelen Engine kleiner als gedacht, weil nur Misses
CPU-Bytes kosten und der kritische Pfad dann ggf. die GPU-Seite ist. Idee D1–D3 ist publiziert (HOBBIT, MatMoE, DPA-MoE). Offen nur die
empirische Signal-Frage und ein AVX2-Kernel (`phase-d-research.md`).

## 13. Übernehmen statt neu entwickeln
- CPU/GPU-Expert-Parallelität + residente Experten im VRAM (PolyStrata/RustingStrata) statt eigenes Tiering/Caching auf llama.cpp.
- MTP-Implementierung von PolyStrata statt eigenem MTP-Tuning.
- FDEC-Kernel (Tensor-Core-Decode-Attention) für lange Kontexte.
- Unser Prefetch-Patch hat im Upstream kein Gegenstück und lässt sich nicht mehr sauber anwenden (2 von 7 Hunks) [C]; PolyStrata ist im Prefill ohnehin schneller.

## 14./15. Empfehlungen für unseren Produktivdienst: interne Entscheidung, nicht Teil dieser Veröffentlichung.
## 16. Tatsächlich offene Forschungsfragen: `phase-d-research.md` (O1–O4).

## Nachtrag Phase G (2026-11-26 mittags, `phase-g-profiling.md`) [M]
- Token-Zeit bei 8K: Poly 12,96 / RS 13,37 ms (instrumentiert), unkontrolliert ~81 gegen ~82 t/s. Gleich sind GDN, Head und die übrigen
  Nicht-Experten-Kernel (Δ 0,4 ms). Verschieden ist nur die Expertenbehandlung: RS wait_cpu 3,5 ms (zu 73 % der Worker-Zeit auf dem
  krit. Pfad, zusätzliche Worker-Latenz zu ~100 %), Poly transfer_only 2,4 ms (42 MB H2D/Token).
- RS bei 32K: wait_cpu ×2,06 = 1,63× Misses × 1,27× Kosten je Miss. KV-Verdrängung erklärt davon nur ~¼, der Rest ist der lange Prompt.
  Die ×1,27 je Miss sind ×1,11 reine Überlappungsarithmetik (konstant ~1,1 ms/Token von der GPU verdeckt) und ×1,15 echte
  CPU-Kosten (busy je Miss 73 → 82 µs). Der CPU-Expertenpfad läuft bei 22–25 GB/s und ist damit speicherbandbreitengebunden.
- H4c sauber wiederholt (Thinking aus wie der Server): Poly-One-Shot ohne Python 13,2 ms/Token gegen Server warm 12,2 / kalt 14,2.
  Python liegt nicht auf dem kritischen Pfad; das Thinking machte 1,4 ms der alten Differenz (14,6) aus.
- σ ≈ 0,4 (R² 0,91), DRAM-Anteil ≈ 0: Uploads stören über PCIe/Kopier-Engine, nicht über die Speicherbandbreite. RS-Decode liest 11,3 GB/s;
  die Plattform schafft ≥ 27,7 GB/s (2×16 GB DDR4-3000, Single-Rank).
- Übertragbare Hebel klein (≤ 0,7 ms je Richtung im Ablauf); der große bleibt die Kapazität (`research/phase-g-optimierungsinventar.md`).
- Wiederverwendungsdistanz online vorhersagen: 7–38 % der Bélády-Lücke, ≈ 1–3 % Token-Zeit (`research/predictor-reuse-distance.md`).

## Messunsicherheiten und Fehlversuche
- n=3 (Phase A) bzw. n=2 (Ablationen); Spannweiten in den Tabellen. Einzelner Ausreißer: upstream-Decode in Phase A (31 statt 35 t/s), Wiederholung normal.
- GPU-Thermik 03:33–03:43 (SW-Thermal +15,4 s) → 122K-Werte von rs/poly eher zu niedrig.
- PolyStrata ist nicht deterministisch (KL 0,005 zwischen zwei identischen exakten Läufen) – Vergleichsgrenze für jede Qualitätsaussage.
- PolyStrata-Profil lernte in Phase A auf Eval-Prompts mit (Regelverstoß gegen 6.4, erkannt und in Phase B mit Kalibrierprofil kontrolliert: Effekt ±10 %).
- Kalter Dateicache nicht hergestellt (kein Page-Cache-Flush ohne Freigabe) → alle Ladezeiten mit warmem Cache, „kalter Start“ **nicht verifiziert**.
- Energie: ohne RAPL (root) keine Systemleistung; nur GPU-Leistung.
- Tooling-Fehler meinerseits: Readiness-Check (RustingStrata antwortet vor dem Laden), ctx128k-Prompt zu groß (140K), Linkfehler PolyStrata (gcc-Mix),
  ein Warteskript-Deadlock (30 min Leerlauf 04:06–04:36).
