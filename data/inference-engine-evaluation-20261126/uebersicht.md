# Inference-Engine-Evaluation (Nacht 2026-11-25/26)

Auftrag: beste Inferenz-Engine für Qwen3.6-35B-A3B UD-Q4_K_XL auf der Testmaschine (i9-10850K, RTX 3070 8 GB, PCIe 3.0, DDR4-3000) bei unveränderter
Modellqualität. Verglichen: unser Dienst-Build (llama.cpp b12156-pf, „hist“), llama.cpp upstream 9c003a9, PolyStrata (strata-poly) d62dfac,
RustingStrata 1.3.7 (e3a7e43). Alle auf **derselben GGUF-Datei**.

## Kurzfassung

| (kalte Prompts, 128k konfiguriert, exakt) | hist | upstream | PolyStrata | RustingStrata |
|---|--:|--:|--:|--:|
| Decode kurz (chat/code) t/s | 35,5 / 35,8 | 35,6 / 35,6¹ | **65,7 / 68,0** | 62,5 / 58,7 |
| Decode 22K / 77K / 122K | 34,6 / 31,2 / 26,6 | 34,1 / 28,7 / 28,8 | **63,8 / 49,5 / 41,2** | 53,2 / 42,8 / 38,5 |
| Prefill 22K / 77K / 122K | 2067 / 1924 / 1680 | 1498 / 1392 / 1256 | **2395 / 2219 / 1922** | 1365 / 1220 / 1059 |
| KLD gegen upstream (ctx 512) | 0,0049 | 0 (Basis) | 0,0056 | 0,0063 |
| tool-test (28, 1 Seed) | 27,5 in 4,4 min | 26,5 in 5,1 min | 27,5 in **3,2 min** | 26,5 in 4,1 min |
| min. MemAvailable unter Last | 3,5 GiB | 4,5 GiB | **13,2 GiB** | (mmap) |
| + MTP (verifizierte Spekulation) | – | – | **84–100 / 72 / –** | – |

¹ Wiederholung; Phase-A-Durchgang von upstream war ein Ausreißer (31 t/s).

Zusätzlich **upstream mit Hybrid-Expert-Cache** (32k Kontext, ub 1024, `--moe-cache-mib 3072 --moe-cache-cpu-share 0.8`, Tuner-Empfehlung):
Decode chat/code/json/22K 59,7 / 57,5 / 52,6 / 53,6 t/s (Kontrolle ohne Cache auf gleicher Basis 31,7 / 36,3 / 31,9 / 30,7), Prefill 22K nur ~700 t/s.

**Befund:** Die drei Engines rechnen numerisch gleichwertig (KLD untereinander 0,005–0,006, so viel wie zwischen zwei llama.cpp-Builds).
PolyStrata ist ohne jede Approximation 1,6–1,9× schneller im Decode und 12–16 % schneller im Prefill als unser Dienst. Der Grund ist
Expertenplatzierung (20–25 % der Experten resident im VRAM) und parallele CPU/GPU-Expertenberechnung, nicht Attention.
Unser CPU-MoE-Flaschenhals ist damit überwiegend implementierungsbedingt.

**Phase G (Profiling Poly/RS, `phase-g-profiling.md`):** Bei 8K sind beide Engines gleich schnell (~12–13 ms/Token). GDN (~3,4 ms),
Head (1,34) und die übrigen Nicht-Experten-Kernel sind gleich (H4b). Der Unterschied liegt nur in der Expertenbehandlung: RS wartet
3,5 ms auf CPU-Experten, Poly verliert 2,4 ms an Uploads. Polys Host-Routing kostet auf dem kritischen Pfad < 0,7 ms (H4a verfehlt),
Python nichts (H4c). Upload-Störung σ ≈ 0,4 (≈ 21 µs je Upload), davon praktisch nichts aus DRAM-Konkurrenz, sondern PCIe/Kopier-Engine.
Ein Online-Prädiktor der Wiederverwendungsdistanz holt nur 7–38 % der Bélády-Lücke (`research/predictor-reuse-distance.md`).

## Dateien

| Datei | Inhalt |
|---|---|
| `hardware.md` | Phase 0: Hardware/Software, PCIe-Bandbreite, DIMM-Belegung, Bandbreiten-Rätsel |
| `methodology.md` | Evidenzklassen, Harness, Regeln |
| `engine-compatibility.md` | Builds, Commits, Lizenzen, effektive Konfigurationen, Funktionslücken |
| `phase-a.md` | regulärer Vergleich 0,1K–122K |
| `phase-b.md` | Ablationen PolyStrata (FATTN, FDEC, Freeze, Swaps, cpu-share, MTP, N-Gram), upstream Hybrid-Cache |
| `phase-c.md` | Tail-Skip (approximativ) |
| `phase-d-research.md` | Forschungsplan, offene Fragen nach Prior-Art-Abgleich |
| `phase-e-scheduling-sim.md` | Scheduling-Simulator auf Routing-Traces: Orakel, Adaption, Ideen B/C geprüft |
| `phase-e-ab.md` | A/B RustingStrata-Adaption (EVERY/SWAPS): +2–3 %, Simulatorvorhersage daneben (1019 statt 2200 Slots) |
| `phase-f-capacity.md` | Kontext-Sweep RS/Poly, VRAM-Aufteilung, Simulator v2/v2.1 neu kalibriert und validiert: Kapazität (gemessen 1,22–1,31×) ≥ Orakel-Vorhersage; Poly hat dynamische Speicherverwaltung schon |
| `quality/` | KLD-Parität, tool-test (Korpora nicht veröffentlicht) |
| `research/` | Code-/Doku-Analysen der Engines, Prior Art |
| `findings.md` | Antworten auf die 16 Forschungsfragen |
| `reproducibility.md` | exakte Befehle |
| `scripts/`, `configurations/`, `profiles/`, `raw/` | Werkzeuge, Configs, Profile, Rohdaten |
