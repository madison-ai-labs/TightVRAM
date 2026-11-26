# Phase E – Scheduling-Simulator: Wie viel steckt noch in der Expertenplatzierung? (2026-11-26 vormittags)

Anlass: ein Ideenpapier (ChatGPT, „Mosaic“) mit fünf Hebeln. A: Experten teilen. B: kritischer Pfad statt Hit-Rate.
C: Residency aus der Aufgabe. D: andere Darstellungen der Experten. E: gemeinsames Autotuning. Vorschlag dort: erst einen
Offline-Simulator mit Orakel bauen. Das ist hiermit gemacht.

Werkzeuge: `scripts/linux/moe-trace/sched-sim.py` (Politiken, Kostenmodell), `sched-check.py` (Aufwärmphase, Kalibrierung),
`sched-env.py` (RustingStrata-Env-Varianten). Daten: die vorhandenen Routing-Traces vom 2026-11-25 (`~/bench/moe-trace/traces/`
auf der Testmaschine, 6 Prompts, 43 335 Token, **3844 Decode-Token**, UD-Q4_K_XL, Routing auf der CPU aufgezeichnet).
Ergebnisse: `data/moe-trace/sched-sim.{json,log}`, `sched-check.log`, `sched-env.log`. Auf der Testmaschine lief dafür nichts außer dem Kopieren.

## Modell [R, Annahmen]

- C Slots im VRAM, global über alle Layer (wie bei PolyStrata/RustingStrata, nicht pro Layer gleich).
  2200 Slots ≈ das, was die Strata-Engines auf 8 GB halten (2060–2662).
- Treffer laufen auf der GPU parallel, ein Miss kostet c auf der CPU. Ein Tausch liest dieselben Bytes aus dem DRAM wie ein
  CPU-Lauf des Experten und kostet σ·c (σ = 0 / 0,5 / 1).
- Zeit je Token: `T = S + Σ_l max(G_l, c·m_l) + σ·c·swaps`, mit G_l = 20 µs + 5 µs je Treffer (großzügig geschätzt).
- **Kalibrierung:** Mit S = 5,4 ms und c = 104 µs (≈ 18,5 GB/s, wie der Mikrobenchmark in `hardware.md`) liefert die
  nachgebaute RustingStrata-Serve-Politik **59,7 t/s. Gemessen wurden ~60** (Phase A). Die simulierte Treffer-Rate
  dieser Politik (66–70 % bei 2200–2600 Slots) passt zu PolyStratas geloggten 67–70 % bei ~2600 Residenten (KLD-Lauf).
  Die absoluten t/s hängen an S und c, deshalb gelten unten vor allem die Verhältnisse. Die liegen über
  S ∈ {3; 5,4} ms und c ∈ {67; 104} µs in einem engen Band (`sched-check.log`).

## Ergebnis bei 2200 Slots (Decode-gewichtet, `sched-sim.log`)

| Politik | Treffer | Tausche/Token | Bedeutung |
|---|--:|--:|---|
| lopo (Profil aus anderen Prompts, fest) | 50,8 % | 0 | Profil ohne Anpassung |
| mix (eigener Prefill + Profil, fest) | 55,7 % | 0 | Idee C, realistisch |
| **rs-serve** (RustingStrata `serve`: alle 16 Token ≤ 16 Tausche, Zerfall 0,95) | **66,2 %** | 0,97 | **heutiger Stand der Engine** |
| rs EVERY=4 SWAPS=32 (nur Env-Variablen) | **75,0 %** | 4,45 | schnellere Adaption |
| oracle-static (fester Satz = häufigste Experten des eigenen Decodes) | 78,5 % | 0 | Obergrenze für jede feste oder aufgabenbasierte Wahl |
| belady (Bélády mit Bypass, Zukunft bekannt) | 90,2 % | 21,9 | Obergrenze für jede Politik bei 2200 Slots |

Verhältnis zu rs-serve (σ = 1, über die Kalibrierungsspanne): schnellere Adaption **1,16–1,23×**,
oracle-static 1,27–1,41×, Bélády 1,42–1,68×.

## Befunde zu den Ideen

1. **Größter billiger Hebel: schneller adaptieren** [R, Sicherheit mittel]. RustingStrata im `serve`-Modus adaptiert
   zu träge. Mit `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=32` (Env, kein Code) sagt der Simulator 75 % statt 66 % Treffer
   voraus, also ~70 statt ~60 t/s. PCIe-Kosten 0,7 ms/Token, asynchron. Der Vorsprung kommt nicht nur aus der Aufwärmphase:
   Ab Token 128 steht es 77,5 % gegen 68,7 % (`sched-check.log`). Die nicht-serve-Defaults der Engine (8/64) liegen mit 73 % fast gleichauf.
   **Prüfbar mit einem A/B auf der Testmaschine.** Für PolyStrata ist der Swap-Mechanismus (`--expert-swaps`, „bis zu N unterwegs“)
   nicht im Detail gelesen. Dass `--expert-swaps 0` nicht schlechter war (Phase B), deutet auf denselben Effekt hin. [H]
2. **Idee C (aufgabenbezogene Residency): klein.** Selbst die perfekte feste Wahl, also mit Kenntnis des eigenen Decodes,
   liegt nur 3,5 Punkte über guter Adaption. Der eigene Prefill als Seed bringt +5 Punkte über das Profil, aber nur bis die
   Adaption greift. Für den Produktivdienst lohnt das keine Arbeit.
3. **Idee B (kritischer Pfad): klein, wächst mit der Treffer-Rate.** Die Zeit in GPU-gebundenen Layern beträgt bei
   66–75 % Treffern 0,3–0,5 ms/Token (≤ 4 %), bei Bélády-Niveau 1,3 ms (~10 %). Mehr kann Balance-Platzierung bei
   gleicher Trefferzahl nicht zurückholen. Erst relevant, wenn die Trefferquote steigt. Mit G-Kosten aus einer Messung statt
   einer Schätzung wäre die Aussage belastbarer.
4. **Der eigentliche offene Hebel ist Vorhersage, nicht Politik:** Bélády liegt 15 Punkte über guter Adaption (1,25–1,35×)
   und braucht ~22 Tausche/Token, das sind ~3,4 ms PCIe pro Token. Das reicht bandbreitenmäßig. Erreichbar ist es nur, wenn sich
   das Routing ~1 Layer im Voraus vorhersagen lässt (Prior Art: Pre-gated MoE, ProMoE, AdapMoE, HOBBIT). Ob das auf Qwen3.6
   klappt, sagen die Traces nicht. Dafür braucht es die Hidden States: der Router von Layer l+1 angewendet auf den Residual von
   Layer l, Top-8-Überdeckung gemessen. Das ist ein neuer Trace-Lauf, offline auswertbar.
5. **Idee A (Experten teilen) und D:** mit Routing-Traces nicht prüfbar (A braucht Aktivierungen je Neuron). D ist schon in
   `phase-d-research.md` abgedeckt.

## Grenzen

- 3844 Decode-Token, 6 Prompts. Jeder Prompt ist eine frische Session mit einem Prefill. Echte Agenten-Sessions wechseln
  Prefill (Tool-Ausgaben) und Decode ab, das ist nicht simuliert.
- Das Routing stammt aus einem CPU-Lauf von llama.cpp. Die Engines routen numerisch fast gleich (KLD ~0,005), an knappen
  Top-k-Grenzen können sie abweichen.
- σ (DRAM-Konkurrenz durch Uploads) ist unbekannt. Bei den empfohlenen 4–5 Tauschen/Token macht σ zwischen 0 und 1 höchstens ~3 % aus.
- MTP-Verify (mehrere Token je Schritt) ist nicht simuliert. Die Vereinigungsmenge pro Batch senkt die Treffer-Rate je Byte (Union-Faktor 0,81 bei n = 2).

## Nächste Schritte (Vorschlag)

1. **A/B RustingStrata `serve`**: Default gegen `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=32`, Workloads aus Phase A,
   n = 3, Hit/Miss aus `/metrics`. Vorhersage: +15–20 % Decode und ~75 % Treffer. Braucht die GPU (Dienst stoppen), ~20 min.
2. PolyStrata-Swap-Code lesen (`engine.cpp`, `expert_swaps`). Danach dieselbe Simulation mit seiner Politik.
3. Routing-Vorhersagbarkeit (Punkt 4) als Trace-Erweiterung, wenn 1 die Simulation bestätigt.

## Nachtrag 2026-11-26 09:16: A/B auf der Testmaschine (`phase-e-ab.md`)

Vorhersage **nicht bestätigt**. `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=32` bringt +1–3 % Decode (Median 1,025×) und
+2–5 Punkte Decode-Treffer (A ~54 %, B ~58 %), nicht +15–20 % und 66 → 75 %. 8/64 liegt dazwischen (+1 %).
Hauptursache: Die Annahme von 2200 Slots war falsch. RustingStrata hält bei 128k Kontext nur **1019** Experten resident.
Bei 1019 Slots sagt der Simulator 50,6 → 56,1 % und 1,08× voraus (`../moe-trace/sched-env-1019.log`), also näher am Messwert.
Außerdem sind die Miss-Kosten mit ~69 µs (aus Worker busy) kleiner als die kalibrierten 104 µs, und die Worker-Ersparnis kommt nur
zu ~20–70 % in der Token-Zeit an. Die Verhältnisse oben (Tabelle, Befund 1) gelten daher nur für ~2200 Slots. Bevor weitere Aussagen
daraus abgeleitet werden, braucht der Simulator eine Neukalibrierung.
