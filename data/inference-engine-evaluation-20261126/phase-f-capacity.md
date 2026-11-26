# Phase F – Kapazität statt Politik: Kontext-Sweep, VRAM-Aufteilung, Neukalibrierung (2026-11-26)

Auftrag (nach `phase-e-ab.md`): keine weitere Scheduler-Implementierung auf Basis des alten Simulators. Erst messen, wie viel
Expert-Kapazität die Engines bei welchem Kontext tatsächlich haben, was sie kostet und was sie bringt. Danach den Simulator mit
gemessenen Größen neu kalibrieren und an getrennten Workloads validieren. Keine neuen Engines, keine Änderung am Dienst
(außer dem Stopp für die Messzeit), keine Kombination geschätzter Speedups.

## Vorab festgelegt (vor der ersten Messung geschrieben)

**F1 Sweep (Kalibrier-Workloads).** RustingStrata 1.3.7 und PolyStrata d62dfac, Startbefehle wie Phase A (`scripts/engines.sh`),
nur der konfigurierte Kontext variiert: 4096, 8192, 16384, 32768, 65536, 131072 (RS `--ctx`, Poly `--max-context`).
Je (Engine, Kontext) ein frischer Serverstart (RS frisches `XDG_CACHE_HOME`, Poly frische Kopie des Kalibrierprofils
`profile-calib.txt` aus Phase B), Warmup chat+code verworfen, dann **chat, code, json** (Phase-A-Prompts, ≤ 3K Token, passen in 4K) mit Nonce.
n = 2 Durchgänge, Durchgang 1 Kontexte aufsteigend, Durchgang 2 absteigend (Drift trennt sich so von Kontexteffekt).
Erfasst je Block: Startlog (VRAM-Plan, residente Experten), `nvidia-smi memory.used` nach Laden und am Ende, Decode/Prefill t/s,
ITL p50/p99, Expert-Treffer/-Misses je Decode (RS: `/metrics`-Differenzen wie Phase E; Poly: was der Code hergibt, siehe
`research/capacity-memory-code.md`), Swaps und Worker-busy aus dem Stopp-Log.

**F2 Quellcode** (`research/capacity-memory-code.md`): VRAM-Posten und ihre Formel, ob KV/Expert-Cache dynamisch sind und
Speicher tauschen, Ersetzungspolitik, CPU/GPU-Überlappung, Messpunkte.

**F3 Neukalibrierung – strikte Trennung.**
- Kalibrierung nur auf F1-Daten von **RustingStrata** (chat, code, json): S (serieller Rest je Token), c (CPU-Kosten je Miss),
  GPU-Term, Slot-Zahl je Kontext aus dem Log, Swap-Kosten aus den Swap-Zählern.
- Validierung auf Workloads, die nicht in die Kalibrierung eingehen: die moe-trace-Prompts (chat-en, code-neu, agent-tools, review)
  als Chat-Requests mit Greedy-Decode und der n_predict-Länge der Traces, auf RS bei 3 Kontexten (8K/32K/128K, review nur ≥ 16K).
  Die Simulator-Vorhersage für jeden Validierungspunkt (Trefferquote, t/s) wird **vor** dem Validierungslauf in
  `phase-f-predictions.json` committet.
- PolyStrata wird nicht kalibriert, sondern als zweite Validierung benutzt: Slots aus seinem Log, Kosten aus RS → Vorhersage, dann Vergleich.

**F4 Orakel neu.** Bélády und oracle-static mit kalibrierten Kosten und zusätzlich mit physikalischen Grenzen:
PCIe-Durchsatz für Uploads (gemessen in `hardware.md`), Upload muss vor dem Aufruf fertig sein (Vorlauf in Layern als Parameter:
0 = nur nachträglich, 1, 2, ∞), CPU/GPU-Überlappung nach dem in F2 gelesenen Ablauf.

**F5 Frage.** Was ist der größere realistische Hebel: mehr Kapazität (gemessen über den Kontext-Sweep, also ohne Vorhersage) oder
bessere Vorhersage bei gleicher Kapazität (Simulator, Vorlauf 1–2 Layer)? Beides in t/s mit Spanne, nicht addiert.

**Kriterien für die Gültigkeit des neuen Simulators:** auf den Validierungspunkten Trefferquote innerhalb ±3 Punkte und
Decode t/s innerhalb ±7 % der Messung (Median über n). Verfehlt er das, werden F4/F5 nur als Rangfolge berichtet, nicht in t/s.

### Nachtrag vor dem PolyStrata-Sweep (nach Code-Lektüre, vor der ersten Poly-Messung)

Laut `research/capacity-memory-code.md` [C] mappt PolyStrata den KV nur bis zur tatsächlich gebrauchten Länge (Schritte von 4096 Zeilen)
und passt den Expert-Cache vor jedem Request an den freien VRAM an. RustingStrata plant fest: Slots = frei − KV(ctx) − Prefill-Scratch − Margin.
**Vorhersage Poly:** Bei kurzen Prompts hängen residente Experten und Decode kaum vom konfigurierten Kontext ab
(Spanne der Mediane über 4K…128K ≤ 3 %). RS dagegen: Slots fallen mit dem Kontext (2360 bei 4K → 1019 bei 128K).
Poly-Trefferquote je Request aus der Server-Zeile `[strata] done: … expert cache XX.X% hit` bzw. `/metrics` `requests[].hit_rate`.

**Kostenmodell für die Kalibrierung (festgelegt, bevor RS-Daten ausgewertet sind):** Decode-Zeit je Token
T = S(p) + k · m mit m = CPU-Misses je Token (aus `/metrics`, 320 · (1 − Treffer)) und S(p) = s0 + s1 · p (p = Prompt-Token).
s0, s1, k per kleinster Quadrate über alle RS-Kalibrierblöcke (chat, code, json × 6 Kontexte × 2). k ist also die **effektive**
Kosten je Miss auf dem kritischen Pfad (Überlappung eingerechnet), nicht die Worker-Zeit. Das Trefferquoten-Modell (RS `serve`-Politik
mit gemessener Slot-Zahl) hat keine freien Parameter; es wird nur auf den Trace-Prompts validiert, weil es für workload-a keine Traces gibt.

## Ergebnisse (2026-11-26 09:36–10:18, Dienst in dieser Zeit gestoppt, danach heretic wieder ok)

Rohdaten: `raw/phaseF-sweep/` (Tabellen `summary.md`), `raw/phaseF-val/`, `raw/phaseF-holdout/`, Simulation `raw/phaseF-sim/`.
Skripte: `scripts/sweep-ctx.sh`, `validate-rs.sh`, `holdout-rs.sh`, `sweep_summary.py`, `calib_fit.py`, `val_compare.py`,
`holdout_compare.py`, `f4_table.py`; Simulator `scripts/linux/moe-trace/sched-sim2.py`. 0 fehlerhafte Requests.

### F1/F2 Kapazität und VRAM-Aufteilung [M + C]

**RustingStrata: fester Plan, Kontext frisst Experten.** Posten laut Startlog/Code (`research/capacity-memory-code.md`):
Basisgewichte + State ≈ 2,1 GB (konstant), Prefill-Scratch 555 MB (konstant, linear in `--chunk`), KV f16 = 20 KiB/Token × `--ctx`
(vorab reserviert), Margin 512 MB, Expert-Slots = Rest. `nvidia-smi` gesamt 7383–7415 MiB in allen Läufen.

| `--ctx` | KV MB | Slots MB | resident | chat t/s | code t/s | json t/s | Treffer chat/code/json % | ITL p50 chat ms |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 4K | 80 | 4324 | 2360 | 80,4¹ | 73,3¹ | 65,3¹ | 83 / 77 / 71 | 12,2 |
| 8K | 160 | 4267 | 2329 | 79,4 | 73,9 | 64,9 | 83 / 76 / 71 | 11,5 |
| 16K | 320 | 4104 | 2240 | 78,1 | 74,0 | 63,8 | 82 / 76 / 69 | 11,8 |
| 32K | 640 | 3774 | 2060 | 76,6 | 73,4 | 62,5 | 80 / 75 / 67 | 12,0 |
| 64K | 1280 | 3131 | 1709 | 72,3 | 67,9 | 59,0 | 76 / 70 / 62 | 12,8 |
| 128K | 2560 | 1867 | 1019 | 62,0 | 59,2 | 51,0 | 63 / 57 / 47 | 15,2 |

Median n = 2; ¹ nur Durchgang 2 (Durchgang 1 war der erste Start nach dem Dienststopp, 70,0/67,5 t/s, kalte Seiten; im Fit enthalten, siehe F3).
Spannweite sonst ≤ 2,6 %. Prefill (json 3K): 880 t/s bei 128K, 960–990 bei ≤ 32K. ITL p99 unverändert 27–47 ms.
**8K statt 128K: +28 % chat, +25 % code, +27 % json**, nur durch mehr Slots. Kontext unter 32K bringt fast nichts mehr (≤ +4 %).

**PolyStrata: Kapazität unabhängig vom konfigurierten Kontext** (Vorhersage bestätigt, bei chat knapp verfehlt).
Start 2411 Experten (4,3 GiB), nach dem ersten Request 2551 (4,55 GiB), in allen 24 Messungen gleich. Gesamt 7375 MiB.
Der KV wird erst bei Bedarf in 4096-Zeilen-Schritten gemappt und nimmt dann Experten weg (Phase-A-Log: 1722 Experten während der langen Prompts) [C/M].
Decode-Mediane über 4K…128K: chat 64,9–67,2 (Spanne 3,5 %, Grenze 3 % knapp verfehlt), code 69,0–69,6 (0,9 %), json 57,0–57,6 (1,0 %).
Treffer chat 80–83 %, code 87 %, json 76 %. Prefill json 1180–1280 t/s.

**Querbefund [M + R]:** Bei kurzem Kontext ist RS schneller als Poly (chat 79 gegen 66, code 74 gegen 69, json 65 gegen 57 t/s),
obwohl Poly mehr Treffer hat (code 87 % gegen 76 %). Mit dem RS-Kostenmodell (k ≈ 53 µs/Miss) liegt Polys Expertenteil bei
~2–3 ms von 14–15 ms je Token. Der Rest (~12 ms gegen ~9,6 ms bei RS) ist nicht expertenbedingt. Die Übertragung von k auf Poly ist
eine Annahme [R]. Folge: Bei Poly bringt mehr Kapazität oder bessere Vorhersage bei kurzen Kontexten höchstens ~20 %. Der größere
Posten bei Poly ist unbekannt (Kandidaten laut Code: Host-Routing mit 40 Sync-Roundtrips/Token, Python-Server; nicht gemessen).

### F3 Neukalibrierung und Validierung

**Kostenmodell, vorab festgelegt:** T = s0 + s1·p + k·m, Fit über alle 36 RS-Blöcke: s0 = 9,86 ms, s1 = 0,28 µs/Prompt-Token,
k = 51 µs/Miss (RMS 0,39 ms; ohne Kaltstart-Block RMS 0,12 ms, max 1,6 %). k liegt unter der Worker-Zeit je Miss (69 µs):
~75 % der CPU-Expertenzeit liegen auf dem kritischen Pfad.

**Validierung v2 (vorab, `phase-f-predictions.json`): durchgefallen, 0/11 Punkte.** Treffer +1,5 bis +17 Punkte über der Vorhersage, t/s +2 bis +18 %.
Ursache im Code [C]: Meine Nachbildung der `serve`-Politik war falsch. RS tauscht je **Pool** (11 Pools zu ≤ 2 GiB, aus der GGUF
rekonstruiert) bis zu 16 statt global 16, ruft nach jedem Prefill `settle()` (unbegrenzt tauschen) und dann `reset_counts()` auf.
Der Decode adaptiert also sofort statt träge. Das erklärt auch die 6,4 gemessenen gegen 0,8 simulierten Tausche/Token aus Phase E.

**Holdout v2.1 (Politik nach Code, Vorhersage vorab in `phase-f-predictions-holdout.json`):**

| Kontext | Prompt (~15,4K Token) | Treffer gemessen | v2.1 | Δ | t/s gemessen | v2.1 | Δ |
|---|---|--:|--:|--:|--:|--:|--:|
| 32K | agent-quelltext | 69,8 | 68,9 | +0,9 | 64,6 | 52,2 | +24 % |
| 32K | doku-deutsch | 73,2 | 74,3 | −1,2 | 66,8 | 54,6 | +22 % |
| 128K | agent-quelltext | 49,4 | 50,6 | −1,2 | 52,2 | 45,1 | +16 % |
| 128K | doku-deutsch | 58,1 | 56,8 | +1,3 | 57,0 | 47,2 | +21 % |

- **Treffer-Modell gültig: 4/4 innerhalb ±1,3 Punkte** (v2 hätte bis −8 Punkte gelegen). Auch auf den 11 Validierungspunkten liegt v2.1
  bei 8/11 innerhalb ±3 (Ausreißer agent-tools +4…+5: Antwort endet nach ~325 statt 144 Token wie im Trace).
- **Kostenmodell wie vorab festgelegt: durchgefallen.** Der Prompt-Term s1 ist falsch identifiziert. Er stützte sich nur auf json (3K),
  und json ist aus einem anderen, ungeklärten Grund langsamer (keine Grammatik im Request). Ein 15K-Prompt kostet im Decode real nur ~5 %.
- **Nachträglich (kein Nachweis):** T = 9,59 ms + 53 µs·m, nur an chat/code gefittet, trifft 22/22 Validierungspunkte (−4,9 … +1,3 %)
  und 8/8 Holdout-Punkte (−6,0 … −4,6 %) (`raw/phaseF-sim/posthoc-cost.log`). Nach der Vorab-Regel gelten F4/F5 daher als
  **Rangfolge und in Misses/Token**; t/s nur als Indiz mit diesem nachträglichen Modell.

### F4 Orakel mit Zeit (RS-Struktur, 4 Validierungs-Prompts, `raw/phaseF-sim/f5-table.md`)

Uploads seriell über PCIe (0,16 ms je Experte), Slot ab Uploadbeginn belegt, nutzbar erst nach Ankunft, Verdrängung Bélády.
σ = DRAM-Konkurrenz der Uploads (0 = keine, 1 = jeder Upload kostet wie ein Miss), **unbekannt**.

| Slots | Politik | Treffer % | Misses/Token | Uploads/Token | PCIe | t/s Indiz σ0 / σ1 |
|---|---|--:|--:|--:|--:|--:|
| 2329 (8K) | RS `serve` (v2.1) | 74,2 | 83 | 4,1 | 4 % | 71,6 / 70,5 |
| | oracle-static (feste beste Menge) | 80,3 | 63 | 0 | 0 | 77,3 |
| | Bélády auf Abruf (Zukunft bekannt, Upload erst beim Miss) | 91,2 | 28 | 19,5 | 26 % | 90,2 / 82,5 |
| | + Prefetch 1 Layer voraus, Recall 0,5 | 93,2 | 22 | 21,5 | 30 % | 93,1 / 84,2 |
| | + Prefetch 1 Layer voraus, perfekt | 95,7 | 14 | 23,5 | 34 % | 96,9 / 86,5 |
| 1019 (128K) | RS `serve` (v2.1) | 53,8 | 148 | 2,5 | 2 % | 57,3 / 56,9 |
| | oracle-static | 58,8 | 132 | 0 | 0 | 60,3 |
| | Bélády auf Abruf | 78,7 | 68 | 42,8 | 49 % | 75,7 / 64,6 |
| | + Prefetch 1 Layer, perfekt | 86,4 | 44 | 51,8 | 65 % | 84,0 / 68,2 |

1. **Der Orakel-Abstand steckt in der Verdrängung, nicht im Next-Layer-Prefetch.** Zu wissen, welcher Experte in den nächsten
   Token wieder gebraucht wird, bringt 74 → 91 % (8K). Ein perfekter Next-Layer-Prädiktor legt nur +4,5 Punkte drauf, einer mit Recall 0,5 nur +2.
   Die klassische Router-Vorhersage (Pre-gating, ProMoE) adressiert also den kleineren Teil.
2. **Eine feste Menge hilft wenig:** Selbst mit Kenntnis der eigenen Antwort sind es nur +6 Punkte (1,07–1,10×). Damit ist auch
   „Residency aus der Aufgabe“ endgültig klein.
3. **σ entscheidet über die Hälfte des Orakel-Gewinns.** Bei 128K braucht Bélády 43–52 Uploads/Token, das sind 49–65 % der PCIe-Zeit.
   Ohne Messung der DRAM-Konkurrenz (`perf stat` uncore, Freigabe offen) bleibt die Obergrenze 1,14–1,46× statt einer Zahl.
4. Alle Orakel-t/s liegen bei < 54 Misses/Token außerhalb des kalibrierten Bereichs (extrapoliert).

### F5 Kapazität oder Vorhersage? [M für Kapazität, R/Sim für Vorhersage]

| Hebel | RS, gleiche Politik | Art |
|---|---|---|
| **Mehr Kapazität** (1019 → 2329 Slots, `--ctx` 128K → 8K) | **1,22–1,31×** (chat-en 57,4 → 75,3; code-neu 57,5 → 70,4; agent-tools 51,5 → 64,6; workload-a 1,25–1,28×) | gemessen |
| Vorhersage bei 2329 Slots (Orakel-Obergrenze) | 1,17–1,26× (Abruf) … 1,23–1,35× (mit perfektem Prefetch) | simuliert, extrapoliert, σ offen |
| Vorhersage bei 1019 Slots (Orakel-Obergrenze) | 1,14–1,32× … 1,20–1,46× | simuliert, σ offen |

**Größerer realistischer Hebel: Kapazität** [Sicherheit hoch für RS]. Sie ist gemessen, kostet keine Vorhersage und ist so groß wie die
Orakel-Obergrenze der Vorhersage. Ein realer Prädiktor erreicht nur einen Teil davon. **PolyStrata hat die dynamische Speicherverwaltung
schon** (KV bei Bedarf, Cache passt sich vor jedem Request an). Dort ist der Kapazitätshebel bei kurzen Kontexten also schon geerntet,
bei langen echten Kontexten bleibt er (KV verdrängt Experten). Kombinationen beider Hebel sind nicht gemessen und werden nicht angegeben.

### Was das für die drei Investitionsoptionen heißt

- **Expert-Prediction:** Obergrenze ~1,2–1,35× bei RS mit viel Kapazität, nur wenn die Vorhersage die *Wiederverwendung über mehrere
  Token* trifft (Bélády-Verdrängung), nicht nur den nächsten Layer. Bei Poly kleiner, weil dort der Expertenteil nur ~20 % der Token-Zeit ist [R].
  Vor einer Investition nötig: σ messen und prüfen, wie gut sich die Wiederverwendungsdistanz online vorhersagen lässt (offline auf Traces machbar).
- **Dynamische Speicherverwaltung:** gemessen der größte Hebel, aber in PolyStrata schon umgesetzt. Bei RS reicht ein kleineres `--ctx`.
  Offen bleibt nur der Fall langer echter Kontexte (KV gegen Experten, z. B. KV-Quantisierung, die dann nicht mehr exakt ist).
- **Gemeinsame Repräsentation redundanter Experten:** durch diese Phase nicht geprüft. Es gibt einen negativen Vorbefund vom 2026-11-25:
  Gemeinsame Basis + Delta ist für dieses Modell tot, das Delta trägt 99,7–99,8 % der Energie (`docs/idee-pfadbewusste-quantisierung.md`).
  Überlappung auf Neuronenebene ist nicht gemessen.

### Fehler und Grenzen dieser Phase

- Eigener Bedienfehler: Das Sweep-Skript wurde einmal mit einem Platzhalter überschrieben. Der Job wurde nach 1 s abgebrochen, vor jedem Serverstart.
  Das Skript wurde neu abgelegt und per SHA256 gegen die Mac-Fassung geprüft.
- Ein Warteskript fand sich per `pgrep -f` selbst: ~10 min Leerlauf, der Dienst war dadurch länger aus (insgesamt ~42 min).
- n = 2 je Punkt. Workload-a hat keine Traces, darum ist das Treffermodell nur auf Trace-Prompts validiert.
- Die Traces stammen aus llama.cpp-CPU-Routing (greedy). Die Engine-Antworten weichen in der Länge ab (agent-tools).
- Poly: Treffer aus der `[strata] done`-Zeile. Swaps, CPU-ms und Router-Wartezeit loggt Poly im Serve-Modus nicht.
