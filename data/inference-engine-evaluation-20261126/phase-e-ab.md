# Phase E – A/B RustingStrata `serve`: schnellere Expert-Adaption (2026-11-26)

Hypothese aus `phase-e-scheduling-sim.md` (Befund 1): `serve` adaptiert zu träge (Default 16 Token / ≤ 16 Tausche je Pool).

## Vorab festgelegt (vor der ersten Messung geschrieben und committet)

**Arme** (alle sonst identisch mit Phase A, `start_rs` aus `scripts/engines.sh`, Build `~/src/iee/rustingstrata-target`, nichts neu gebaut):

| Arm | Env | Bedeutung |
|---|---|---|
| A | – | `serve`-Default 16/16 (`gpu_model.rs:3462-3463`) |
| B | `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=32` | Vorhersage-Arm |
| C (optional) | `STRATA_ADAPT_EVERY=8 STRATA_ADAPT_SWAPS=64` | Nicht-serve-Default der Engine |

**Ablauf:** Blöcke A B B A A B (danach optional C C C, dann nicht interleaved → nur indikativ). Jeder Block ist ein eigener
Serverstart mit frischem `XDG_CACHE_HOME` (kein Profil, gleicher Start für alle Arme), Warmup chat+code verworfen (wie Phase A),
dann die Workloads chat, code, json, ctx16k (Phase-A-Prompts, mit Nonce) je einmal in dieser Reihenfolge. n = 3 Blöcke je Arm.
Vor jedem gemessenen Request ein Prefill-Probe-Request desselben Prompts (eigene Nonce, `max_tokens=1`).
`/metrics` (`strata_expert_hits_total`, `strata_expert_misses_total`) vor/nach Probe und vor/nach Request.

**Größen:**
- Decode t/s (wall), wie Phase A (`iee_bench.summarize`).
- Decode-Trefferquote = (ΔHits_Request − ΔHits_Probe) / (ΔLookups_Request − ΔLookups_Probe).
  Kontrolle: Lookups des Decodes ≈ 8 · 40 · (completion_tokens − 1) und Lookups der Probe ≈ 8 · 40 · prompt_tokens
  (Zählung je Token × Experte, `gpu_model.rs:3596-3620`). Weicht das um > 2 % ab, wird die Trefferquote als unsicher markiert.
- Prefill t/s (wall), Worker-busy-Zeile aus stderr beim Stopp (`main.rs:344-351`, Summe über den Block).

**Kriterien (je Workload, Decode t/s, Median über n = 3):**
- **Gewinn B** in einer Workload: Median(B) ≥ 1,10 × Median(A) **und** min(B) > max(A).
- **Gesamturteil Gewinn**: Gewinn in ≥ 3 der 4 Workloads und in keiner Workload Median(B) < 0,97 × Median(A).
- **Kein Effekt**: alle Workload-Verhältnisse in [0,97; 1,03]. Alles dazwischen: „unentschieden“, mit Zahlen berichtet.
- **Schutzkriterium Prefill**: In Arm B adaptiert auch der Prefill öfter (`adapt` nach jedem Prefill-Chunk mit doppelten Tauschen).
  Fällt Prefill t/s in json oder ctx16k im Median um > 5 %, wird das als Kosten neben dem Urteil berichtet.
- **Vorhersage gilt als getroffen**, wenn das Decode-Verhältnis (Median über die 4 Workloads) in [1,15; 1,20] liegt
  und die Decode-Trefferquote von B um ≥ 6 Punkte über A liegt (Vorhersage ~66 → ~75 %). Richtung richtig, Betrag daneben:
  Verhältnis in [1,05; 1,15) oder > 1,20. Daneben: < 1,05.
- Ausreißerregel: keine Werte verwerfen. Fehlerhafte Requests (HTTP ≠ 200, finish ≠ length/stop) werden markiert und wiederholt.

## Durchführung [M]

2026-11-26 09:01–09:16, Testmaschine. Dienst (heretic) gestoppt (0/1 Slots belegt);
danach heretic wieder gestartet, health ok 09:16. Ausfall des Dienstes ~15 min.
Skripte: `scripts/ab-adapt.sh` (Blöcke), `scripts/ab_adapt.py` (Probe + `/metrics`-Differenzen), `scripts/ab_summary.py` (Tabellen).
Reihenfolge A1 B1 B2 A2 A3 B3, danach C1 C2 C3. Rohdaten `raw/phaseE-ab/` (runs.jsonl mit `ab`-Feld je Request, Sampler,
Server-Logs mit stderr, Env, cmdline, `/metrics` am Blockende). 0 fehlerhafte Requests, 0 Prefix-Cache-Treffer, alle `finish=length`.
Lastgrenze: unser Monitoring meldete während C2 kurz „drosselt an der Leistungsgrenze“ (wie in Phase A).

**Arm A reproduziert Phase A:** chat 61,5 (Phase A 62,5), code 57,4 (58,7), json 51,1 (51,1), ctx16k 51,3 (53,2) t/s.

## Ergebnis (n = 3 Blöcke je Arm, `ab_summary.py`)

| Workload | Arm | Decode t/s Median (min–max) | Decode-Treffer % Median (min–max) | Prefill t/s | ITL p50 / p99 ms |
|---|---|--:|--:|--:|--:|
| chat | A | 61,51 (60,43–61,82) | 62,2 (60,8–62,4) | 62 | 15,5 / 36,2 |
| chat | B | 62,07 (61,35–62,31) | 64,1 (63,8–65,1) | 62 | 15,5 / 27,8 |
| chat | C | 61,50 (61,13–62,28) | 63,2 (62,7–63,4) | 62 | 15,4 / 30,3 |
| code | A | 57,36 (57,32–57,79) | 55,1 (54,2–55,1) | 66 | 16,9 / 26,4 |
| code | B | 58,60 (58,26–59,19) | 58,3 (57,7–59,1) | 66 | 16,7 / 24,5 |
| code | C | 58,07 (57,99–58,39) | 56,8 (55,8–56,8) | 66 | 16,7 / 25,8 |
| json | A | 51,07 (50,62–51,11) | 47,0 (46,7–47,2) | 887 | 18,9 / 50,6 |
| json | B | 52,49 (52,27–52,72) | 50,7 (50,5–50,8) | 881 | 18,4 / 36,3 |
| json | C | 51,60 (50,40–51,71) | 48,8 (47,7–49,1) | 883 | 18,8 / 31,1 |
| ctx16k (22K) | A | 51,31 (50,97–52,28) | 53,3 (53,0–54,6) | 1337 | 18,6 / 50,2 |
| ctx16k (22K) | B | 52,85 (52,42–53,56) | 58,6 (58,2–59,8) | 1315 | 18,3 / 38,4 |
| ctx16k (22K) | C | 52,15 (52,03–53,34) | 56,3 (56,0–58,1) | 1329 | 18,2 / 31,6 |

| B gegen A | chat | code | json | ctx16k |
|---|--:|--:|--:|--:|
| Decode-Verhältnis (Median) | 1,009 | 1,022 | 1,028 | 1,030 |
| min(B) > max(A) | nein | ja | ja | ja |
| Δ Decode-Treffer (Pkt.) | +1,9 | +3,3 | +3,7 | +5,2 |
| Prefill-Verhältnis | 0,996 | 0,997 | 0,992 | 0,983 |

C gegen A: Decode 1,000 / 1,012 / 1,010 / 1,016, Treffer +1,0 / +1,7 / +1,8 / +2,9 Punkte (C nicht interleaved, nur indikativ).

Je Block (stderr beim Stopp, über alle Token des Blocks inkl. Warmup):

| Arm | Treffer gesamt | Cache-Swaps | Worker busy µs/Token |
|---|--:|--:|--:|
| A | 54,1–54,3 % | 13 056–13 149 | 10 059–10 464 |
| B | 57,8–58,2 % | 17 937–18 158 | 9 288–9 386 |
| C | 55,7–56,1 % | 15 761–15 813 | 9 792–9 876 |

## Urteil nach den Vorab-Kriterien

- **Kein Gewinn** (0/4 Workloads ≥ 1,10). Formal **unentschieden**, aber knapp: ctx16k liegt mit 1,03003 nur um 0,00003 über der
  vorab gesetzten „Kein Effekt“-Grenze 1,03, die anderen drei darunter (1,009 / 1,022 / 1,028). Praktisch also an der Grenze
  zwischen „kein Effekt“ und einem kleinen Effekt. Dass B in code, json und ctx16k sauber getrennt vorn liegt (min(B) > max(A)),
  spricht für einen echten, aber kleinen Vorteil von **+2–3 %**.
- Schutzkriterium Prefill: nicht verletzt (−0,4 bis −1,7 %).
- Vorhersage: Verhältnis 1,025 < 1,05 → **daneben**. Treffer +3,6 Punkte (Median) statt +9 → ebenfalls daneben.
- Nebenbefund: B senkt das ITL-p99 deutlich (json 50,6 → 36,3 ms, ctx16k 50,2 → 38,4 ms): weniger Token mit vielen CPU-Experten.

## Warum die Vorhersage danebenlag [M + R]

1. **Kapazität falsch angenommen.** Der Simulator rechnete mit 2200 Slots. RustingStrata hält mit `--ctx 131072` nur
   **1019/10240 Experten** resident (Log: „weights+state+scratch 5216 MB (KV 2560 MB …), expert slots 1867 MB, resident experts
   1019/10240“, in allen 9 Blöcken gleich). Die 2060–2662 aus der Sim-Annahme stammen von PolyStrata bzw. anderen Kontextlängen.
   Simulator neu bei 1019 Slots (`data/moe-trace/sched-env-1019.log`, Env `SLOTS=1019,2200` in `sched-env.py`):
   A 50,6 % → B 56,1 % (+5,5 Pkt.), C 54,2 %, Verhältnis 1,079 (S 5,4 ms / c 104 µs). Gemessen: A ~54 %, B ~58 % (+3,6), C ~56 %.
   Bei richtiger Kapazität stimmen Rangfolge (B > C > A) und Größenordnung der Treffer, der Simulator überschätzt den Zuwachs um ~2 Punkte.
2. **Miss-Kosten kleiner als kalibriert.** Worker busy / Misses je Token ergibt in A und B gleich **~69 µs je CPU-Experte**
   (A: 10,2 ms / ~147, B: 9,3 ms / ~135) statt 104 µs. Die Kalibrierung „59,7 t/s bei 2200 Slots ≈ 60 gemessen“ war damit ein
   Zufallstreffer zweier falscher Annahmen (zu viele Slots, zu teure Misses). [R aus M]
3. **Worker-Zeit liegt nur teilweise auf dem kritischen Pfad.** B spart ~0,8 ms Worker-Zeit je Token, die Token-Zeit sinkt aber nur um
   0,15 (chat) bis 0,57 ms (ctx16k). Der Rest überlappt mit GPU-Arbeit oder geht an die zusätzlichen ~5000 Swaps je Block. Das
   Kostenmodell `max(G_l, c·m_l)` mit G = 20 µs + 5 µs/Treffer unterschätzt den GPU-Anteil. [R, Sicherheit mittel]
4. Swaps zählt die Engine je Pool (`adapt`, max_swaps je Pool), der Simulator global. Gemessen ~6,4 Swaps/Token in A (13 100 / ~2050 Token,
   inkl. Prefill-Adapts) gegen 0,8 im Simulator. Nicht weiter aufgeschlüsselt. [M, offen]
5. Messtechnik: Der Prefill zählt in `/metrics` nur ~2500 Lookups je Request, unabhängig von der Prompt-Länge (Probe: 26,9 Lookups/Token
   bei 95 Token, 0,1 bei 22K). Der große Prefill läuft offenbar ohne Routing-Zählung, gezählt wird nur ein kurzes Stück
   (Ursache im Code nicht abschließend gelesen). Die Decode-Kontrolle stimmt exakt (320,0 Lookups/Token = 8 × 40 in allen 36 Requests).
   Die vorab notierte Prefill-Kontrolle (≈ 320 · prompt_tokens) traf daher nicht zu. Für die Decode-Trefferquote ist das unerheblich,
   der Probe-Anteil ist < 1 % der Request-Lookups. [M + C]

## Folgerungen

- `STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=32` ist ein kleiner, risikoloser Gewinn (+2–3 % Decode, p99 −25 %). Kein Grund für Umbau.
- Der größere Hebel bei RustingStrata ist die **Kapazität**: 128k Kontext kostet 2560 MB KV und lässt nur 1019 Slots. Laut Simulator
  bringen 2200 Slots ~66 % statt ~51 % Treffer. Das ist eine Hypothese für einen eigenen Test mit kleinerem `--ctx` (z. B. 32k) oder
  `--kv q8` (dann nicht mehr exakt). [H]
- Der Simulator braucht vor weiteren Aussagen eine Kalibrierung an diesen Messungen: Slots aus dem Engine-Log, c ≈ 70 µs,
  G aus einer Messung. Danach Punkt 4 von `phase-e-scheduling-sim.md` (Vorhersagbarkeit) neu bewerten.
