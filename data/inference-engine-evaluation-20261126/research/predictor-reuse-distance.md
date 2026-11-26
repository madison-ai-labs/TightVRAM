# Forschungsfrage: Wiederverwendungsdistanz-Prädiktor für den Expert-Cache (Phase G, 2026-11-26)

Frage aus Phase F: Expert-Prediction lohnt nur, wenn sie die *Wiederverwendung über mehrere Token* trifft (Bélády-Verdrängung),
nicht nur den nächsten Layer. Wie gut lässt sich die Restzeit bis zum nächsten Aufruf eines Experten **online** vorhersagen?
Nur offline auf Traces, keine Engine-Änderung.

## Daten und Split

- Traces: `~/bench/moe-trace/traces/*.bin` (llama.cpp-CPU-Routing, greedy, Qwen3.6-35B-A3B, 39 von 40 MoE-Layern: der letzte ist
  im Prefill unvollständig und fällt weg). Decode-Token je Trace: agent-quelltext 900, agent-tools 144, chat-en 600, code-neu 900,
  doku-deutsch 600, review 700. Prompts 34 bis 15 485 Token.
- **Chronologischer Split ist möglich:** Die Traces enthalten je Token die Phase (Prompt/Decode) in Reihenfolge, und die
  Routing-Zeilen liegen in Token-Reihenfolge (ubatches nacheinander). Damit lässt sich jede Decode-Folge zeitlich teilen.
  Genutzt: (c) Fit auf der ersten Decode-Hälfte desselben Traces, Test auf der zweiten; (x) leave-one-trace-out, Fit auf dem
  ganzen Decode der anderen fünf, Test auf der zweiten Hälfte. Bei (x) gibt es kein Leck aus der Zukunft, bei (c) auch nicht.
- Skript: `scripts/linux/moe-trace/predictor-reuse.py` (Laufzeit ~1 min je Kapazität, auf dem Mac gerechnet, damit die σ-Messung
  auf der Testmaschine nicht gestört wird).

## Modell

Globaler Cache mit C Plätzen über alle (Layer, Experte), Einfügen beim Miss, Verdrängung des residenten Kandidaten mit der größten
vorhergesagten Restzeit. Merkmale, alle online verfügbar: log Alter seit letztem Aufruf, log EMA-Frequenz (Halbwertszeit 16 und 128
Token, der Prompt zählt mit), log letzte Lücke, log Aufrufzahl, Router-Gewicht beim letzten Aufruf. Ziel: log1p(Restzeit in Token),
lineare kleinste Quadrate. Vergleich: LRU, LFU, Bélády (Orakel). Alle Politiken starten aus demselben Zustand (LRU nach der ersten
Hälfte). ρ = Spearman zwischen Vorhersage und wahrer Restzeit über die Kandidaten an Verdrängungszeitpunkten (Median).

## Ergebnis (Treffer % in der zweiten Decode-Hälfte)

C = 2262 (RS 8K: 2320 von 10 240 residente Experten, auf 39 Layer skaliert):

| Trace | LRU | LFU | PRED-c | PRED-x | Bélády | ρ-c | ρ-x | Lücke LRU→Bélády geschlossen |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| agent-quelltext | 76,2 | 58,7 | 77,0 | 77,1 | 88,6 | 0,38 | 0,36 | 7 % |
| agent-tools | 65,5 | 65,0 | 68,5 | 71,4 | 84,5 | 0,09 | 0,19 | 31 % |
| chat-en | 83,1 | 84,7 | 86,7 | 84,1 | 92,7 | 0,46 | 0,32 | 38 % |
| code-neu | 74,5 | 70,5 | 75,8 | 72,4 | 87,3 | 0,49 | 0,30 | 10 % |
| doku-deutsch | 82,4 | 71,4 | 82,0 | 83,1 | 91,7 | 0,28 | 0,32 | 8 % |
| review | 84,2 | 69,7 | 84,3 | 85,5 | 93,0 | 0,42 | 0,44 | 14 % |

C = 2008 (RS 32K, 2059 skaliert): gleiches Bild, geschlossen 5–35 %, ρ 0,10–0,49.

- **Bélády liegt 9–19 Punkte über LRU.** Das ist die Obergrenze für eine bessere Verdrängung bei Demand-Einfügen.
- **Der Online-Prädiktor holt davon wenig:** +0,1 bis +5,9 Punkte über LRU (Median ≈ +1,3), 7–38 % der Lücke. Bei der
  Rangkorrelation ρ ≈ 0,3–0,5 sind Alter und Frequenz schon fast alles, was im Merkmalsraum steckt; LRU nutzt das Alter bereits.
- Fit über andere Traces (x) ist nicht schlechter als der Fit auf dem eigenen Anfang (c). Es gibt also kein promptspezifisches
  Muster, das ein lineares Modell fände.
- LFU mit Prompt-Zählern ist bei langen Prompts deutlich schlechter als LRU (Prompt-Routing ≠ Decode-Routing).

Grob umgerechnet mit dem Phase-F-Kostenmodell (k = 53 µs je Miss, ~312 Aufrufe/Token): 1 Punkt Treffer ≈ 3,1 Misses/Token
≈ 0,17 ms ≈ 1,4 % Token-Zeit bei RS 8K. Die Bélády-Lücke entspräche ~12–25 %, der lineare Prädiktor ~0–8 %, Median ~2 %.
**Nicht eingerechnet:** Demand-Einfügen heißt ein Upload je Miss (~50/Token). Mit dem in Phase G gemessenen σ ≈ 0,4
(≈ 21 µs je Upload, siehe `phase-g-profiling.md`) kostet allein das ~1 ms/Token. Eine Politik muss also auch entscheiden, *ob*
sie einfügt, nicht nur, was sie verdrängt. Das ist hier nicht simuliert.

**Bewertung:** Ein einfacher Online-Prädiktor der Wiederverwendungsdistanz rechtfertigt keine Investition (erwartbar ~1–3 %).
Die Obergrenze (Bélády) ist groß, aber aus Alter, Frequenz und Router-Gewicht nicht erreichbar. Offen bleibt, ob Merkmale aus der
*aktuellen* Aktivierung (Router-Logits der nächsten Layer, Hidden-State-Ähnlichkeit) mehr tragen. Dafür bräuchte es Traces mit
Router-Logits aller Experten, nicht nur top-8.

## Gemeinsame Basis vs. funktionale Redundanz

Der negative Vorbefund vom 2026-11-25 („Gemeinsame Basis + Delta ist tot, das Delta trägt 99,7–99,8 % der Energie“,
`docs/idee-pfadbewusste-quantisierung.md`) betrifft **lineare Redundanz im Gewichtsraum**: Es gibt keine gemeinsame Matrix, aus
der sich die Experten als kleine Abweichung darstellen lassen. Er schließt **funktionale Redundanz** nicht aus: Zwei Experten können
auf den tatsächlich vorkommenden Aktivierungen ähnliche Ausgaben liefern, obwohl ihre Gewichte nicht nahe beieinander liegen
(andere Basis, Permutation der Zwischenneuronen, Ähnlichkeit nur im genutzten Unterraum). Für den Cache zählt genau diese: Ein
Miss ließe sich durch einen residenten Ersatz-Experten beantworten. Zu prüfen wäre das, ohne Engine-Änderung, so:
(1) Ausgabe-Ähnlichkeit je Expertenpaar desselben Layers auf Aktivierungsproben aus den Traces (Kosinus, relativer Fehler);
(2) Substitutions-KL: Miss durch den ähnlichsten residenten Experten ersetzen, KL der Logits gegen exakt (Werkzeug wie `kld`);
(3) Überlappung auf Neuronenebene (Zwischenneuronen nach Permutationsabgleich). Nichts davon ist gemessen, und es ist kein exaktes
Verfahren mehr (Qualität muss mit KL belegt werden).
