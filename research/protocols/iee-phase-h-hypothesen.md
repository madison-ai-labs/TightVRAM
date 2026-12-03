# Phase H – Vorab-Hypothesen (2026-11-26, vor jeder Auswertung)

Diese Datei ist committet, **bevor** H0 gerechnet und bevor irgendetwas auf der GPU gemessen wurde. Sie wird danach
nicht mehr inhaltlich geändert; Ergebnisse und Abweichungen stehen in den Ergebnisdateien und verweisen hierher.

Grundlage: `phase-h-bestandsaufnahme.md` und `research/phase-h-*.md`. Bekannte Zahlen, auf denen die Vorhersagen
aufbauen: Union-Faktor 0,52 bei n = 8, 94–98 % Experten je ubatch 4096 [M], ein ubatch liest 29–33 GB [M],
H2D gepinnt 12,4 GB/s [M], ein Experte (gate+up+down) ≈ 1,83 MiB, alle gerouteten Experten 18 760 MiB [M],
hist-Agenten-Turns 1,2–1,5K neue Token in 2,0–2,4 s [R aus M].

## Phasen (Nummerierung ab hier, ersetzt die aus der Bestandsaufnahme)

| Phase | Frage | GPU |
|---|---|---|
| H0 | Expert-Union über Batchgröße aus vorhandenen Traces | nein |
| H1 | Cache-Invalidierung: Template × Thinking × Checkpoints | teilweise |
| H2 | Inkrementeller Prefill, erst f16, dann q8_0 | ja |
| H3 | Long-Context-Qualität f16 / q8_0 / q4_0 | ja |
| H4 | Asymmetrisches K/V (nur nach H3) | ja |
| H5 | Vollständige Agenten-Sessions (synthetisch, öffentliches Repo) | ja |

Die drei Kandidaten für langsamen Agenten-Prefill (Expert-Transfer, KV-Dequantisierung, Cache-Invalidierung) werden
**getrennt** geprüft. Keine Hypothese setzt voraus, dass einer davon den anderen erklärt; auch der Qualitätsbefund
des Reddit-Nutzers („Ärger unter Q8_0“) wird unabhängig vom Tempo behandelt.

## H0 – Expert-Union

- **H0.1** Der Anteil verschiedener Experten je Layer steigt schnell: bei n = 128 sind ≥ 75 % der 256 Experten eines
  Layers berührt, bei n = 512 ≥ 95 %. Gegenhypothese: Routing ist bei realem Text so lokal, dass n = 128 unter 50 % bleibt.
- **H0.2** Code und Doku (agent-quelltext, review) haben eine *niedrigere* Union als deutsche Prosa (doku-deutsch),
  Unterschied bei n = 128 ≤ 10 Prozentpunkte – also kein Workload, bei dem kleine Batches deutlich billiger werden.
- **H0.3** Die Union schwankt zwischen Layern stärker als zwischen Workloads (Spanne über Layer > Spanne über Workloads).
- **H0.4** Ein statischer Hot-Set in den VRAM-Budgets, die bei 64K/128K frei sind (≈ 2600 / 800 MiB), senkt die
  idealisierten Transferbytes je Batch ab n ≥ 512 um höchstens 15 %, weil fast jeder Experte ohnehin gebraucht wird.

Entscheidungskriterium: Ist H0.1 wahr, kostet für Agenten-Deltas ≥ 128 Token jeder Batch fast den vollen
Expertensatz, ganz gleich ob eine Engine pro Experte oder pro Tensor überträgt. Dann helfen nur **weniger Batches**
(größerer ubatch, weniger erneut verarbeitete Token) oder CPU-Rechnung der Experten – nicht selektives Laden.
Ist H0.1 falsch, ist selektives Laden pro Experte ein eigener Hebel, und H2 muss Poly/RS gegen llama.cpp gerade im
Bereich 16–512 Token vergleichen.

Erwartung für llama.cpp unabhängig von H0: Ab 32 Token je Batch lädt es den ganzen Experten-Tensor eines Layers auf
die GPU, unter 32 rechnet die CPU. Die Union spielt dort also keine Rolle; sie betrifft nur Engines mit
Pro-Experte-Transfer (Poly, RS) und eine mögliche eigene Engine.

## H1 – Cache-Invalidierung

- **H1.1** Thinking an, Tool-Loop innerhalb *einer* User-Nachricht: präfixstabil, erneut verarbeitet werden nur die
  angehängten Token (Tool-Ergebnis + Template-Rahmen, < 50 Token Rahmen).
- **H1.2** Thinking an, *neue User-Nachricht* nach einem Tool-Loop: das Template entfernt das Reasoning aller
  Assistant-Turns seit der vorigen User-Nachricht. Der gemeinsame Präfix endet am ersten entfernten Reasoning-Block,
  also am Anfang des vorigen Loops. Ohne Checkpoint vor dieser Stelle verarbeitet llama.cpp ab dem letzten
  Checkpoint davor neu – bei Checkpoint-Abstand ≥ 8192 typischerweise **mehrere tausend bis zehntausende Token**,
  Rücksprung auf 0, wenn keiner existiert.
- **H1.3** Thinking aus: auch neue User-Nachrichten sind präfixstabil (nur Anhängen).
- **H1.4** Poly (Checkpoint am Start des letzten Turns, alle 2048 Token) verarbeitet in H1.2 weniger neu als
  llama.cpp; RS (ein Zustand) ebenso viel oder mehr.
- **H1.5** Ein Checkpoint direkt vor jeder Assistant-Antwort mit Reasoning würde H1.2 auf die Länge des entfernten
  Teils plus Neues begrenzen. Kosten: ≈ 63 MiB rekurrenter Zustand je Checkpoint (Host-RAM), das Abschneiden des
  Attention-KV ist gratis. Das Template so zu ändern, dass Reasoning *erhalten* bleibt, wäre präfixstabil, ändert aber
  den Prompt gegenüber dem Training – Qualitätswirkung unbekannt, deshalb nicht ohne Messung deployen.

Entscheidungskriterium: Liegt der vermeidbare Anteil (H1.2-Neuverarbeitung über das tatsächlich Neue hinaus) in einer
realistischen Session über 30 % der Prefill-Token, ist Vermeiden der größere Hebel als schnellerer Prefill.

## H2 – Inkrementeller Prefill

- **H2.1** hist/upstream f16: Zeit ≈ Anzahl Batches × fester Expertenaufwand. 128 neue Token ≈ 1,6–2,4 s
  (≈ 55–80 t/s), 512 ≈ wie 128, 2048 bei ub 2048 ≈ 2,2–2,6 s. Die Tiefe des bestehenden Kontexts (16K → 128K) erhöht
  die Zeit um < 15 %, weil nur 10 von 40 Layern Attention haben.
- **H2.2** Unser Prefetch (-pf, erst ab 64 Token) bringt bei 128 und 512 Token weniger als bei großen Prompts.
- **H2.3** Poly mit `--cpu-share -1` ist bei 128 und 512 neuen Token mindestens 1,5× schneller als mit `--cpu-share 0`;
  bei 2048 kein Unterschied (Schalter wirkt laut Code nur unter 1024).
- **H2.4** q8_0 gegen f16: die Dequantisierung des ganzen Caches je Batch kostet bei 128K und 128 neuen Token
  < 10 % der Turn-Zeit in llama.cpp und Poly, weil der Expertenaufwand je Batch (Sekunden) die Konvertierung
  (≈ 1,4 GB q8_0 lesen, 2,6 GB f16 schreiben, Millisekunden) weit übersteigt. Gegenhypothese: der Compute-Buffer
  zwingt bei q8_0 zu kleinerem ubatch oder mehr CPU-Experten, dann ist der Verlust indirekt und größer.

## H3 – Qualität bei langem Kontext

- **H3.1** q8_0 ≈ f16 bei 32K/64K/128K gefülltem Kontext: Abstand in Retrieval/Multi-Hop/JSON ≤ 3 Prozentpunkte,
  im Rahmen des Rauschens der Aufgabenzahl.
- **H3.2** q4_0 verliert ab 64K messbar (≥ 5 Prozentpunkte), am stärksten bei Multi-Hop und ähnlichen Distraktoren,
  weniger bei exaktem Retrieval. Unsicherheit hoch: K wird bei llama.cpp pro Token-Block quantisiert, die
  KIVI-Ergebnisse (Kanal-Ausreißer in K) übertragen sich nur teilweise.
- **H3.3** Wiederholungsschleifen treten bei keinem KV-Format häufiger auf als bei f16 (nicht unterscheidbar bei
  unserer Stichprobe).
- **H3.4** Der „Ärger unter Q8_0“ des Reddit-Nutzers kommt nicht aus q8_0-KV-Qualität, sondern aus Tempo oder einem
  anderen Pfad (int8/q36). Wird nur geprüft, soweit H3.1 es zulässt; den Pfad des Nutzers kennen wir nicht.

## H4 – Asymmetrisches K/V

- **H4.1** Nur wenn H3.2 zutrifft: K q8_0 / V q4_0 liegt in der Qualität nahe q8_0/q8_0, K q4_0 / V q8_0 nahe q4_0/q4_0.

## H5 – Gesamte Agenten-Latenz

- **H5.1** In einer synthetischen Session mit mehreren User-Nachrichten und Tool-Loops (Thinking an) entsteht auf hist
  ≥ 30 % der Prefill-Zeit durch vermeidbare Neuverarbeitung (H1.2), in einer reinen Tool-Loop-Session < 5 %.
- **H5.2** Der notwendige Teil (nur neue Token) ist auf hist durch die Batchzahl × Expertenaufwand bestimmt, nicht
  durch KV-Format oder Kontexttiefe.

Am Ende steht je Session die Zerlegung: Zeit für notwendige Berechnung (neue Token), Zeit für vermeidbare erneute
Verarbeitung (Token vor dem Divergenzpunkt), Decode. Gemessen, nicht geschätzt; Schätzungen nur getrennt ausgewiesen.
