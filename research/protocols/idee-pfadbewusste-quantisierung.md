# Idee für später: pfadbewusste Quantisierung (Platzierung, Transport, Präzision gemeinsam)

Stand 2026-11-25. **Nicht in Arbeit, nichts davon gemessen.** Entstanden aus einem Parallelchat über Quantisierung,
abgeglichen mit `BENCHMARKS.md`. Wieder aufnehmen, wenn die nächsten Schritte dort (fester Expertensatz, UD-Q3_K_XL mit
KL, Prefill-Überlappung) gelaufen sind. Dann ist klar, wie viel Luft übrig bleibt.

## Der Gedanke

Quantisierung nicht als feste Eigenschaft der Modelldatei behandeln, sondern als Transportformat. Ein Tensor hat dann keine
einzelne Präzision, sondern eine progressive Darstellung: `W ≈ Basis(Q2) + Residuum1 + Residuum2 + Ausreißer`. Eine
Runtime entscheidet pro Layer, Phase (Prefill/Decode), Hotness und Stufe (SSD/RAM/PCIe/VRAM), wie viele Bits sie liest
oder überträgt. Das Ziel heißt nicht mehr „beste Genauigkeit bei 4 Bit“, sondern:

    min  Bytes/BW + T_decode + T_convert + T_compute   unter   ΔQualität < ε

Ein kleines Format mit teurem Entpacken kann also langsamer sein als ein größeres mit schnellem Entpacken.

## Was davon zu the-box passt (abgeglichen mit Messungen)

- **Die SSD ist bei Qwen3.6-35B-A3B nicht im Pfad.** 18,5 von 20,8 GB liegen im Page-Cache, unter Last gab es 6 Major
  Faults und 0 Bytes Lesezugriff. SSD-Streaming (io_uring, `O_DIRECT`, Queue-Tiefen) zählt erst bei einem Modell über
  ~28 GB.
- **tg geht nicht über PCIe.** Die CPU rechnet die Experten direkt aus dem RAM (~30 GB/s in der CPU-Phase, PCIe gepinnt
  12,4 GB/s). Präzision wirkt in tg also über die Bytes, die die CPU liest.
- **Prefill ist an PCIe gebunden.** Pro ubatch dauern 1,59 s von 2,22 s den Upload. Hier wäre „nur die Basis hochladen,
  tg liest die volle Präzision“ ein echter Hebel. Billiger zuerst: Upload und Rechnen überlappen.
- **Präzision nach Router-Gewicht statt Experten weglassen.** Die zwei kleinsten von 8 Experten tragen 15,7 % des
  Gewichts (Trace D). Statt Top-k 6 (−25 % Bytes, Qualitätsrisiko) würden diese zwei nur mit der Basis gerechnet, die
  starken mit Basis plus Residuum. Offen: Kostet die zweite Dot-Product-Arbeit auf AVX2 mehr, als die Bytes einsparen?
  Die CPU-Phase liegt bei ~80 % der Bandbreite.
- **Präzision nach Hotness:** Mit kleinerem Quant passen mehr heiße Experten in den festen Satz auf der GPU.

## Was es bräuchte (Schätzung: Wochen bis Monate, mit Forschungsrisiko)

Eigenes Tensorformat in GGUF (Basis und Residuen getrennt), einen Quantisierer für Basis plus Residuum, Kernels für AVX2
und CUDA, die beides kombinieren, einen Präzisions-Scheduler und eine Qualitätsbewertung pro Kombination (KL gegen Q8,
Tool-Test).

Voraussetzungen, die die nächsten Schritte ohnehin liefern: KL pro Tensor (aus dem Q3-Test), einen Kopier-Stream mit
Events (aus dem Prefill-Patch) und eine Platzierung nach Hotness (aus dem Fork).

## Quellen aus dem Parallelchat, alle nicht nachgeprüft

Alle Links kamen aus einer ChatGPT-Antwort. Sie sind weder gelesen noch geprüft. („Qwen3.8-27B“ gibt es, die GGUF liegt
auf the-box.)

- StrataFlux (arXiv 2611.08363): Basis mit niedriger Präzision auf der GPU, zusätzliche Präzision selektiv aus RAM/SSD.
  Der nächste Vergleichspunkt, zuerst lesen.
- Disaggregated Quantization (arXiv 2609.26333): eigene Quantisierung für Prefill und für Decode.
- LeanStream (arXiv 2609.03079): spekulatives SSD-I/O für Gewichtsgruppen.
- SSD-LLaMA (arXiv 2609.18110): MoE als System mit drei Stufen (SSD, RAM, VRAM).
- D²-MoE (PMLR v267): Experten als gemeinsame Basis plus Low-Rank-Delta.
- PowerInfer (SOSP 2024): heiße Neuronen auf der GPU, kalte auf der CPU.
- Storage-Studie mit über 25 000 Kombinationen (DOI 10.1145/3788106).

## Messung 1: Tensor-Transport-Benchmark ohne GPU (2026-11-25, 19:00–19:41)

Werkzeug `scripts/linux/tensor-transport/` (`tt.cpp` gegen ggml @45b6604b2, `lauf-quant.sh`, `lauf-zeit.sh`,
`auswertung.py`), Rohdaten und Tabellen in `bench-data/tensor-transport-20261125/` (`auswertung.md`).

**Aufbau.** Echte Expertentensoren blk.5 und blk.20 (gate, up, down, je 256 Experten) in **BF16** per HTTP-Range aus
`unsloth/Qwen3.6-35B-A3B-GGUF` (sparse Datei, 3,1 GB belegt). Quantisiert mit ggml und der **unsloth-imatrix**
(`imatrix_unsloth.gguf_file`) je Experte, wie `llama-quantize`. Fehler = aktivierungsgewichteter relativer Fehler
`sqrt(Σ in_sum2·ΔW² / Σ in_sum2·W²)` über die Kalibrier-Tokens (Diagonalnäherung, kein KL). **Prüfung der Harness:** Q4_K
mit imatrix reproduziert die ausgelieferten UD-Q4_K-Tensoren exakt (0,06814 = 0,06814, blk.5 gate). Ohne imatrix gerechnet
sähe der Frobenius-Fehler die ausgelieferte Datei gleichauf mit einer naiven Q4_K, die Metrik muss also gewichtet sein.
CPU-Zeit: `MUL_MAT_ID`, 1 Token, 8 zufällige von 256 Experten pro Wiederholung, 10 Threads, 300 Wiederholungen, Median,
2 Durchgänge. Neben dem idle laufenden Dienst gemessen (coding, health ok). GPU, H2D und Prefill kamen am selben Abend
nach (Abschnitt „GPU, H2D und Prefill“ unten). Der erste Versuch war am Auto-Mode-Classifier gescheitert, der das Stoppen
des Dienstes ablehnte.

**Ergebnisse (sicher für diese zwei Layer; die Layer weichen bis auf die dritte Stelle nicht voneinander ab):**

| Format | bpw | Fehler | CPU tg, ms/Token nur MoE-FFN (40 Layer) |
|---|---:|---:|---:|
| Q8_0 | 8,50 | 0,0056 | 30,9 |
| Q4_K+Q2_K (Basis+Residuum) | 7,12 | 0,0166 | 29,2 |
| Q6_K | 6,56 | 0,0176 | 24,9 |
| Q5_K | 5,50 | 0,0349 | 21,1 |
| Q2_K+Q2_K | 5,25 | 0,0650 | 22,8 |
| Q4_K | 4,50 | 0,0693 | 17,1 |
| IQ4_XS | 4,25 | 0,0754 | 16,4 |
| Q3_K | 3,44 | 0,1455 | 13,5 |
| IQ3_S | 3,44 | 0,1340 | 19,9 |
| Q2_K | 2,62 | 0,2597 | 10,3 |

1. **Progressive Darstellung lohnt im tg-Pfad nicht.** Basis+Residuum kostet je Qualitätsstufe ~0,5 bpw Overhead
   (Q4_K+Q2_K 7,12 bpw ≈ Q6_K 6,56 bpw) und auf der CPU zwei Kernel-Durchläufe: Q4_K+Q2_K braucht 17 % mehr Zeit als Q6_K
   bei gleichem Fehler. Kein progressives Format liegt auf der Pareto-Front.
2. **Ausreißer-Kanal: kein Hebel.** Q2_K + 1 % Ausreißer exakt (+0,24 bpw) senkt den Fehler nur von 0,260 auf 0,254, mit 2 %
   auf 0,243. Die Expertengewichte haben keine schweren Ausreißer.
3. **Gemeinsame Basis + Delta (D²-MoE-artig): tot für dieses Modell.** Das Delta zum Expertenmittel trägt 99,7 bis 99,8 % der
   Energie. Ein Low-Rank-Delta ist nicht gemessen, mit diesem Befund aber aussichtslos.
4. **Auf AVX2 rechnen die IQ-Formate teurer als ihre Bytes.** IQ3_S braucht 47 % mehr Zeit als Q3_K bei gleicher Größe,
   IQ2_XS mehr als Q2_K. Auf der Front liegen Q2_K, Q3_K, IQ4_XS, Q4_K, Q5_K, Q6_K, Q8_0.
5. **Fehler je bpw:** Jede Stufe Q6→Q5→Q4→Q3→Q2 verdoppelt den Fehler ungefähr. Die CPU-Zeit folgt den Bytes (Q-K-Familie
   ~linear).
6. **SSD (970 EVO, O_DIRECT):** maximal 3,58 GB/s (4 MiB, 2 Threads), 1 MiB mit 2 bis 8 Threads 3,5 GB/s. Einzelläufe, die
   Werte bei 4 bis 16 MiB mit 4 bis 8 Threads (2,2 bis 2,5) sind nicht wiederholt. Ein Token mit allen Experten von der SSD
   bräuchte bei Q4_K ~150 ms MoE-I/O, das bleibt irrelevant, solange das Modell in den RAM passt.

**Was übrig bleibt (ungemessen):** Präzision nach Router-Gewicht nicht als Residuum, sondern als **zwei getrennte Kopien**
(Q4_K für die 6 starken, Q2_K für die 2 schwachen Experten): geschätzt 6/8 × 17,1 + 2/8 × 10,3 = 15,4 ms, also −10 % in der
MoE-CPU-Phase, kostet ~1,6× RAM für die Experten (passt nicht in 32 GB neben dem Rest). Qualität bräuchte KL am Modell.
Der Prefill-Pfad ist inzwischen gemessen, siehe unten.

### GPU, H2D und Prefill (2026-11-25, 21:25–21:26)

Gemessen über `gpu_fenster` im MCP `the-box` (Fenster `20261125-212457-8c9c`, Job `lauf-zeit.sh gpu`): Dienst gestoppt,
Karte leer und als `gpu-fenster` gesperrt, kein Drossel-Befund. Nach dem Job hat die Kiste coding selbst wieder gestartet
(health ok nach 3 s). Je Format und Matrix (Layer 20, gate K=2048 und down K=512) `MUL_MAT_ID` im VRAM mit 1, 512 und
4096 Token, Median über 200 Wiederholungen (40 bei 4096). Dazu H2D ganzer Tensoren, gepinnt und pageable, Median über 10.
Ein Durchgang, keine Wiederholung. Rohdaten `gpu.tsv`, `h2d.tsv`, `gpu.log`, Tabellen in `auswertung.md` (neu erzeugt).

**H2D:** gepinnt 12,42 GB/s (min 12,41, max 12,43), pageable 10,03 GB/s, über alle Größen von 59 bis 537 MB gleich.

**Prefill (ubatch 4096, je MoE-Layer: Upload gepinnt + Rechnen):**

| Format | bpw | Fehler | Rechnen ms | Upload + Rechnen seriell ms | überlappt ms | pp t/s seriell (nur MoE) |
|---|---:|---:|---:|---:|---:|---:|
| Q8_0 | 8,50 | 0,0056 | 8,5 | 77,4 | 68,9 | 1323 |
| Q4_K+Q2_K | 7,12 | 0,0166 | 19,6 | 77,4 | 57,8 | 1323 |
| Q6_K | 6,56 | 0,0176 | 8,1 | 61,3 | 53,2 | 1671 |
| Q5_K | 5,50 | 0,0349 | 7,7 | 52,2 | 44,6 | 1962 |
| Q4_K | 4,50 | 0,0693 | 7,3 | 43,8 | 36,5 | 2340 |
| IQ4_XS | 4,25 | 0,0754 | 7,1 | 41,5 | 34,5 | 2465 |
| IQ3_S | 3,44 | 0,1340 | 7,2 | 35,1 | 27,9 | 2921 |
| Q2_K | 2,62 | 0,2597 | 9,1 | 30,4 | 21,3 | 3369 |
| IQ2_XS | 2,31 | 0,2920 | 7,9 | 26,6 | 18,7 | 3848 |

7. **Im Prefill zählt der Upload, nicht der Kernel.** Bei Q4_K dauert der Upload eines Layers 36,5 ms und das Rechnen von
   4096 Token 7,3 ms, also das Fünffache. Bei einfachen Formaten liegt die Rechenzeit unabhängig vom Format bei 7 bis 9 ms.
   Die Prefill-Zeit folgt damit fast linear den Bytes. Weniger bpw macht den Prefill direkt schneller, ohne Kernelkosten.
8. **Progressive Formate verlieren auch im Prefill.** Q4_K+Q2_K hat denselben Fehler wie Q6_K, braucht aber mehr Bytes und
   zwei Kernel (19,6 statt 8,1 ms): 77,4 statt 61,3 ms seriell. Das gilt für alle Basis+Residuum-Kombinationen. Damit liegt
   die progressive Darstellung in keinem der drei Pfade (tg-CPU, tg-GPU, Prefill) vorn. Die Idee „Basis hochladen, Residuum
   nur bei Bedarf“ ist für dieses Modell erledigt.
9. **Auf der GPU kosten die IQ-Formate nicht mehr als ihre Bytes**, anders als auf der CPU (Punkt 4). IQ4_XS, IQ3_S und
   IQ2_XS liegen im Prefill auf der Pareto-Front. Die Ausnahme ist IQ1_M mit 40,8 ms Kernel. Für einen Transport, der nur
   dem Prefill dient, wäre IQ4_XS statt Q4_K 5 % schneller bei etwas mehr Fehler (0,0754 statt 0,0693). Das ist klein.
10. **Überlappen von Upload und Rechnen** brächte bei Q4_K 2340 → 2807 t/s (+20 %, Obergrenze ohne Attention). Ob der
    Offload-Pfad in llama.cpp das schon tut, ist hier nicht gemessen. Das wäre der nächste Hebel im Prefill, vor jedem
    Format. Die Zahlen sind Obergrenzen nur für den MoE-FFN-Anteil. Dass der Dienst bei langen Prompts ~1500 t/s schafft
    (siehe `INFERENZSERVER.md`), widerspricht ihnen nicht.
11. **tg mit Experten im VRAM** (nur als Referenz, passt auf 8 GB nicht): Q4_K 2,44 ms/Token für den MoE-FFN-Anteil von 40
    Layern, auf der CPU 17,1 ms.
