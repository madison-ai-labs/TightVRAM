# Numerische Engine-Parität (Teacher Forcing, KLD) [M]

2026-11-26 02:42–03:02. Gleiches GGUF (UD-Q4_K_XL, SHA256 `707a55a8…`), Korpus `quality/kld-corpus.txt`
(html/posts + docs/idee-* + README, 92 632 Zeichen, SHA256-Präfix `a200ce433db8e784`, **nicht** Teil der Benchmark-Workloads),
ctx 512, 36 Chunks, bewertet je Chunk Position 256–510 (9180 Token). Volle Logit-Verteilungen (keine Top-k-Näherung),
16-bit-quantisierte log-softmax im llama-Format. Skripte: `scripts/kld-run.sh`, `scripts/kld_*.py`, `scripts/poly_to_kldbase.py`, `scripts/KLD-README.md`.

Basis = llama.cpp upstream 9c003a9 (`llama-perplexity -ngl 99 -ncmoe 40 -fa on -t 10 -b 512`).

| Test gegen Basis | Methode | mittl. KLD | Median | p95 | p99 | Max | Same top-1 | RMS Δp | PPL Test (Basis 9,6110) |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| upstream (2. Lauf) = Rauschboden | llama liest up.kld | 0,000000 | 0,000000 | 0,000022 | 0,000036 | 0,000061 | 99,99 % | 0,001 % | 9,6162* |
| hist b12156 (45b6604b2) | llama liest up.kld | 0,004911 ± 0,000107 | 0,002217 | 0,017333 | 0,041123 | 0,288 | 96,44 % | 1,59 % | 9,6381 |
| RustingStrata 1.3.7 | llama(up) liest rs.kld | 0,006260 ± 0,000158 | 0,002665 | 0,021659 | 0,056278 | 0,574 | 96,06 % | 1,88 % | 9,6297 (RS selbst: 9,6347) |
| PolyStrata poly_logits_dump | llama(up) liest poly.kld | 0,005587 ± 0,000116 | 0,002558 | 0,020090 | 0,045850 | 0,427 | 95,96 % | 1,63 % | 9,6064 |
| **PolyStrata exakt vs PolyStrata exakt (2. Lauf) = Poly-Rauschboden** | `kld_compare.py` | 0,005027 | – | – | – | – | 96,42 % | – | – |
| RustingStrata vs PolyStrata | `kld_compare.py` (beide Seiten quantisiert) | 0,006161 | 0,002667 | 0,021444 | 0,054102 | 0,575 | 96,15 % | – | 9,6297 / 9,6064 |

\* PPL(Q) der Testseite; die Basis-PPL der quantisierten Datei ist 9,6110, die exakte 9,6162 (16-bit-Quantisierung der Basis kostet ln-PPL 0,0005).

Richtungen: Zeilen 1–4 sind KL(Engine-Basis ‖ llama-up), weil llama-perplexity die fremde Datei als Basis liest. kld_compare (Zeile 5) KL(A‖B) mit beiden Seiten quantisiert.

## Interpretation

- **PolyStrata ist nicht deterministisch: zwei identische exakte Läufe weichen um KL 0,0050 / Top-1 96,4 % voneinander ab** (2026-11-26 06:02).
  Die Abweichung PolyStrata ↔ llama.cpp (0,0056) ist damit fast vollständig PolyStratas eigene Lauf-zu-Lauf-Streuung, keine systematische
  Fehlinterpretation der Gewichte. Ursache [H, plausibel aus Code]: adaptive Expertenplatzierung – derselbe Experte wird je nach Cache-Zustand auf
  CPU (Q8-Aktivierungen) oder GPU gerechnet und rundet verschieden. Für Reproduzierbarkeit: `STRATA_GPU_EXPERTS=N` / feste Platzierung (nicht gemessen).

- Innerhalb eines Builds ist llama.cpp deterministisch (KLD 0). **Zwei llama.cpp-Builds mit 609 Commits Abstand weichen schon um KLD 0,0049
  und 3,6 % Top-1-Wechsel ab.** Das ist die realistische Implementierungs-Streuung, gegen die man fremde Engines messen muss, nicht 0.
- RustingStrata (0,0063) und PolyStrata (0,0056) liegen im selben Band wie hist ↔ upstream. Die PPL-Unterschiede (9,606–9,638) liegen
  innerhalb von ±0,3 % und innerhalb des statistischen Fehlers (± 0,27). **Keine Engine verändert die Interpretation der Gewichte erkennbar
  stärker als ein llama.cpp-Versionssprung.** [M, Sicherheit hoch für diesen Korpus/ctx 512]
- Welche Implementierung „näher an der Wahrheit“ ist, lässt sich ohne höherpräzise Referenz (BF16/Q8_0 des 35B, ~37 GB, passt nicht in RAM+VRAM
  ohne SSD-Streaming) **nicht** entscheiden. Fragestellung 2 aus dem Auftrag (Quantisierungsfehler) ist damit nicht beantwortet.
- Größte Einzel-KLD 0,29–0,57: seltene Positionen mit knapper Top-2-Entscheidung; nicht weiter untersucht.

## Einschränkungen

- llama-perplexity rechnet die Chunks im Batch (512 Token) → Experten-Matmuls über den GPU-Prefill-Pfad (Upload), nicht über den
  CPU-Decode-Pfad der Server. RustingStrata bewertet die zweite Hälfte Token für Token (Decode-Pfad). poly_logits_dump: Position 256 aus
  dem Prefill-, 257–510 aus dem Decode-Pfad, aber **ohne** die sm_86-Kerneltabelle (`nv_defaults`), die der Server verwendet → die
  Produktions-Kernels von PolyStrata sind numerisch nicht gemessen (nur funktional über die Benchmarks).
- RustingStrata verwendet für CPU-Experten Q8_K-Aktivierungen, GPU-Experten anders; die Expertenplatzierung hängt vom Lauf ab.
  Ein zweiter RS-Lauf (RS-Rauschboden) fehlt noch.
- ctx 512 sagt nichts über Long-Context-Numerik (FDEC greift erst ab 4096 Kontext) – offen.
