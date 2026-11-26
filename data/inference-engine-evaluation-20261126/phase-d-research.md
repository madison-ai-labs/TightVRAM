# Phase D – Adaptive MoE Inference: Forschungsplan (keine Implementierung)

Stand 2026-11-26 morgens. Grundlage: Phase-A-Messungen (`phase-a.md`), KLD-Parität (`quality/kld-paritaet.md`),
Prior-Art-Recherche (`research/prior-art-adaptive-moe.md`, Quellen mit Lesetiefe [A]/[H]/[S] gekennzeichnet).

## Was sich durch die Nacht an der Ausgangslage geändert hat

1. **Der größte Hebel war nicht Präzision, sondern Platzierung und Parallelität.** Ohne Approximation decodieren PolyStrata und RustingStrata
   1,4–1,9× schneller als unser Dienst, indem sie 20–25 % der Experten im VRAM halten und CPU- und GPU-Experten parallel rechnen [M].
   Die D1-Rechnung (6×Q4+2×Q2 → ~37 t/s statt 34,8, also +6 %) [R] ist gegenüber diesem Sprung klein. **D1 auf unserer llama.cpp-Basis zu
   bauen, ergibt keinen Sinn mehr.** Wenn überhaupt, dann auf einer Engine mit CPU/GPU-Expert-Parallelität, wo nur noch die
   CPU-Experten den kritischen Pfad bilden.
2. **D1–D3 sind veröffentlicht**, auch für MoE: HOBBIT (Präzision/Skip nach Router-Gewicht beim Offloading), MatMoE (Matryoshka-MoE,
   dynamische Bitbreite nach Routing-Score, LUT-CPU-Kernel auf ARM), DPA-MoE (Bit-Plane-Chunks nach Gate-Scores, Qwen3-30B-A3B; **nur Abstract
   gelesen**), DyMoE (Skip = 0-Bit-Stufe). D4/Cache-Bias: Skliar et al. 2412.00099; PolyStrata `--cache-bias` implementiert genau diese Idee.
   **Keine Neuheitsbehauptung** für D1–D4 als Idee.
3. Die ChatGPT-Quellen aus `docs/idee-pfadbewusste-quantisierung.md` existieren (StrataFlux 2611.08363 u. a.), Inhalte passen grob.
4. „Don't Skip the Baseline“ (Workshop 2026, [S/A]): ein statisch kleineres k schlägt dynamische Skip-Methoden oft bei gleichem Budget →
   jede adaptive Policy braucht diese Baseline.

## Was nach Recherche + Messung tatsächlich offen ist (nur „nicht gefunden“)

| # | Frage | Warum offen | Billigster Test |
|---|---|---|---|
| O1 | Welches Signal (Gewicht, Rang, Entropie, Margin, Layer, Aktivierungsnorm) sagt **per Token** den KL-Schaden einer Präzisionsabsenkung bzw. eines Skips voraus – auf Qwen3.6-A3B mit K-Quants? | HOBBIT/MatMoE nehmen das Gewicht an, messen es nicht gegen KL | KLD-Harness + Fake-Quant (tt.cpp) offline, Spearman je Signal |
| O2 | Lohnt Präzision statt Skip **auf der CPU-Seite einer parallelen Engine**, wo nur Misses CPU-Bytes kosten? | Literatur adressiert PCIe-Ladezeit (HOBBIT) oder ARM (MatMoE) | Kostenmodell unten mit gemessenen Hit-Raten; dann `--tail-skip` (rangbasiert, PolyStrata) vs. Q2-Fake-Quant bei gleichem Byte-Budget |
| O3 | Erreicht ein nested Bit-Plane-Dot (2+2) auf **AVX2/DDR4** Q2_K-Zeit im Base-Pfad und Q4_K-Zeit im Voll-Pfad? | MatMoE: ARM-LUT, Any-Precision: GPU; unsere Residual-Messung Q4+Q2 (29,2 ms) verlor | Mikrobenchmark im tt.cpp-Stil, kein Engine-Umbau |
| O4 | Cache-Bias × Präzision × CPU/GPU-Split gemeinsam unter KL-Budget auf 8 GB / PCIe 3 | Skliar: Phone-CPU, nur Bias; PolyStrata: nur Bias | Phase C4 (`--cache-bias` 0/0,25/0,5 mit KLD + tool-test) liefert die erste Achse |

## Kostenmodell (Entwurf, zu kalibrieren)

Pro Token und MoE-Layer ℓ, ausgewählte Experten E_ℓ (8), residente Menge R:

    t_ℓ = max( t_GPU(E_ℓ ∩ R) ,  t_CPU(E_ℓ \ R, p) ) + t_sync
    t_CPU ≈ Σ_{e ∉ R} bytes(e, p_e) / BW_CPU_eff        (p_e = Präzision des Experten e)
    Qualität: ΔKL ≈ Σ_e f(signal_e, p_e)                   (f aus O1 zu schätzen)
    min Σ_ℓ t_ℓ   unter   E[ΔKL] ≤ ε   (und Tail-Bedingung p99-KL ≤ ε99)

Mit Phase-A-Zahlen [M/R]: RustingStrata Hit-Rate 47,5 % → ~52 % der 586 MB/Token = ~305 MB/Token aus dem CPU-RAM; Worker busy 11,3 ms/Token
(→ effektiv ~27 GB/s). PolyStrata ≈ 30 % CPU-Anteil im KLD-Lauf. **Folgerung:** Eine Präzisionsabsenkung nur der CPU-seitigen Experten
spart bei ~50 % Hit-Rate höchstens die Hälfte der D1-Ersparnis; der kritische Pfad wird dann ggf. die GPU-Seite (max-Term). Der
Gewinn ist also kleiner als die naive Rechnung und hängt vom Gleichgewicht der beiden max-Terme ab. Das ist messbar (B3: Worker busy vs. GPU-Zeit).

## Reihenfolge (Vorschlag)

1. Phase C auf PolyStrata (Tail-Skip, Skip-Weight, Cache-Bias) mit **unserem** KLD-Harness + tool-test → liefert die empirische Skip/Bias-Front.
2. O1 offline (keine Engine-Änderung): entscheidet, ob ein Signal besser ist als Rang (der von PolyStrata genutzt wird).
3. O3 Mikrobenchmark: entscheidet, ob D2 auf x86 überhaupt physikalisch etwas bringen kann.
4. Erst wenn 2 und 3 positiv: Prototyp in der Forschungsplattform (siehe (interne Notiz, nicht veröffentlicht)), nicht in llama.cpp.
5. DPA-MoE-Volltext lesen, bevor O1/O2 als offen gelten.
