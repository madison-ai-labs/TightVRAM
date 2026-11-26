# Phase G: Optimierungen, die nur eine Engine hat, und ob sie übertragbar sind (2026-11-26)

Grundlage: Code-Lesungen `phase-g-rs-decode-path.md` §5 und `phase-g-poly-decode-path.md` §5 [C], gemessene Zerlegung des
kritischen Pfads (P1 8K chat+code, gpu-Modus) und full-Modus [M]. „Hebel“ = obere Schranke aus dem gemessenen Anteil auf dem
kritischen Pfad, keine Vorhersage. Nichts davon ist umgesetzt oder gemessen übertragen (Auftrag: messen, nicht bauen).

Kritischer Pfad P1, ms/Token: Poly 12,96 = GDN 3,47 + transfer_only 2,43 + routed 2,11 + head 1,34 + attention 0,99 + shared 0,76 +
router 0,66 + gpu_idle 0,62 + … ; RS 13,37 = wait_cpu 3,47 + GDN 3,32 + routed 1,63 + head 1,33 + attention 0,90 + gpu_idle 0,82 +
transfer_only 0,72 + …

## Nur RustingStrata

| Optimierung | Wirkung gemessen | nach Poly übertragbar? Hebel dort |
|---|---|---|
| Ganzer Token als **ein** CUDA Graph (1 Launch/Token statt 121 Graphen + 281 Kernel) | Host-API 1,2 statt 11,4 ms/Token | technisch ja, nur mit Kartenrouting. Hebel klein: Poly gpu_idle + host_route = 0,69 ms (5 %) |
| GPU-Routing mit Spin-Mailbox statt Host-Sync je Layer (`moe_route`/`moe_combine`) | 17 µs Host-Block statt 9,1 ms | Poly hat das als `card_far_` (aus auf der Testmaschine, `phase-g-poly-decode-path.md` §6). Hebel ≤ 0,69 ms, denn der Host-Sync liegt fast nicht auf dem kritischen Pfad (H4a verfehlt) |
| CPU rechnet Misses parallel zur GPU (hybrid), keine Uploads je Miss | wait_cpu 3,47 ms, transfer_only 0,72 | Poly macht das Gegenteil (Upload, transfer_only 2,43 ms). Hebel ist der Tausch: σ ≈ 0,4 → Upload ≈ 21 µs gegen Miss auf der CPU ≈ 53 µs (RS). Für Poly *billiger* zu laden, solange PCIe nicht voll ist; kein klarer Gewinn in Richtung RS-Modell |
| Fusionen `rms_norm_rope`, `conv_silu`+L2, `moe_combine` mit Shared+Residuum | H4b: Nicht-Experten-Kernel beider Engines gleich (7,9 gegen 7,5 ms) | kein Hebel erkennbar |
| Threads = physische Kerne, Worker rechnet mit | RS 3,1 Kerne busy, IPC 0,88 | Poly spinnt mit 5,3 Kernen (IPC 0,46). Hebel für CPU-Nebenlast, nicht für die Token-Zeit |

## Nur PolyStrata

| Optimierung | Wirkung gemessen | nach RS übertragbar? Hebel dort |
|---|---|---|
| **Dynamischer KV (VMM, 4096-Zeilen-Schritte), Cache passt sich vor jedem Request an** | Phase F: Kapazität bei kurzen Kontexten unabhängig von `--ctx` | **größter Hebel:** RS 8K statt 128K +22–31 % (Phase F). Bei RS ohne Code über kleineres `--ctx`, bei langen echten Kontexten offen |
| `settle()` nach jedem Prefill (unbegrenzt tauschen), dann Zähler zurück | One-Shot ohne diesen Zustand ≈ kalter Server (14,6 gegen 12,2 ms, H4c) | RS tauscht träge (alle 16 Pos., ≤ 16 Swaps). Hebel unbekannt; bei P2 fallen RS-Treffer auf 70 % und die Misses steigen um 39/Token, davon ~29 vom Workload. Eine schnelle Anpassung an den Prompt zielt genau darauf [H] |
| **Asynchrone Swaps auf eigenem Stream** (`swap_st_`) | – | RS-Swaps laufen synchron auf dem Hauptstream: transfer_only 0,72 ms/Token (5 %) = obere Schranke |
| `vram_ahead`: Vermutung der Experten des nächsten Layers + Upload | 42 MB H2D/Token, transfer_only 2,43 ms | In RS würde das Uploads statt CPU-Rechnung bedeuten. Mit σ ≈ 0,4 kostet jeder Upload ~21 µs, also nur lohnend bei Trefferquote der Vermutung ≫ 40 %; nicht gemessen |
| Bis zu 32 gecachte Experten je Launch (`native_mmvq_slots`) | routed GPU Poly 2,11 gegen RS 1,63 ms bei mehr Treffern | kein Hebel für RS erkennbar (RS ist hier schon schneller je Treffer) |
| FDEC (Tensorcore-Decode-Attention ab 4096 Kontext) | P2: Poly 15,3 gegen RS 18,5 ms, Unterschied vor allem wait_cpu | Attention-Anteil RS 0,9 ms bei 8K; bei 32K nicht getrennt gemessen [offen] |

## Fazit

Bei kurzen Kontexten ist der Hebel nach RS die Kapazität (Phase F, schon gemessen). Im Decode-Ablauf sind es die asynchronen
Swaps (≤ 0,7 ms) und schnellere Anpassung an den Prompt (unbeziffert). Nach Poly ist im Ablauf wenig zu holen (≤ 0,7 ms). Polys
größter Einzelposten neben GDN ist transfer_only 2,4 ms, also die eigene Upload-Politik, nicht eine fehlende RS-Technik. GDN
(~3,4 ms) und Head (1,34 ms) sind in beiden Engines gleich und damit der gemeinsame Boden.
