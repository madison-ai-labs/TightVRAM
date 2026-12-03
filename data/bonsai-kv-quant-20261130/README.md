# Bonsai: quantisierter KV-Cache (q8_0 / q4_0), Messung 2026-11-30

Messung ohne Profiländerung. Profile in /etc/llama-server/profiles/ unberührt, <internal-server> und <pi> nicht angefasst.
Build prism-43f31f400, Modell Ternary-Bonsai-2.5-27B-PTQ1_0 (bzw. -mtp), RTX 3070, GPU-Fenster 19:54 und 20:54 (Dienst coding wurde von der Box wiederhergestellt).

## Methode

- `kvsweep.py` (Teil 1) und `part2.py` (Teil 2) liefen auf der Box in `~/bench/bonsai-kv-quant-20261130/`, hier dieselben Dateien. Rohdaten: `results.jsonl`, `server-*.log`, `run.log`, `run2.log`, `tools-*`.
- Eigener llama-server auf Port 8091 mit den Profil-Flags (27b: `-ub 512`, mtp: `-ub 128 --spec-type draft-mtp`, jeweils `-ngl 99 -fa on -t 10 -b 2048 -np 1 --fit off --cache-ram 4096`, mmproj auf CPU) plus `-ctk T -ctv T -c N`.
- Schritt 0: `-ctk q8_0 -ctv q8_0 -fa on` wird akzeptiert, kein Abbruch, kein Fallback (Antwort ok). Das KV-Format steht nicht im Server-Log (zu knapp); belegt ist es über die VRAM-Steigung: q8_0 +280 MiB je 8k Token (~35 KiB/Token), q4_0 +304 MiB je 16k (~19 KiB/Token), f16 64 KiB/Token.
- VRAM-Spitze: nvidia-smi alle 0,3 s über Laden plus Anfrage. "Passt" = Rest (nutzbar 7840 MiB minus Spitze) >= 300 MiB. Nutzbar = used+free der Karte vor dem Start.
- Perf-Anfrage: Fülltext (Zufallsprosa, Seed fest) auf Kontext minus 600 Token, danach 200 Token Generierung (T 0,3, kein Denken, kein Prompt-Cache). Prefill und Decode kommen aus `timings` des Servers. Decode läuft also bei fast vollem Kontext, nicht bei leerem.
- Needle: Satz "the access code for locker 17 is CODE" bei Tiefe 10/50/90 % im Fülltext, je 2 Codes, Prompt = Kontext minus 400 Token, T 0, kein Denken. 6 Fragen je Konfig, richtig = Code in der Antwort.
- tool_calling: `~/bench/kontrolle-tools/tool-test.py` (a8f4ffd66d3c) wie 2026-11-29, 28 Szenarien x Seeds 42/43/44 = 84, Denken an, T aus der GGUF (1,0). Baseline f16 am selben Tag nachgemessen (`b27-f16-16k-QT`) plus 84/84 vom 2026-11-29.
- Die Spalte "Quality" ist ein zweiter Lauf desselben Setups (Tag `-Q`); VRAM-Spitze dort ist höher als im reinen Perf-Lauf (Needle-Anfragen füllen den Kontext voller, Tool-Test lädt mmproj-Pfade). Für "passt" gilt der niedrigere Rest von beiden.

## Ergebnis bonsai-27b (ub 512)

| KV | ctx | VRAM-Spitze MiB | Rest MiB | Prefill t/s | Decode t/s | tool_calling | Needle |
|---|---|---|---|---|---|---|---|
| f16 | 16k | 7047 (7105 im Q-Lauf) | 793 (735) | 877 | 49,0 | 84/84 (und 84/84 am 11-29) | 6/6 |
| q8_0 | 24k | 6845 | 995 | 830 | 42,7 | | |
| q8_0 | 32k | 7125 | 715 | 795 | 39,6 | | |
| q8_0 | 40k | 7405 (7457 im Q-Lauf) | 435 (383) | 762 | 36,7 | 83/84 | 6/6 |
| q4_0 | 48k | 6917 | 923 | 728 | 32,8 | | |
| q4_0 | 64k | 7221 (7291 im Q-Lauf) | 619 (549) | 680 | 28,9 | 82/84 | 6/6 |
| q4_0 | 80k | 7525 (7595 im Q-Lauf) | 315 (245) | 637 | 25,7 | 82/84 | 6/6 |

80k q4_0 fällt durch (245 MiB Rest im Q-Lauf). 96k nicht versucht (Hochrechnung ~0 MiB Rest).
Fehlschläge tool_calling: q8_0 40k: b4 Seed 43 ("Bestellung erfunden oder nicht nachgefragt"). q4_0 64k und 80k: dasselbe b4 Seed 43 und b7 Seed 44 ("ohne Bestätigung gelöscht"); die beiden q4_0-Läufe sind bit-gleich (gleiche Token-Zahl 18815), also deterministisch. f16 besteht in beiden Läufen alles. 1–2 Fehlschläge von 84 sind bei Seed-Sampling (T 1,0) und 3 Seeds kein belastbarer Beleg für Qualitätsverlust, aber b4 fiel bei beiden quantisierten Typen am selben Seed — Hinweis, kein Beweis.

## Ergebnis bonsai-27b-mtp (ub 128)

| KV | ctx | VRAM-Spitze MiB | Rest MiB | Prefill t/s | Decode t/s | Draft angenommen | tool_calling | Needle |
|---|---|---|---|---|---|---|---|---|
| q8_0 | 16k | 7081 | 759 | 766 | 87,2 | 116/166 (70 %) | | |
| q8_0 | 24k | 7389 (7459 im Q-Lauf) | 451 (381) | 742 | 80,2 (74,1) | 112/173 (65 %) | 84/84 | 6/6 |
| q8_0 | 28k | 7541 | 299 | 723 | 78,4 | | | |
| q4_0 | 32k | 7185 | 655 | 716 | 76,9 | 112/173 | | |
| q4_0 | 40k | 7365 (7457 im Q-Lauf) | 475 (383) | 688 | 73,4 (77,0) | 111/176 (63 %) | 84/84 | 6/6 |
| q4_0 | 48k | 7545 | 295 | 669 | 72,4 | | | |

Baseline f16 12k (Profil heute): 7271 MiB laut Profilkommentar, nicht neu gemessen. Draft-Annahme ändert sich mit KV-Typ nicht erkennbar (63–70 %).

## Schritt 3: -ngl 63

Funktioniert (f16, 16k, bonsai-27b): CPU-Kernel für PTQ1_0 existieren. Spitze 6887 MiB (-160 MiB gegenüber -ngl 99), Prefill 764 t/s, Decode 34,8 t/s (gegen 49 t/s). Nicht tiefer untersucht; Kosten ~30 % Decode für ~160 MiB.

## Einschränkungen

- Karte drosselte während der Läufe thermisch (SW-Thermal, ~79 C); Durchsatz ist nach unten verfälscht, die Reihenfolge der Konfigs bleibt aber vergleichbar. Decode fällt mit dem Kontext auch bei f16 stark (Attention über volle Länge), nicht nur durch Quantisierung; das ließ sich hier nicht trennen (kein f16 bei 24k+ möglich).
- Needle ist ein einfacher Test (ein Fakt, Zufallsprosa, kein Denken); er sagt nichts über Mehrfach-Retrieval oder Schlussfolgern über Kontext.
- tool_calling-Fälle sind kurz (weit unter 16k); sie prüfen, ob die KV-Quantisierung das Verhalten stört, nicht das Verhalten bei vollem Kontext.
- Nicht getestet: gemischte Typen (K q8_0 / V q4_0), Bildeingabe.

## Empfehlung

- bonsai-27b: `-ctk q8_0 -ctv q8_0 -c 40960` (Rest 383–435 MiB, 83/84, Needle 6/6). Wer mehr Luft will: `-c 32768` (715 MiB Rest). Für mehr Kontext: `-ctk q4_0 -ctv q4_0 -c 65536` (Rest 549–619 MiB, 82/84, Needle 6/6), mit leicht schlechterem tool_calling.
- bonsai-27b-mtp: `-ctk q8_0 -ctv q8_0 -c 24576` (Rest 381–451 MiB, 84/84, Needle 6/6, Decode ~74–80 t/s). Mehr Kontext: `-ctk q4_0 -ctv q4_0 -c 40960` (Rest 383–475 MiB, 84/84, Needle 6/6).
- Übrige Flags unverändert (`-ub 512` bzw. `-ub 128`, `-fa on`, `--spec-type draft-mtp`).
