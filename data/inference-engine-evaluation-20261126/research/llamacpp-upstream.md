# llama.cpp upstream: Stand 9c003a97a (2026-11-25) gegen unseren Build 45b6604b2

Gelesen am 2026-11-26 im blobless Klon `/tmp/iee-src/llama.cpp` (Worktree `/tmp/iee-src/llama-wt` auf 9c003a9). Nichts gebaut, nichts gestartet.
Kennzeichen: **[Code]** aus dem Quelltext bei 9c003a9, **[PR]** aus PR-Text oder Kommentar (extern, ungeprueft), **[Verm.]** Vermutung/Rechnung von mir.

## 0. Zusammenfassung (15 Zeilen)

1. 45b6604b2 (2026-11-05) liegt **vor** #30966 (e95426f16, 2026-11-08) und #31888 (cf34d3113, 2026-11-08); beide sind Nachfahren. 609 Commits dazwischen. [Code, git]
2. Der Base-Build hat den MoE-Cache schon (#29887, #30112, #30637 SLRU), aber **ohne** `--moe-cache-cpu-share`, ohne ClassLRU (#31233), ohne Scheduler-Prefetch der Aktivierungen. Unsere Messung "Cache = reiner Verlust" (BENCHMARKS.md, 0,07 % Treffer) war an diesem Stand. [Code, git]
3. #30966 fuegt hinzu: Teil der Cache-Misses laeuft auf der CPU aus den Host-Experten (statt Upload), parallel zur GPU, die die Treffer rechnet; dazu `scripts/moe-cache-tune.py`. Zuteilung per Anteil `F` mit Uebertrag, die Misses mit niedrigstem CRF gehen an die CPU. [Code]
4. Der Cache wirkt nur bei Batches bis 32 Token (Decode, Speculative). Prefill (ub 4096) nutzt ihn nur als D2D-Quelle fuer schon gecachte Experten, der Rest wird wie bisher hochgeladen. [Code]
5. Einschraenkungen: nur Layer, deren Experten **alle** auf einem Host-Weights-Buffer liegen (-ncmoe/-cmoe/-ot); CPU-Anteil nicht mit LoRA, Hadamard-gedrehten Experten, `weight_before_ffn`; keine Tensor-Parallelitaet; Pipeline-Parallelitaet aus. Hybrid-rekurrente Modelle sind **nicht** ausgeschlossen, qwen35moe/qwen3next rufen `build_moe_ffn`. [Code]
6. #31888 (3 Zeilen) ist allgemein, nicht Gemma-spezifisch im Code, wirkt aber nur, wenn der Router einen anderen Eingang liest als die Experten. Fuer Qwen3.6 laut PR-Text "keine Aenderung". [Code + PR]
7. Externe Zahlen zu Qwen3.6-35B-A3B (Q6_K_XL, `-cmoe`, 136 GB/s RAM, PCIe 3): 2080 Ti 11 GB 42 -> ~65 t/s, 5060 Ti 16 GB 44 -> ~61 t/s (gemessen, 6784 bzw. 8320 MiB Cache, Share 0.95). Die Maschinen haben 2,5-7x schnelleren RAM als wir. [PR]
8. **Unser Engpass ist der VRAM**: coding-pf hat ~0,4 GB frei, coding ~1 GB; der Tuner rechnet `free - used - 512` und bricht ohne Platz ab. Ein Cache ueber dem Tokenbedarf (608 MiB) braucht Platz, den nur kleinerer Kontext/ub schafft. [Code + eigene Messung]
9. Unser Prefetch-Patch (`patch-prefetch-port.diff`) **wendet sich nicht mehr an**: 2 von 7 Hunks scheitern (Hunk 3 und 4), weil `ggml_backend_sched_copy_input`/`compute_splits` umgebaut wurden. Port: kleiner Aufwand, Wechselwirkung mit Cache-Callback offen. [Code, patch --dry-run]
10. Upstream hat **kein** Gegenstueck zu `GGML_SCHED_PREFETCH_EXPERTS`: nur `ggml_backend_sched_prefetch_inputs` (Aktivierungen des naechsten Splits per D2H) und `sched_copy_experts` (nur die laut ids benutzten Experten hochladen, seit vor 45b6604b2). Offener Draft #21067 "allow prefetching tensor overrides" (am17an, seit 2026-03), Branch-PR #28414 geschlossen. [Code + gh]
11. MTP fuer Qwen3.6: Ja, `--spec-type draft-mtp`, qwen35moe laedt `nextn`-Tensoren, ctx_dft haengt am Ziel-Modell (kein `-md` noetig, wenn die GGUF die MTP-Tensoren enthaelt; sonst MTP-only-Datei per `-md`). Welche Unsloth-GGUF genau, ist hier nicht geprueft. [Code]
12. Seit Base fuer uns relevant: GDN replay statt rollback (#31669, hybride Modelle + Speculative), CUDA few-row MMQ fuer MUL_MAT_ID 2-24 Token (#31533, #32065), duplicate expert IDs (#32505), MTP-Hidden-States auf dem Device (#31927, +4-10 % Prefill laut PR). Nichts zu AVX2/CPU-Repack fuer x86 ausser VNNI Q2_0. [Code, git log]
13. `moe-cache-tune.py` startet **selbst** 6 llama-server (ephemerer Port, 127.0.0.1), je 2 Generierungen; Dauer: 6 Ladevorgaenge + Generierung (2048/512 Token) = Minuten, bei uns mit dio und 20 GB je Start eher 10-20 min [Verm.]. Der Dienst auf 8080 muss dafuer weg (VRAM). [Code]
14. Lizenz: MIT, "Copyright (c) 2023-2026 The ggml authors", plus `licenses/LICENSE-jsonhpp`. [Code]
15. Empfehlung [Verm.]: Der Cache lohnt auf unserer Hardware nur mit kleinerem Kontext/ub und Share ~0.9; als Kandidat testen, aber das Profil mit 128k/ub4096 und Prefetch-Patch bleibt der Referenzstand fuer Prefill.

## 1. Ahnenreihenfolge

[Code, git]
- `45b6604b2` = `45b6604b20f17b7d7638042306c0cd1b6af5999c`, 2026-11-05 17:47 +0100.
- `9c003a9` = `9c003a97ab34a69cc49243f9b02014038205ffae`, 2026-11-25 22:39 +0100 ("ui: open settings, ... sheets on phones").
- `git merge-base --is-ancestor 45b6604b2 9c003a9` -> ja. `git rev-list --count 45b6604b2..9c003a9` = **609**.
- Beide Cache-PRs sind Nachfahren von 45b6604b2 (`is-ancestor 45b6604b2 e95426f16` und `... cf34d3113` jeweils wahr; umgekehrt falsch):
  - #30966 -> `e95426f16`, gemergt 2026-11-07T16:20Z (Commitdatum 2026-11-08), +1169/-183 in 17 Dateien, Autor am17an.
  - #31888 -> `cf34d3113`, 2026-11-08, +3/-0 in `src/llama-graph.cpp`, Autor sanmai.
- Cache-Commits seit Base (alle nach 45b6604b2):
  `c4fb57969` #31233 ClassLRU (2026-11-06), `e95426f16` #30966, `a2b301831` #31497 (kein Cache fuer das Draft-Modell), `cf34d3113` #31888,
  `3bce8bd50` #32100 (Prefetch nur Ergebnisse frueherer Splits), `951d465f5` #32157 (Refactor in `llama-moe-cache.cpp`), `4c4a0f0a4` #32636 (Graphknoten reservieren),
  `5bacb7c86` #32807 (alle Experten eines von mehreren Knoten geteilten Host-Gewichts kopieren; Korruption bei Inkling-2-Loop, fuer Qwen nicht einschlaegig [Verm.]).
- Stand im Base [Code, `git show 45b6604b2:...`]: `src/llama-moe-cache.cpp` existiert, `docs/moe-cache.md` nicht; `sched_copy_experts` (nur benutzte Experten, Cache-D2D) und `callback_copy` im Scheduler sind schon da; `prefetch` kommt in `ggml-backend.cpp` nicht vor.

## 2. Was #30966 und #31888 implementieren

### 2.1 Argumente und Semantik [Code: common/arg.cpp:2751-2771, docs/moe-cache.md]
- `--moe-cache-mib N` (env `LLAMA_ARG_MOE_CACHE_MIB`, Default 0 = aus): Cachegroesse in MiB, bei mehreren GPUs nach `--tensor-split` bzw. freiem Speicher geteilt. Intern: Banks pro Gruppe gleich geformter Layer; Slots = so viele, wie in `budget` passen (`alloc_size` = je Expertentensor `nb[2]*(n_slots + n_zero + 1)` auf Alignment). Mindestens `n_expert_used` Slots, sonst "budget is too small ... not cached"; unter einem Token-Bedarf gar kein Cache.
- `--moe-cache-cpu-share F` (0..1, Default 0; `NaN` nicht abgefangen, siehe Bot-Review): Anteil der Misses, die die CPU aus den Host-Experten rechnet, **erst wenn der Cache voll ist** (`g.lru.n_filled == g.lru.n_slots`). Davor wird jeder Miss hochgeladen, der Cache fuellt sich also genauso schnell wie ohne Share.
- Log beim Start (INFO): `llama_moe_cache: <buft> MoE cache size = X MiB for Y MiB of host experts, Z% of the misses on the CPU` und je Gruppe `N layers, <typ>: S slots (p%, t tokens worth)`. "tokens worth" = Slots/(Layer*n_expert_used): unter 1.0 kann kein Token vollstaendig aus dem Cache laufen.

### 2.2 Zuteilung Miss -> CPU oder Upload [Code: moe_cache_lru::plan, impl::copy]
- Pro MoE-Layer und ubatch liest der Callback die gewaehlten Experten (D2H der `ids`, danach `ggml_backend_synchronize(backend)`), ruft `plan()`.
- `plan()`: distinct Experten sammeln; CRF aller gewaehlten aktualisieren; Treffer in ihre Klasse hochstufen; Rest = Misses.
- Anzahl CPU-Misses: `share_q = round(F*65536)` (Ganzzahl), pro Layer ein Uebertrag `cpu_acc` (Bruchteil in 1/65536), `n_cpu(n_miss) = (n_miss*share_q + cpu_acc) >> 16`. Der Uebertrag haelt den Anteil im Mittel auch bei wenigen Misses; F=1.0 schickt alle Misses zur CPU (dann gelangen keine neuen Experten mehr in den Cache, ausser bei Zero-Slot-Ueberlauf) [Verm. aus Code].
- Welche Misses zur CPU gehen: nach CRF aufsteigend sortiert, die **niedrigsten** CRF zuerst ("a miss that keeps being used gains CRF and enters the cache"). Pro Token gibt es `n_zero = min(n_expert_used, 64)` Zero-Slots hinter dem Cache; ein CPU-Miss belegt je Token einen davon, wer keinen findet, wird doch gecacht.
- Die uebrigen Misses: `victim()` waehlt Slots, Upload `tensor_set_async` pro Expert, zusammenhaengende Experten/Slots in einem Aufruf.
- Mechanik des CPU-Teils: das Modell bekommt zwei Expertenpfade, der Cache-Pfad liest `slots` (CPU-Misses zeigen auf Zero-Slots, rechnen 0), der CPU-Pfad liest `cpu_ids` (-1 fuer alle anderen, `MUL_MAT_ID` mit negativer id = Nullzeile auf der CPU, neue Semantik in `ggml.h`/`ggml-cpu`/`repack.cpp`); Summe per `ggml_add` (`build_experts`).

### 2.3 CRF-Platzierung [Code: moe_cache_lru; PR #31233 Text]
- ClassLRU: 8 LRU-Listen (Klassen 0-7). CRF = `alt*2^(-Delta_Token/128) + 1` (Halbwertszeit 128 Decode-Token je Layer, `crf_half_life=128`). Klasse = `floor(log2(CRF))`, max 7. CRF bleibt ueber Evictions erhalten.
- Opfer: leerer Slot, sonst unter den aeltesten Slots jeder Klasse der mit groesstem `age/2^klasse`. Experten, die der laufende `plan()` braucht, werden nie verdraengt. Ein Cache pro Gruppe gleich geformter Layer (bei uns 1 Gruppe ueber 40 Layer) mit gemeinsamer LRU.
- Batches > 32 Token fassen CRF/Cache nicht an (Prefill ueberspringt die Statistik). [PR #31233: +6 % Decode gegen SLRU auf QFN, +7 % GLM, 8 % weniger Uploads; Belady-Grenze 93,8 % Treffer gegen 87,6 %]

### 2.4 Warmup [Code]
- Kein eigener Warmup-Schritt. Der Cache startet leer (`slot_map` = "nicht gecacht"), jeder Miss wird hochgeladen, bis alle Slots belegt sind; erst dann greift der CPU-Share. Ein Tuner-Lauf nutzt eine Generierung vorab als Aufwaermphase: im Tuner werden die ersten 50 % der aufgezeichneten Token bei der Vorhersage uebersprungen (`skip = trace_tokens // 2`).

### 2.5 CPU/GPU-Ueberlappung [Code: llama-moe-cache.cpp, ggml-backend.cpp, llama-graph.cpp]
- Keine eigenen Threads und keine zweite CUDA-Stream-Instanz. Alles laeuft ueber den Scheduler: je MoE-Layer Split A (GPU: Attention, Router) -> Split B (Lookup `get_rows` auf der Slot-Map; die Slot-Map ist ein Host-Gewicht, deshalb beginnt hier ein neuer Split und der Copy-Callback laeuft) -> Split C (GPU: Experten-Matmuls auf den Banks) -> Split D (CPU: `MUL_MAT_ID` auf den Host-Experten mit `cpu_ids`).
- `build_experts` expandiert den Cache-Pfad zuerst, damit die GPU rechnet, waehrend die CPU ihren Teil rechnet (async Launch auf der GPU, CPU-Split auf dem CPU-Threadpool).
- `ggml_backend_sched_prefetch_inputs` (neu in #30966, in #32100 auf Ergebnisse frueherer Splits begrenzt): vor dem GPU-Split wird der Eingang des folgenden CPU-Splits per `tensor_get_async` nach Host kopiert und mit einem Event (`prefetch_events`) markiert, der CPU-Split wartet nur auf diese Kopie statt auf den GPU-Split. Das ist der Teil, der CPU und GPU ueberlappen laesst.
- Synchronisation: je Layer ein `ggml_backend_synchronize` fuer das D2H der `ids` (CPU wartet auf Split A), Uploads und Slot-Map per `tensor_set_async` auf demselben Stream wie die Rechnung (Reihenfolge durch den Stream) [Verm.: der Upload kann deshalb nicht hinter dem Matmul desselben Layers verschwinden]. Das Ergebnis des CPU-Teils wird async hochgeladen und vom Lookup des naechsten Layers abgeschlossen.
- #31888: `cur` wird vor dem Lookup in den Graphen expandiert, sonst berechnet der Lookup-Split `ffn_norm_2` und der CPU-Split wartet je Layer auf die GPU (Gemma 4: Router liest einen eigenen Eingang).

### 2.6 Logs und Metriken [Code: log_stats, `~impl`]
- Nur **beim Beenden** (Destruktor), INFO-Level (Tuner startet mit `-lv 4`):
  `llama_moe_cache: ubatch <= 8: hits = H, misses = M (C on the CPU), hit rate = P%, uploaded = U MiB`,
  dieselbe Zeile fuer `ubatch  > 8` (Batches 9-32) und `llama_moe_cache: large batches: N experts copied from the cache, X MiB`.
- Kein laufender Zaehler im Server, keine Prometheus-Metrik. `LLAMA_MOE_CACHE_TRACE=<pfad>` schreibt das Routing aller Lookups binaer (Format "MCT1") fuer den Simulator.
- "hit rate" zaehlt distinct Experten je Layer und ubatch, nicht Tokens.

### 2.7 Einschraenkungen [Code]
- Backends: nur GPU/iGPU-Devices (`GGML_BACKEND_DEVICE_TYPE_GPU/IGPU`), sonst `MoE cache requires a GPU backend`. CUDA ist getestet (PR-Autoren), Vulkan siehe #32100 (Fallback, wenn das Device den gecachten `MUL_MAT_ID` nicht kann).
- Nicht mit `--split-mode tensor`; Pipeline-Parallelitaet wird bei aktivem Cache abgeschaltet.
- Layer werden nur gecacht, wenn **alle** ihre Expertentensoren auf einem Host-Weights-Buffer liegen (`-cmoe`, `-ncmoe`, `-ot`); mit `-ncmoe 40` bei 40 Layern sind das alle.
- Batchgroesse: Lookup nur bei `n_tokens <= 32` (`max_batch`) und wenn `min(n_tokens*n_used, n_expert)` in die Slots passt. Groessere Batches (Prefill, ub 4096): kein Lookup, aber `copy_experts` kopiert bereits gecachte Experten D2D ins Staging statt per PCIe. Cache-Eintraege werden vom Prefill nicht verdraengt.
- CPU-Anteil entfaellt je Layer bei: `weight_before_ffn`, aktiven LoRAs, Hadamard-gedrehten Experten; ausserdem wenn ein GPU-Device den `MUL_MAT_ID` mit dieser Batchgroesse selbst offloaden wuerde (`ggml_backend_offload_op`, CUDA: Batch >= `op_offload_min_batch_size`, also nur <32 Token wie oben).
- Draft-Kontexte: Cache nur fuer das Zielmodell (#31497, `common/speculative.cpp: result.moe_cache_size = 0`).
- `graph_max_nodes` +32*n_layer bei aktivem Cache (#32636).
- Mmap vs. dio: Host-Experten werden mit `-lm none|mlock|dio` gepinnt, nicht bei mmap (Default). Laut Doku bringt der CPU-Share bei gepinnten Experten oft weniger, weil die GPU dann mit voller Linkgeschwindigkeit hochlaedt. [Code: docs/moe-cache.md] -- Das trifft **uns**: `coding-pf` nutzt dio.
- Hybrid-rekurrent: im Cache-Code kein Ausschluss; `qwen35moe.cpp:472/641` und `qwen3next.cpp:554/738` rufen `build_moe_ffn`. Der Cache wirkt nur auf die MoE-FFN, nicht auf GDN-Zustaende. `test-llama-archs` testet Cache-Konfigurationen (ohne CPU-Share, grep `cpu_share` in `tests/` = leer) [Code]; auf CUDA mit Qwen3.6 fehlt uns jeder Nachweis, dass Qwen3.6 + CPU-Share ausgabegleich ist (PR-Autor Qwen3.8-Flash-Next).

### 2.8 Ergebnisse der PRs (extern, ungeprueft) [PR]
- #30966 Beschreibung (Desktop des Autors, Qwen3.8-Flash-Next IQ4_NL, 64,8 GiB Experten, `-cmoe -t 8 -c 128000`, CUDA 92,6 GiB frei = nicht unser Kartentyp): Upload 9,6 GiB/s, CPU-Experten 48,7 GiB/s; Tuner empfahl 24000 MiB Cache, Share 0, 83 t/s; 6464 MiB: Share 0 24,2 t/s, Share 0.95 47,6 t/s; 19392 MiB: 65,5 / 54,1 t/s.
- Kommentar pwilkin: R9700 + RAM, Qwen3.8 Next IQ3_XXS ~10 % Decode.
- satoyon: RTX 3090 24 GB, Ryzen 9 5950X, Qwen3.8-Flash-Next UD-IQ4_XS, `-cmoe -t 20`: Upload 8,9 GiB/s, CPU 30,1 GiB/s (**unser Verhaeltnis 3-4x**), 8192 MiB Cache: Share 0 27,2 t/s, Share 0.9 vorhergesagt 36,1 t/s. Mit `--load-mode dio` 5632 MiB Share 0 schon 32,1 t/s, Share 0.5 35,9, Share 0.95 33,4 (dio hilft dem Upload, Share bringt wenig). Abbruch bei dio + 8192 MiB: VRAM-Ueberlauf (cudaMalloc OOM, danach cublasGemmEx-Fehler).
- MichaelDietzel: **Qwen3.6-35B-A3B UD-Q6_K_XL**, `-cmoe -c 32768 -np 1 -t 22 --load-mode none`; 2080 Ti 11 GB (Upload 11,6, CPU 84,7 GiB/s): Baseline `-cmoe` ohne Cache 42,1 t/s; 6784 MiB Share 0.95 gemessen 64,5 t/s (Share 0: 50,2); Tuner-Empfehlung 66,7 t/s (Share 0.9). 5060 Ti 16 GB (Upload 6,5, CPU 75,1 GiB/s): Baseline 44,2 t/s; 8320 MiB Share 0.95 61,1 t/s, Empfehlung 11840 MiB / 0.9 ~73,7 t/s. Kleine Caches mit Share 0 sind **langsamer** als ohne Cache (23,5 und 18,7 t/s).
- #31888 (Gemma 4 26B-A4B UD-IQ4_NL, RTX 5090, `-cmoe -b 1024 -ub 1024`): mmap 2x-Cache (1340 MB) Share 0.95: 60,7 -> 65,5 t/s; 4x (2650 MB) 84,8 -> 92,7 t/s; `-lm none` 4x Share 0.95 86,9 -> 93,2 t/s; ohne Cache und volle GPU unveraendert (264,8 vs 264,6 t/s tg128). Gemeldet "+7-9 % TG".
- #31233: Treffer ClassLRU 87,6 % gegen SLRU 86,5 %, Belady 93,8 % (QFN, Cache 15 GB).
- Alle Zahlen: Karten mit >= 11 GB, RAM-Bandbreite >= 30 GiB/s, meist >= 75 GiB/s. Keine 8-GB-Karte, kein DDR4-3000 mit 10 Kernen, kein `-ub 4096`/128k Kontext. [PR]

### 2.9 `scripts/moe-cache-tune.py` [Code, 636 Zeilen]
- Aufruf: `python3 scripts/moe-cache-tune.py [--max-mib N] [--out DIR] [--markdown] -- llama-server -m model.gguf <eigene Args>`; **eigene Args muessen die Expertenplatzierung enthalten** (sonst "no MoE cache: the experts must be in host memory").
- Startet den Server **selbst**: haengt `--host 127.0.0.1 --port <freier Port> -lv 4 --moe-cache-mib X --moe-cache-cpu-share S` an (ein eigenes `--port` in der Kommandozeile wird dadurch ueberschrieben [Verm.: letztes Argument gewinnt]); setzt `LLAMA_MOE_CACHE_TRACE`. Beendet per SIGINT, wartet 120 s, killt dann.
- Ablauf: (0) bei mmap/auto das Modell einmal lesen. (1) Lauf 1: Cache = 10 % der Experten, Share 0, 2048 Token; Log liefert freien VRAM + belegte Buffer -> `room = free - used - 512`. (2) Laeufe 2-6: klein x {0.5, 0.95}, gross (30 % der Experten oder `room`, je nach `--max-mib`) x {0, 0.5, 0.95}, je 512 Token, jede Messung 2 Generierungen (`/completion`, `ignore_eos`, Temp 0.8, `cache_prompt: false`), Wiederholung bei auffaellig langsamer zweiter Generierung. (3) Aus den 6 Zeitmessungen Fit eines Zeitmodells (Upload-GiB/s, CPU-GiB/s, CPU-Teil ms, Ueberlappung ms/GiB, Rest je Token), Pruefung "fit within <10 %", sonst Abbruch ("machine busy?"). (4) Replay der aufgezeichneten Routing-Spur durch eine Python-Kopie der Cache-Logik fuer weitere Groessen und Shares {0, 0.5, 0.8, 0.9, 0.95, 0.98}. (5) Empfehlung = groesster Cache, niedrigster Share innerhalb 5 % des Besten.
- Dauer: PR-Text "a few minutes, mostly model loading". Bei uns 6 Server-Starts mit dio (laut INFERENZSERVER.md 14 s Laden mit dio, bei kaltem Cache laenger) + 2*2048 und 5*2*512 Token bei 20-40 t/s -> grob 8-15 min [Verm.]. Ergebnisse werden in `--out` (Default `moe-cache-tune/` im aktuellen Verzeichnis) wiederverwendet, solange der Befehl gleich bleibt.
- Grenzen [Code + PR-Kommentar]: Mit `--mmproj` zaehlt der Tuner den Vision-Speicher nicht in `used` (Absturz moeglich); wenn `cap >= full` empfiehlt er, `-cmoe` wegzulassen; bei nicht genug Platz: "no room on <dev> for a cache larger than N MiB".
- Voraussetzung Python 3 ohne Zusatzpakete (nur Standardbibliothek). [Code]

## 3. #31888: Gemma-spezifisch oder allgemein?

[Code: src/llama-graph.cpp, `build_moe_ffn`; PR-Text]
- Aenderung: 3 Zeilen, die `cur` (Experteneingang) vor dem Lookup in den Graphen expandieren. Das gilt im Code fuer **jedes** Modell, das `build_moe_ffn` mit Cache benutzt.
- Wirkung: nur dort, wo der Router seinen eigenen Eingang liest und `cur` (Experteneingang) erst spaeter im Graphen entsteht (PR-Text: Gemma 4 `ffn_norm_2`; im Code-Kommentar/PR als aehnlich genannt: Muse Spark, Nemotron-H latent, Kimi K3/K3.1). Bei Modellen, deren Router `cur` direkt liest (Qwen), steht `cur` beim Expandieren von `weights` schon im Graphen, die Split-Reihenfolge bleibt gleich (PR: "No performance changes on QFN", mit `GGML_SCHED_DEBUG=2` geprueft).
- Fuer Qwen3.6-35B-A3B: **kein erwarteter Effekt** (Sicherheit mittel: ich habe `qwen35moe.cpp` nicht Zeile fuer Zeile gegen die Splitreihenfolge geprueft).

## 4. Weitere Aenderungen seit 45b6604b2 (609 Commits, Grep auf Betreff) [Code, git log]

- **Qwen/hybrid**: `4df3f2959` #32393 qwen3next Output-Projection-Skalierung; `4b69c79cc` #32660 CUDA GDN supports_op; `d35dc4d9e` #31669 **GDN replay statt rollback** (alle Backends, CUDA dabei; laut PR bis -91 % Speicher des rekurrenten Zustands bei n_rs_seq 15; Geschwindigkeitstabelle im Text leer); `0a7675746` #31913 NaN im rekurrenten Zustand; `52975342f` #32434 Slot-Scheduling mit LoRA/rekurrent; `19bc41dbb` #32669 `.scale`-Tensoren automatisch; `3ba1ce0e2` Qwen3.5-Tensoren beim Konvertieren mergen; `51a77c4f2` EAGLE-3 fuer qwen3vl.
- **Speculative/MTP**: `a8fad21e9` #31927 Hidden-States des Ziels auf dem Device (laut PR +4-10 % Prefill); `32bdc3a89` DFlash-Refactor; neue Typen `draft-dflash/-dflash2/-dspark/-lilicorr`, `ngram-*` (Liste in `docs/speculative.md`). `a2b301831` Cache nicht fuers Draft-Modell.
- **MoE allgemein**: `bba840882` #29539 `LLAMA_MOE_RANDOM_ROUTING=1` (Benchmark-only); `5d4c8eeb2` #32067 leere MoE-Kacheln im MMQ-Stream-k ueberspringen; `398f00d65` V100.
- **CUDA, sm_86-relevant**: `0fb8f1577` #31533 few-row MMQ fuer 2-24 Spalten (Ampere+, Q4_K u. a.), `8777c0c83` #32065 das fuer `MUL_MAT_ID` (PR: 5090 +0-8 %, Spark +2-22 %; keine Ampere-Zahl), `b94959a64` #32505 doppelte Experten-IDs (neuer mmid-Helferkernel, schneller laut PR, RTX 3090 +1-5 % bei granitemoe), `9fbe30c2a`, `46f4da217` Zero-Block-Fix, `922cff91e`/`03ec5b432` Fusionen RMS_NORM/NORM, `94a1e4b72` FA-Laden refaktoriert (#32901), `4c92c5bfb`/`e96417565` Softmax, `2cbfc3cf3` FP16/BF16-Akkumulation je SKU. Unser Profil nutzt `-fa on`; ob eine davon auf der 3070 mehr als Rauschen bringt, ist nicht gemessen. [Verm.]
- **CPU**: `ff6b8d176` #32514 alle Threads fuer grosses GET_ROWS; `7f24aacde` FA-V in F32 (CPU); `b54752df4` x86 VNNI Q2_0. **Nichts Neues zu AVX2-Repack fuer Q4_K** (Grep auf repack/avx/x86). Wichtig: CPU-`MUL_MAT_ID` bekommt die Semantik "negative id = Nullzeile" (`ggml-cpu.c`, `repack.cpp`).
- **Load-Mode/dio**: kein Commit zu `-lm dio` im Zeitraum (Grep `load-mode|dio|direct.io`); nur `58e38bdf6` iGPU-Lazy-Mode. `-lm none|mmap|mlock|mmap+mlock|dio` existiert unveraendert (`common/arg.cpp:2666`).
- **Prefetch von Experten**: kein Commit ausser `3bce8bd50`. Grep `PREFETCH_EXPERTS` im Baum: leer. Offen: Draft **#21067** "ggml: allow prefetching tensor overrides" (am17an, zuletzt aktualisiert 2026-10-22); #28414 (Port von `fable5/prefetch-experts`) geschlossen; Issue #25859 geschlossen. Die in `sched_copy_experts` vorhandene Logik laedt nur die laut `ids` benutzten Experten (mit Sync auf das D2H der ids), das ist das **Gegenteil** unseres Ansatzes (ganze Tensoren ohne ids-Sync). [Code + gh]
- **MTP fuer Qwen3.6**: `src/models/qwen35moe.cpp:39-136` laedt NextN/MTP-Tensoren (`blk.<n_layer>.nextn.*`, eigener Block mit eigenen Experten); `conversion/qwen.py:340-376` mappt `mtp.*` aus dem HF-Checkpoint, `add_nextn_predict_layers`; `--no-mtp` entfernt, `--mtp` exportiert nur den Kopf (MTP-only-Datei). Laufzeit: `--spec-type draft-mtp` (setzt `load_mtp`, `common/common.cpp:1725`); ohne `-md` wird der Draft-Kontext (`LLAMA_CONTEXT_TYPE_MTP`) gegen das Zielmodell gebaut, mit `-md <mtp.gguf>` aus einer separaten MTP-Datei; `-hf` laedt einen `mtp-`-Sidecar (`download.cpp:698`). Weitere Flags: `--spec-draft-n-max N`, `--spec-draft-n-min`, `--spec-draft-p-min`, `--spec-draft-backend-sampling`. `-ncmoe N` erfasst nur die Layer 0..N-1 (`llm_add_n_cpu_ffn_overrides`: `for i < n`), die Experten des MTP-Blocks (Layer 40) lagen dann auf der GPU [Verm.: ~1/40 der Experten, ~0,5 GB; mit `-cmoe` oder `-ot` regex waeren sie auf der CPU]. **Welche Unsloth-GGUF** (`Qwen3.6-35B-A3B-MTP-GGUF` laut unserer INFERENZSERVER.md) die Tensoren in der Hauptdatei oder als Sidecar liefert, ist nicht geprueft.

## 5. Unser Prefetch-Patch auf 9c003a9

[Code, Worktree `/tmp/iee-src/llama-wt` auf 9c003a9, nur `git apply --check` / `patch --dry-run`]
- `git apply --check patch-prefetch-port.diff` -> **schlaegt fehl** (`ggml/src/ggml-backend.cpp:2080`). `patch -p1 --dry-run`: **2 von 7 Hunks** scheitern, Hunks 1, 2 (Makro, Struct-Felder; Offset +11/+12) sowie 5-7 (Init, Free, Synchronize) passen.
- Hunk 3 (Einfuegen der Prefetch-Funktionen nach `ggml_backend_sched_is_host_weight`): der Kontext ist weg, `ggml_backend_sched_copy_input` liefert jetzt `bool` und enthaelt Prefetch-Abgleich, `fast_async_host_input`, Callback fuer Host-Gewichte.
- Hunk 4 (`compute_splits`, Schleife ueber Host-Gewichte): umgebaut. Upstream kopiert jetzt erst alle Nicht-Gewichts-Inputs, ruft `ggml_backend_sched_prefetch_inputs`, kopiert dann die Host-Gewichte (mit `host_read_pending`-Sync). Upstream hat inzwischen eigene Felder `prefetch_events`, `prefetched[]`, `prefetch_split`, `prefetch_backend_id` (Hunk 2 passt textlich, die Namen kollidieren nicht wortgleich mit unseren `prefetch_backend/slots/ready/free/used/cur`, beide Mechanismen koexistieren aber in `compute_splits`) [Verm.].
- Wechselwirkung [Verm.]: Der Copy-Callback (`sched_copy_experts` und der MoE-Cache) laeuft in `copy_input` fuer Host-Gewichte. Unser Port ueberspringt `copy_input` fuer das erste Host-Gewicht einer MUL_MAT_ID-Split, wenn ein Slot frei ist; damit entfaellt auch `copy_experts` (D2D-Kopie aus dem Cache). Bei `--moe-cache-mib 0` kein Problem; bei aktivem Cache muss man Prefetch fuer Splits mit Cache-Treffern ausschalten oder den Callback aufrufen.
- Aufwand fuer einen Port: Hunk 3 und 4 neu auf die neue Struktur schreiben, ~1-2 h plus Messung [Verm.].

## 6. Build-Rezept und Startkommandos (nicht ausgefuehrt)

### 6.1 Isolierter Bau auf der Testmaschine [Code + BENCHMARKS.md Zeile 14]
Abhaengigkeiten wie fuer unseren Build: cmake >= 3.18 (CUDA), `nvidia-cuda-toolkit` (nvcc 12.4, Host-Compiler g++-13 wegen gcc 15.2 als System-gcc), `libcurl4-openssl-dev` oder `-DLLAMA_CURL=OFF`/aktuelle Option pruefen (Kommando unten laesst HF-Downloads weg), `python3` fuer den Tuner. Eigener Pfad, nicht `/opt/llama.cpp/current`:
```
git clone <upstream> ~/src/llama.cpp-up && git -C ~/src/llama.cpp-up checkout 9c003a97ab34a69cc49243f9b02014038205ffae
cd ~/src/llama.cpp-up
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build -j8 --target llama-server llama-bench llama-cli
```
`GGML_NATIVE` ist Standard AN ausser bei Cross-Builds (`ggml/CMakeLists.txt:106-109`); der i9-10850K hat AVX2, kein AVX-512 (nativ passend). `CMAKE_CUDA_ARCHITECTURES` ist ohne Angabe eine Liste inkl. `86-real` (`ggml-cuda/CMakeLists.txt:48`), `=86` verkuerzt die Bauzeit. Die Option `LLAMA_CURL` habe ich nicht gegen `CMakeLists.txt` geprueft [Verm.]; bei Fehler weglassen. Neuere CCCL (CUB TopK >= 3.4.3) nur optional (`docs/build.md:201`).

### 6.2 (a) Kontrolle ohne Hybrid-Cache, aequivalent zu `coding-pf` ohne Patch (= `coding-dio`)
Argumente aus `data/prefill-ueberlappung-20261125/lauf.sh` und INFERENZSERVER.md; Port 8090, GPU-Claim vorher setzen und den Dienst auf 8080 stoppen (VRAM):
```
B=~/src/llama.cpp-up/build/bin
$B/llama-server -m /path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --cache-ram 4096 \
  -lm dio --fit off --host 127.0.0.1 --port 8090
```
- `--moe-cache-mib` bleibt unangetastet (Default 0). Der Upstream-Build ohne Prefetch-Patch entspricht `coding-dio` (kein `GGML_SCHED_PREFETCH_EXPERTS`), nicht `coding-pf`. `--cache-ram` und `--fit off` sind meine Annahme aus der Profilbeschreibung (die `.env` selbst habe ich nicht gelesen); `--mmproj`/`--no-mmproj-offload` fuer Bildtests ergaenzen.
- Vergleichsmessung Prefill: `llama-bench` mit denselben Argumenten (`-p 4096,16384,65536 -n 0 -r 3`) wie in `lauf.sh`; tg: `-n 128`.

### 6.3 (b) Hybrid-Cache, Startwerte
Der VRAM bestimmt alles: coding hat 7,0 GB belegt, coding-pf ~7,8 GB von 8 GB, Tokenbedarf 608 MiB (eigene Messung am Base-Build, BENCHMARKS.md), und Kosten der Karte (Cache + CUDA-Kontext + Compute-Buffer bei ub 4096). Mit 128k/ub 4096 gibt es **keinen Platz** fuer einen Cache, der den Tokenbedarf uebersteigt. Deshalb zwei Varianten:
```
# b1: gleiches Profil, nur Cache + Share (zeigt, ob 256-512 MiB ueberhaupt starten; erwartet: kaum Treffer, nach alter Messung Verlust) 
$B/llama-server <wie (a)> --moe-cache-mib 512 --moe-cache-cpu-share 0.9
# b2: Platz schaffen: kleinerer Kontext und ub (aendert auch Prefill, getrennt bewerten)
$B/llama-server -m ...gguf -ngl 99 -ncmoe 40 -fa on -t 10 -b 1024 -ub 1024 -c 32768 -np 1 \
  -lm dio --fit off --host 127.0.0.1 --port 8090 --moe-cache-mib 2048 --moe-cache-cpu-share 0.9
```
Begruendung der Startwerte [Verm.]: Cache >= 2-3 "tokens worth" (je ~608 MiB) fuer nennenswerte Treffer; Share 0.9 nach den externen Tunern (0.9 bei allen drei Maschinen mit Verhaeltnis CPU/Upload >= 3,4); bei uns ist das Verhaeltnis (DDR4-3000 Dual-Channel, 10 Kerne AVX2 gegen PCIe 3.0 x16 ~12 GB/s) eher 2-3x, also vermutlich ein niedrigerer optimaler Share (0.5-0.8), das muss der Tuner entscheiden. Fuer b2 gilt: KV bei 32k statt 128k und ub 1024 statt 4096 sparen nach Modell-Architektur grob 2 GB [Verm., nicht aus dem GGUF gelesen]. Die Hit-Rate steht erst im Log nach dem Beenden (`-lv 4`). Kleine Caches mit Share 0 waren in den externen Tunern langsamer als gar kein Cache; **Cache nie ohne Share 0.5+ testen**.

### 6.4 (c) Tuner
```
cd ~/src/llama.cpp-up
python3 scripts/moe-cache-tune.py --out ~/experimente/moe-cache-tune-b2 --max-mib 3072 -- \
  build/bin/llama-server -m /path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  -ngl 99 -ncmoe 40 -fa on -t 10 -b 1024 -ub 1024 -c 32768 -np 1 -lm dio --fit off
```
- Port: der Tuner vergibt selbst einen freien Port (nicht 8090); 8090 bleibt fuer die Dienstlaeufe. Der Tuner braucht `-m`, die Expertenplatzierung (`-ncmoe 40`), und die Argumente der Zielkonfiguration; `--max-mib` begrenzt, was in `room` hineinpasst.
- Vorher: Dienst auf 8080 stoppen, GPU-Claim, RAM-Check (dio pinnt ~20 GiB, mehrere Starts nacheinander; zwischen den Laeufen gibt der Tuner den Speicher frei, weil er pro Lauf den Server beendet).
- Bei 128k/ub 4096 (Profil (a)) bricht der Tuner voraussichtlich ab: `room = free - used - 512 <= small` -> "no room on CUDA0 for a cache larger than N MiB" [Verm. aus Code, `tune()`].
- Ergebnis fuer den Dienst: die ausgegebene Zeile `--moe-cache-mib N --moe-cache-cpu-share S` plus die Tabelle "predicted t/s, warm cache" in den Bericht uebernehmen (`--markdown` fuer Tabellen).

## 7. Lizenz [Code]
MIT (`LICENSE`: "MIT License, Copyright (c) 2023-2026 The ggml authors"); `licenses/LICENSE-jsonhpp` fuer die gebuendelte JSON-Bibliothek, weitere Lizenzen unter `vendor/`. Ein privater Patch/Betrieb ist erlaubt, Weitergabe mit Lizenzhinweis. Beitragsregeln: `AGENTS.md`/`CONTRIBUTING.md` verlangen, dass KI-erzeugter Code vom Einreicher verstanden und verantwortet wird (nur relevant, wenn wir etwas upstream schicken).

## 8. Offene Punkte (nicht geprueft)
- Ob `-lm dio`-Host-Experten bei uns im Cache-Pfad `ggml_backend_buffer_is_host` und Usage WEIGHTS erfuellen (Doku sagt gepinnt+Host, ich habe den Loader nicht gelesen).
- Ob Qwen3.6 UD-Q4_K_XL mit CPU-Share ausgabegleich zum Base ist (PR nennt nur Logit-Gleichheit bei Gemma 4 und Dummies; wir haben schon beobachtet, dass Cache-Budgets Ausgaben verschieben, BENCHMARKS.md).
- Wirkung von #31669 (GDN replay) auf unser ngram-mod/MTP-Break-even bei hybriden Modellen: Zahlen stehen nicht im PR-Text.
- CPU-Bandbreite fuer die Experten bei uns: nicht gemessen; der Tuner liefert sie (Zeile "machine: uploads ... CPU ...").
