# Phase G: PolyStrata Decode-Pfad (1 Token, Qwen3.6, Host-Routing) – Code-Lektüre

Stand 2026-11-26. Quelle: `~/src/iee/PolyStrata` @ d62dfac, nur gelesen (plus `gguf_dump` des Modellkopfs, nur lesend). Nichts gebaut, gestartet, keine GPU.
Pfade: **P** = `engine/src/poly/`, **K** = `engine/src/kernels/cuda/`, **I** = `engine/include/strata/`, **S** = `terminal/serve/`. Evidenz: **[C]** gelesen, **[H]** Schluss/Rechnung.
Vorwissen aus `polystrata.md` / `capacity-memory-code.md` wird nicht wiederholt, nur präzisiert.

## 0. Rahmen (präzisiert)

- Modell laut GGUF-Kopf [C, `gguf_dump`]: n_embd 2048, 16 Q-Köpfe, 2 KV-Köpfe, head_dim 256, SSM state 128, groups 16, inner 4096, dt_rank 32, n_vocab 248320. **Alle dichten Gewichte Q8_0** (attn_q/k/v/output, attn_qkv, attn_gate, ssm_out, shexp gate/up/down, output, token_embd). Router `ffn_gate_inp`, `ffn_gate_inp_shexp`, `ssm_alpha/beta` **F32**. Experten: gate/up **Q4_K**, down **Q5_K** (blk.0, blk.3 gelesen; andere Blöcke nicht geprüft).
- Alle 40 Layer haben MoE (Log: „40 round trips“) [C: Engine-Log `raw/abl-poly-ref/poly-engine.log`].
- Decode mit `--window 1 --lookup 0 --no-draft`: `most = 1` (P/main.cpp:394), jede Runde `use.t == 1` → `engine.eval(&t, 1, true)` (P/main.cpp:592-598) [C].
- **Wichtig zur Konfiguration:** Mit `STRATA_FREEZE_EXPERTS` ist `vram_ahead` im Decode **aus**: `aheads = ahead_slots_ > 0 && !freeze_experts_` (P/engine.cpp:5244). Der Router des *nächsten* Layers wird trotzdem gerechnet und mitkopiert (P/engine.cpp:4712-4724, `prefetch_k_` hängt nicht am Freeze, P/engine.cpp:6250-6267) [C]. Die Ref-Logs (`raw/abl-poly-ref/`) enthalten **keine** Zeile „the experts' split is frozen …“ (P/engine.cpp:3407), nur `raw/abl-poly-freeze/` hat sie [C: grep]. Welche Messung (66 t/s chat) mit/ohne Freeze lief, ist hier **offen** – davon hängt ab, ob `vram_ahead`-Uploads im Profil auftauchen.

## 1. Decode-Schritt als geordnete Liste

Einstieg: `Engine::eval` (P/engine.cpp:8162) → `Engine::run` (P/engine.cpp:7221). Ein Stream für alles Rechnen: `st_` (non-blocking, P/engine.cpp:3411-3413). Uploads auf `up_` (vram_ahead), Swaps auf `swap_st_`.

### 1.1 Graph-Grenzen (CUDA Graphs)

- Default `graphs = true` (P/engine.hpp:106), aus mit `--no-graphs` (P/main.cpp:2156). Replay-Bedingung: `graphs && n <= window && (… || n == 1) && !dump && !prompt_scratch_` (P/engine.cpp:7268-7269) [C].
- **Host-Routing (unser Fall): drei Graphen je Layer, kein Ganzpass-Graph.** `up()` (P/engine.cpp:7295-7308): Graph `L.heads` = `layer_head` (inkl. Router + Router-Kopie zum Host), dann **außerhalb** `cudaEventRecord(ev_)`, dann Graph `L.shared` = Shared Expert. Danach Host-`moe()` mit **direkt** gelaunchten Experten-Kernels (kein Graph), `moe_add` direkt, dann Graph `L.tail` (P/engine.cpp:7309-7313, Schleife 7528-7545) [C].
  → Ja: die Graphen werden **pro Layer-Segment zwischen den Router-Syncs** gelauncht: 3 `cudaGraphLaunch`/Layer = 120 + 1 Output-Graph = **121 Graph-Launches/Token** [C+H Zählung].
- Ganzpass-Graph (`whole`, ein bis zwei Recordings für alle Layer) nur wenn `card && replay` und jeder Layer `L.card == 1` (P/engine.cpp:7422-7428), d. h. nur mit `card_routes()` (alle Experten im VRAM oder `card_far_`) [C]. Auf der Testmaschine nicht aktiv (§6).
- Attention-Head-Graphen werden je `room_key` (Zweierpotenz-Stufen ab 1024 Positionen) neu aufgenommen (P/qwen35.cpp:1217, P/engine.cpp:6895-6899) [C].
- Kein VRAM für eine Aufnahme → Lauf ungraphiert; mit Freeze kann `graph_room()` keinen Cache abgeben und schaltet für 256 Aufrufe ab, Logzeile „no VRAM for recordings … run unrecorded“ (P/engine.cpp:7072-7095, 7000-7006). In unseren Logs nicht gefunden [C: grep].
- Output-Head: eigener Graph `tail_picks_` bzw. `tail_` (P/engine.cpp:8180-8200) [C].

### 1.2 Ablauf je Token

**A. Token-Start (Host + Direktlaunches)** [C: P/engine.cpp:7221-7283]
1. `cover()`, `graph_room()`; **`cudaStreamSynchronize(st_)`** (7231, Stream ist nach dem vorigen `eval` schon leer).
2. `lock_settle()`; `settle_swaps()` (wenn `n_swap_ > 0`, Default 64): Spin/`yield` auf offene Swaps + **`cudaStreamSynchronize(swap_st_)`** + `follow()` (P/engine.cpp:1780-1791, Aufruf 7245-7248). Mit Freeze kehrt `follow()` früh zurück (P/engine.cpp:3088).
3. `embed_rows()` auf dem Host: Q8_0-Zeile aus `token_embd` → `h_r_` (pinned) (P/engine.cpp:4579-4594).
4. `copy2_kernel` h_r_ → r_ (Kernel liest pinned Host-Speicher, zero-copy; P/engine.cpp:7255, P/kernels.cu:3916).
5. `copy2_kernel` h_at_ → at_ (Position für die Graphen, P/engine.cpp:7280-7285).

**B. Je Layer (40×)** – Reihenfolge auf `st_`:

| # | Was | Kernel (CUPTI-Name, Namespaces können davorstehen) | Graph | Fundstelle |
|---|---|---|---|---|
| 1 | Pre-Norm + Q8_1-Quantisierung | `native_add_rms_norm_q8_1_kernel<512>` (threads = `sum_threads(2048)` = 512) | heads | P/qwen35.cpp:1483-1484, K/native_mmvq.cu:3695-3711, P/kernels.cu:205 |
| 2a | **GDN** (30 Layer): qkv- und z-Projektion | 2× `native_small_mmvq_kernel<Q80Block,8,…>` (n=1: `lin_pair` fällt auf 2× `lin`, Paar erst ab n≥2) | heads | P/qwen35.cpp:711, P/engine.cpp:4621-4637, K/native_mmvq.cu:4584-4589, 2947-2969 |
| 2b | GDN alpha/beta (F32) | `gemv_pair_kernel<float>` (`gemv_rows_fit` braucht rows≥2) | heads | P/qwen35.cpp:712, P/kernels.cu:3465-3482, 215-217 |
| 2c | Conv1d+SiLU | `conv4_silu_kernel` (rows<16) | heads | P/qwen35.cpp:744, P/kernels.cu:5252-5261 |
| 2d | DeltaNet-Schritt | `gdn_norm_kernel`, `gdn_gates_kernel`, `gdn_state_reg_kernel<4>` (dim 128/32), `gdn_out_kernel`. GDN-MMA nicht beim Aufnehmen (`!recording_`) | heads | P/qwen35.cpp:747-752, P/kernels.cu:5312-5334 |
| 2e | ssm_out | `native_quantize_q8_1_kernel` + `native_small_mmvq_kernel<Q80Block,8,…>` | heads | P/qwen35.cpp:754, P/engine.cpp:4682-4689 |
| 3a | **Attention** (10 Layer): Q(+Gate) | `native_small_mmvq_kernel<Q80Block,8,…>`, `head_norm_rope_kernel<false>` | heads | P/qwen35.cpp:1225-1233 |
| 3b | K/V + Cache schreiben | 2× `native_small_mmvq_kernel`, `head_norm_rope_kernel<false>`, 2× `store_f16_at_kernel` | heads | P/qwen35.cpp:824-866, P/kernels.cu:3655 |
| 3c | Decode-Attention, Kontext < 4096 | `attn_score_reg_kernel<8,2,false>`, `attn_softmax_kernel`, `attn_value_t_kernel<1,false>` (Ast `wt`, sonst `attn_value_kernel<false>`) | heads | P/qwen35.cpp:1257-1262, P/kernels.cu:4169-4255 |
| 3c' | Kontext ≥ 4096 (FDEC) | `fdec_kernel<1|2,F16,Group>`, `fdec_merge_kernel<Group>` | heads | P/qwen35.cpp:1251-1256, P/fattn.cu:640-662 |
| 3d | Gate + Out-Projektion | `mul_sigmoid_kernel`, `native_quantize_q8_1_kernel`, `native_small_mmvq_kernel` | heads | P/qwen35.cpp:1264-1265 |
| 4 | Residual + Post-Norm + Q8_1 | `native_add_rms_norm_q8_1_kernel<512>` | heads | P/qwen35.cpp:1499 |
| 5 | **Router** (+ Router des nächsten Layers, wenn `prefetch_k_ > 0`) | `gemv_pair_kernel<float>` (beide F32-Router in einem Launch); ohne Prefetch `gemv_kernel<float>` | heads | P/engine.cpp:4705-4724 |
| 6 | **Router-IDs D2H** | `copy3_kernel` schreibt rl_ (256 f), xn_ (2048 f), Nächst-Router (256 f) direkt in pinned Host-Speicher (~10 KB/Layer); ohne Prefetch `copy2_kernel` | heads | P/engine.cpp:4724, 4729, P/kernels.cu:4030 |
| 7 | Event | `cudaEventRecord(ev_)` (API, kein Kernel) | – | P/engine.cpp:7305 |
| 8 | **Shared Expert** | 2× `native_small_mmvq_kernel` (gate, up), `swiglu_clamp_kernel`, `native_quantize_q8_1_kernel` + `native_small_mmvq_kernel` (down), `gemv_kernel<float>` (shexp-Gate F32), `mul_sigmoid_kernel` | shared | P/qwen35.cpp:1577-1584 |
| 9 | **Host-Sync Router** | `cudaEventSynchronize(ev_)` → `route_wait_ms` | – | P/engine.cpp:5233-5235 |
| 10 | Host-Routing | `route()`: Softmax über 256 + Top-8 auf dem Hauptthread (bei n=1 kein `workers_->run`, `spread` braucht m>1) | – | P/engine.cpp:5277-5300, P/qwen35.cpp:1515-1535 |
| 11 | Klassifikation | gecacht (`L.slot[e]`) / vram_ahead-Treffer / Host; ggf. eigener Upload des häufigsten Miss | – | P/engine.cpp:5302-5418 |
| 12 | **Routed Experts GPU** (Gruppe ≤32 Slots; bei n=1 eine Gruppe), Launch vom Thread `aside_` (wenn es Misses gibt) bzw. vom Hauptthread (keine Misses) | `native_mmvq_slots_warp_kernel<Q4KTraits,…>` oder `native_mmvq_slots_kernel<Q4KTraits,…>` (gate+up in einem, nicht „mixed“), `swiglu_clamp_rows_kernel`, `native_quantize_q8_1_kernel`, `native_mmvq_slots(_warp)_kernel<Q5KTraits,…>` (down), `add_scaled_kernel` | **direkt** | P/engine.cpp:5426-5506, K/native_mmvq.cu:2088-2106, 4730-4781 |
| 12' | vram_ahead (nur ohne Freeze) | `cudaEventRecord`, `cudaStreamWaitEvent(up_)`, `cudaMemcpyAsync` H2D Spiegel → `stage_` (CUPTI: MEMCPY HtoD auf Stream `up_`) | direkt | P/engine.cpp:5429-5437, 5513-5517, 4789-4846 |
| 13 | **CPU-Experten** | `cpu_experts()` auf `workers_` (Hauptthread + 13 Worker), währenddessen `aside_` launcht #12; dann `aside_->finish()` | – | P/engine.cpp:5555-5582 |
| 14 | **CPU-Summe-Add** | `axpy_kernel` liest `h_cpu_` (pinned, zero-copy, 8 KB) und addiert auf fo_ – **kein** separates H2D-memcpy | direkt | P/engine.cpp:5590, 7538, P/kernels.cu:3897 |
| 15 | Residual | `axpy_kernel` (fo_ → r_) | tail | P/qwen35.cpp:1507 |

Kein Miss im Layer: `launch()` läuft auf dem Hauptthread, `h_cpu_` wird genullt, **kein** `moe_add` (P/engine.cpp:5520-5531) [C].

**C. Output-Head + Sampling** [C: P/engine.cpp:8180-8203, P/main.cpp:556-598]
1. Graph `tail_picks_`: `rms_norm_kernel` (output_norm), `native_small_mmvq_kernel` (output, Q8_0, 2048 → 248320), bei Greedy `likeliest_kernel` + memcpy-Knoten D2H **8 Byte** (`Likeliest{int32 token; float prob}`, I/poly/kernels.hpp:494-497).
2. **`cudaStreamSynchronize(st_)`** (8203).
3. Greedy (`card_picks`: `temperature 0`, kein `--follow`, kein `--top-probs`): Token = `picked(0)`. Sonst volle Logits D2H 248320×4 = **993 KB** + Host-Sampler (P/engine.cpp:8194-8197).
4. Serve: `printf("T %d\n")` + `fflush` (P/main.cpp:1612-1617).

### 1.3 Zuordnungstabelle Kernelname → Komponente

| Komponente | Kernelnamen-Muster |
|---|---|
| Attention | `head_norm_rope_kernel`, `store_f16_at_kernel`, `attn_score_reg_kernel<8,2,*>`, `attn_softmax_kernel`, `attn_value_t_kernel`/`attn_value_kernel`, `fdec_kernel`, `fdec_merge_kernel`, `mul_sigmoid_kernel` (Gate; **auch** Shared-Expert-Gate, s. u.), Q8_0-mmvq in Attention-Heads |
| Gated DeltaNet | `conv4_silu_kernel`, `gdn_norm_kernel`, `gdn_gates_kernel`, `gdn_state_reg_kernel<4>`, `gdn_out_kernel`, `gemv_pair_kernel<float>` (alpha/beta) |
| Dichte Projektionen (Attn/GDN/Shared/Output) | `native_small_mmvq_kernel<Q80Block,8,…>` – **Name allein unterscheidet die Komponente nicht**; Zuordnung nur über Reihenfolge/Grid (n_out 8192/4096/512/2048/248320) oder NVTX (gibt es nicht) |
| Router (Gate+TopK) | `gemv_pair_kernel<float>` direkt vor `copy3_kernel` (bzw. `gemv_kernel<float>` + `copy2_kernel`); TopK läuft **auf dem Host** (kein Kernel) |
| Shared Expert | 3× `native_small_mmvq_kernel` (n_out 512/512/2048), `swiglu_clamp_kernel`, `gemv_kernel<float>` (n_out 1), `mul_sigmoid_kernel` – im zweiten Graph des Layers |
| Routed Experts GPU | `native_mmvq_slots_warp_kernel` / `native_mmvq_slots_kernel` (Q4KTraits, Q5KTraits), `swiglu_clamp_rows_kernel`, `add_scaled_kernel`; `native_quantize_q8_1_kernel` dazwischen |
| CPU-Summe-Add | `axpy_kernel` direkt nach `add_scaled_kernel`/vor dem Tail-Graph (zweites `axpy_kernel` = Residual im Tail-Graph) |
| Output Head + Sampling | `rms_norm_kernel` (einziger Aufruf/Token), `native_small_mmvq_kernel` mit n_out 248320, `likeliest_kernel` |
| Norm/Sonstiges | `native_add_rms_norm_q8_1_kernel<512>` (2×/Layer), `native_quantize_q8_1_kernel` |
| Transfers | Router-D2H = `copy3_kernel`/`copy2_kernel` (Kernel-Schreibzugriffe auf pinned, **kein** MEMCPY-Record in CUPTI); Embedding H2D = `copy2_kernel`; `h_cpu_` = Lesezugriff in `axpy_kernel`; `vram_ahead` = MEMCPY HtoD auf `up_`; Logits/Pick = MEMCPY DtoH (8 B bzw. 993 KB); Swaps = MEMCPY HtoD auf `swap_st_` |
| Synchronisation | `cudaEventSynchronize` (40/Token), `cudaStreamSynchronize` (3/Token: st_ Start, swap_st_ in `settle_swaps`, st_ Ende), `cudaEventRecord`, `cudaStreamWaitEvent` |

Hinweis [H]: Zero-copy-Transfers (copy2/copy3/axpy auf pinned) erscheinen in CUPTI/nsys als Kernelzeit, nicht als Memcpy. Wer „Transfers“ sauber trennen will, muss `copy3_kernel` und das `axpy_kernel` direkt nach den Routed Experts als Transfer zählen.

Launch-Zahl je Token [C+H]: Graph-Launches 121; Direktlaunches ≈ 2 (Start) + 40 × (5 Experten-Launches + 1 `moe_add` bei Miss) ≈ 240; Kernels in Graphen ≈ 40 × (≈14–17 head + 6 shared + 1 tail) + 3–4 Output.

## 2. Wer wartet worauf

**Host-Syncs je Token** [C]:
| Art | Anzahl | Fundstelle |
|---|---|---|
| `cudaEventSynchronize(ev_)` Router | 40 | P/engine.cpp:5234 |
| `cudaStreamSynchronize(st_)` Run-Start (Stream schon leer) | 1 | P/engine.cpp:7231 |
| `settle_swaps`: Spin/`yield` auf 64 Swap-Slots + `cudaStreamSynchronize(swap_st_)` | 1 | P/engine.cpp:1780-1791, 7245 |
| `cudaStreamSynchronize(st_)` nach Output | 1 | P/engine.cpp:8203 |
| Thread-Joins (`aside_->finish`, `Workers::run`-Ende) | je Layer mit Miss 1+1 | P/engine.cpp:5571, P/cpu_experts.cpp:208-229, 278-282 |

- `route_wait_ms` misst nur die Wartezeit in `cudaEventSynchronize(ev_)` – das ist **GPU-Restzeit des Head-Graphen (Attention/GDN/Router) + Sync-Latenz**, nicht reiner Overhead (P/engine.cpp:5233-5235) [C]. Der Shared Expert wird hinter `ev_` eingereiht (P/engine.cpp:7305-7307), läuft also während des Host-Routings [C].
- Keine `cudaSetDeviceFlags`/`cudaEventBlockingSync` in P gefunden [C: grep], Events mit `cudaEventDisableTiming` (P/engine.cpp:3414-3418) → Default-Scheduling `cudaDeviceScheduleAuto` (Spin oder Yield nach CUDA-Heuristik) [H].
- Kritischer Pfad je Layer [H aus Ablauf]: GPU-Head → Event-Sync → Host-Routing (`route()` ~3,4 µs/Zeile laut Kommentar P/engine.cpp:5276) → max(CPU-Experten, Shared+Expert-Launches+GPU-Experten) → Launch `moe_add`, Tail, nächster Head. Die GPU läuft leer zwischen Ende Shared Expert und Ankunft der Experten-Launches sowie zwischen GPU-Experten-Ende und Launch des nächsten Heads (der erst nach dem CPU-Join kommt). Startmessung Testmaschine: reiner Round-Trip 10 µs (Log, §6) → 40 × 10 µs ≈ 0,4 ms/Token reine Sync-Latenz bei leerer GPU [C Log + H].

**Threads** [C]:
- Hauptthread: Launches, Event-Sync, Routing, CPU-Experten-Anteil (ist Teil von `Workers`).
- `workers_`: `Workers(threads)` = Hauptthread + `threads-1` Worker (P/cpu_experts.cpp:137-139); Log der Testmaschine „14 CPU threads“ → **13 Worker + Hauptthread**. Leerlauf: 20 000 × `_mm_pause` (~1 ms laut Kommentar) **spinnen**, dann `atomic::wait` (Futex) (P/cpu_experts.cpp:26, 175-205). Abstand zwischen Layern < 1 ms → im Decode spinnen sie durchgehend [H].
- `aside_`: ein Thread, gleiche Spin-dann-Schlaf-Logik (P/cpu_experts.cpp:242-269); `start()` wartet erst das vorige `finish()` ab (271-276); `finish()` spinnt (278-282).
- Weitere: `follow_loop` (Swap-Uploads, P/engine.cpp:2994), `lock_thread_` nur mit `--lock-experts` (P/engine.cpp:6144), `stagers_` nur Prompt (6860), stdin-Leserthread für STOP (P/main.cpp:332-340).
- **Pinning:** keins im Decode. `stay_near` setzt `sched_setaffinity` nur bei mehreren NUMA-Knoten mit ≥60 % der Seiten auf einem (P/engine.cpp:213-233, Default an P/engine.hpp:105, aus `--any-node`); Die Testmaschine ist ein Knoten → no-op [H]. Python pinnt nur Replikas (S/server.py:933-934).

**Token-Ende** [C]: Greedy: `likeliest_kernel` + 8 B D2H + Stream-Sync; Nicht-Greedy/`--follow`/`--top-probs`: 993 KB D2H + Host-Sampler (P/engine.cpp:8188-8197, P/main.cpp:556-557).

## 3. Engine ↔ Python-Server im Decode

- Protokoll: stdin `GEN …`/`STOP`/`QUIT`; stdout `RESUME`, `PP`, **`T <id>\n` je Token mit `fflush`**, `DONE …` (P/main.cpp:7, 1612-1617, 1658-1664) [C].
- Engine wartet **nicht** auf Python: Die Decode-Schleife (`Session::generate`, P/main.cpp:560-614) ruft `on_token` = `printf`+`fflush` und rechnet weiter. Einzige Rückkopplung: `STOP` über den stdin-Thread setzt ein Atomic (P/main.cpp:335-338), geprüft in `show()` (P/main.cpp:549). Backpressure nur bei vollem Pipe-Puffer (~64 KiB ≈ 8000 `T`-Zeilen) [H: Linux-Default].
- Python: Thread `_pump` liest `proc.stdout` zeilenweise (`bufsize=1`, text) in eine Queue (S/server.py:944-947, 1130-1190); `Engine.generate` holt aus der Queue und `yield`et die ID (S/server.py:2794-2814); der HTTP-Pfad prüft je Token Stop-IDs, Repeat-Stop, `detok.push(t)`, `parser.feed` (Reasoning/Tool-Parser), Stop-Strings, dann SSE `json.dumps` + `wfile.write` + `flush` (S/server.py:6905-6950, 9085-9095) [C].
- Wo Python auf den kritischen Pfad kommen kann [H]: (a) nur in der **clientseitig** gemessenen Zeit (Zeile → Queue → SSE), nicht in der Engine-Rate; (b) indirekt über CPU-Konkurrenz: 13 spinnende Worker + `aside_` + Hauptthread + Python-Threads auf 20 logischen CPUs (i9-10850K) – ein Python-Thread auf einem HT-Geschwister eines Workers bremst dessen Experten-Dots.
- Abgleich vorhandener Daten [C Log + H Zuordnung nach Reihenfolge]: `raw/abl-poly-ref` chat rep 0: Engine „256 generated in 3884 ms“ (Logzeile 79), Client `ttlt−ttft` = 3947 ms; rep 1: Engine 3952 ms (Zeile 90), Client ≈ 3923 ms. Differenz ±2 %, d. h. **~15,2 ms/Token entstehen in der Engine**, Python fügt ≤ ~0,25 ms/Token hinzu.

## 4. Messschalter ohne Codeänderung

| Schalter | Wirkung | Fundstelle |
|---|---|---|
| `--tokens IDS|@FILE --max-new N` (ohne `--serve`) | One-Shot `once()`, Greedy per Default (`temperature 0`, `max_new 32`) | P/main.cpp:98-105, 2117, 2220-2237, 2366 |
| `--no-graphs` | jeder Kernel einzeln gelauncht (Graph-Anteil messen) | P/main.cpp:2156, P/engine.hpp:106 |
| `--dump-layers` | Checksummen je Layer, schaltet Replays und `card_moe` ab – **verfälscht Timing** | P/main.cpp:2216, P/engine.cpp:7268, 5596 |
| `STRATA_POLY_AHEAD=0` | vram_ahead aus | P/engine.cpp:6248-6253 |
| `STRATA_POLY_CARD_FAR=1` | Kartenrouting erzwingen (§6) | P/engine.cpp:6188, 6236-6240 |
| `STRATA_SLOTS_WARP=0` | Slots-Kernel ohne Warp-Variante (main setzt sonst 1) | P/main.cpp:2102-2111, K/native_mmvq.cu:4758-4767 |
| `--expert-swaps 0` | keine Swaps, `settle_swaps` entfällt; **schaltet auch vram_ahead ab** | P/engine.cpp:1781, 6250 |
| `STRATA_DISPATCH_REPORT=<pfad>` | JSON beim Exit: welche mmvq-Varianten nach Typ/Form gewählt; innerhalb einer Graph-Aufnahme nur einmal gezählt → Varianten, **keine** Laufzahlen | I/core/dispatch_stats.hpp:1-12, 107-119, K/native_mmvq.cu:4686 |
| `STRATA_FDEC=0/1`, `STRATA_FATTN=0` | Decode-/Prompt-Attention-Pfad | P/qwen35.cpp:434, 445 |
| `STRATA_BATCH_TRACE=1` (Server) | stderr-Zeile je Steuerzeile (`ctl< T …`), ohne Zeitstempel, nur im `_control`-Pfad | S/server_parts/engines.py:417-422, S/server.py:1683 |
| `STRATA_REQUEST_LINES=1` (Server) | Engine-Zusammenfassung je Request auf Server-stdout | S/server.py:626, 921 |

Kein `STRATA_*PROF*`/`*TRACE*`/`*TIMING*` im Poly-Pfad gefunden [C: grep P, K]. Kein NVTX. Für Kernelzeiten bleibt nsys/CUPTI extern.

**One-Shot-Ausgabe** (stderr, P/main.cpp:1766-1778): `prompt … tok/s, generated N tokens X tok/s; experts from VRAM %, CPU experts A ms/token, router wait B ms/token, … swapped, … uploaded ahead for … uses, … left out`.
- `generated tok/s` = (produced − 1) / decode_ms (P/main.cpp:1773); decode_ms ab Prompt-Ende (P/main.cpp:524).
- `CPU experts ms/token` = Σ `cpu_ms` / `stats.tokens`. `cpu_ms` = Wandzeit von vor `aside_->start` bis nach `aside_->finish()` je Layer **mit** Misses (P/engine.cpp:5543, 5560-5582): enthält CPU-Dots, Spin-Join der Worker, Warten auf den `aside_`-Launch-Thread, Pool-Reads; **nicht** enthalten: `route()` und Klassifikation. Layer ohne Miss zählen 0.
- `router wait ms/token` = Σ Wartezeit in `cudaEventSynchronize(ev_)` / `stats.tokens` (P/engine.cpp:5233-5235; Prompt-Pfad zusätzlich 6484, 6875).
- **Falle:** `stats.tokens` zählt **Prompt- und Decode-Token** (`read()` P/engine.cpp:8421/8608/8710, `eval` 8211), und `cpu_ms`/`route_wait_ms` enthalten den Prompt. Die ms/token-Werte sind also verdünnt/vermischt [C]. Sauber [H]: zwei Läufe mit gleichem Prompt, `--max-new N1` und `N2`, Summen = Wert × (Prompt + produced − 1), Differenz / (N2 − N1).
- `--tokens`-Format: **eine Zeile**, IDs durch Kommas (Leerzeichen erlaubt), keine Zeilenumbrüche mitten in der Datei; nur Zeilenenden am Schluss werden abgeschnitten (P/main.cpp:201-215, 2227-2237). Beispiel `ids.txt`: `248045,846,198,…`.
- Für Timing **ohne** `--top-probs` und ohne `--follow` laufen (beide schalten `card_picks` ab → 993 KB D2H + Host-Auswahl je Token; `--top-probs` zusätzlich Host-Sortierung + stderr) (P/main.cpp:556-557, 1758-1763).
- Identische IDs wie im Serve: Server hat keinen `/tokenize`-Endpunkt [C: grep S]; IDs aus Template + Tokenizer des Servers zu erzeugen ist **offen** (nicht gelesen). Env für den One-Shot wie im Serve: `STRATA_FREEZE_EXPERTS=1 STRATA_ROUTE_TAIL_SKIP=0`, gleiche Flags, gleiche Profilkopie.

## 5. Optimierungen im Decode-Pfad (je 1 Zeile)

- **CUDA Graphs**: 3 Graphen/Layer + Output-Graph; Ganzpass nur mit Kartenrouting (P/engine.cpp:7260-7313, 7422-7520, 6916-6965).
- **Fusion Norm+Quant**: `native_add_rms_norm_q8_1` (Residual-Add + RMSNorm + Q8_1 in einem) (P/qwen35.cpp:1484, 1499).
- **Fusion Router**: aktueller + nächster Router in einem `gemv_pair`, eine `copy3` für alle Host-Kopien (P/engine.cpp:4713-4724).
- **Fusion Experten**: bis 32 gecachte Experten je Launch (`native_mmvq_slots`), gate+up in einem, Summe per `add_scaled` (P/engine.cpp:5420-5506, P/runtime.hpp:24-25).
- **Dichte-Paar-mmvq** `native_mmvq_pair` nur ab n≥2 – im Decode (n=1) **nicht** aktiv (P/engine.cpp:4630-4633).
- **INT8-Tensorcore dense** `dense_i8_tc_mmvq` erst ab ncols ≥ 3 – im Decode nicht aktiv (K/native_mmvq.cu:4666-4672).
- **PDL** (`launch_pdl`) für `native_quantize_q8_1_kernel` und Multi-Kernel (K/native_mmvq.cu:3658, 1939); Wirkung in Graphen nicht geprüft [offen].
- **FDEC** ab 4096 Kontext (P/qwen35.cpp:445, 1251); **FATTN**, **eigene MMQ** (`mmq_own.cu`, P/engine.cpp:4664-4676) und **GDN-MMA** nur Prompt (P/qwen35.cpp:747).
- **Eigene MMVQ** `native_*_mmvq_kernel` (K/native_mmvq.cu:4663-4705), Wave-Variante nur gfx906 (K/native_mmvq.cu:2864-2944).
- **CPU-Kernel `strata_quant`** (ggml-bitgleiche Dots, AVX2) (P/cpu_experts.cpp:1-6, 75-110).
- **Pinned Spiegel** der Nicht-VRAM-Experten, CPU liest daraus (P/engine.cpp:5968, 5404-5407); Log der Testmaschine: 14,1 GiB pinned.
- **Zero-copy** Router-Kopie und `h_cpu_`-Lesen statt memcpy (P/engine.cpp:4724, 5590; P/engine.cpp:3950-3953 `cudaMallocHost`).
- **vram_ahead**: 4 Vermutungen/Token des nächsten Layers per Upload, plus Upload des häufigsten Miss (P/engine.cpp:4789-4846, 5381-5413); **aus mit Freeze** (5244), mit `card_far_`, `--expert-swaps 0`, `STRATA_POLY_AHEAD=0` (6250).
- **Greedy-Pick auf der Karte** (`likeliest`, 8 B statt 993 KB) (P/engine.cpp:8190-8193, P/main.cpp:556).
- **`card_far_`/`card_routes`**: Kartenrouting ohne Host-Sync, Misses per `far_pull` vom Spiegel (P/engine.cpp:5594-5708, 6147-6240).
- **Thread-Modell**: `aside_` launcht GPU-Experten parallel zu CPU-Experten; spinnende Worker (P/engine.cpp:5420-5425, 5552-5571; P/cpu_experts.cpp:23-80, 175-282).
- **KV-VMM**: KV wächst in 4096-Zeilen-Schritten (P/engine.cpp:1681-1727).
- **Async Swaps** auf `swap_st_` (P/engine.cpp:2994-3075); mit Freeze keine neuen Tausche (3088).

## 6. `card_far_`: Entscheidung und die Testmaschine

- Entscheidung einmal beim Laden am Ende von `build_mirror()` (P/engine.cpp:6147-6240) [C]:
  - Voraussetzung `fits = d_far_ && batch == 0 && card_rows()*ahead_stride_ <= stage_narrow_`, Profil vorhanden, ≥ 2 Kopiergruppen (6189-6191).
  - Misst `far_pull` (Kopierrate über PCIe, Median) und einen Round-Trip (copy2 → Event-Sync → `route()`, 32 Wiederholungen, Median). `far_ms` = Bytes, die dem Cache laut Profil fehlen / Rate; `host_ms` = 40 × Round-Trip. `card_far_ = far_ms < host_ms` (6192-6231).
  - Logzeile (6232-6235): `strata-poly: a token's experts the card lacks: X MiB by the profile, Y ms at Z GB/s; routed on the host, N round trips of R us, H ms: routed on the host|card`.
- Testmaschine [C: `raw/*/poly-engine.log`]: 130–197 MiB/Token, 11,7–17,6 ms bei 11,2–11,7 GB/s gegen 40 × 10 µs = 0,38–0,42 ms → **„routed on the host“** in allen Läufen. Qwen3.6 läuft auf der Testmaschine also mit **Host-Routing** (40 Router-Syncs, Graphen je Segment).
- Erzwingen: **`STRATA_POLY_CARD_FAR=1`** (nur wenn `fits`; dann keine Messung, Log „experts the card lacks: copied by the card from the mirror (STRATA_POLY_CARD_FAR=1)“); jeder andere Wert erzwingt Host (6236-6240). Folge [C+H]: Misses werden nicht mehr auf der CPU gerechnet, sondern je Token ~130–200 MiB über PCIe auf die Karte kopiert (`far_plan_kernel`, `far_pull`) → laut Startmessung ~12–18 ms/Token Kopierzeit; vram_ahead aus (6250); Ganzpass-Graph möglich.
- Doorbell (`bells()`, Kartenrouting mit CPU-Misses ohne Host-Wait) gibt es nur für Inkling2 (P/engine.hpp:547, P/inkling2.hpp:149); `STRATA_POLY_BELL` kann ihn nur abschalten (P/engine.cpp:4059-4060) → für Qwen3.6 nicht verfügbar [C].

## 7. Offen

1. Genaue Template-Argumente `native_mmvq_slots_warp_kernel` vs. `native_mmvq_slots_kernel` und `native_small_mmvq_kernel<…,true|false>`: hängen von `F::DIV`/`F::T`/`BPI` ab, nicht nachgerechnet → per `STRATA_DISPATCH_REPORT` oder CUPTI-Namen klären.
2. Down-Typ der Experten nur für blk.0/blk.3 geprüft (Q5_K); andere Layer könnten Q6_K haben.
3. Welche Messläufe mit `STRATA_FREEZE_EXPERTS` liefen (Ref-Logs ohne Freeze-Zeile, §0) – entscheidet, ob `vram_ahead`-Uploads (MEMCPY HtoD auf `up_`) im Profil zu erwarten sind.
4. Spin- vs. Yield-Verhalten von `cudaEventSynchronize` unter `cudaDeviceScheduleAuto` auf der Testmaschine: nur mit Profil/`perf` messbar.
5. Erzeugung identischer Prompt-IDs aus dem Server-Template für `--tokens` (kein `/tokenize`-Endpunkt).
