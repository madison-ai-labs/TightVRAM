# Phase G: RustingStrata-Decode-Pfad (1 Token, `serve`, ohne MTP, `--parallel 1`) – Code-Lesung für das Profiling

Stand 2026-11-26. Quelle: `~/src/iee/RustingStrata/src/` @ e3a7e43 (1.3.7). Nur gelesen, nichts gebaut/gestartet, keine GPU.
Pfade relativ zu `src/`. Evidenz: **[C]** Code gelesen, **[H]** Schluss/Annahme ohne direkte Belegstelle.
Vorwissen: `research/rustingstrata.md`, `research/capacity-memory-code.md` (dort Belegtes wird nicht wiederholt).

Modellmaße, die in Kernelnamen/Gridgrößen eingehen, sind hier **nicht** aus dem GGUF geprüft [H]: n_embd 2048, head_dim 256,
16 Q-Köpfe, 2 KV-Köpfe (passt zu `kv = 512` aus capacity-memory-code.md), ssm_d_state 128, Vokabular ~248k.

## 0. Einstieg: welcher Pfad läuft

- Serve, eine Slot (`slots()==1` -> `Runner::Gpu`, `main.rs:3202`), greedy (Server-Default `--temp 0`), ohne Grammatik/logit_bias
  (`free`), ohne MTP/ngram (`--spec-type` Default `none`, `main.rs:54-56`): `decode()` ruft **`g.step_greedy(next)`** (`main.rs:2995-2996`) [C].
- `step_greedy` -> `verify_greedy(&[token])` (`gpu_model.rs:1463-1466, 1480-1507`) -> `pass(1)` -> `run(1)` -> `gpu.graph(key, forward)`
  (`gpu_model.rs:1397-1400, 1963-1970`) [C].
- Mit Sampling (`temp>0`) stattdessen `r.step(next)` -> `GpuModel::step` (`gpu_model.rs:1437-1461`): gleicher Graph, aber volle Logits zum Host (s. 6) [C].
- `STRATA_VERIFY_GEMM` ist per Default 0 -> `verify_gemm()==false` -> überall der GEMV-Pfad, kein `gemm_*` im Decode (`gpu_model.rs:1196-1199`) [C].

## 1. Ablauf eines Decode-Schritts

### 1.1 Host-Seite je Token (Modell-Thread, `verify_greedy`, `gpu_model.rs:1480-1507`) [C]

| # | Aktion | Fundstelle | CUPTI-Sicht [H] |
|---|---|---|---|
| 1 | `begin_seq()` -> `CpuWorker::begin()`: seq+1, **mpsc-send** an den Worker (weckt ihn aus `rx.recv()`) | `gpu_model.rs:3476-3480`, `cpu_worker.rs:159-163, 81` | – |
| 2 | `put_embed`: Embedding-Zeile **auf der CPU** dequantisiert (`Model::embed` -> `token_embd.weight.row`) und per htod kopiert, n_embd·4 B (≈8 KiB [H]) | `gpu_model.rs:1423-1435`, `model.rs:334-339` | Memcpy HtoD, pageable, Hauptstream |
| 3 | `put(step_buf)` und `put(rope_buf)`, je 2×i32 = 8 B | `gpu_model.rs:1488-1489` | 2× Memcpy HtoD 8 B, pageable |
| 4 | `pass(1)` -> `run(1)` -> **`cuGraphLaunch`** des ganzen Forwards (40 Layer + Output-Norm + LM-Head); kein `sync`, weil nicht gesplittet (`next.is_none()`) | `gpu_model.rs:1397-1400, 1963-1970`; `cuda/mod.rs:925-926` | Graph-Launch, Hauptstream |
| 5 | `argmax_rows` **außerhalb** des Graphen: Kernel `argmax_part`, `argmax_rows` | `gpu_model.rs:1491`; `cuda/mod.rs:1048-1054` | 2 Kernel, Hauptstream |
| 6 | `get::<i32>(amax,1)` -> `dtoh`: `wait()` (Event record + Poll `try_is_complete`, je 256×`spin_loop` dazwischen), dann `memcpy_dtoh_async` 4 B + `stream.synchronize()` | `gpu_model.rs:1492`; `cuda/mod.rs:793-800, 872-879` | Memcpy DtoH 4 B, pageable; `cuStreamSynchronize` |
| 7 | `finish()`: `gpu.stalled()` ist auf CUDA immer `false` -> nichts | `gpu_model.rs:2983-3003`; `backend.rs:162` (CUDA überschreibt nicht, nur `vulkan/mod.rs:1181`) | – |
| 8 | `after_forward` -> `after_experts`: je MoE-Layer `w.routing(il)` (Host-Lesen aus der gemappten Mailbox), `tally`, `cache.record`; `cpu_time = w.busy()`; alle `adapt_every` Positionen `cache.adapt` (Swaps, s. 3) | `gpu_model.rs:3579-3619` | ggf. Memcpy HtoD (Swaps) |
| 9 | Danach in `decode()`: Tokenizer-Decode, `emit` (SSE-Write), `term::decoded` | `main.rs:2999-3010ff.` | Host-Lücke zwischen Tokens |

### 1.2 Graph und Streams [C]

- Ein Hauptstream `stream` + ein `side`-Stream (`cuda/mod.rs:2, 34-36, 542`). Innerhalb `batch(..)` gehen ungerade Launches auf `side`
  (`st()`, `cuda/mod.rs:580-586`), Fork/Join per `side.join(stream)` / `stream.join(side)` (`cuda/mod.rs:898-905`).
  Unter Capture werden daraus **parallele Graph-Zweige** (`cuda/mod.rs:35`).
- Capture: `begin_capture(THREAD_LOCAL)` -> `forward()` -> `end_capture(AUTO_FREE_ON_LAUNCH)` -> Launch; Schlüssel
  `graph_tag | nt | gq<<8 | cur<<40 | rope<<48` (`cuda/mod.rs:925-945`, `gpu_model.rs:1968`). Für nt=1 zwei Regime:
  `gq_min = i32::MAX` solange pos+1 < 2048, danach 0 (`gpu_model.rs:30-33`, `ATT_GQA_MIN=2048` `backend.rs:13`) -> **zwei Decode-Graphen**,
  der zweite wird bei Position 2047 aufgenommen.
- Erste Aufnahme: fehlt die RoPE-Frequenztabelle, liefert `rope_fr` während Capture 0, der Graph wird nach dem Launch **nicht** gespeichert und
  beim nächsten Token neu aufgenommen (`cuda/mod.rs:548-566, 936-941`) [C]. Also: die ersten 1-2 Decode-Tokens laufen als Capture+Launch, nicht als Replay.
- Obergrenze 32 Graphen, darüber uncaptured (`GRAPHS_MAX`, `cuda/mod.rs:140, 930`).
- Alle Kernel im Graph haben die Mailbox-Adressen und `step_buf` (pos, seq) als Zeiger; deshalb kann derselbe Graph jedes Token replayen (`gpu_model.rs:473`).

### 1.3 Kernelfolge je Layer (nt=1, `layer()`, `gpu_model.rs:3096-3445`) [C, Typen der Gewichte H]

Namensregel: GEMV-Kernel heißen `gemv_<typ>` bzw. `gemv_<typ>_p` (wenn cols % 256 != 0), Experten `moe_gemv_<typ>[_p]`, `<typ>` = `GgmlType::name()` klein
(z. B. `q4_k`, `q5_k`, `q6_k`, `q8_0`, `f32`) (`cuda/mod.rs:462, 596-600`; `quant/mod.rs:48-53`). Bei nt=1 immer `gemv_*`, nie `gemvn_*` (`cuda/mod.rs:759-762`).
**Alle** `__global__` in `cuda/kernels.cu` sind `extern "C"` (grep: kein `__global__` ohne `extern "C"`), also unverstümmelte Namen in CUPTI.
`gemvq2` = zwei Matrizen in **einem** Launch (`grid.z=2`), wenn Typ und cols gleich, sonst zwei Launches (`cuda/mod.rs:998-1007`).

**GDN-Layer (30×)** — `[B]` = innerhalb `batch` (Zweige main/side):
1. `rms_norm` (attn_norm; addiert ggf. Residuum `res`, schreibt int8-Quant `hq`) — `gpu_model.rs:3137`, `cuda/mod.rs:1038-1040`
2. `gemv_<typ>` ssm qkv — `gpu_model.rs:3166`
3. [B] `conv_silu` (inkl. q/k-L2-Norm, da dk=128 -> `nn=2*nk`), `gemv_<typ>` gate->z, `gemv_<typ>` beta+alpha (gemvq2) — `gpu_model.rs:3151, 3171-3181`
4. (`l2_norm` entfällt, da `nn!=0`) — `gpu_model.rs:3183`
5. `deltanet_seq` (wendet ssm_gates mit dt_bias/a selbst an) — `gpu_model.rs:3194`, `cuda/mod.rs:1240-1247`, `backend.rs:~417`
6. `norm_gate` (gated RMSNorm + int8-Quant `oq`) — `gpu_model.rs:3201`, `cuda/mod.rs:1299-1303`
7. `gemv_<typ>` ssm_out -> `mix` — `gpu_model.rs:3202`
8. `rms_norm` (post_attention_norm, addiert `mix` als Residuum in x, quantisiert) — `gpu_model.rs:3320`
9. MoE-Block (unten)

**Attention-Layer (10×)**:
1. `rms_norm` (attn_norm) — `gpu_model.rs:3137`
2. [B] `gemv_<typ>` q(+Gate, qs=2·hd)+k (gemvq2), `gemv_<typ>` v — `gpu_model.rs:3214`
3. [B] `rms_norm_rope` (Q- und K-Norm + NeoX-RoPE + **KV-Store** in einem Launch; in `batch` kein `rope_cs`-Kernel) — `gpu_model.rs:3255-3257`, `cuda/mod.rs:571-578, 1080-1089`
4. `attn_decode_256` (pos < 2047) **oder** `attn_decode_gqa_256` (ab 2047), Split-K mit 16 Splits — `gpu_model.rs:3291`, `cuda/mod.rs:770-787, 1355-1359`, `backend.rs:11`
   (`attn_decode_gqa4_128` nur bei hd 128/G=4, hier nicht [H über hd])
5. `attn_merge` (Splits zusammenführen, Q-Gate `qg`, Quant `attq`) — `cuda/mod.rs:786`
6. `gemv_<typ>` o_proj -> `mix` — `gpu_model.rs:3296`
7. `rms_norm` (post-norm + Residuum) — `gpu_model.rs:3320`
8. MoE-Block

**MoE-Block (40×)** — `gpu_model.rs:3355-3440`:
1. [B] `gemv_<typ>` Router `ffn_gate_inp` (+ `ffn_gate_inp_shexp` als Paar, wenn gleicher Typ/cols) und `gemv_<typ>` Shared gate+up (gemvq2) — `:3397-3401`
2. `moe_route` (1 Block, 256 Thr.): Top-8 + Slot-Lookup (`table_dev`), `wh`; schreibt IDs/Gewichte/Slots **über PCIe in die gemappte Mailbox**; bei Miss zusätzlich h (n_embd f32) + `__threadfence_system` + REQ-Flag, sonst nur SKIP-Flag ohne Systemfence — `:3407`; `kernels.cu:3498-3528`
3. [B] `moe_gemv_<typ>` routed gate+up (ein Launch, `grid.z=2`, Slots < 0 werden übersprungen), `swiglu_q` Shared — `:3408-3419`; `cuda/mod.rs:1009-1022`
4. [B] `swiglu_q` routed (k Zeilen), `gemv_<typ>` Shared down — `:3425-3429`
5. `moe_gemv_<typ>` routed down — `backend.rs:531-536` (CUDA nutzt die Default-Implementierung)
6. `moe_combine`: x += Σ w·ye + sigmoid(sg)·shared + CPU-Ergebnis; **wartet bei Miss im Kernel auf DONE** — `kernels.cu:3552-3580`

**Output-Head** (`forward`, `gpu_model.rs:2013-2040`): `rms_norm` (output_norm, quantisiert `hq`) -> `gemv_<typ>` output (n_vocab Zeilen) — im Graph.
Danach außerhalb: `argmax_part` (64 Blöcke), `argmax_rows` (`cuda/mod.rs:1048-1054`, `AMAX_PARTS=64` `cuda/mod.rs:91`).

**Embedding**: kein Kernel; CPU-Dequant + Memcpy HtoD (1.1 #2).

Kernel je Token [H, Zählung aus dem Pfad oben, gemvq2-Paare als 1 gezählt]: GDN 19, Attn 17 -> 30·19 + 10·17 + 2 ≈ **742 Kernel im Graph** + 2 Argmax.
Teilt `gemvq2` wegen ungleicher Typen (UD-Q4_K_XL mischt Typen), werden es mehr.

### 1.4 Zuordnungstabelle Kernelname -> Komponente

| Komponente | Kernelnamen (CUPTI) | Anmerkung |
|---|---|---|
| Attention | `attn_decode_256`, `attn_decode_gqa_256`, `attn_merge`, `rms_norm_rope`; `gemv_*` für q/k/v/o in Attention-Layern | `gemv_*` nicht vom Namen her trennbar: nur über Reihenfolge/Graph-Node-Position oder Grid-Größe [H] |
| Gated DeltaNet | `conv_silu`, `deltanet_seq`, `norm_gate`; `gemv_*` für qkv/z/beta+alpha/ssm_out in GDN-Layern | (`l2_norm`, `conv_seq`, `conv_state` nur Prefill/nt>1) |
| Router (Gate+TopK) | `moe_route` (TopK+Lookup+Mailbox); Router-GEMV ist ein `gemv_*` (oft gepaart mit `ffn_gate_inp_shexp`) | `router_topk` wird im Decode **nicht** benutzt |
| Shared Expert | `gemv_*` (gate+up gepaart, down), `swiglu_q` (Shared-Instanz) | Sigmoid-Gate wird in `moe_combine` angewandt |
| Routed Experts (GPU-Treffer) | `moe_gemv_<typ>` (2 Launches je Layer: gate+up, down), `swiglu_q` (routed) | Laufzeit hängt an Trefferzahl (Slots<0 übersprungen) |
| Combine/Warte-Kernel | `moe_combine` | Enthält die **Wartezeit auf die CPU** (Spin auf DONE) und die PCIe-Lesezugriffe auf das CPU-Ergebnis |
| Output Head (+Sampling) | `rms_norm` (letzter), `gemv_*` (n_vocab Zeilen, größter GEMV), `argmax_part`, `argmax_rows` | Argmax nicht im Graph |
| Norm/Sonstiges | `rms_norm` (2 je Layer, fused Residual+Quant); einmalig `rope_freq`; `add` nur bei Split/Eagle/DFlash | `quant_q8`, `quant_xq` nicht im nt=1-Pfad [H] |
| Transfers | Memcpy HtoD: Embedding (~8 KiB), step/rope (2×8 B) je Token; Swaps (Memcpy HtoD ≥256 KiB aus gepinntem Ring, <256 KiB pageable), Tabellen-Put je getauschtem Layer (256×i32) | **Mailbox ist Zero-Copy**: erscheint in CUPTI nicht als Memcpy, sondern steckt in `moe_route`/`moe_combine` |
| Synchronisation | `cuStreamSynchronize` + Event-Poll in `dtoh` (einmal je Token), Event-Records/Waits der `batch`-Joins (im Graph als Kanten), Ring-Event-Syncs bei Swaps | |

## 2. Wer wartet worauf

### 2.1 GPU-Kernel, die auf Host-Flags pollen [C]
- **Nur `moe_combine`** (`kernels.cu:3552-3580`): Thread 0 **jedes Blocks** (Grid = n_embd/256 Blöcke) prüft, ob ein Slot < 0 ist; wenn ja
  Spin `while (mb[16] != seq) { __nanosleep(100); }` (`:3567-3570`), dann `__threadfence_system`. Abbruch: DONE == seq; nach 2^27 Runden `__trap()`
  ("~15 s: CPU worker gone", `:3569`) — **kein Aufgeben mit Wiederaufnahme auf CUDA** (das gibt es nur auf Vulkan).
- `moe_route` wartet nicht, schreibt nur (`kernels.cu:3519-3527`).

### 2.2 Host-Threads, die auf GPU oder Flags warten [C]
- **Modell-Thread** (der `Serving`-Loop, `main.rs:1974-1984`; [H] = Prozess-Hauptthread): genau **ein** Sync je Token in `dtoh`:
  `wait()` = Event record + Poll mit 256×`spin_loop` zwischen `try_is_complete` (bewusst statt Driver-Tight-Spin, Kommentar `cuda/mod.rs:790-792`),
  danach `memcpy_dtoh_async` + `stream.synchronize()` (`cuda/mod.rs:872-879`). Dieser Thread **spinnt** also während des ganzen Forwards (CPU-Last).
  Weitere Syncs nur bei Swaps (Ring voll: `busy...synchronize()`, `cuda/mod.rs:858`) und einmalig in `rope_fr` (`:564`).
- **CPU-Worker** (`cpu_worker.rs:75-155`): zwischen Tokens blockiert in `rx.recv()` (`:81`); ab `begin()` läuft er die MoE-Layer der Reihe nach ab und
  **spinnt** je Layer auf REQ==seq bzw. SKIP>=seq (`spin_loop`, `:86-93`). Bei REQ: liest IDs/Slots/h aus der Mailbox, rechnet die Misses, schreibt y,
  `fence(SeqCst)`, DONE=seq (`:146-150`).
- Token-Ende: Argmax-Ergebnis 4 B per DtoH + Stream-Sync (1.1 #6). Danach liest der Host die Routing-Daten aller 40 Layer aus der Mailbox (`after_experts`).

### 2.3 Threads im Decode [C, Rolle im Decode teils H]
| Thread | Fundstelle | Rolle im Decode |
|---|---|---|
| Modell-Thread (Serving) | `main.rs:1974ff.` | Launch, Sync-Spin, Mailbox-Auswertung, Adapt/Swaps, Tokenizer/SSE |
| `strata-cpu-experts` | `cpu_worker.rs:75` | ruft nur `pool.install` und blockiert; die Schleife läuft auf einem Pool-Thread |
| `strata-experts-0..N-1` (N = `--threads`, Default physische Kerne; `rayon::current_num_threads()` des globalen Pools) | `cpu_worker.rs:73-75`, `main.rs:488-495` | einer davon fährt die Spin-Schleife und rechnet mit, die übrigen rechnen `par_chunks_mut` |
| `weights::Prefetch` (madvise WILLNEED der Miss-Experten, fire-and-forget) | `cpu_worker.rs:79, 107-113`; `weights.rs:393-402, 297-306` | je Miss-Layer ein Channel-Send |
| globaler rayon-Pool (N Threads) | `main.rs:494` | im Decode-Pfad nicht benutzt [H] |
| HTTP: Accept-Thread + je Verbindung ein Thread, SIGTERM-Wächter | `main.rs:1813, 1820, 1852` | I/O |
| `term::live` Statuszeile (alle 2 s) | `term.rs:108-124` | Log |
| Preload (beim Laden) | `weights.rs:362` | – |
| **Kein** eigener Swap/Adapt-Thread | grep | Swaps laufen im Modell-Thread |

## 3. Swap/Adaption im Decode [C]
- Wann: `after_experts`, wenn `(pos-1)/every < pos/every` (positionsbasiert), nicht im Fast-Path (`gpu_model.rs:3613-3616`). Serve setzt
  `adapt_every=16`, `adapt_swaps=16` (wenn nicht per Env) (`gpu_model.rs:3458-3465`, Aufruf `main.rs:3642`) -> **alle 16 Positionen, bis 16 Tausche je Pool**.
- Was: Zähler zerfallen (`KEEP`/`LONG_KEEP` über alle 10240 Einträge), Auswahl heiß/kalt per Teilsortierung, Tausch bei `heiß >= 1.5·kalt + 2`
  (`expert_cache.rs:252-283`).
- Wie: `place()` kopiert je Matrix (gate, up, down) `gpu.htod(mmap-Slice, pool, off)` (`expert_cache.rs:161-174`), danach `sync_table` (put 256×i32) je
  berührtem Layer (`:176-179, 280`). `htod` (`cuda/mod.rs:845-868`): Quelle ist die **pageable mmap**; < 256 KiB direkt `memcpy_htod_async`,
  ≥ 256 KiB (`RING_MIN`) Host-`memcpy` in einen **gepinnten 64-MiB-Ring** und `memcpy_htod_async` daraus, Event je Stück; Stream = **Hauptstream**
  (außerhalb `batch`). `cold()` (MADV_DONTNEED) ist No-op, wenn die Datei mit 4 GiB Reserve in den RAM passt (`weights.rs:383-389, 315-321`).
- **Synchron im Modell-Thread, zwischen zwei Tokens**: blockiert den Decode host-seitig um die memcpy-Zeit (plus Page-Faults, falls nicht im Page Cache)
  und GPU-seitig, weil die Kopien im Hauptstream vor dem nächsten Graph-Launch liegen. Kein eigener Swap-Stream, kein Thread.
- Nach dem Prefill (nicht Decode, beeinflusst aber den Start): `settle()` mit **unbegrenzten** Tauschen, im Serve danach `reset_counts()`
  (capacity-memory-code.md 3.1).

## 4. Mess-/Debug-Schalter ohne Codeänderung [C]

| Schalter | Wirkung | Fundstelle |
|---|---|---|
| `STRATA_TEST_WORKER_DELAY=<ms>` | Ganzzahl in **Millisekunden** (`Duration::from_millis`). Im Worker **nach** dem Rechnen eines Miss-Layers und **vor** DONE: `thread::sleep(d)`, wenn `(seq·31 + il) % 17 == 0`. Nur Layer mit REQ (≥1 Miss); SKIP-Layer nie. Für ein Token trifft es die Layer mit `il ≡ −31·seq (mod 17)`, also 2-3 der 40 Layer-Indizes (je nach Rest), sofern diese Layer einen Miss haben [C+Rechnung]. Auf CUDA wartet `moe_combine` dann einfach länger (kein Aufgeben). Die Schlafzeit zählt in `worker busy` mit (t0 vor, `fetch_add` nach dem Sleep). Ab ~13-15 s je Wartefall `__trap`. Für kausale Messung: verzögert **nur** die CPU-Seite; effektive Token-Verlängerung = d − (GPU-Schlupf an diesem Layer) [H]. ms-Auflösung ist grob gegen µs-Layerzeiten. | `cpu_worker.rs:68-70, 98, 147-151`; `kernels.cu:3569` |
| `STRATA_NO_GRAPH` | Kein Capture/Replay, jeder Forward launcht alle Kernel einzeln vom Host | `cuda/mod.rs:924-930` |
| `STRATA_CUDA_SYNC` | Keine Graphen + `stream`/`side.synchronize()` nach jedem Launch (Fehlerlokalisierung, verfälscht Timing) | `cuda/mod.rs:442-455, 930` |
| `STRATA_VK_PROF` | Trotz Namen auch auf CUDA: je Token Zeile `greedy_prof pos=..: embed_htod, pass_submit, gpu_wait_dtoh, after_experts, total` in µs (`step_prof` im Sampling-Pfad) | `gpu_model.rs:1483-1505, 1440-1459` |
| `STRATA_ADAPT_EVERY`, `STRATA_ADAPT_SWAPS`, `STRATA_RESET_COUNTS`, `STRATA_FIXED_EXPERTS`/`--fixed-experts`, `STRATA_EXPERT_MB` | Adaption/Platzierung steuern bzw. abschalten (`ADAPT_EVERY=0` schaltet `adapt` ab) | `gpu_model.rs:1146-1148, 3458-3465, 3614` |
| `STRATA_MOE_PREFETCH=1` | L2-Prefetch der vorhergesagten Experten des nächsten Layers (Kernel `moe_prefetch`, zusätzlicher Kernel je MoE-Layer) | `gpu_model.rs:1122-1128, 3486-3495` |
| `STRATA_HUGEPAGE` | `MADV_HUGEPAGE` auf die GGUF-mmap | `gguf.rs:127-131` |
| `STRATA_PRELOAD`, `STRATA_COLD_KEEP` | Page-Cache-Verhalten (`fits_ram`, DONTNEED vs. COLD) | `weights.rs:315-321, 383-389` |
| `STRATA_SCALAR`, `STRATA_AVX512` | CPU-Dot-Kernel umschalten | `cpu_moe.rs:1436-1470` |
| `STRATA_RPW*`, `STRATA_GEMV_BLOCK*`, `STRATA_GEMV_LOADW`, `STRATA_SMEM_CARVEOUT`, `STRATA_VERIFY_GEMM` | GEMV-Tuning bzw. GEMM-Pfad (ändert Kernelnamen!) | `cuda/mod.rs:147-163, 306-320, 690-711`; `gpu_model.rs:1196` |

Zähler/Logs (stderr bei `finish()`, `main.rs:336-354`):
- `expert hit rate X% (N misses), cache swaps N`.
- `worker busy X µs/token`: Summe `busy_ns` über **nur Miss-Layer**, gemessen von *nach* dem Spin (REQ gesehen + Fence) bis *nach* DONE-Write; enthält
  Mailbox-Lesen, Q8_K-Quantisierung, Dots, y-Write, Prefetch-Send und ggf. den Test-Delay; **enthält keine Spin-Zeit** und keine Skip-Layer.
  Geteilt durch `tokens` (Forwards über den Step-Pfad; Chunk-Prefill zählt nicht) (`cpu_worker.rs:98, 151, 195`; `gpu_model.rs:3597, 3611`; `main.rs:346-350`).
- `worker stalls N` = `resumed`, wird nur in `finish()` bei `stalled()` erhöht -> **auf CUDA immer 0** (`gpu_model.rs:2983-3001`, `backend.rs:162`).
- `mailbox traffic: N GPU writes, N host routing reads (fast path ...)` (`main.rs:351-354`).
- Laufend: Statuszeile `decode: X tok/s` alle 2 s (`term.rs:105-124`); `/metrics` nur hits/misses (Vorwissen).

## 5. Optimierungen im Decode-Pfad (je 1 Zeile)

1. Ganzer Token-Forward als **ein CUDA Graph** (Capture beim ersten Mal, dann Replay) — `gpu_model.rs:1963-1970`, `cuda/mod.rs:925-945` [C]
2. Zwei Streams in `batch` -> parallele Graph-Zweige (Router‖Shared, GEMV‖conv_silu usw.) — `cuda/mod.rs:580-586, 898-905` [C]
3. `rms_norm` fusioniert Residual-Add + Norm + int8-Quantisierung der Aktivierung (einmal statt je GEMV-Block) — `gpu_model.rs:3101`, `cuda/mod.rs:1038-1040` [C]
4. Integer-GEMV mit vorquantisierter Aktivierung (`xq`) auf GPU, alle GGUF-Typen nativ (kein Umpacken) — `kernels.cu:941-987`, `gpu_model.rs:3102-3103` [C]
5. `gemvq2`: zwei Matrizen gleicher Form in einem Launch (q+k, beta+alpha, Router+Shared-Gate, Shared gate+up) — `cuda/mod.rs:998-1007` [C]
6. `moe_gemv` gate+up in einem Launch (`grid.z=2`), übersprungene Misses — `gpu_model.rs:3409-3411`, `kernels.cu:939` [C]
7. `conv_silu` mit q/k-L2-Norm fusioniert (dk=128, nt=1) — `gpu_model.rs:3151, 3157` [C]
8. `deltanet_seq` wendet ssm_gates (dt_bias, A) intern an — `backend.rs:~417`, `cuda/mod.rs:1240-1247` [C]
9. `norm_gate` / `swiglu_q` / `attn_merge` quantisieren ihr Ergebnis gleich mit für den folgenden GEMV — `cuda/mod.rs:1225-1227, 1299-1303, 786` [C]
10. `rms_norm_rope`: Q/K-Norm + RoPE + KV-Store in einem Launch — `cuda/mod.rs:1080-1089` [C]
11. Split-K-Decode-Attention (16 Splits) mit eigenem GQA-Kernel ab 2048 Positionen, cp.async bei f16-KV — `cuda/mod.rs:770-787`, `backend.rs:9-13` [C]
12. `moe_route`: TopK + Cache-Lookup + Mailbox-Write + Flag in einem Kernel; ohne Miss nur SKIP-Flag ohne `__threadfence_system` (~4 µs gespart laut Kommentar) — `kernels.cu:3493-3528` [C]
13. `moe_combine`: routed + Shared (Sigmoid-Gate) + CPU-Summe + Residuum in einem Kernel, wartet nur bei Miss — `kernels.cu:3550-3580` [C]
14. Spin-Mailbox in host-gemapptem gepinntem Speicher statt Stream-Syncs je Layer — `cpu_worker.rs:1-6`, `cuda/mod.rs:954-965` [C]
15. Argmax auf der GPU, nur 4 B DtoH je Token — `main.rs:2995`, `gpu_model.rs:1491-1492` [C]
16. Host-Wait pollt ein Event mit Pausen statt Driver-Tight-Spin (+2 % Decode laut Kommentar) — `cuda/mod.rs:790-800` [C]
17. CPU-Experten: Aktivierung -> Q8_K, Integer-Dots (AVX2, AVX-512 opt-in), gate+up aller Miss-Experten in einem Parallel-Pass, down in einem zweiten, `par_chunks_mut(16)` — `cpu_moe.rs:28-44, 1436-1470, 1496-1550` [C]
18. Worker-Schleife läuft auf einem Pool-Thread und rechnet mit (~12 µs/Layer laut Kommentar) — `cpu_worker.rs:71-75` [C]
19. Threads = physische Kerne (keine SMT-Geschwister) — `main.rs:488-495` [C]; **kein Thread-Pinning/Affinity, kein mlock** (grep ohne Treffer außer Vulkan/HIP/deepseek) [C: Abwesenheit]
20. MADV_WILLNEED-Vorlesen der Miss-Experten eines Layers in eigenem Thread — `cpu_worker.rs:107-113`, `weights.rs:297-306` [C]
21. Huge Pages nur opt-in (`STRATA_HUGEPAGE`) — `gguf.rs:127-131` [C]
22. CPU-Experten bleiben im GGUF-Layout der mmap (kein Repack); GPU-Slot hält gate+up+down zusammenhängend, 16-B-aligned — `expert_cache.rs:14, 78`, Vorwissen [C]
23. Adaptiver Expert-Cache (alle 16 Pos., ≤16 Swaps/Pool, synchron) + Profil-Persistenz — `expert_cache.rs:252-283`, `gpu_model.rs:3458-3465` [C]
24. Große H2D über gepinnten 64-MiB-Ring — `cuda/mod.rs:73-76, 851-866` [C]
25. Optional L2-Prefetch nächster Layer (`STRATA_MOE_PREFETCH`, aus) — `gpu_model.rs:3486-3495` [C]

## 6. Sampling / Output-Head [C]
- Greedy ohne Grammatik/logit_bias (Serve-Default): `gemv_<typ>` LM-Head im Graph, dann `argmax_part` + `argmax_rows` auf der GPU,
  **DtoH = 4 B (ein i32) je Token** (`gpu_model.rs:1491-1492`). Plus HtoD je Token ≈ n_embd·4 B Embedding + 16 B step/rope [H: 8 KiB bei n_embd 2048].
- Sampling (`temp>0`) oder Grammatik/logit_bias: `GpuModel::step` holt die **vollen Logits**, n_vocab·4 B (≈ 1 MB bei ~248k Vokabular [H]),
  Sampling auf der CPU (`smp.pick`) (`gpu_model.rs:1450`, `main.rs:2978, 2998`).
- Mailbox-Verkehr (Zero-Copy, nicht als Memcpy sichtbar) je Layer: GPU schreibt 3·k Worte + Flags; bei Miss zusätzlich h (n_embd f32) und liest y (n_embd f32) im `moe_combine` (`kernels.cu:3515-3527, 3577`).

## 7. Offen
1. Exakte Tensortypen der UD-Q4_K_XL-Datei (bestimmen die `gemv_<typ>`-Namen und ob `gemvq2` paart) — mit `rustingstrata info` prüfbar, hier nicht gemacht.
2. Wie CUPTI Kernel aus Graph-Zweigen dem Stream zuordnet (Launch-Stream vs. Capture-Stream): nicht aus RS-Code ableitbar [H: Launch-Stream, Graph-/Node-ID unterscheidet].
3. Kosten der Host-Lücke zwischen Tokens (Tokenizer, SSE, `after_experts` über 40 Layer, adapt-Sortierung) nicht quantifiziert; `STRATA_VK_PROF` misst `after_experts` getrennt.
4. Ob `fits_ram()` auf der Testmaschine wahr ist (22 GB + 4 GiB <= RAM): bestimmt, ob `cold()` nach Swaps Seiten wirft. Nicht geprüft.
