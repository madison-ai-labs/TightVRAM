# VRAM-Aufteilung, Dynamik, Adaption, Messbarkeit: PolyStrata und RustingStrata (Code-Lesung)

Stand 2026-11-26. Nur gelesen (auf der Testmaschine), nichts gebaut/gestartet. Quellen: `~/src/iee/PolyStrata` @ d62dfac, `~/src/iee/RustingStrata` 1.3.7.
Evidenz: **[C]** Code gelesen, **[D]** Doku/Kommentar im Code, **[H]** Hypothese/Schluss ohne direkte Belegstelle. Pfade: P = `PolyStrata/engine/src/poly/`, PS = `PolyStrata/terminal/serve/`, R = `RustingStrata/src/`.

## 0. Kurzfassung

- **RustingStrata: Plan fix.** Alle Posten (Basis, KV für die volle `--ctx`, Prefill-Scratch, Expert-Slots) werden beim Laden einmal angelegt; KV und Expert-Slots tauschen zur Laufzeit nichts. Der Expert-Cache ändert nur den *Inhalt* seiner festen Slots. [C]
- **PolyStrata: Plan dynamisch.** KV wächst in 4096-Zeilen-Schritten (VMM-Seiten) mit der Sequenzlänge, der Expert-Cache gibt dafür Slots ab und holt sie zurück; Prompt-Puffer werden dem Expert-Cache zwischen Prompts geliehen; ein Wächter (`mind_vram`) passt die Cachegröße vor jedem Request an das aktuell freie VRAM an. Daher „2757 -> 2548 experts". [C]
- Beide haben die Expert-Zahl nicht als Flag, sie ergibt sich aus „frei minus Reserve/Margin". [C]

## 1. VRAM-Aufteilung

### 1.1 RustingStrata (Qwen3.6-35B-A3B, 40 Layer, 10 Attention-Layer, 256 Experten/Layer)

Plan-Zeile: `R/gpu_model.rs:1129-1136`. Reihenfolge in `load_part` (`R/gpu_model.rs:660-1131`): Gewichte hochladen, Zustände/KV allozieren, Prefill-Scratch, dann Expert-Cache mit **Rest**.

| Posten | Wo | Formel | Abhängigkeit |
|---|---|---|---|
| Basisgewichte (alles außer `_exps`: Attention, GDN-Projektionen, Router, Shared Expert, Output) | `upload` pro Tensor, `gpu_model.rs:662-760` | Summe der Nicht-Experten-Tensoren | konstant (~2,1 GB hier, s. u.) |
| KV-Cache | `gpu_model.rs:758-759`, Anzeige `:1131` | `2(K,V) * 2 B * kv_words(ctx*kv) * n_attn_layer`, `kv = n_head_kv*head_dim` (hier 512) | **linear in `--ctx`**, vorab komplett (`gpu.zeros`) |
| `kv_words(n)` je KV-Typ | `R/cuda/mod.rs:1337-1339` | f16: n, q8: n*17/32, q4: n*9/32, q2: n*3/16 | `--kv` |
| GDN/SSM-Zustand | `gpu_model.rs:752-754` | je Delta-Layer `4*((ssm_conv-1)*channels + nv*dv*dk)` B (f32), mal Slots (`--parallel`) | konstant (klein), x`--parallel` |
| Prefill-Scratch | `R/gpu_model/prefill.rs:34-98` (`Scratch::new`, `bytes()`), Aufruf `gpu_model.rs:1055` | Slab `~ chunk*(hd+ne + Summe der take()-Breiten)*4 B` + `ints 3*chunk*k*4` + `tiles` + **Staging `3*STAGE(16)*stage_bytes`** (`prefill.rs:12,88`) | **linear in `--chunk`** (Default 4096, `main.rs:470,573`), gedeckelt `chunk.min(ctx)` |
| Expert-Slots | `ExpertCache::new`, `R/expert_cache.rs:65-135`; Budget `gpu_model.rs:1108-1119` | `budget = free1 - vram_margin`; `frac = min(1, budget/total)`; Slots je Pool `frac*k`; Slotgröße = gate+up+down je 16 B ausgerichtet | Rest |
| Margin | `--vram-margin`, Default 512 MB (`main.rs:2383`); Check `free1 >= min(margin,512MB)` `gpu_model.rs:1098-1101` | fest | Flag |
| CUDA-Kontext | nicht im Plan: `free0` wird *nach* Kontexterzeugung gemessen (`gpu_model.rs:706`) | - | zählt zur Margin/Rest [H] |

Verifikation an den Logzahlen [C+Rechnung]:
- KV: `2*2*(131072*512)*10 Attn-Layer = 2,68e9 B = 2560 MiB` ✓; bei ctx 4096: 80 MiB ✓. (Qwen3.6: 20 KiB/Token f16.)
- „weights+state+scratch" = `free0 - free1`: 5216 - 2560 - 555 = 2101 MB; 2752 - 80 - 555 = 2117 MB. Also ~2,1 GB Basisgewichte + State, +16 MB Rest. Die 555 MB sind der Prefill-Scratch (`p.bytes()`), unabhängig von ctx bei ctx >= chunk. Bei ctx 4096 ist `chunk.min(ctx)` = 4096 = Default-chunk, daher gleich. [C]
- Expert-Slots: 1867 -> 4324 MB (+2457 MB) = KV-Differenz (2480 MB) minus ~23 MB. ✓ Die Slots schlucken exakt, was KV und Kontext nicht brauchen. 1867 MB/1019 = 1,83 MB je Expert; 4324/2360 = 1,83 MB ✓.
- Summe: 5216+1867 = 7083 MB + 512 Margin ≈ 7595 MB = nutzbarer freier VRAM der 8-GB-Karte nach Kontext (≈ 8192 - Fremdbelegung/Kontext) [H].
- **Schalter**: `STRATA_EXPERT_MB` überschreibt das Slot-Budget (`gpu_model.rs:1108-1116`, 0 = keine Slots) [C]. Sonst gibt es keine Expert-Anzahl-Flag.
- Wirkung von `--chunk` (Scratch) und `--ctx` (KV): jede ersparte MB wird 1:1 zu Expert-Slots (÷1,83 MB je Expert). Bsp.: `--chunk 1024` würde den Slab etwa vierteln (nur Slab, Staging-Anteil ist chunkunabhängig) [H, nicht nachgerechnet].
- `--parallel N`: KV und State pro Slot (`gpu_model.rs:758-759, 752`), `fit`-Rechnung `:719-723` [C].

### 1.2 PolyStrata (Qwen3.6, `qwen35.cpp`)

| Posten | Wo | Formel / Verhalten |
|---|---|---|
| Basisgewichte | `Engine::load`, Experten-Mapping aus GGUF in place (`P/engine.cpp` Ladepfad) | konstant; nicht gemessen [offen: Betrag] |
| KV-Cache | Adressraum `reserved` für `--max-context` vorab reserviert, **gemappt nur bis `kv_rows_`** (`cover()`, `P/engine.cpp:1681-1727`; `kv_rows_for()` `:1729-1732`) | fp16: 2 * 2 B * 512 * 10 Attn-Layer = 20 KiB/Token (Rust-Log bestätigt dieselbe Geometrie). Gemappt: `ceil((end + kv_ahead 1024)/kv_grow 4096)*4096` Zeilen, Obergrenze `max_context`. (`runtime.hpp:66`: `kKvGrow=4096, kKvAhead=1024`; mit `--batch` 1024/256, `:70`) |
| KV q8_0 (CUDA) | `P/qwen35.cpp:205-225` | ein Array Codes + ein Array Scales je Sequenz, wächst in 2-MB-Seiten |
| GDN-State | `state_` (`copy_seq`, `engine.cpp:1664`) | konstant, klein |
| Prompt-Puffer (`gu_,hx_,dx_,mq_,...`) | `engine.cpp:3995-4036` | linear in `--prompt-batch` (Default 1024, `engine.hpp:77`; Kommentar: ~1,4 MiB VRAM/Token Scratch); in `prompt_map_` per VMM, **dem Expert-Cache zwischen Prompts geliehen** (`lend_prompt()` `:2784-2800`, `take_prompt()` `:2746`) |
| Produkt-Arbeitsspeicher (`work_map_`) | `:4026-4036` | ebenso geliehen |
| Staging-Puffer für Experten außerhalb VRAM | `stage_mib` Default 128 MiB (`engine.cpp:4108-4125`), beim langen Prompt auf Layergröße verbreitert (`widen_stage` `:2830-2860`), danach `narrow_stage` | Der Cache gibt dafür Experten ab und holt sie zurück |
| Expert-Cache | `fill_expert_cache()` `:2335-2540` | `arena = min(alle Experten, free - reserve, ...)`; Auswahl nach `Nutzung/Byte` (Profil + `use_`), `:2395-2415` |
| Reserve | `--vram-reserve-mib`, mindestens 256 (`:2339`), Default `total>>25` clamp 256..768 MiB bzw. `>>24` clamp 512..1024 bei knappem RAM (`:784-787`) | Start mit `--vram-reserve-mib 512` -> 512 MiB |
| Aufnahmen (CUDA-Graphen) und Bibliotheksspeicher | kommt aus der Reserve (`:2326-2329`: „180 MiB in der ersten Request"), `graph_room()`/`rec_room_mib_` (`:6981-7090`) | im ersten Request ~180-200 MiB |
| cuBLAS/CUDA-Kontext | nicht ausgewiesen [offen] |

Zur Logzeile „2407 of 10240 routed experts (4.3 GiB)" beim Start: Cache wird bei `cover(1)` (`engine.cpp:3873`, nur 4096 KV-Zeilen = 80 MiB gemappt) und gelieferten Prompt-Puffern bemessen, d. h. **mit minimalem KV** (+ Reserve 512 MiB); die Kontextgröße 131072 spielt beim Start-Cache keine Rolle [C]. Das ist der Hauptunterschied: RS bucht 2560 MiB KV im Voraus, Poly erst bei Bedarf. Der Preis steht in 2.

**Formel Poly (zu jedem Zeitpunkt)** [C+H]:
`Expert-Cache ≈ frei_nach_Basis - Reserve(512) - KV_gemappt(20 KiB * gemappte Zeilen) - Staging(128 MiB, bei langem Prompt breiter) - geliehene Prompt-Puffer (bei Prompt) - Aufnahmen`.
Beispiel Log: 2757 -> 2548 Experten (-209 Experten ≈ -0,4 GiB bei ~1,9 MB/Slot, bei Q4_K_M-Slotgröße; 4,55 GiB bei 2548 -> 1,83 MB/Expert) ≈ ein bis zwei KV-Schritte (1 Schritt = 4096*20 KiB = 80 MiB) plus Aufnahmen [H].

## 2. Dynamik

### 2.1 RustingStrata [C]
- KV: **vorab voll für `--ctx`** (`gpu.zeros(kv_words(ctx*kv))` je Attn-Layer und Slot, `gpu_model.rs:758-759`). Nichts wächst/schrumpft.
- Expert-Cache: einmalige Allokation (`expert_cache.rs:105-117`; bei Alloc-Fehler Retry mit -10 %). Pools fest; `place()`/`swap()` überschreiben nur Slotinhalte (`expert_cache.rs:161-174, 262-283`). Kein Tausch mit KV, kein Auf-/Abbau.
- Schalter: `--ctx`, `--kv`, `--chunk`, `--vram-margin`, `STRATA_EXPERT_MB`; `--fixed-experts`/`STRATA_FIXED_EXPERTS` = kein Profil, nie bewegen (`expert_cache.rs:95`); `STRATA_ADAPT_EVERY/SWAPS`, `STRATA_RESET_COUNTS` (`gpu_model.rs:1146-1148`). Serve-Modus: `adapt_every=16, adapt_swaps=16`, wenn nicht per Env gesetzt (`:3462-3463`).
- Fazit: kein „Expert-Zahl-vs-Kontext"-Tausch zur Laufzeit; wer mehr Experten will, startet mit kleinerem `--ctx`/`--chunk` neu. `/api/load` kann Optionen ändern (`main.rs:415-428`: ctx, kv, vram_margin, chunk), das lädt neu [C].

### 2.2 PolyStrata [C]
Auslöser der Logzeile `the expert cache A -> B experts (X GiB) for the VRAM free now, N MiB left`: `main.cpp:1605-1610`: **vor jedem Request** ruft der Server-Loop `engine.mind_vram()`; liefert es `true` (Cache geändert), wird die Zeile gedruckt.
`mind_card_vram()` (`engine.cpp:2705-2735`), ohne `--vram-pool` (Default aus, `engine.hpp:69`) und mit VMM:
1. erster Aufruf (`minds_++ == 0`): nichts (vor erstem Request nichts aufgezeichnet).
2. `keep = (reserve_gegeben || ram_tight ? reserve_mib : max(reserve/2,128)) + rec_room_mib_`. Mit `--vram-reserve-mib 512` also `keep = 512 + rec_room`.
3. `free < keep/2` -> `shrink_cache(keep - free)` (gibt die am wenigsten genutzten Experten her, **Cache schrumpft**; das ist „2757 -> 2548" mit 526 MiB übrig).
4. `free >= keep + kArenaPiece` -> `grow_cache(free - keep)` (**Cache wächst**, füllt mit den meistgenutzten fehlenden; „1680 -> 1722").
Andere Auslöser für Größenänderung:
- `cover(end)` (`:1681-1727`): wächst der KV über `kv_rows_`, wird das Fehlende (4096-Zeilen-Schritte) gemappt; reicht `free` nicht (`free_b < more + quarter(reserve/4)` oder über `budget_`), `shrink_cache(cut)` (`:1711-1718`). **KV nimmt Slots vom Expert-Cache.**
- `trim_kv(n)` (`:1754-1776`, Aufruf `main.cpp:431-436`): beginnt ein Request mit kürzerem Kontext als zuvor (+ der Request davor), werden KV-Seiten freigegeben; danach `mind_vram()` -> Cache wächst. Log: „the attention caches gave back X GiB ... the expert cache A -> B".
- `lend_prompt()/take_prompt()` (`:2746-2800`): bei Prompt-Batches >= `kStageRows` (32) holt sich der Prompt die Puffer (Prompt-Puffer + Work) vom Cache (kleinste Experten raus), danach Rückgabe. `widen_stage()/narrow_stage()` analog (`:2830-2870`). Bei langen Prompts erklärt das „1680 -> 1722": nach der Verbreiterung/Rückgabe mehr Platz [H zur genauen Zeile].
- `graph_room()` Zeile „VRAM for recordings: the expert cache %d -> %d" (`engine.cpp:7086`).
- `resize_cache()/POST /v1/vram` (`main.cpp:1318-1335`, `PS/server.py:5543-5570`): Betreiber-Resize; `--vram-pool`, `--kv-whole` (`engine.hpp:107`, `main.cpp:2157`) ändern das Modell: `--kv-whole` mappt KV für die ganze Kontextlänge beim Laden (Cache dann klein, aber stabil), `--vram-pool` claimt einmal alles (`:2395-2435`).
- Sonderfall: **Wenn alle Experten in VRAM passen** (`all_cached()`), mappt Poly KV vorab komplett (`engine.cpp:3531-3545`) [C]. Auf 8 GB nicht der Fall.
- `STRATA_FREEZE_EXPERTS` blockiert `shrink_cache`, `mind_vram`, `resize_card_cache` (`:1796ff, 2701, 2648`): dann ändert sich Cache nur zwischen Requests per Operator-Resize. **Folge für Messung: mit Freeze ändert sich der Cache während der Antwort nicht, aber KV-Wachstum kann trotzdem `cover()` -> `shrink_cache` auslösen?** `shrink_cache` kehrt bei Freeze früh zurück (Kommentar `:1799-1803`) -> dann kann `vmm_map` fehlschlagen statt Cache zu verkleinern [H, Rest der Funktion nicht gelesen].
- KV vs. Experten: KV-Zuwachs entzieht Experten (`cover`), KV-Rückgabe gibt sie zurück (`trim_kv`+`mind_vram`). Hysterese: im Poolmodus bleiben „zwei Schritte KV-Wachstum" frei (`kv_step_bytes`, `:2716`), im Default (kein Pool) nicht.

Schalter Poly (Flags): `--max-context`, `--kv`, `--vram-reserve-mib`, `--prompt-batch`, `--stage-mib`, `--stage-read-mib`, `--kv-whole`, `--kv-resident N` (Rest streamt aus RAM), `--vram-pool`, `--expert-swaps`, `--no-gpu-experts`; Env: `STRATA_FREEZE_EXPERTS`, `STRATA_GPU_EXPERTS=N`, `STRATA_POLY_BELL`, `STRATA_POLY_AHEAD`, `STRATA_POLY_MIRROR`, `STRATA_POLY_CARD_FAR` [C: Fundstellen oben].

## 3. Ersetzungs-/Adaptionspolitik

### 3.1 RustingStrata [C]
- Zähler pro (Layer,Expert): `counts` (Zerfall `KEEP=0.95` je `adapt`) und `long` (`LONG_KEEP=0.999`) (`expert_cache.rs:10-12,252-257`).
- Trigger: `after_experts()` (`gpu_model.rs:3596-3619`): nach jedem Forward; `adapt` wenn `(count-nt)/every < count/every` (alle 8 Tokens Default, im Serve 16) und nicht `fast` (nicht vollresident). **Pro Pool bis `max_swaps`** (64 / Serve 16) kalte Slots gegen heißere nicht-residente tauschen; Bedingung `heiss >= 1.5*kalt + 2` (`expert_cache.rs:268`). Sortierung nach `counts`.
- Nach dem Prefill: `settle()` faltet die Prompt-Routing-Zähler (auf Steady-State-Größe skaliert) ein und tauscht **unbegrenzt** (`usize::MAX`) (`expert_cache.rs:232-247`, Aufruf `prefill.rs:169-176,151`). Im Serve: danach `reset_counts()` (`set_decode_only`, `gpu_model.rs:3458-3470`, `prefill.rs:153`), damit die Antwort die Platzierung bestimmt.
- Synchron: `place()` -> `gpu.htod` aus dem mmap-GGUF (pageable) im Rechenthread (`expert_cache.rs:161-170`); `cuda/mod.rs:845-860`: kleine Kopien `memcpy_htod_async` auf dem Haupt-/Side-Stream, ab `RING_MIN` über einen gepinnten Ring (`RING`, `ring.lock()`) mit Event-Synchronisation. Kein eigener Swap-Thread; Swaps passieren zwischen Forwards (also *auf* dem kritischen Pfad, bis 16/64 Experten x 1,83 MB je 16/8 Tokens) [C: Aufrufstelle; Dauer H].
- Profil zwischen Läufen: `$XDG_CACHE_HOME/rusting_strata/profile-...f32` (`expert_cache.rs:57-60,285-300`), Schlüssel ohne Dateiname (Bestehende Notiz bestätigt).
- Prefill-Experten außerhalb: **nicht über den Cache**, sondern Staging über PCIe: Gruppen zu `STAGE=16` Experten, 3 Staging-Drittel, die Kopie der Gruppe s läuft neben GEMMs der Gruppe s-2 bzw. der resident-Chunks (`prefill.rs:640-740`, `g.beside`, Side-Stream, `beside_overlaps()`); Host-Vorlese-Thread `pre.send(...)` [C].

### 3.2 PolyStrata [C]
- Zähler: `use_[i]` (insgesamt, Profil-Quelle), `recent_[i]` (Nutzung je geschriebenem Token, **halbiert alle `kSwapHalf=128` Token**, `runtime.hpp:43-47`; `engine.cpp:3103,3182-3183`). `follow(written)` wird je Fenster/Token aufgerufen.
- Trade-Regel (`engine.cpp:3205-3260`): pro Slotgröße die Top-`n_free` Kandidaten „rein" (`recent >= kSwapMin`, nicht schon unterwegs) und „raus" (`recent` aufsteigend); Tausch nur wenn `in.recent >= 2*out.recent + kSwapMin`; größter Gewinn zuerst. `n_free` = freie Swap-Slots = bis zu `--expert-swaps` (Default 64: `engine.cpp:3628`; 0 = Cache bleibt wie geladen, `start_swaps()` startet dann nichts `:2614`). **„Bis zu N unterwegs"**: es sind max. N Uploads gleichzeitig in Flug, nicht N pro Schritt; je `follow()` werden so viele neue Tausche gestartet, wie Slots frei sind. Mit `card_far_` höchstens `kFarTrades=4` je Fenster.
- Asynchron: eigener Thread `follow_loop()` (`engine.cpp:2994-3075`) + eigener Stream `swap_st_` (non-blocking). Pfad: mmap/Spiegel -> **gepinnter Puffer** (`swap_pin_[2]`, je `slot_max_`, doppelt gepuffert, Events) -> `cudaMemcpyAsync` H2D auf `swap_st_`. Mit gepinntem Spiegel (`mirror`) direkt Spiegel -> Karte ohne Zwischenkopie. Der Slot wird erst bei Ankunft (`cudaEventQuery`, `follow()` `:3112-3150`) in `L.slot[e]` gesetzt; bis dahin rechnet die CPU den Experten. Der Rechenthread blockiert nicht [C]. Ausgelagerter Experte wird ggf. in den Spiegel zurückkopiert (`spare`).
- Initialbelegung: nach `use_/Byte` mit Profil (`prior_`) (`:2395-2415`). Profil wird nach Antwort max. alle 10 s zurückgeschrieben (laut bestehender Notiz).
- Prompt-Prefetch: Prompt-Batches kopieren nicht-gecachte Experten über Staging (`plan_ahead`, `engine.cpp:2975-2985`; `stage-ahead` ab 1024 Tokens). Zusätzlich `vram_ahead()` (`STRATA_POLY_AHEAD=0` aus, `:6244-6250`): vor dem Layer-Routing werden wahrscheinliche Misses voraus hochgeladen; Zähler `ahead_sent/ahead_used`.

## 4. Messbarkeit

### 4.1 PolyStrata [C]
| Größe | Wo | Sichtbar über |
|---|---|---|
| Hits/Lookups je Request (nur Decode-Anteil, „a prompt batch's go through VRAM either way") | `DONE`-Zeile Felder 9/10 (`main.cpp:1660-1666`, Delta von `stats().gpu_experts/cpu_experts`); Python `_parse_done` `PS/server.py:1381-1401` | (a) **Server-stdout**: `[strata] done: N tokens in … s (… tok/s) (finish, cancel=…), expert cache XX.X% hit (+Y% of routed experts over PCIe)` (`server.py:7248-7250`); (b) **`GET /metrics`**: `requests[]` je Request mit `hit_rate`, `pcie_share`, `ram_blobs`, `file_blobs`, `file_mb`, `prompt_read`, `reused`, `decode_tok_s`, `drafts_*` (`server.py:7198-7222`, `5831-5895`); `/metrics/prometheus` hat Latenz/Throughput-Totale (`:5896`) - ob Hit-Zähler enthalten **nicht gelesen** [offen] |
| Swaps gesamt | `Stats::swapped_experts` (`engine.cpp:3144`) | nur im One-Shot-Pfad `--tokens` (`main.cpp:1769-1782`): stderr „… experts swapped into VRAM"; **im Serve-Modus nicht ausgegeben** [C: kein Print in der Serve-Schleife] |
| CPU-Expertenzeit/Token, Router-Wartezeit/Token | `Stats::cpu_ms`, `route_wait_ms` (`engine.cpp:5235,5582,5807,6484,6875`) | nur `--tokens`-Pfad (`main.cpp:1777-1778`: „CPU experts X ms/token, router wait Y ms/token"); **Serve: nicht ausgegeben** |
| übertragene Bytes | kein Zähler [C: grep]. Ableitbar: `swapped_experts * slot_bytes`, `ahead_sent`, `file_mb` (DONE Feld 14) | |
| Cache-Größe/Reserve | stderr-Zeilen: „the expert cache A -> B experts (X GiB) … N MiB left" (`main.cpp:1608`), „VRAM %d MiB kept free …" (`:1327`), `VRAM reserve_mib=… expert_slots=…` Antwort auf VRAM-Kommando (`:1331`), `engine.info["vram"]` (`server.py:1463`) | Serverlog `terminal/strata-<m>.log` |
| Tail-Skip | `tail_experts` | nur `--tokens` |

Minimaler Einstieg ohne Codeänderung: `/metrics` (history) vor/nach der Messung + Server-stdout-Zeile. Für Swaps/CPU-ms im Serve-Betrieb müsste man `ss.engine.stats()` nach dem `DONE`-printf (`main.cpp:1660-1666`) auf stderr ausgeben (Hinweis, nicht geändert): `Stats` hat bereits alle Felder. Alternative ohne Server: `strata-poly --tokens … ` One-Shot liefert alles in einer stderr-Zeile.

### 4.2 RustingStrata [C]
- `/metrics`: `strata_expert_hits_total`, `strata_expert_misses_total` (`serve.rs:596-597`), seit Modellladen, aus `GpuModel.hits/misses`.
- stderr (nur bei `finish()`): „expert hit rate X% (N misses), cache swaps N" (`main.rs:344`), „worker busy X µs/token, worker stalls N" (`main.rs:350`) -- kein Endpoint für Busy.
- **Warum im Prefill nur ~2500 Lookups je Request, unabhängig von der Promptlänge** [C + Rechnung]: Hits/Misses werden ausschließlich in `after_experts()` gezählt (`gpu_model.rs:3596-3612`) und im MTP-Pfad (`:2965-2972`). Der Chunk-Prefill (`prefill_chunk`, `prefill.rs:343ff`) ruft weder `after_forward` noch `after_experts` auf, nur `cache.record_prompt(il, &ids)` (`prefill.rs:620`) - das zählt in `prompt`-Zähler, **nicht** in `hits/misses`. Experten außerhalb werden im Prefill nicht auf der CPU berechnet, sondern per PCIe-Staging auf die GPU (`prefill.rs:640-740`), sind also gar keine „Misses". Einzige Zählstellen pro Request: Tokens, die über `step` laufen (Antwort-Tokens und evtl. Prompts `< --short`, `prefill_with` `prefill.rs:138`). Ein Token = 40 MoE-Layer x 8 = **320 Lookups** -> 2500 ≈ 7,8 Tokens. [H: Es sind die ersten/erzeugten Tokens deiner Testantwort bzw. der letzte Prompt-Schritt; zu prüfen: `max_tokens` der Messanfragen]. Der Batch-Pfad `prefill.rs:941` ruft `after_experts` nur im `--parallel`-Zeilenmodus.
  - Konsequenz: RS-Hit-Rate ist reine **Decode-Hit-Rate**; Prefill-Misses stecken in der Prefill-Zeit, nicht im Zähler. Das entspricht Poly (DONE-Hits sind „Decode-Anteil").

## 5. CPU/GPU-Überlappung

### 5.1 RustingStrata [C]
Pro MoE-Layer (`R/cpu_worker.rs:1-6`, 92): GPU berechnet Router + Top-k, schreibt IDs/Gewichte/Slots und bei Miss die normalisierte Aktivierung in **host-gemappten gepinnten Speicher** (Mailbox) und hebt ein Request-Flag (bei Layern ohne Miss ein Skip-Flag). Der CPU-Worker (rayon-Pool, `--threads`, Default physische Kerne) **spinnt** auf dem Flag, rechnet die Misses (Q8_K-Integer-Dots), schreibt die gewichtete Summe zurück und hebt DONE. GPU rechnet **parallel** Treffer + Shared Expert; der Combine-Kernel auf der GPU wartet nur bei Miss auf DONE (Flag-Polling im Kernel), keine Host-Stream-Syncs je Layer. Die Hit-Seite wartet also auf die CPU, wenn die CPU-Seite länger braucht (Layer-Latenz = max(GPU-Treffer, CPU-Misses) + Mailbox-Roundtrip). Loggt: `worker busy µs/token`, `worker stalls` (Ende), nichts je Layer [C].

### 5.2 PolyStrata (Qwen3.6, Host-Routing, kein Türklingel-Modus) [C]
- `bells()` ist nur für Inkling2 `true` (`inkling2.hpp:149`); für Qwen3.6 routet der **Host** (`moe()`, `engine.cpp:5218ff`), außer `all_cached()`/`card_far_` (`card_routes()` `engine.hpp:1218`; `card_far_` wird beim Start per Messung entschieden: Zeile „a token's experts the card lacks … routed on the host … / card", `engine.cpp:6232-6235`).
- Pro Layer: Router läuft auf der GPU; der Host wartet `cudaEventSynchronize(ev_)` (`moe()` `:5220-5236`, **Router-Wait**, `Stats::route_wait_ms`), liest die IDs, teilt in gecachte (Slot vorhanden) und Host-Experten. Dann läuft parallel: ein **eigener Thread (`aside_`)** gibt die GPU-Launches der gecachten Experten ab (`launch`/`aside_->start`, `:5420-5540,5560-5575`), während die CPU-Threads (`cpu_experts(*workers_,…)`) die Misses rechnen; danach `aside_->finish()`, die CPU-Summe wartet in `h_cpu_`, `moe_add()` (`:5586`) addiert sie auf der GPU (`axpy` auf `st_`). Die GPU-Seite arbeitet während der CPU-Experten, es gibt je Layer genau einen Host-Sync (Router) + einen Join (CPU fertig -> H2D `h_cpu_` -> `moe_add`). Zusätzlich `vram_ahead` (Prefetch des nächsten Layers, `ahead_dev_`).
- Messbar: `route_wait_ms` und `cpu_ms` pro Token **nur** im `--tokens`-Lauf (s. 4.1). Der Server-Modus loggt sie nicht.

## 6. Offene Punkte

1. Poly-Basisgewichte (Betrag) und CUDA-/cuBLAS-Kontext nicht ausgewiesen; nur messbar über `nvidia-smi` minus Cache/KV. [offen]
2. Poly `shrink_cache` bei `STRATA_FREEZE_EXPERTS` und gleichzeitigem KV-Wachstum: Verhalten (Abbruch? Fehler beim Map?) nicht zu Ende gelesen (`engine.cpp:1796-1860`). Relevant für Messläufe mit Freeze und langen Kontexten.
3. Poly `/metrics/prometheus`: ob Hit-/Swap-Zähler enthalten sind, nicht gelesen.
4. RS 2500 Lookups/Request: Erklärung 7,8 Tokens x 320 ist Rechnung [H]; durch Logs mit bekannten `max_tokens` und `/metrics`-Delta prüfbar.
5. RS Swap-Kosten im Rechenpfad (htod aus pageable mmap, Ring bei `RING_MIN`) sind nicht gemessen; Größenordnung: pro `adapt` bis 16/64 Experten x 1,83 MB. Poly macht dasselbe asynchron mit Pinned-Buffer. Nicht quantifiziert. [offen]
6. RS Vulkan-/andere Backends nicht betrachtet; Poly Metal/HIP-Pfade nicht betrachtet.
7. Poly: Genauer Betrag, um den KV+Prompt-Puffer+Staging die Cachegröße auf 8 GB drücken, aus Logs ableitbar (Start: 2407 Experten x 1,83 MB = 4,3 GiB ✓), nicht aus Code hergeleitet.
