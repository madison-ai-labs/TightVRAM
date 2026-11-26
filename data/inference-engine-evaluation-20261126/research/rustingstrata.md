# RustingStrata: Recherche fuer die Engine-Evaluation

Stand: 2026-11-26. Quelle: Klon /tmp/iee-src/RustingStrata, gepinnt auf e3a7e43fc454d70fb9f124164fc53f7250d54508
(Version 1.3.7 laut Cargo.toml; juengstes GitHub-Release ist v1.3.6, der Pin liegt also einen Commit-Stapel davor/darueber).
Nichts gebaut, nichts ausgefuehrt, nur gelesen. Kennzeichnung: **[Code]** aus Quelltext, **[Doku-extern]** Herstellerangabe
(README/docs, nicht von uns gemessen), **[Vermutung]** meine Ableitung, ungeprueft.

## 0. Kurzfassung

Reine Rust-Engine fuer GGUF-MoE-Modelle, die nicht in den VRAM passen. Kein ggml, keine C++-Kernel. CUDA-Kernel werden zur
Laufzeit per NVRTC kompiliert (ein einziges `kernels.cu`, 15 s beim ersten Start), dieselben Kernel laufen als SPIR-V auf
Vulkan. Experten ausserhalb des VRAM rechnet die CPU gleichzeitig zur GPU; die VRAM-Belegung passt sich dem beobachteten
Routing an. Projekt ist 7 Wochen alt (erster Commit 2026-10-06, 1016 Commits, ueberwiegend ein Autor), sehr schnelles
Tempo (1.3.3 bis 1.3.7 innerhalb von zwei Tagen).

## 1. Architektur

### 1.1 Crate-Struktur [Code]
- **Ein** Cargo-Paket `rusting_strata` 1.3.7, Edition 2024, lib + bin (`Cargo.toml:1-10`, `src/lib.rs`), kein Workspace.
  Binary: `target/release/rustingstrata`. 144 Pakete in Cargo.lock, keine git-Abhaengigkeiten.
- Wichtige Abhaengigkeiten (`Cargo.toml:12-28`): `cudarc 0.19` (nur driver+nvrtc-Bindings, `dynamic-loading`, Feature
  `cuda-13010`), `ash 0.38` (Vulkan), `tokenizers 0.20` (onig), `memmap2`, `rayon`, `half`, `clap`, `ureq`+rustls,
  `image` (Vision).
- Modulkarte (README "Source map" + Dateigroessen): `gguf.rs` (626 Z., Leser), `quant/mod.rs` (487, Dequant-Referenz),
  `model.rs` (1549, CPU-Referenz-Forward, "correctness oracle", `model.rs:2`), `cpu_moe.rs` (1797, schnelle CPU-Expertenpfade),
  `cpu_worker.rs` (216), `expert_cache.rs` (403), `gpu_model.rs` (3666) + `gpu_model/prefill.rs` (944), `backend.rs` (586,
  Trait `Backend`), `cuda/mod.rs` (1745) + `cuda/kernels.cu` + `cuda/nvrtc.rs` (144), `vulkan/` (1641 + SPIR-V),
  `hip/` (experimentell, AMD), eigene Forward-Pfade fuer deepseek/glm/hy4/gemma4/inkling2/kolibri, `serve.rs` (770),
  `chat.rs` (812, Templates + Tool-Calls), `grammar.rs` (566, GBNF), `ngram.rs` (1302, Lookup-Spekulation), `main.rs` (4703, CLI + HTTP-Server).
- Qwen3.5/3.6 (`general.architecture = qwen35moe`) laeuft ueber den "Haupt"-Pfad: `GpuModel` in `gpu_model.rs`. [Code; docs/MODELS.md:14]

### 1.2 Backend-Wahl [Code]
- `--backend cuda|vulkan|hip` (`main.rs`, Struct `Engine`, Feld `backend`); ohne Flag: CUDA, bei "CUDA init"-Fehler stiller Fallback auf
  Vulkan mit einer Logzeile (`backend.rs:77-96`). Fuer reproduzierbare Messung **immer `--backend cuda` setzen**, sonst
  kann ein NVRTC-Fehler zu Vulkan wechseln (und dann gilt eine andere Calibration-Datei, `-vulkan`-Suffix).
- `--gpu` ist Pflicht fuer den GPU-Pfad; ohne `--gpu` rechnet die CPU-Referenz ("slow and meant for checking", README).
- Backend-Trait (`backend.rs:119`ff.) kapselt Speicher (`Buf` = Device-Adresse + Eigentuemer) und alle Kernel-Ops; Modellcode sieht keine
  Backend-Typen. CUDA: `cuda/mod.rs`; Vulkan: `vulkan/mod.rs`.
- CUDA-Mindestanforderung sm_70 (`cuda/mod.rs:243`); RTX 3070 = sm_86 ist die gleiche Klasse wie die Referenzkarte RTX 3060
  (sm_86): int8-Tensor-Core-GEMM, `mma.m16n8k16`, `cp.async` (`docs/SUPPORTED_GPUS.md`). [Doku-extern]

### 1.3 Expert-Cache und Platzierung [Code]
- `expert_cache.rs:1-3`: Pro Expertengroesse ein Pool von Slots; ein Slot haelt gate+up+down eines Experten hintereinander
  (`MATS`, `expert_cache.rs:14`; Offsets 16-Byte-ausgerichtet, `:78`, "GEMV-Kernel lesen 8-Byte-Woerter"). Pro Layer eine Tabelle
  Expert-ID -> Slot (-1 = liegt auf der CPU), `table_dev` im VRAM (`:19-24`). Pool-Cap 2 GiB pro Buffer (`MAX_POOL_FULL_BYTES`, `:71`).
- Die Expertenbytes werden **unveraendert aus dem mmap-GGUF per htod kopiert** (`place`, `expert_cache.rs:~143`). Kein Umpacken,
  kein Requantisieren, keine Konvertierung ausser F16 -> F32 fuer GPU-Matvecs (`quant/mod.rs:~52` "F16 ... Backend::upload converts it to F32, which holds its values exactly";
  `backend.rs:117 upload_type`). Numerisch verlustfrei. [Code]
- Budget fuer Slots kommt vom VRAM-Frei-Schaetzer minus `--vram-margin` (Default 512 MB). Bei Alloc-Fehlern wird der Anteil um 10 % gesenkt
  und neu versucht (`expert_cache.rs:~108`).
- Initiale Fuellung: nach gespeichertem Routingprofil (heisseste zuerst), sonst Layer-Reihenfolge (`:127-130`).
- Siehe Abschnitt 3 fuer Adaption.

### 1.4 CPU-Worker und CPU/GPU-Synchronisierung [Code]
- `cpu_worker.rs:1-6`: Pro MoE-Layer schreibt die GPU Routing-IDs, Gewichte, Cache-Slots und (bei Miss) die normalisierte Aktivierung
  in **host-gemappten gepinnten Speicher** ("Mailbox") und hebt ein Request-Flag; bei Layer ohne Miss nur ein Skip-Flag (CUDA). Der
  Worker-Thread **spinnt** auf dem Flag (`spin_loop`, `cpu_worker.rs:~92`), rechnet die fehlenden Experten mit `cpu_moe`, schreibt die gewichtete
  Summe zurueck und hebt DONE; der GPU-Combine-Kernel wartet nur bei einem Miss darauf. Keine Stream-Syncs pro Layer.
- Eigener rayon-Pool "strata-experts-N" (`cpu_worker.rs:~74`), Thread-Zahl = `--threads`, Default auf GPU = **physische Kerne**
  (`main.rs:492`, `physical_cores` `:637`) = 10 auf dem i9-10850K. [Vermutung: ein Kern spinnt dauerhaft; bei 20 Threads gaebe es Konkurrenz mit HT-Geschwistern, das Projekt rechnet 6 gegen 12 Threads vor und findet 6 besser (docs/USAGE.md, extern).]
- Mailbox fuer bis zu `TMAX = 17` Tokens (1 + 16 Draft-Tokens, `cpu_worker.rs:25`): Verifikation und Prefill-Spezialfaelle nutzen denselben Weg.
- CPU-Expertenpfad: Aktivierungen werden zu **Q8_K-Bloecken quantisiert**, dann Integer-Dotprodukte pro Gewichtstyp (portiert aus ggml
  `ggml_vec_dot_*_q8_K_generic`, `cpu_moe.rs:1-3`). Typen ohne Integer-Kernel fallen auf f32-Dequantisierung zurueck.
  => GPU-Experten und CPU-Experten **runden unterschiedlich**; wo ein Expert liegt (und damit die Adaption) kann Greedy-Tokens bei
  Beinahe-Gleichstaenden aendern (Hersteller sagt das selbst, docs/BENCHMARKS.md:60-64).

### 1.5 MTP-Verifikation [Code]
- `GpuModel::spec_step` (`gpu_model.rs:2650`ff.): Draft-Kopf (nextn-Layer, eigenes KV und eigener CPU-Worker, `gpu_model.rs:119`) liefert k Drafts;
  das Zielmodell prueft `[t, drafts...]` in **einem** Batch-Forward (`verify` / `verify_greedy`, `:1480`). Greedy: Draft akzeptiert, solange
  Argmax der Zielzeile == Draft (`:2706`); Rollback der abgelehnten Zeilen (`rollback`, `:2713`).
- Sampling: Standard-Rejection-Verfahren ueber `smp.accept(&l[n], draft)` -> **verteilungserhaltend** laut Code-Kommentar (`:2653`: "sampling keeps the exact target distribution"). [Code, Beweis nicht geprueft]
- Greedy-Gleichheit gilt **nicht bitgenau**: der Batch-Verify rundet anders als Einzeltoken-Decode (docs/USAGE.md "the batched check rounds differently ... greedy output can differ at a near tie"), Hersteller: "MTP on and off give identical greedy tokens" fuer Q2_K_XL (BENCHMARKS.md:66). [Doku-extern] => Fuer exakte Laeufe `--mtp 0`.
- Der Draft-`lm_head` nutzt eine Vokabular-Shortlist (ASCII/Latin/Greek/Math/Code, `gpu_model.rs:357`, `STRATA_MTP_FULL_VOCAB=1` deaktiviert sie): betrifft nur Drafts, nie die Verifikation.
- MTP laeuft bei teilweise residenten MoE-Modellen mit adaptiver Draft-Zahl und Pausen (`partial_moe`, `adapt_skip`, `gpu_model.rs:2667-2700`).
- `--mtp N` braucht nextn-Tensoren im GGUF: also **nur** `Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf`, nicht das normale UD-Q4_K_XL (kein MTP-Kopf, "this model has no MTP head", `main.rs:~725`). Separate Kopfdatei: `--mtp-model`. Mit `--parallel > 1` ist MTP aus (`main.rs:~715`).
- Default von `--mtp`: **aus der Calibration-Datei, sonst 0** (Flag-Doku in `Engine`). Eine zufaellig vorhandene Calibration-Datei kann MTP also stillschweigend einschalten; deshalb `--mtp 0` immer explizit.

### 1.6 Perplexity / KLD [Code]
- `Cmd::Perplexity` (`main.rs:1117-1129`, Implementierung `:1407-1442`): Text tokenisieren (ohne BOS, "Qwen does not"), Chunks von `--ctx-len`
  (Default 512), je Chunk `reset`, die **erste Haelfte per Prefill**, die zweite Haelfte **Token fuer Token als Decode** (`r.step`), bewertet wird die zweite Haelfte
  (n-1-n/2 Zeilen) -- die gleiche Fensterlogik wie llama-perplexity (`first = n_ctx/2`, perplexity.cpp:540).
- Logits-Schreiber `log_probs` (`main.rs:699-713`): u16-Quantisierung wie llama.cpp.
- Ausgabe `PPL = ...` auf stdout, Fortschritt `[chunk]ppl,` auf stderr.
- Seitenfolge: Der Decode-Pfad der zweiten Haelfte nutzt Expert-Cache, CPU-Worker und alle GPU-Kernel wie im Betrieb: gemessen wird also die reale Engine
  inkl. CPU/GPU-Rundungsmix, nicht ein sauberer Referenzpfad (dafuer gibt es `--llama-numerics`, "much slower attention", und `--fixed-experts`).

## 2. Quant-Typen und Modellunterstuetzung

### 2.1 Typen [Code]
- Enum `GgmlType` (`quant/mod.rs:11`): F32, F16, BF16, F8E4M3, Q2_0, TQ1_0, TQ2_0, Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K..Q6_K, IQ1_S/M, IQ2_XXS/XS/S,
  IQ3_XXS/S, IQ4_XS, IQ4_NL, NVFP4, TQ-Trellis (TQ2_T/TQK6/TQK7). **Nicht unterstuetzt**: MXFP4, Q8_1, Q8_K, I-Typen, Gyro-L (`quant/mod.rs:26-31` Fehlermeldung).
- **UD-Q4_K_XL von Qwen3.6**: unsloth mischt dort Q4_K / Q5_K / Q6_K / Q8_0 plus F32 (Norms, SSM-Skalare) und ggf. BF16/F16 [Vermutung bzgl. der exakten Tensor-Typliste dieser Datei; alle genannten Typen
  sind in der Enum]. Vorab billig und ohne GPU pruefbar: `rustingstrata info --model <gguf>` ("model config and tensor type histogram", `main.rs:~931`). Ein unbekannter Typ bricht beim Laden mit klarer Meldung ab.
- **CUDA**: Kernel fuer alle Typen ausser F16 (F16 wird auf F32 hochgeladen; `GgmlType::gpu`, `quant/mod.rs:~51`). Aktivierungen laufen auf der GPU je nach Typ als int8 (`float_x()` -> F32/BF16/F8/Trellis lesen Float-Eingaben, `quant/mod.rs:36`).
- **CPU-Kernel (Expertenpfad)** [Code, `cpu_moe.rs:1436-1465`]:
  - Standard: AVX2-Kernel (`#[cfg(target_feature="avx2")]`, wird mit `target-cpu=native` bzw. `x86-64-v3` einkompiliert) fuer IQ1_S/M, IQ2_XXS/XS/S, IQ3_XXS/S, IQ4_NL/XS, Q2_K..Q6_K, Q8_0, Q4_0/Q4_1/Q5_0/Q5_1, Q2_0, TQ1_0, NVFP4; TQ2_0 und Trellis-Typen skalar/float.
    **Q4_K, Q5_K, Q6_K, Q8_0 (die UD-Q4_K_XL-Typen) haben AVX2-Kernel** -- passt zum i9-10850K.
  - **AVX-512 ist opt-in** (`STRATA_AVX512=1`, nur wenn mit avx512f/bw/vnni/vbmi gebaut, `cpu_moe.rs:1437-1440`), "differs in the last bits". Kein Nachteil fuer uns: fehlt AVX-512, gilt AVX2.
  - `STRATA_SCALAR=1` erzwingt den skalaren Pfad (Referenz/Vergleich).
  - Release-Binaries sind fuer `x86-64-v3` gebaut (AVX2+FMA), eigener Build per `.cargo/config.toml` mit `target-cpu=native` (`.cargo/config.toml:2`).
- Kein Umpacken/Repacken beim Laden: Tensoren sind Slices des mmap-GGUF (`weights.rs:10-20`); Hochladen kopiert Rohbytes (Ausnahme F16 -> F32, exakt). LoRA wuerde backen (`bake_lora`), hier irrelevant. [Code]

### 2.2 Qwen3.6-Architektur [Code]
- `qwen35moe` ist ausdruecklich unterstuetzt (`docs/MODELS.md:14`; Referenzpfad spiegelt llama.cpp `qwen35moe.cpp`, `model.rs:2`). **Hybrid-Layer mit Gated-DeltaNet**: `Model::deltanet` (`model.rs:647-700`) mit ssm_conv1d,
  ssm_alpha/beta/dt/a/norm/out; rekurrenter Zustand `LayerState::Recurrent{conv,s}` (`model.rs:59,386`); GPU-Kernel `deltanet_seq`, `conv_silu`, `ssm_gates`, `norm_gate` (`cuda/mod.rs:21`).
  Snapshots fuer Spec-Rollback der DeltaNet-Zustaende (`gpu_model.rs:535`).
- Doku nennt Qwen3.6-35B-A3B in UD-Q2_K_XL, Q3_K_M, IQ4_XS, Q5_K_M, Q8_0 als getestet (`docs/MODELS.md:41`, BENCHMARKS.md). **UD-Q4_K_XL taucht nirgends als getestete Datei auf** [Doku-extern]; Q4_K_M ebenfalls nicht. Kein Blocker laut Code, aber ungemessen. Prioritaet: zuerst `info`-Histogramm, dann Laden.
- MTP aus eigenem GGUF: ja, wenn nextn-Tensoren in der Datei sind (MTP-UD-Q4_K_XL); `--mtp-model` fuer separate Koepfe. Bild-Eingaben schalten den Kopf ab (`gpu_model.rs:1244`).

## 3. Expert-Cache-Semantik, Kalibrierung, NVRTC

### 3.1 Adaptive Expertenverwaltung [Code]
- Zaehler pro (Layer, Expert): `counts` (kurzes Gedaechtnis, Zerfall `KEEP = 0.95` pro `adapt`, ca. Hunderte Tokens) und `long` (`LONG_KEEP = 0.999`, ca. 10^4 Tokens) -- `expert_cache.rs:10-12`. `prompt`-Zaehler fuer Prefill, per `settle` auf Steady-State-Groesse skaliert eingefaltet (`:232`), damit lange Prompts die Antwort-Statistik nicht ueberstimmen.
- `adapt` (`:252`): Zaehler zerfallen, dann je Pool bis `max_swaps` kalte Residenten gegen "deutlich heissere" nicht-residente tauschen; Bedingung `heiss >= 1.5*kalt + 2` (`:268`).
- Defaults: `STRATA_ADAPT_EVERY` = 8 Tokens, `STRATA_ADAPT_SWAPS` = 64 (`gpu_model.rs:1146-1147`); fuer `serve` auf 16/16 gesetzt, wenn nicht per Env gesetzt (`gpu_model.rs:3462-3463`; Doku: "16 swaps every 16 tokens after the prompt"). `STRATA_RESET_COUNTS`, `STRATA_COLD_KEEP`, `STRATA_PRELOAD` siehe docs/USAGE.md "Page cache".
- **Profil wird zwischen Laeufen persistiert**: `$XDG_CACHE_HOME/rusting_strata/profile-<arch>-<layers>x<experts>-<ntensors>.f32` (`expert_cache.rs:57-60`), geschrieben bei `finish()`/Modellwechsel (`save_profile`, `:285`).
  **Schluessel enthaelt weder Dateiname noch Quant**: Q4_K_XL, Q4_K_M und MTP-Datei teilen sich ein Profil, wenn Arch/Layer/Experten/Tensorzahl gleich sind (MTP-Datei hat mehr Tensoren, `n` im Namen unterscheidet dann). Folge: Lauf N+1 startet mit anderer Platzierung als Lauf N (Hersteller-Kommentar `expert_cache.rs:36-41` beschreibt genau dieses Flackern).
  => fuer Messungen entweder frisches `XDG_CACHE_HOME` pro Lauf oder `--fixed-experts` (Layer-Reihenfolge, nie bewegen, Profil unberuehrt, `main.rs:124,380,506`).
- Parameter, die wir nutzen koennten: `--vram-margin` (MB frei, Default 512), `--threads`, `--chunk`, `--short`, `--ctx`, `--kv f16|q8|q4|q2`, `--cache-ram` (MB Host-RAM fuer geparkte Konversationen, Default 4096), `--ram-margin`/`--max-ram`.
  Kein Flag "Anzahl Experten im VRAM": die Zahl folgt aus Budget (freier VRAM minus Margin, Modellrest, KV, Scratch).
- 8-GB-Erwartung [Vermutung]: UD-Q4_K_XL hat ca. 20 GiB Experten, nach Dense-Teilen/KV/Scratch bleiben auf 8 GB grob 4-5 GiB fuer Slots, also nur ~20-25 % der Experten resident. Decode wird CPU/RAM-bandbreitenbegrenzt (DDR4-3000 Dual-Channel ca. 40-45 GB/s theoretisch). Hersteller-Zahlen (Abschnitt 7) kommen von DDR5 und 12 GB.

### 3.2 Kalibrierung (docs/CALIBRATION.md, `main.rs:2807 calibrate_v2`) [Doku-extern + Code]
- **Was**: ausschliesslich Prefill-`chunk` (256..4096), `mtp` (0,1,2,4; nur mit Kopf) und `short` (Schwelle fuer Token-fuer-Token-Prefill). Experten-Platzierung/-Cache werden **nicht** kalibriert (die ergibt sich online, 3.1). Kontext, KV-Format, Threads nicht (explizit "memory choices the user makes").
- **Wie**: je Sample ein Kindprozess `bench` (JSON `strata.bench.v1`), Score = Geometrisches Mittel aus Prefill- und Decode-Speedup gegenueber Baseline (Defaults). Suche: Baseline, grobe Low-Discrepancy-Sweep, Multi-Start-Koordinatenabstieg, Polish. Baseline muss um >2 % geschlagen werden (Score 1,02).
- **Korpus**: eingebauter wiederholter Prosa-Absatz (`prose`, Default), eingebautes Code-Snippet (`coding`, `main.rs:2400`), oder `user:PATH`. Tiefen `--pp 128,512,2048`, `--tg 64`.
- **Dauer**: Default 24 Samples, `--reps 2`, `--minutes 30` Deckel. Herstellerwert Q3.6-35B-A3B MTP Q5_K_M auf 3060: 305 s fuer 24 Samples (Commit 2026-11-26); auf unserem Rechner mit weniger VRAM/Bandbreite [Vermutung] eher laenger (bis Deckel 30 min).
- **Determinismus**: Suche deterministisch bei festem `--seed` (Default 1), Messungen aber Wall-Clock und Page-Cache-abhaengig (Herstellerwerte schwanken ~30 %) => Ergebnis nicht reproduzierbar im strengen Sinn. [Vermutung auf Basis von Code/Doku]
- **Speicherort**: `$XDG_CACHE_HOME/rusting_strata/strata-<modell>[-vulkan][-dev0-1].json` (Default `~/.cache/rusting_strata`); enthaelt GPU-Name und Dateigroesse; Datei einer anderen GPU/Groesse wird mit Warnung ignoriert.
- Eine vorhandene Datei setzt Defaults fuer `--chunk`, `--mtp`, `--short` (Flags ueberschreiben sie). Phase A sollte **ohne** Calibration laufen (Flags explizit) und Calibrate als eigener Schritt B.

### 3.3 NVRTC [Code]
- `cuda/nvrtc.rs`: eigener dlopen-Lader (`libloading`), sucht `libnvrtc.so` (cudarc-Kandidaten), `STRATA_NVRTC` ersetzt die Liste; kein CUDA-Toolkit zum Bauen noetig, **nur `libnvrtc.so` + `libnvrtc-builtins` zur Laufzeit** (Toolkit-Paket oder `nvidia-cuda-nvrtc` o. ae.) und der Treiber (`libcuda`, geladen per `dynamic-loading`).
  Fehlt NVRTC: Fehlermeldung mit Suchliste; ohne `--backend` Fallback auf Vulkan (nur bei dem Fehlertext "CUDA init").
- Kompilierung `--gpu-architecture=<arch>` + `-std=c++17` direkt zu **CUBIN** (`nvrtc::cubin`, `nvrtc.rs:96`), Cache `$XDG_CACHE_HOME/rusting_strata/<hash>.cubin`, Schluessel = (Quelltext, Arch, NVRTC-Version) (`cuda/mod.rs:389,399-433`); nicht genutzte Cubins werden nach Alter geloescht. Log: "compiling CUDA kernels for sm_86 with NVRTC x (first run only, ~15 s)". Zeitangabe 15 s [Doku-extern/Code-Log]; Kernel-Quelle haengt von `--kv` ab (Teil des Schluessels via Quelltext) -> anderer KV-Modus = neue Kompilierung.
- Eigener Cache-Ordner per `XDG_CACHE_HOME` ist zugleich Ort von Profil und Calibration: **fuer Isolation ein eigenes Verzeichnis setzen** (Abschnitt 9).
- NVRTC 13.x unterstuetzt sm_86; Treiber 595.91 ist neuer als CUDA 13.1. [Vermutung: NVRTC der Version <= Treiber-CUDA-Version waehlen; Cubin wird direkt geladen, kein PTX-JIT.]

## 4. Server / API [Code + Doku-extern]

- `serve` (Default `127.0.0.1:8080`, Flag `--addr HOST:PORT`, es gibt **kein** `--port`, `main.rs:~977`). Reines HTTP, **kein TLS** (Reverse Proxy noetig; TLS waere extern).
- OpenAI-kompatibel: `POST /v1/chat/completions` (streaming + non-streaming, `stream_options.include_usage`, `serve.rs:388,464`), `GET /v1/models`,
  `/tokenize`, `/detokenize` (llama.cpp-Form), zusaetzlich **Anthropic Messages** `POST /v1/messages` + `count_tokens`.
  **Nicht** gefunden: `/v1/completions`, `/v1/embeddings`, `logprobs`/`top_logprobs`, `response_format`/`json_schema` (grep ohne Treffer in serve.rs/main.rs). [Code: Abwesenheit per grep]
- Streaming: SSE; Keep-Alive-Kommentar `: keep-alive` alle 15 s waehrend Prompt-Prefill/Tool-Call-Zurueckhaltung; `reasoning_content` als eigenes Delta (`main.rs:3126`).
- Tool-Calling: `tools`/`tool_choice` -> `tool_calls` mit `finish_reason:"tool_calls"`; `tool_choice:"required"` **erzwingt keinen** Call (Doku). Qwen3.6-XML-Format (`<function=..>`) und Qwen3-2507-JSON-Format (`chat.rs:1-4`).
- Grammatik: `grammar` (GBNF-String, llama.cpp-Format) fuer jedes Modell, begrenzte Expansion (Commit 2026-11-26); mit Grammatik oder `logit_bias` sind GPU-Drafts (MTP/ngram) fuer die Anfrage aus; ca. 10 ms/Token fuer 150K-Vokabular. JSON-Schema muss selbst zu GBNF uebersetzt werden.
- Chat-Template: **keine Jinja-Engine**. `chat.rs` rendert zwei Template-Familien (Qwen3.6, Qwen3-2507/Next) plus DeepSeek-V4.1 handcodiert "as llama.cpp's Jinja engine renders" und prueft per `tests/serve.rs` byteweise gegen llama-server `/apply-template`. Ein Template, das diese Marker nicht hat, ist fraglich; fuer Qwen3.6 egal. `--jinja`-aequivalent: nicht noetig.
- Thinking: Default an (`--think false` aus); pro Anfrage `chat_template_kwargs.enable_thinking`, `thinking_budget` (injiziert `</think>`), `preserve_thinking` (Default **true**: Think-Bloecke bleiben im Prompt; weicht damit vom Qwen-Template ab, aber bewahrt Prefix-Cache, `--preserve-thinking false` = Template-Verhalten).
- Prefix-Cache: aktueller Zustand wird fortgesetzt, wenn die Anfrage die vorigen Messages wiederholt (`usage.prompt_tokens_details.cached_tokens`); andere Historie parkt den Zustand im Host-RAM (`--cache-ram`, Default 4096 MB). Optional `--prompt-cache FILE` fuer Disk-Cache (Warm Start). DeltaNet-Zustand und KV werden gemeinsam gesichert.
- Parallelitaet: `--parallel N` (Default 1). Batch-Forward erst ab 8 gleichzeitig dekodierenden Anfragen (16 bei Experten-Modellen, `STRATA_BATCH_MIN`); **MTP aus bei `--parallel > 1`**.
- Sampler: temperature, top_k, top_p, min_p, seed, presence/frequency/repeat_penalty, DRY, logit_bias, stop (max 16), `n` muss 1 sein. Greedy, wenn nichts gesetzt (Server-Default `--temp 0`!): ohne explizite Parameter dekodiert die Engine **greedy**, nicht nach Modell-Empfehlung.
- Keys: `--api-key` oder `STRATA_API_KEY` (Bearer), `--api-keys FILE` fuer Kundenschluessel, `--usage-log`, `--max-waiting`, `--max-per-key`, `--allowed-hosts`. Ohne Key-Konfiguration gilt jeder Aufrufer als Admin (`serve.rs:252`); bei Bindung an 0.0.0.0 Host-Header-Pruefung (`--allowed-hosts`).
- **Netzwerk-Nebenwirkung**: `serve` fragt beim Start einmal `api.github.com/.../releases/latest` (5 s Limit, `update.rs:8,62`), abschaltbar mit `STRATA_NO_UPDATE_CHECK=1`. Chat-Seite kann HF-Downloads anstossen (nur auf Nutzeraktion). `rustingstrata update` ersetzt das Binary (nicht ausfuehren).
- Metriken: `GET /metrics` (Prometheus, **nur Admin/ohne Key**, `main.rs:1871`, `serve.rs:574`): `strata_up, slots, busy, waiting, uptime_seconds, requests_total, prompt_tokens_total, cached_prompt_tokens_total, completion_tokens_total, vram_used_bytes, vram_total_bytes, ram_cap_bytes, expert_hits_total, expert_misses_total`. `GET /api/stats` liefert JSON mit zusaetzlich `system` (CPU/RAM). `GET /health`.
  **Expert-Traffic**: hits/misses als Zaehler (seit Modellladen), Bytes pro Token nur im `bench`-JSON (`expert.bytes_per_token`, `gb_per_s`, `main.rs:880-910`).
  **Worker-Busy-Time**: `worker busy X us/token, worker stalls N` wird nur von `finish()` auf stderr gedruckt (`main.rs:348-351`, aufgerufen nach generate/bench/perplexity und beim Modellwechsel/Entladen im Server, `main.rs:3663`); **kein HTTP-Endpoint dafuer** [Code]. Fuer Server-Messungen: stderr loggen; Zeitreihe der Hit-Rate aus `/metrics`-Differenzen.
- Statuszeilen auf stderr mit Zeitstempel, "prefill: X tok/s" und "decode: X tok/s" alle ~2 s (docs/USAGE.md).

## 5. CLI-Flags fuer exakte Laeufe und KLD

### 5.1 Server, exakt (Phase A) -- Flags
Kern: `--gpu --backend cuda --device 0 --ctx N --kv f16 --mtp 0 --chunk N --short 32 --threads 10 --vram-margin 512 --parallel 1`.
Fuer Reproduzierbarkeit zusaetzlich `--fixed-experts` (Variante A2) oder frisches `XDG_CACHE_HOME` (adaptiv, Variante A1). Keine Approximationen:
`--kv f16` (Default; q8/q4/q2 runden), kein `--spec-type` (Default `none`), kein `--draft-model`, kein LoRA, Default-Sampler (greedy) oder explizit `temperature 0` in der Anfrage.
`--llama-numerics` (q8_K-Aktivierungen, f32-Prefill-Attention, f16-Decode-Akkumulator, "attention gets much slower") nur fuer Paritaetsmessungen gegen llama.cpp, nicht fuer Geschwindigkeit; verlangt f16-KV.

Nicht-exakt bleibt auch dann: CPU-Experten (Q8_K-Aktivierung) vs. GPU-Experten (int8-GEMV) runden verschieden; adaptive Platzierung veraendert die Mischung. Das ist Teil der Engine, kein Flag.

### 5.2 Perplexity / KLD
```
rustingstrata perplexity --model M --file wiki.test.raw --ctx-len 512 --chunks 36 \
  --gpu --backend cuda --mtp 0 --fixed-experts --kld-base base.bin
llama-perplexity -m M -f wiki.test.raw -c 512 --chunks 36 --kl-divergence --kl-divergence-base base.bin <llama-Offload-Flags>
```
Befehl so in docs/BENCHMARKS.md:238-240 (extern). Alle Engine-Flags gelten wie bei `serve` (`#[command(flatten)] engine`). `--ctx-len` Default 512, `--chunks` begrenzt.

### 5.3 Format-Kompatibilitaet `--kld-base` <-> `--kl-divergence-base` [Code, beide Seiten gelesen]
Rust schreibt (`main.rs:1419-1433`), llama.cpp liest/schreibt (perplexity.cpp:466-523, 1690-1740):

| Feld | RustingStrata | llama.cpp (/tmp/iee-src/llama.cpp @ 9c003a9) | Ergebnis |
|---|---|---|---|
| Magic | `"_logits_"` (8 B) | `"_logits_"` (:466, Pruefung :1690) | gleich |
| n_ctx | u32 LE | u32/int | gleich |
| n_vocab | u32 LE | int | gleich |
| n_chunk | u32 LE | int (:523) | gleich |
| Tokens | n_chunk*n_ctx * u32 LE | n_chunk*n_ctx * llama_token (int32) | gleich |
| Zeilen pro Chunk | n_ctx-1-n_ctx/2 Zeilen | `n_ctx - 1 - first`, `first = n_ctx/2` | gleich |
| Zeile | 2 f32 (scale, min_log_prob) + n_vocab u16, auf gerade Anzahl aufgefuellt: `2*((n_vocab+1)/2)+4` u16 | identisch (`nv = 2*((n_vocab+1)/2)+4`, :147,258) | gleich |
| Quantisierung | 16 nats unter Max, u16-Schritte, 0 darunter (`main.rs:699-713`) | identisch (:79-107) | gleich |

- **Kein Versions-Header** in beiden Formaten (nur Magic). **Volle Logits**, nicht Top-k: ganzer Vokabularvektor pro Position, 16-Bit-quantisiert ueber den Bereich max-16 nats (Werte unterhalb werden zu 0; das schneidet den Schwanz ab, gilt aber auf beiden Seiten identisch).
- Richtung: **Nur RustingStrata schreibt, llama.cpp liest.** Rust hat keinen Reader fuer eine llama-Basisdatei und keine KLD-Berechnung. KLD/Top-token-Uebereinstimmung/PPL beider Seiten gibt `llama-perplexity --kl-divergence` aus, mit RustingStrata als *Basis* (Referenzverteilung). Wollen wir llama.cpp als Basis (ueblich: Q8_0/BF16-Referenz), geht das mit RustingStrata nicht; dann nur PPL-Vergleich.
- Beim Lesen prueft llama.cpp `n_vocab` nur per `LOG_ERR` ohne Abbruch (:1708). `-c` muss >= n_ctx der Datei sein. Rust verlangt `n >= 4`.
- Tokenisierung: Rust ohne BOS-Logik; llama.cpp ersetzt das erste Token durch BOS nur wenn `add_bos` (Qwen3.x: nein) und tokenisiert mit `add_special=true`. Gleiche Tokens sind Voraussetzung fuer sinnvolles KLD; kleine Abweichungen bei Sonderzeichen im Korpus [Vermutung]. Die Basis-Datei enthaelt die Token-IDs, llama.cpp bewertet **diese** IDs (nicht die eigene Tokenisierung), daher kein Token-Mismatch moeglich, nur ein Vokabular-Groessen-Mismatch.
- Rechenunterschied: llama-perplexity bewertet im Batch, RustingStrata die zweite Haelfte per Einzeltoken-Decode. Hersteller beziffert den eigenen Modusunterschied bei llama.cpp auf ~1,7 % Top-Token-Agreement (BENCHMARKS.md:241). [Doku-extern]
- Plattenbedarf [Vermutung, Vokabular 248K angenommen]: ca. (248320+4)*2 B = 0,5 MB pro Zeile, 255 Zeilen/Chunk = ca. 127 MB/Chunk, 36 Chunks = ca. 4,6 GB, 100 Chunks = ca. 12,7 GB. Laufzeit: 255 Decode-Schritte/Chunk bei ca. 10 tok/s = ca. 25 s/Chunk [Vermutung].
- Herstellerergebnis (extern): UD-Q3_K_M, 36x512 Tokens, Prosa aus Repo-Docs: PPL 9,0714 vs 9,0587, mittlere KLD 0,0055, Top-Token gleich 96,3 %.

## 6. Build, Toolchain, Lizenz

### 6.1 Toolchain [Code]
- **Kein `rust-toolchain.toml`** im Repo (Verzeichnisliste, `ls` ohne Treffer). Edition 2024 + Let-Chains (`if let ... && let ...`, z. B. `main.rs:1861`) => Rust >= 1.88 [Vermutung: Let-Chains in Edition 2024 sind seit 1.88 stabil]. CI nutzt `rustup update stable` (`.github/workflows/ci.yml`), also **aktuelles stable verwenden**.
- `.cargo/config.toml`: `rustflags = ["-C","target-cpu=native"]` (im Repo versioniert). Beim Bauen auf der Testmaschine => Optimierung fuer den i9-10850K (AVX2/FMA/BMI2/F16C, kein AVX-512, daher keine AVX-512-Pfade einkompiliert). CI-Release nutzt `RUSTFLAGS=-C target-cpu=x86-64-v3` (Env-Variable hat Vorrang vor der Config).
- Release-Profil: opt-level 3, `debug = 1`, `codegen-units = 1`, `lto = "thin"` (`Cargo.toml:30-33`). Rechne mit mehreren Minuten Build auf 10C/20T [Vermutung 4-10 min], viel RAM beim Linken (thin LTO, Debuginfo) [Vermutung ~2-4 GB].

### 6.2 CUDA / build.rs [Code]
- **Kein `build.rs` im Repo.** Kein nvcc, kein Toolkit zum Bauen noetig. CUDA-Kernel entstehen zur Laufzeit (3.3). `cudarc` mit `dynamic-loading`: libcuda und libnvrtc werden erst zur Laufzeit geoeffnet.
- Laufzeit-Voraussetzung: Treiber (595.91) + `libnvrtc.so` aus dem CUDA-12/13-Toolkit oder pip-Paket `nvidia-cuda-nvrtc`; oder `STRATA_NVRTC=/pfad/libnvrtc.so.13`. [Vermutung: Ubuntu 26.04: Paket `libnvrtc*` / `nvidia-cuda-toolkit`; vorher auf der Testmaschine mit `find / -name 'libnvrtc*'` pruefen; llama.cpp ist dort schon gebaut, ein CUDA-Toolkit liegt wahrscheinlich vor.]
- Dependencies-Build-Skripte (aus Cargo.lock/Abhaengigkeitsbaum, **Vermutung** ohne Build): `onig_sys` (Regex der HF-Tokenizer) und `ring` (rustls) kompilieren C-Code => `cc`/`gcc` + `make` noetig; sonst keine System-Libs. Alle Crates kommen von crates.io (Internet beim Build); `cargo build --release --locked` nimmt exakt Cargo.lock.
- Keine Downloads durch das Build selbst ausser crates.io; kein sudo, kein globales Install im Build-Pfad. `install.sh` (nicht benutzen) laedt ein Release-Binary nach `~/.local/bin`.

### 6.3 Sicheres Rezept [Vermutung/Vorschlag; nichts davon wurde ausgefuehrt]
1. Toolchain im Home: `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --no-modify-path` mit `RUSTUP_HOME=$HOME/iee/rustup CARGO_HOME=$HOME/iee/cargo` (nichts unter /usr, kein sudo; nur falls `rustc >= 1.88` nicht schon vorhanden).
2. Quellen in eigenem Verzeichnis: `git clone`/`git worktree` auf `e3a7e43...` nach `~/iee/rustingstrata-src`.
3. `CARGO_TARGET_DIR=$HOME/iee/rustingstrata-target cargo build --release --locked` im Quellverzeichnis (nicht im Home-Cache anderer Projekte). Optional `CARGO_PROFILE_RELEASE_DEBUG=0` (kleiner/schneller; CI tut das).
4. Binary danach: `$HOME/iee/rustingstrata-target/release/rustingstrata`.
5. Laufzeit isolieren (Abschnitt 9): `XDG_CACHE_HOME=$HOME/iee/rustingstrata-cache`, `STRATA_NO_UPDATE_CHECK=1`.
6. Erst `rustingstrata info --model ~/models/...UD-Q4_K_XL.gguf` (keine GPU, kein Server).

### 6.4 Lizenz (LICENSE.md, "RustingStrata License 1.0", gelesen) [Code]
GitHub meldet NOASSERTION, weil es eine eigene, nicht SPDX-gelistete Lizenz ist (`Cargo.toml`: `license-file = "LICENSE.md"`). Inhalt:
- **Erlaubt** (§1): nutzen, kopieren, studieren, aendern, verbreiten; auch kommerziell; Anwendungen/Dienste/Erzeugnisse damit duerfen verkauft werden.
- **Verboten** (§2): RustingStrata selbst (original oder modifiziert) verkaufen, lizenzieren gegen Gebuehr, vermieten oder Zugang berechnen, wenn das Produkt "im Wesentlichen RustingStrata" ist oder als Ersatz dafuer vermarktet wird. Bezahlte API-Dienste ueber RustingStrata ausdruecklich erlaubt.
- **Namensnennung** (§3): Urheber Vasyl Trefilov nennen; weitergegebene Kopien/Modifikationen muessen Lizenz + Copyright enthalten, Aenderungen beschreiben und **unter derselben Lizenz** stehen; Werke, die es nur *nutzen*, muessen den Quellcode nicht offenlegen, aber in Doku/Credits/Paket-Metadaten den Satz "Uses RustingStrata by Vasyl Trefilov." fuehren.
- §4 kein Endorsement/Branding-Nutzung; §5 automatische Beendigung bei Verstoss, einmalig 30 Tage Heilungsfrist nach schriftlicher Mitteilung; §6 Haftungsausschluss; §7 Drittkomponenten (ggml-Portierungen laut Quell-Kommentaren MIT) behalten ihre Lizenz.
- Bewertung fuer **interne Evaluation auf der Testmaschine**: unproblematisch (Nutzung/Aenderung erlaubt, keine Weitergabe, kein Verkauf). Nicht OSI-"Open Source" (Verkaufsverbot). Eventuelle Weitergabe von Binaries/Patches nur mit Lizenzdatei + Namensnennung + Changes-Beschreibung. [Keine Rechtsberatung.]

## 7. Externe Benchmarks (alle **EXTERN**, Hersteller, nicht verifiziert)

Referenzmaschine des Herstellers (docs/BENCHMARKS.md:11-14): **RTX 3060 12 GB, Ryzen 5 7600X (6C, DDR5), 32 GB RAM**. Greedy, gleiche Datei, gleicher Prompt, eine Session.
Entscheidend fuer uns: andere GPU (12 GB statt 8 GB), anderer RAM (DDR5 statt DDR4-3000), anderer Kern (Zen 4 mit AVX-512 vs. Comet Lake mit AVX2) -- **Zahlen nicht uebertragbar**.

**UD-Q5_K_M** (25,2 GiB, ein Drittel der Experten im VRAM; BENCHMARKS.md:27-47): Messung bei Commit 5a27ed1 (1.2.5), `serve --gpu --ctx 8192 --mtp 0`, 4241-Token-Prompt, 128 Token, Thinking aus, je zwei Loads, Warm-up + erste Anfrage verworfen, Decode = Mittel Laeufe 4-8.
| | RustingStrata | llama.cpp b12191 (`-cmoe --moe-cache-mib 7500 -ngl 99 -fa on -t 6 -ub 2048 -b 2048`) |
|---|---|---|
| Decode nach 4K | 80,5 tok/s (75,1-82,0) | 64,4 (58,8-66,0) |
| Prefill 4K | 1530 (1451-1596) | 1118-1122 mit `-ncmoe 27` bzw. 793 mit den Decode-Flags |
Hersteller-Einschraenkung: nur ca. 20 GiB RAM frei fuer die 25,2-GiB-Datei, Antwortlaenge 128 vs 125 Token. PPL gegen llama.cpp auf dieser Datei **nicht** gemessen.

**UD-Q2_K_XL** (11,7 GiB, passt nicht ganz; `-ncmoe 12 -ub 2048 -b 2048`, llama.cpp b11876): Decode 113,4 (nach 4K) / 118,2 (kurz) vs. 66,5 / 68,4; Prefill 4K 2216 vs. ~2236; Top-1-Agreement 98-99 % (20 Prompts x 32 Token). Mit MTP bis 160 / 152 tok/s.
**8-GB-Werte: es gibt keine echten.** BENCHMARKS.md:70: "simulated on the 3060 with `--vram-margin` (not measured on real 8 GB or 6 GB cards): ~8 GB keeps 116 / 110 tok/s decode and 2128 tok/s 4K prefill" (nur Q2_K_XL). Fuer Q4_K_XL (22,4 GiB) gibt es keine Herstellerzahl auf irgendeiner Karte.

**UD-Q3_K_M vs. PolyStrata vs. llama.cpp** (15,9 GiB, MTP-Layer enthalten, `docs/BENCHMARKS.md:~74-98`): Prompt 6474 Token, Thinking aus, greedy, 128 Token, je Engine ueber den OpenAI-Server mit demselben Skript, Prefill = erste (kalte) Anfrage, Decode = Mittel Laeufe 2-4.
| | RustingStrata (`serve --gpu --ctx 8192 --mtp 0\|1`) | PolyStrata (Q3_K_M-Config, `--no-draft --lookup 0 --window 1` ohne MTP) | llama.cpp b12191 (`-ngl 99 -fa on -ub 2048 -b 2048 -c 8192`) |
|---|---|---|---|
| Prefill | 2088 | 1780 | 1408-1742 (abh. von `-ncmoe`) |
| Decode ohne MTP | 83,0 | 79,2 | 67,5 (`-ncmoe 36 --moe-cache-mib 5000`); 50,4 mit `-ncmoe 22` ohne Cache |
| Decode mit MTP | 108,0 (90 % akzeptiert) | 113,3 | 101,1 (87,5 %, `--spec-type draft-mtp`) |
Hersteller-Hinweise: PolyStrata nutzt llama.cpp-CUDA-Kernel; mit MTP liegt PolyStrata vorn; Prefill nach der ersten Anfrage kommt aus dem Prompt-Cache.

Weitere Herstellerzahlen: Parallel-Last (RTX 3060, Q5_K_M MoE): 1/4/16/64 Clients = 49,0 / 88,9 / 100,7 / 129,3 tok/s gesamt (README). Qualitaet siehe 5.3.
Methodischer Vorbehalt: Hersteller vergleicht gegen ein **neues llama.cpp mit `--moe-cache-mib`** (b12191); ob das in unserem llama.cpp-Build vorhanden ist, vor dem Vergleich pruefen.
Drittanbieter-Zahlen: A100/L40S/H100 von Dritten (docs/SUPPORTED_GPUS.md), nicht relevant fuer 8 GB.

## 8. Aktivitaet, Tests, Qualitaet

- **Alter/Tempo** [Code/git, gh]: erster Commit 2026-10-06, 1016 Commits bis 2026-11-26 (davon 838 von Vasyl-Trefilov, 92 Gianmarco Venturi, 29 Hannes Klas, Rest Einzelne, plus Kollaborationen); Releases v1.3.3 bis v1.3.6 alle am 2026-11-25 (jeweils ca. 1-3 h Abstand), Pin ist 1.3.7 vom 2026-11-26 (noch ohne GitHub-Release zum Zeitpunkt der Abfrage). Sehr hohe Aenderungsrate => Verhalten kann sich zwischen Pin und Folgeversionen aendern; der Pin ist die richtige Wahl.
- **Issues** (gh, 12 offen, Auszug): HIP-Erkennung, Windows-Berichte, Pi-Agent Timeout (UND_ERR_BODY_TIMEOUT) mit Inkling-2, Wunsch nach Tensor-Split (#70), `router.ini` (#86), frequenzbasierte residente Expertenmenge (#53, "with measured hit rates"). Keine offenen Bugs zu Qwen3.6 + CUDA sichtbar. [gh, Stand 2026-11-26]
- **Tests**: ca. 391 `#[test]` in src/ und tests/ (grob gezaehlt); Integrationstests `tests/*.rs` fuer Quant, Kernel, GPU-Modell (braucht `STRATA_MODEL=...gguf`), Serve (Template-Byte-Vergleich), Tokenizer, MCP, Vision. **CI baut nur** (`.github/workflows/ci.yml`: `cargo build --release --locked`, Ubuntu 22.04 + Windows), laesst keine Tests laufen; README: "CI only builds, so run the tests before a pull request."
- `tools/parity.py` (Paritaet gegen llama.cpp), `tools/loadtest.py`, `tools/mtp_bench.sh`, `docs/parity/*.json`. Selbstberichtete Paritaet: Top-1 98-99 %.
- **Codequalitaet** [Code, grob]: ausfuehrliche Kommentare mit Issue-Verweisen und Messbegruendungen; sehr grosse Dateien (`main.rs` 4703 Z. mit CLI, Server, Calibrate, Templates; `gpu_model.rs` 3666 Z.); ca. 370 `unsafe`-Vorkommen (FFI, Kernel-Launches, Mailbox-Speicher); handgeschriebener HTTP-Server in `main.rs` (kein hyper/axum), eigene JSON-Writer in `serve.rs`. Zwei Modellpfade (GpuModel vs. eigene Forward fuer Exoten). Kommentarstil teils sehr dicht ("ponytail:"-Marker, Issue-Referenzen). Keine Fuzz-Tests, kein Sandbox-Konzept (`serve` ohne Key: jeder Aufrufer ist Admin, MCP-Tools nur auf Loopback/mit Key).
- Verlassen sich auf Hersteller-Behauptungen: "Reviewed by Aletheore" Badge im README (Drittanbieter-Badge, nicht geprueft).

## 9. Phase A: konkreter Startbefehl (Port 8092) [Vorschlag, nichts ausgefuehrt]

Voraussetzungen **Blocker/Abstimmung**:
- 8-GB-Karte wird vom Dienst `llama-server.service` gehalten und von anderen Sessions geclaimt: erst `gpu('claim')`, dann Dienst per `llama('server', op=stop)` (nie killen). RustingStrata plant sonst mit zu wenig freiem VRAM (Budget = frei minus Margin).
- RAM: 22,4 GiB GGUF im Page-Cache + Host-Anteil (`--cache-ram` Default 4096 MB!) bei 32 GB RAM. Fuer Phase A `--cache-ram 1024` setzen. Preload in den Page-Cache startet automatisch, wenn die Datei mit 4 GiB Reserve passt (`STRATA_PRELOAD`).
- `libnvrtc.so` muss auffindbar sein (sonst Vulkan-Fallback oder Fehler). Vorab pruefen.

```sh
export XDG_CACHE_HOME=$HOME/iee/rustingstrata-cache      # cubin + Profil + Calibration isoliert, frisch = keine Altprofile
export STRATA_NO_UPDATE_CHECK=1                          # kein api.github.com-Zugriff beim Start
export STRATA_API_KEY=...                                # optional, aus einer Secret-Verwaltung, nicht in der Befehlszeile

$HOME/iee/rustingstrata-target/release/rustingstrata serve \
  --model $HOME/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf \
  --gpu --backend cuda --device 0 \
  --addr 127.0.0.1:8092 \
  --ctx 8192 --kv f16 \
  --mtp 0 --parallel 1 \
  --chunk 2048 --short 32 --threads 10 \
  --vram-margin 512 --cache-ram 1024 \
  --fixed-experts           # Variante A2 (Platzierung fix); fuer A1 (adaptiv) weglassen und XDG_CACHE_HOME pro Lauf neu anlegen
```
Anmerkungen:
- `--addr` nicht `--port`; fuer Zugriff von aussen `0.0.0.0:8092` plus `--api-key` und `--allowed-hosts server.local`. Kein TLS.
- `--chunk 2048` und `--ctx 8192` sind **meine Wahl** (Chunk-Groesse bestimmt Scratch-VRAM beim Prefill; der Default 4096 nimmt auf 8 GB mehr Platz weg als Expertenslots). Nicht vom Hersteller fuer diese Karte validiert. `--threads 10` = Default (physische Kerne) explizit.
- `--think` nicht setzen, Request-seitig steuern (`chat_template_kwargs.enable_thinking`). Greedy ist Serverdefault; fuer Vergleich Sampler explizit in der Anfrage angeben.
- Danach `curl http://127.0.0.1:8092/metrics` (ohne Key oder mit Admin-Key) vor/nach jeder Messung differenzieren: `strata_expert_hits_total`, `strata_expert_misses_total`, `strata_vram_used_bytes`. Worker-Busy steht nur im stderr-Log nach `finish()`.
- Erster Start: NVRTC-Kompilierung ca. 15 s (Cubin-Cache), Laden der 22 GB aus Page-Cache/NVMe, Slots fuellen; Messung erst nach Warm-up (Hersteller wirft Warm-up + erste Anfrage weg, Laeufe "klettern" in den ersten Anfragen).
- Perplexity-Lauf separat starten (eigener Prozess, Port frei), damit sich VRAM nicht mit dem Server ueberlappt.

## 10. Offene Punkte / vor der Messung zu klaeren
1. `rustingstrata info` auf der UD-Q4_K_XL-Datei: Tensortyp-Histogramm (ggf. unerwarteter Typ). Billig, kein GPU-Claim.
2. libnvrtc-Version auf der Testmaschine; Treiber 595.91 vs. NVRTC.
3. Ob Phase A adaptiv (A1) oder fix (A2); Profil-Persistenz zwischen Laeufen unbedingt kontrollieren.
4. `/metrics` liefert keine Decode-Tokenrate oder Worker-Busy; Messskript muss selbst aus Streaming-Antworten rechnen oder stderr-Zeilen parsen.
5. Der KLD-Vergleich geht nur mit RustingStrata als Basis. Ist ein Referenz-Quant (z. B. Q8_0 oder BF16 aus llama.cpp) als Basis noetig, geht das mit RustingStrata nicht, weil Rust keine llama-Basisdatei lesen kann; dann nur PPL-Vergleich.
