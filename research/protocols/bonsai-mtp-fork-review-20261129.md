# Bonsai MTP fork review (llama.cpp-prism 43f31f400), 2026-11-29
(gelesen = certain, abgeleitet = inferred)

## 1. Verifikation bei temp>0
- gelesen: tools/server/server-context.cpp:559 use_spec_rejection() = temp>0. :4952 use_rejection nur wenn zusaetzlich spec_draft_q nicht leer.
- gelesen: common/speculative.cpp:3180ff (MTP-Draft-Loop): `if (!params.probabilistic) dp.result_q = nullptr;` -> Default greedy (common.h:356, arg.cpp:4339 --spec-draft-sampling {greedy,probabilistic}, Default greedy). Unser Script setzt das Flag nicht -> greedy -> Zweig :4965 common_sampler_sample_and_accept_n (sampling.cpp:954).
- gelesen: sample_and_accept_n zieht pro Position das Token mit dem vollen Ziel-Sampler (temp/top_k/top_p/min_p), akzeptiert den Draft nur bei exakter Gleichheit (`draft[i] != id` -> break), sonst wird das Ziel-Token ausgegeben. Ausgabe ist immer ein Ziel-Sampler-Token; Draft ist nur Tipp. => verteilungstreu (exact match, kein top-k-/Relaxed-Accept). Greedy-Draft = Punktmasse q, Match ist dafuer korrekt.
- gelesen: probabilistic-Modus (sampling.cpp:1000) ist echtes Rejection Sampling min(1,p/q) + Residual max(0,p-q), ebenfalls verteilungstreu (Kommentar im Code sagt es; Grammar-Maskierung beruecksichtigt). Nicht von uns genutzt.
- gelesen: p_min (common.h:340, Default 0.0, arg.cpp:4324) bricht nur das Drafting ab (speculative.cpp:1267) -> aendert Akzeptanzrate, nie die Verteilung. Keine Relaxed-Acceptance-Schwelle in diesen Pfaden gefunden.
- gelesen, aber nicht aktiv: Synth-Accept (server-context.cpp:96, 4955) akzeptiert Drafts zufaellig, nur wenn synth-Raten konfiguriert (Benchmark-Feature, has_synth). Env-Knoepfe LAB_SPEC_DRAFT_N_MAX, LLAMA_MTP_CHAIN (Default aus laut Log "chained drafts off"), LLAMA_MTP_PREFILL_LEAN aendern nur Tempo/Draftlaenge.
- Einschraenkung (abgeleitet): "identisch" gilt in Verteilung, nicht bitgenau: Batch-Verify rechnet numerisch leicht anders und der RNG-Strom hat mit/ohne Spec andere Verbrauch -> gleicher Seed gibt nicht dieselben Tokens bei T>0. Bei T=0 sollte Text bis auf Numerik-Rauschen gleich sein.
- Messung aus result-20261129-124120.txt: T=0.6 acc 286/447 (64%), T=0 270/482 (56%); tg 55.4 -> 86-93 t/s.

## 2. Speicher (gguf-Header gelesen)
qwen35: block_count 65, nextn_predict_layers 1 -> 64 Hauptlayer, full_attention_interval 4 -> 16 Attention-Layer + 48 rekurrente (GDN). head_count_kv 4, key/value_length 256. ssm: conv_kernel 4, inner 6144, state 128, group_count 16, time_step_rank 48.
KV (q8_0 = 34 B/32 Elem): pro Token und Layer (4*256 K + 4*256 V)=2048 Elem *34/32 = 2176 B.
- 16 Layer: 34816 B/Tok = 34 KiB. 8k = 272 MiB, 16k = 544 MiB, 32k = 1088 MiB.
- MTP-Layer (Layer 64) hat vermutlich eigenen KV im Draft-Kontext (abgeleitet, nicht verifiziert): +1 Layer => 17 Layer = 36992 B/Tok: 8k 289, 16k 578, 32k 1156 MiB.
Rekurrent (llama-hparams.cpp:222-251, gelesen; f32 angenommen, abgeleitet): conv n_embd_r = 3*(6144+2*16*128)=30720 Elem = 120 KiB; s n_embd_s = 128*6144 = 786432 Elem = 3 MiB; ~3.12 MiB/Layer * 48 = ~150 MiB je Sequenz, konstant (unabhaengig von ctx). Mit n_rs_seq>0 gibt es (1+n_rs_seq) Zeilen (memory-recurrent.cpp:139) -> bis ~3x = ~450 MiB, ebenfalls konstant (abgeleitet, n_rs_seq im Log nicht geprueft).
Vorhersage (Peak 6811 MiB bei 8k, nur KV skaliert; Compute-Buffer bei -ub 128 vernachlaessigt):
- 16k: +272..289 MiB -> ~7083-7100 MiB
- 32k: +816..867 MiB -> ~7627-7678 MiB  => an der Grenze (7.6 GB nutzbar), kein Spielraum; Compute-Buffer waechst leicht mit. Kein -ctk q4_0-Gewinn geprueft.
Server-Log enthaelt keine Buffergroessen (Loglevel), daher nicht gegen Messung geprueft; 16k messen vor Verlass.

## 3. Chat-Template / Tools
- gelesen: GGUF hat tokenizer.chat_template (8952 Zeichen) eingebettet, enthaelt tools, tool_call, enable_thinking, <think>. use_jinja Default true (common.h:676; aus nur fuer completion/mtmd-Beispiele, arg.cpp:1410). Server loggt "chat template supports preserving reasoning".
- Das Script setzt weder --jinja noch --chat-template; es braucht nichts, das Template kommt aus dem GGUF. Welcher Fix den frueheren "missing template"-Fehler behob: im Script/Notes/Log nicht zu finden (grep template/jinja in ~/bench/bonsai und ~/bench-notes leer) -> wahrscheinlich war das GGUF-Metadatum der Fix (GGUF vorher ohne Template / neu gebaut); unbekannt, nicht belegt.
- Tool-Calling: Template + jinja default => /v1/chat/completions mit tools sollte funktionieren; Test mit tools-Request nicht ausgefuehrt (kein GPU).
