# Experiment index

One row per experiment, measurement, simulation or calculation the posts rely on. Paths are relative to the repo.
`BM §x` = section in `research/protocols/BENCHMARKS.md` (lab notebook, German). `IEE` = `data/inference-engine-evaluation-20261126/`.
Class: M measured, C calculated, S simulated, H hypothesis, R reported (third party). Status:

- **ok**: raw data present.
- **derived**: only an evaluation/summary is present (labelled as such), raw not in this repo.
- **MISSING**: the artefact the post relies on was not found on the box or in the notes. **MISSING (private)**: it exists but was left out
  for privacy. **MISSING (size)**: exists on the box, too large for this repo.
- **n/a**: nothing to archive (pure calculation in the post, third-party claim, code reading).

Where a row names a directory, the run's own README/auswertung inside it is the protocol unless another file is named.

## Part 1: A 35B model on an 8 GB card

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 1.1 | llama-bench sweep n-cpu-moe x ubatch, XMP off (prefill follows ubatch) | M | BM §Baseline: XMP aus | `data/xmp-off/bench-*.jsonl/.log` | `research/scripts/bench/llama-sweep.sh`, `bench-table.py` | ok |
| 1.2 | More expert layers on GPU (nc 40 → 32) | M | BM §Baseline | `data/xmp-off/`, `data/xmp-on/` | `research/scripts/bench/llama-sweep.sh` | ok |
| 1.3 | IMC traffic per ubatch (perf uncore_imc) | M | BM §Warum der Prefill am ubatch hängt | `data/nachtest/imc-ub*.csv`, `data/loadmode/imc/` | `research/scripts/bench/phase-nachtest.sh`, `imc-nachmessung.sh`, `imc-summary.py` | ok |
| 1.4 | ubatch vs VRAM vs max context | M/C | BM §Maximaler Kontext | `data/ctx-max/` | `research/scripts/bench/ctx-max.sh` | ok |
| 1.5 | KV q8_0 vs f16 quality (wikitext-2 PPL/KLD) | M | BM §Baseline | `data/xmp-off/kld-f16.log`, `kld-q8_0.log` | llama-perplexity (cmd in BM) | ok |
| 1.6 | Context-fit table, server VRAM after start | M | BM §Server-Kontext | `data/ctx-max/` | `research/scripts/bench/ctx-max.sh`, `server-smoke.py` | ok (table in BM is derived) |
| 1.7 | Prompt-cache agent replay (follow-up recompute 1.3–1.5k) | M | BM §Replay | `data/replay/` | `research/scripts/bench/replay.py` | ok |
| 1.8 | Smoke test 12.5k tool prompt cold vs repeat | M | BM §Server-Kontext | not located as a separate file | `research/scripts/bench/server-smoke.py` | MISSING (only the number in BM) |
| 1.9 | XMP DDR4-2133 → 3000, rerun + memtester | M | BM §Nach XMP | `data/xmp-on/` | `research/scripts/bench/llama-sweep.sh`, `ram-bench.sh` | ok; `memtester.log` (5.4 MB) skipped, see SKIPPED.tsv |
| 1.10 | STREAM-like kernel thread scaling | M | BM §RAM: Systemgrenze oder Messfehler? | `data/ram-check/`, `data/xmp-on/stream*.txt` | `research/scripts/bench/ram-check.sh`, `stream.c` | ok |
| 1.11 | Governor powersave vs performance A/B/A/B | M | BM §RAM | `data/gov-ab/` | `research/scripts/bench/gov-ab.sh` | ok |
| 1.12 | Peak bandwidth ratio 37.7 / 48 GB/s | C | BM §RAM | from 1.11 | – | n/a |
| 1.13 | Bytes per token predicted from GGUF header (615 MB) | C | BM §RAM | – | `gguf-kopf.py` not copied (notes repo) | n/a |
| 1.14 | Bytes per token measured (624 MB) | M | BM §Threads | `data/threads/` | `research/scripts/bench/threads.sh` | ok |
| 1.15 | Thread scaling tg, --threads-batch, --cpu-mask | M | BM §Threads | `data/threads/`, `data/threads-batch/` | `research/scripts/bench/threads.sh` | ok |
| 1.16 | Process-to-process noise, free vs pinned | M | BM §Rauschen | `data/ub-noise/`, `data/pinning/` | `research/scripts/bench/ub-noise.sh`, `pinning.sh`, `server-vs-bench.py` | ok |
| 1.17 | Pinned memory, code reading + written prediction | C/H | BM §--load-mode none gegen auto | – | – | n/a (prediction text in BM) |
| 1.18 | Pinned vs mmap llama-bench, 12 processes ABBA | M | BM §--load-mode none | `data/loadmode/bench/`, `data/loadmode/load/` | `research/scripts/bench/loadmode-ab.sh` | ok |
| 1.19 | Pinned agent/doc replay, 36 requests x 4 instances | M | BM §Agent-Replay auto gegen none | `data/loadmode/replay/` | `research/scripts/bench/loadmode-replay.sh`, `replay.py` | ok |
| 1.20 | Swap incident with `none`, watchdog | M | BM §Phase 6c / Reclaim-Burst | `data/loadmode/reclaim/`, `none-folge/`, `watchdog.log`, `data/stabilitaet*/` | `research/scripts/bench/loadmode-watchdog.sh`, `stabilitaet.sh`, `reclaim-auswertung.py` | ok |
| 1.21 | `dio` load mode, 40 randomized instances | M | BM §Reclaim-Burst, §dio unter systemd | `data/loadmode/bestaetigung/`, `dio-lang/`, `reclaim/` | `research/scripts/bench/loadmode-replay.sh` | ok |
| 1.22 | `dio` soak 55 min, 504 requests | M | BM §Dauerlauf | `data/loadmode/dauer/`, `dauer-probe/` | `research/scripts/bench/loadmode-replay.sh` | ok |
| 1.23 | Routing random vs real tokens (85 % vs 98 %) | M | IEE `phase-h0-union.md` | `IEE/raw/phaseH/h0/` | `IEE/scripts/h0_union.py` | ok |
| 1.24 | Profiling build overhead 0.5 % | M | `data/prefill-ueberlappung-20261125/auswertung.md` | `data/prefill-ueberlappung-20261125/roh*/` | `patches/llama.cpp-prof.diff` | ok |
| 1.25 | Tool-test upper bound (3 seeds → 0.21) | C | `data/kontrolle-20261129/FORSCHUNGSDATEN-uebersicht.md` | – | `research/scripts/kontrolle-tools/tool-test.py` | n/a |
| 1.26 | Decision dates for dio (6 and 25 Nov) | – | BM §Fazit Phase 6c; `config/profiles/` | – | – | n/a |

## Part 2: Four optimizations that made it slower

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 2.1 | VRAM expert cache `--moe-cache-mib` 0/128/256/512 | M | BM §3. MoE-Cache | `data/loadmode/moe/`, `moe-probe/`, `moe-grenze/` | `research/scripts/bench/loadmode-replay.sh`, `option-auswertung.py` | ok |
| 2.2 | Cache thrash explanation (577 MiB/token, 49 ms) | C | post; corrected 2026-12-03 (LIMITATIONS) | – | – | n/a |
| 2.3 | Token time split 20 ms CPU / 7 ms GPU | M/C | BM §GPU während tg | `data/xmp-on/`, `data/threads/` | – | ok (split is calculated) |
| 2.4 | N-gram speculation `ngram-mod`, ABBAAB | M | BM §4. Spekulatives Decoding | `data/loadmode/spec/`, `spec-probe/`, `spec-lv5/` | `research/scripts/bench/loadmode-replay.sh` | ok; level-5 server log left out (private, full request bodies) |
| 2.5 | Speculation break-even 65–75 % | C | BM §4 | – | – | n/a |
| 2.6 | Speculation non-determinism at T=0 (n_probs test) | H | BM §4 | – | – | n/a (not run) |
| 2.7 | gpu-unlock synthetic GEMM, 4 boots A1 B1 A2 B2 | M | BM §gpu-unlock | `data/gpu-unlock/a-ctrl*/`, `b-unlock*/` | `research/scripts/bench/unlock-arm.sh`, `unlock-auswertung.py`, `gemm.cpp` | ok |
| 2.8 | gpu-unlock on LLM pp/tg + 115k doc | M | BM §gpu-unlock | `data/gpu-unlock/` | `research/scripts/bench/unlock-server.sh` | ok |
| 2.9 | gpu-unlock INT8 explanation | H/R | BM §gpu-unlock | – | – | n/a |
| 2.10 | gpu-unlock on Z-Image-Turbo (ComfyUI), 72 images | M | BM §gpu-unlock (summary) | **not found** | – | **MISSING** (no raw timings or images found on the box; only the summary in BM) |
| 2.11 | gpu-unlock stability (3 boots, Xid/lockup), issue #137 | M/R | BM §gpu-unlock | `data/gpu-unlock/*/zustand.txt` | – | ok |
| 2.12 | hardlockup panic setup test | M | BM §gpu-unlock | `data/gpu-unlock/*/zustand.txt` | – | ok (partial) |
| 2.13 | Routing trace, 6 prompts, 43,335 tokens | M | `data/moe-trace/README.md`, BM (2026-11-25 section in notes) | traces `traces/*.bin` (~280 MB) | `data/moe-trace/moe-trace.cpp`, `lauf.sh`, `mache-prompts.py` | **MISSING (size)** raw traces; **MISSING (private)** prompts; `erg.json` = derived |
| 2.14 | Fixed hot set, leave-one-out | S | `data/moe-trace/` | from 2.13 | `data/moe-trace/auswertung.py` | derived (`erg.json`) |
| 2.15 | Fork tiering simulation (+23 % / +56 %) | S | `data/moe-trace/` | from 2.13 | `data/moe-trace/fork-sim.py` | derived (`fork-sim.json`) |
| 2.16 | Fork tiering measured, ABCDDCBAABCD | M | rule in `data/mtp-fork-check/` runs; `research/protocols/` n/a | `data/mtp-fork-check/run3-20261125-*/` | `data/mtp-fork-check/lauf3.py`, `auswertung3.py` | ok (`run3-20261125-170722/GESTOERT.md` marks a disturbed run) |
| 2.17 | Fork hit-rate recount | C/M | – | from 2.15/2.16 | – | n/a |
| 2.18 | Fork tiering off (arm F), prefill at ub 256 | M | – | `data/mtp-fork-check/run3-*/` | `lauf3.py` | ok |
| 2.19 | MTP in llama.cpp: OOM of draft context | M | – | `data/mtp-fork-check/run-20261125-154635/` | `data/mtp-fork-check/lauf.py` | ok |
| 2.20 | MTP in llama.cpp, window 2, pre-registered rule | M | – | `data/mtp-fork-check/run3-20261125-174153/` | `lauf3.py`, `auswertung3.py` | ok; 32k prompt `prompts/doku-32k.txt` **MISSING (private)** |
| 2.21 | MTP break-even 73 % → 46 % | C | – | – | – | n/a |
| 2.22 | expert_used_count 8/6/4 scaling | M | – | `data/mtp-fork-check/cpu3-20261125-163322/` | `data/mtp-fork-check/cpu-ladetest3.sh` | ok (assignment from script content; not cross-checked number by number) |

## Part 3: Prefill is a transport problem

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 3.1 | Prefill profiling per 4k ubatch (upload 54–65 %) | M | `data/prefill-ueberlappung-20261125/auswertung.md` | `data/prefill-ueberlappung-20261125/roh/`, `roh2/`, `lauf*.log` | `lauf.sh`, `lauf2.py`, `auswert*.py`; `patches/llama.cpp-prof.diff` | ok |
| 3.2 | H2D cross-check 12.4 GB/s vs pp4096 | M/C | `data/tensor-transport-20261125/auswertung.md` | `data/tensor-transport-20261125/h2d.tsv` | `data/h2d/h2d.cu` | ok |
| 3.3 | Quantization formats as transport (30 formats, layers 5/20) | M | `data/tensor-transport-20261125/auswertung.md` | `quant.tsv`, `quant.log` | `data/tensor-transport-20261125/skripte/` | ok (BF16/quantized tensor dumps, 18 GB, not copied) |
| 3.4 | CPU MUL_MAT_ID per format | M | same | `cpu.tsv`, `cpu.log` | `skripte/tt.cpp` | ok |
| 3.5 | GPU upload vs compute per format | M | same | `gpu.tsv`, `gpu.log` | `skripte/tt.cpp` | ok |
| 3.6 | SSD participation (O_DIRECT 3.58 GB/s) | M/C | same | `ssd.tsv`, `ssd.log` | `skripte/` | ok |
| 3.7 | Prefetch model A/B/C | C | `data/prefill-ueberlappung-20261125/auswertung.md` | – | – | n/a |
| 3.8 | Prefetch patch on llama-server (+37..50 %) | M | same; `data/prefill-ueberlappung-20261125/ubatch-und-prefetch.md` | `roh3/`, `roh4/`, `lauf3.log`, `lauf4.log` | `lauf3.py`, `lauf4.py`; `patches/llama.cpp-pf.diff` | ok |
| 3.9 | Prefetch with mmap | M | same | `roh4/` | `lauf4.py` | ok |
| 3.10 | Prefetch correctness (text + top-10 logprobs) | M | same | `roh*/` | `lauf3.py` | ok |
| 3.11 | Prefetch VRAM cost (630 MiB) | M | same | `lauf*.log` | – | ok |
| 3.12 | ubatch 6144/8192/12288 fit | M | `deploy-und-compute-buffer.md` | `roh5/`, `auswertung-lauf5-alloc.txt` | `lauf5.py`, `auswert5-alloc.py` | ok |
| 3.13 | ggml-alloc peak dump (KQ mask 2 GiB) | M | `kq-maske-extern.md` | `roh5/` | `patches/patch-allocdump.diff` | ok |
| 3.14 | Expert union per layer vs n tokens | M/C | IEE `phase-h0-union.md` | `IEE/raw/phaseH/h0/` | `IEE/scripts/h0_union.py` | ok |
| 3.15 | Union transfer times / upper bound 133 t/s | C | same | – | – | n/a |
| 3.16 | Static hot set effect on prefill | C | – | – | – | n/a |
| 3.17 | PCIe Gen4 estimate | H/C | `research/protocols/idee-cpu-tausch-pcie4.md` | – | – | n/a |
| 3.18 | Gen3 link reading | M | – | `config/hardware-software.txt` (LnkCap 8 GT/s x16) | – | ok |
| 3.19 | Path-aware quantization idea | H | `research/protocols/idee-pfadbewusste-quantisierung.md` | – | – | n/a |

## Part 4: Four engines, one GGUF

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 4.1 | Decode comparison, 4 engines, 7 workloads | M | IEE `methodology.md`, `phase-a.md` (also `research/protocols/iee-methodology.md`) | `IEE/raw/phaseA*/`, `pilot4k/` | `IEE/scripts/iee_bench.py`, `engines.sh` | ok; workload prompts `configurations/workload-a.jsonl` **MISSING (private)**, per-request text redacted |
| 4.2 | Prefill and TTFT per engine | M | `phase-a.md` | same | same | ok |
| 4.3 | Upstream outlier (31 vs 35.6 t/s) | M | `phase-a.md` | `IEE/raw/phaseA-uprepeat/` | same | ok |
| 4.4 | Latency distribution p50/p99 | M | `phase-a.md` | `IEE/raw/phaseA*/` | same | ok |
| 4.5 | Memory, GPU util, power | M | `phase-a.md` | `IEE/raw/phaseA/runs.jsonl.sampler.jsonl` | same | ok |
| 4.6 | Thermal throttle at 122K | M | `phase-a.md` | same | same | ok |
| 4.7 | Engine KLD (teacher-forced, 9,180 positions) | M | `quality/kld-paritaet.md` | `IEE/raw/kld-logs/` | `IEE/scripts/kld_compare.py`, `kld_tokens.py` | ok; corpus `quality/kld-corpus.txt` **MISSING (private)** |
| 4.8 | Engine tool test (28 scenarios, 1 seed) | M | `quality/funktional-tool-test.md` | `IEE/raw/func*/` | `research/scripts/kontrolle-tools/tool-test.py`, `IEE/scripts/func.sh` | ok |
| 4.9 | Upstream hybrid expert cache ablation | M | `phase-b.md` | `IEE/raw/abl-up-*/` | `IEE/scripts/abl-up.sh` | ok; six `*.trace` files (7–14 MB) skipped |
| 4.10 | PolyStrata ablations (FATTN, FDEC, freeze, swaps, cpu-share, n-gram) | M | `phase-b.md` | `IEE/raw/abl-poly-*/` | `IEE/scripts/abl-poly.sh`, `abl_table.py` | ok |
| 4.11 | CUPTI profiling Poly vs RS, H4a–H4d | M/H | `phase-g-profiling.md` | `IEE/raw/phaseG*/` | `IEE/scripts/cupti_trace.c` | ok |
| 4.12 | Poly engine without Python server | M | `phase-g-profiling.md` | `IEE/raw/phaseG*/` | – | ok |
| 4.13 | RS expert-worker delay injection | M | `phase-g-profiling.md` | `IEE/raw/phaseG*/` | – | ok |
| 4.14 | CPU expert bandwidth at 32K (perf) | M | `phase-g-profiling.md` | `IEE/raw/phaseG*/` | – | ok |
| 4.15 | DRAM puzzle: microbenchmark vs IMC counters | M | `hardware.md` | `IEE/raw/phase0/` | – | ok (not mapped file by file) |
| 4.16 | llama.cpp DRAM need ≥ 22.4 GB/s | C | `hardware.md` | – | – | n/a |
| 4.17 | Upload/DRAM interference (21–23 µs/upload) | M | `phase-g-profiling.md` | `IEE/raw/phaseG*/` | `IEE/scripts/contend.cu` | ok |
| 4.18 | Cache simulator v1 on traces (policies at 2200 slots) | S | `phase-e-scheduling-sim.md` | traces from 2.13 | `IEE/scripts/` | derived; input traces **MISSING (size)** |
| 4.19 | A/B faster adaptation (EVERY/SWAPS) | M | `phase-e-ab.md` | `IEE/raw/phaseE-ab/` | `IEE/scripts/ab-adapt.sh`, `ab_adapt.py`, `ab_summary.py` | ok |
| 4.20 | Simulator v2/v2.1, pre-registered validation | S | `phase-f-capacity.md`, `phase-f-predictions*.json` | `IEE/raw/phaseF*/` | `IEE/scripts/calib_fit.py`, `holdout_compare.py` | ok |
| 4.21 | Context sweep, resident slots | M | `phase-f-capacity.md` | `IEE/raw/phaseF*/` | – | ok |
| 4.22 | Bélády/oracle with time | S | `phase-f-capacity.md` | – | `IEE/scripts/` | derived |
| 4.23 | Capacity vs oracle | M/S | `phase-f-capacity.md` | – | – | derived |
| 4.24 | Reuse-distance predictor | C/S | `research/predictor-reuse-distance.md` | `research/predictor-reuse-c*.txt` | – | derived |
| 4.25 | Poly vs RS discrepancy (66 vs 79 t/s) | M | `phase-f-capacity.md` | `IEE/raw/` | – | ok |
| 4.26 | MTP on PolyStrata (window 8, n=2) | M | `phase-b.md`, `research/protocols/mtp-verifikation-20261129.md` | `IEE/raw/abl-poly-mtp/` | `IEE/scripts/abl-poly.sh` | ok |
| 4.27 | MTP GGUF tensor diff (95 shared tensors) | M | `data/kontrolle-poly-mtp-2026-11-29/README.md` | same dir | – | ok |
| 4.28 | MTP equality test window 8 vs 1 | M | `data/mtp-gleich-20261129/lauf/diff.md` | `data/mtp-gleich-20261129/lauf/` | `data/mtp-gleich-20261129/gleich.py` | ok |
| 4.29 | Production control coding vs coding-mtp (3 seeds) | M | `data/kontrolle-poly-mtp-2026-11-29/README.md` | `data/kontrolle-poly-2026-11-28/`, `data/kontrolle-poly-mtp-2026-11-29/` | `research/scripts/kontrolle-tools/` | ok |
| 4.30 | PolyStrata default sampling from code/config | M | `research/polystrata.md` | – | – | n/a (code reading) |
| 4.31 | STRATA_FREEZE_EXPERTS empty answer at 77K | M | `phase-b.md` | `IEE/raw/abl-poly-freeze/` | – | ok |
| 4.32 | Commit-velocity claims about PolyStrata/RustingStrata | R | `engine-compatibility.md` | – | – | n/a |

## Part 5: The model as an agent

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 5.1 | Heretic vs original vs Unsloth, tool test 3 seeds | M | BM §Heretic gegen Original | `data/heretic/voll-an/`, `voll-aus/`, `smoke/` | `data/heretic/heretic-lauf.sh`, `tool-test.py` | ok |
| 5.2 | GGUF header diff (90 ssm_* tensors) | M | BM §Heretic | – | – | MISSING (only the result in BM) |
| 5.3 | Unsloth repeat four days later | M | BM §Kontrollmessung coding | `data/kontrolle-coding-2026-11-13/` | `research/scripts/kontrolle-tools/` | ok |
| 5.4 | Clopper-Pearson bounds | C | `data/kontrolle-20261129/*/FORSCHUNGSDATEN.md` | – | – | n/a |
| 5.5 | mmproj on GPU → OOM at 128k | M | BM §Bilder: Vision-Projektor | `data/bild-latenz/box/` | – | ok (not mapped file by file) |
| 5.6 | Screenshot cost (JPEG 1280, PNG 2560) | M | BM §Bild-Latenz | `data/bild-latenz/box/raw/`, `data/bild-latenz/raw/` | `data/bild-latenz/scripts/` | ok; test images skipped (binary) |
| 5.7 | Image encoder timing, 5 sizes | M | BM §Aufteilung Encoder gegen LLM-Prefill | same | same | ok |
| 5.8 | Image levers (Q8_0 projector, --image-max-tokens, threads) | M | BM §Hebel am Server | same | same | ok |
| 5.9 | Legibility ladder | M | BM §Lesbarkeit gegen Bildgröße | same | `data/bild-latenz/scripts/make-testbilder.swift` | ok |
| 5.10 | Cache warm-up shapes | M | BM §Vorwärmen und Präfix-Cache | same | same | ok |
| 5.11 | Slot behaviour on disconnect / during encode | M | BM §Ausfall und Zustand | same | same | ok |
| 5.12 | OCR text vs image (Apple Vision, 20 questions) | M | BM §Text statt Bild, `data/bild-latenz/mac-vision/ERGEBNIS-mac-vision.md` | `data/bild-latenz/mac-vision/raw/eval.jsonl`, `ocr-text/` | `data/bild-latenz/mac-vision/scripts/` | ok; per-box OCR JSON (8 MB) skipped (size) |
| 5.13 | Thinking-loop incident (32,894 thinking tokens, 900 s lease) | M | BM §Sampling coding | agent/job log | – | **MISSING (private)**: incident log is in the agent system, not in the bench data |
| 5.14 | Sampler A/B, 120 runs, 3 arms | M | BM §Sampling coding für agent_tools | `data/sampling-coding-2026-11-15/reihe*.jsonl` | – | ok; replay base request `base.json` messages redacted, `tools.json` **MISSING (private)** |
| 5.15 | Control after sampling deploy (2026-11-26) | M | – | `data/kontrolle-sampling-2026-11-26/` | `research/scripts/kontrolle-tools/` | ok |
| 5.16 | Screenshot transcription within noise of T0 | R | – | `data/vision-sampling-2026-11-26/` | – | ok as data; the post itself calls the claim unverified |
| 5.17 | Model-card sampling values | R | – | – | – | n/a |
| 5.18 | Template hypotheses H1.1–H1.5 | H | IEE `phase-h-hypothesen.md` (also `research/protocols/iee-phase-h-hypothesen.md`) | – | – | n/a |
| 5.19 | Template/prefix-cache simulation | S | IEE `phase-h1-cache-invalidierung.md` | `data/h1/out-s1*/` | `data/h1/h1_prefix_sim.py`, `h5_session_gen.py` | ok |
| 5.20 | GPU replay on upstream llama.cpp (142/144 match) | M | `research/protocols/iee-phase-h-messplan-gpu.md`, IEE `phase-h-g1-ergebnis.md` | `IEE/raw/phaseH/w1/g1.jsonl`, `up.log` | `IEE/scripts/g1_replay.py` | ok |
| 5.21 | Poly/RS replays (run, not evaluated) | M | `phase-h-g1-ergebnis.md` | `IEE/raw/phaseH/w1/poly-*.log`, `rs.log`, `g2.jsonl` | `IEE/scripts/g2_delta.py` | ok (unevaluated) |

## Part 6: A ternary 27B in 8 GB of VRAM

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 6.1 | Ternary GGUF refused by service build (type 143) | M | `data/neue-ggufs-20261129/README.txt`, `config/opt-builds-README.txt` | `data/neue-ggufs-20261129/` | – | ok |
| 6.2 | Dense 27B partial offload (-ngl 22..28) | M | `data/neue-ggufs-20261129/README.txt` | `data/neue-ggufs-20261129/27b-ngl*.log` | `mess-27b.sh` | ok |
| 6.3 | Bonsai speed on empty card (f16 KV, several ctx) | M | `data/neue-ggufs-20261129/README.txt`, `research/protocols/bonsai-mtp-3070-20261129.md` | `data/neue-ggufs-20261129/bonsai-*.log`, `data/bonsai/` | `mess-bonsai.sh`, `data/bonsai/mtp-test.sh` | ok |
| 6.4 | Bonsai tensor diff (851 identical + 15 MTP) | M | `data/kontrolle-20261129/FORSCHUNGSDATEN-uebersicht.md` | `data/kontrolle-20261129/tensor-vergleich/bonsai_tensor_ergebnis.json`, `sha256.txt` | `tensor-vergleich/bonsai_tensor_vergleich.py`, `gguf_min.py` | ok |
| 6.5 | Tool test at f16, 4/5 profiles x 3 seeds | M | same | `data/kontrolle-20261129/<profil>/` | `research/scripts/kontrolle-tools/` | ok |
| 6.6 | KV VRAM slope f16/q8_0/q4_0 | M | `data/bonsai-kv-quant-20261130/README.md` | `results.jsonl`, `server-*.log` | `kvsweep.py` | ok |
| 6.7 | KV quantization sweep (perf, needle, tool test) | M | same | same, `tools-*` | `kvsweep.py`, `part2.py`, `summ.py` | ok |
| 6.8 | Partial offload -ngl 63 | M | same | `server-b27-f16-16k-ngl63.log` | same | ok |
| 6.9 | Case b4/b7 across KV types (n=1 per seed) | M/H | `research/protocols/H9.2-kv-quant-hypothese.md` | `tools-*-s4[234].jsonl` | `research/scripts/kontrolle-tools/tool-test.py` | ok |
| 6.10 | 32k qualification (one config per profile) | M | `data/bonsai-kv32k-qual-20261130/README.md` | `b27-*`, `mtp-*`, `b27-r2-*` | `qual.py`, `summ.py` | ok |
| 6.11 | Long context with a real conversation | M | same | `*-longctx.jsonl` | `qual.py` | ok |
| 6.12 | Context-limit behaviour (HTTP 400, length) | M | same | same dir | `qual.py` | ok |
| 6.13 | Thermal note (79–81 °C, throttling) | M | same | `*-vram-temp.csv` | – | ok |
| 6.14 | Production rollout control (MTP q4_0 32k) | M | – | `data/kontrolle-20261130-kv32k/` | `research/scripts/kontrolle-tools/` | ok (dated 2026-11-30 on the box; post says live 2026-12-01) |
| 6.15 | Router live test (422/403, 18 rounds) | M | `data/live-routing-20261201-kv32k/README.txt` | `data/live-routing-20261201-kv32k/`, `data/live-routing-20261129/` | `live_routing.py` | ok; request texts redacted, `tools.json` **MISSING (private)** |
| 6.16 | Router estimator error (+17 %) | M | same | same | same | ok |
| 6.17 | MoE vs Bonsai decode | M | `data/kontrolle-20261129/FORSCHUNGSDATEN-uebersicht.md` | from 6.5 | – | derived |
| 6.18 | H9.2 retargeted to the 35B MoE | H | `research/protocols/H9.2-kv-quant-hypothese.md` | – | – | n/a (not run) |

## Part 7: Sharing one 8 GB card

| # | Experiment | Class | Protocol / hypothesis | Raw data | Script | Status |
|---|---|---|---|---|---|---|
| 7.1 | Loader timing (cudaHostAlloc / read / memcpy) | M | `research/protocols/idee-schnelleres-laden.md` | `data/schnelleres-laden-20261126/`, `data/reg/out-*/` | `patches/llama.cpp-load.diff`, `data/reg/fenster-laden*.sh` | ok |
| 7.2 | Baseline load times auto/dio/coding-pf | M | same | `data/loadmode/load/`, `data/schnelleres-laden-20261126/` | – | ok |
| 7.3 | memfd/hugetlb microbenchmark | M | same | `data/laden/hp*-1126-*.txt` | `data/laden/hp.cu` | ok |
| 7.4 | cudaHostRegister on GGUF page cache | M | same | `data/reg/out-*/` | `data/reg/reg.cu` | ok |
| 7.5 | hugetlb pin limit (ENOMEM at 20.21 GB) | M | same | `data/laden/`, `data/schnelleres-laden-20261126/` | – | ok |
| 7.6 | CMA pageblock hypothesis | H | same | – | – | n/a |
| 7.7 | Overlap read/copy estimate | C | same | – | – | n/a |
| 7.8 | memfd loader patch | – | `config/opt-builds-README.txt` | – | `patches/llama.cpp-memfd.diff`, `data/laden/llama-memfd.cpp` | ok |
| 7.9 | memfd restart timing (transient unit) | M | same | `data/laden/memfd-lauf*.log`, `memfd-dienst/` | `data/laden/lifecycle.py` | ok |
| 7.10 | memfd performance parity | M | same | `data/laden/`, `data/schnelleres-laden-20261126/` | `data/laden/dienst-check.py` | ok |
| 7.11 | memfd negative tests (injector, 8 cases) | M | same | `data/laden/memfd-negativ*/`, `memfd-negativ*.log` | `data/laden/memfd-inject.cpp` | ok |
| 7.12 | memfd punch-hole release | M | same | `data/laden/`, `data/schnelleres-laden-20261126/` | – | ok |
| 7.13 | Deploy on the real service | M | same | `data/laden/memfd-dienst/` | `data/laden/apply.py` | ok |
| 7.14 | Orphan fd-store memfd in pid 1 (14.1 GB) | M | `data/ram-fdstore-20261129/README.txt` | same dir | – | ok |
| 7.15 | fd-store release sampling | M | same | same dir | – | ok |
| 7.16 | systemd Conflicts=/ExecCondition ordering | M | – | `config/llama-server.service.txt`, `config/service-dropins.txt` | – | n/a (review finding; no measurement log) |
| 7.17 | GPU window usage (19 windows, median 1.7 min) | M | – | audit log of the box tooling | – | **MISSING (private)**: operations audit log, not exported |
| 7.18 | GPU window cost of an emptied fd store | M/C | – | – | – | n/a |
| 7.19 | llama-server router mode evaluation | – | – | – | – | n/a (code/docs reading) |
| 7.20 | Coding profile VRAM / RAM | M | `config/profiles/coding*.env` (header comments) | – | – | derived |

## MISSING, short list

- 1.8 smoke-test 12.5k tool prompt: no separate raw file located.
- 2.10 Z-Image/ComfyUI timings under gpu-unlock: no raw data found.
- 2.13 / 4.18 MoE routing traces (`traces/*.bin`, ~280 MB): size; still on the box.
- 5.2 Heretic GGUF header diff: only the result in the notebook.
- Private: prompt corpora and workloads (`moe-trace/prompts`, `mtp-fork-check/prompts`, IEE `workload-a.jsonl`,
  `workload-calib.jsonl`, `calib-corpus.txt`, `kld-corpus.txt`), agent tool schemas/system prompts (`tools.json`,
  `agent-base.json`), the thinking-loop incident log (5.13), the GPU-window audit log (7.17), one log-level-5 server log (2.4).
