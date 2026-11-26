# Other engines on the same 8 GB card: PolyStrata, RustingStrata, llama.cpp upstream

Measured 2026-11-25/26 on the RTX 3070 box described in the top-level README. Same GGUF for every engine
(`Qwen3.6-35B-A3B-UD-Q4_K_XL`), same prompts, cold prompts, 128k context configured unless noted.

The question: before writing our own expert tiering or prefetch code for llama.cpp, do other engines already
solve the "experts in RAM" problem? Mostly, yes.

Engines compared:

| Label | What | Commit |
|---|---|---|
| hist | our serving build: llama.cpp b12156 + the prefetch patch from `patches/` | `45b6604b2` |
| upstream | llama.cpp upstream | `9c003a97ab34` (b12765) |
| PolyStrata | `strata-poly` from simplexai-labs/PolyStrata (MIT) | `d62dfac` |
| RustingStrata | RustingStrata (own non-OSI license, see below) | 1.3.7, `e3a7e43` |

## Results

| (cold prompts, 128k configured, exact) | hist | upstream | PolyStrata | RustingStrata |
|---|--:|--:|--:|--:|
| Decode short (chat / code), t/s | 35.5 / 35.8 | 35.6 / 35.6¹ | **65.7 / 68.0** | 62.5 / 58.7 |
| Decode 22K / 77K / 122K, t/s | 34.6 / 31.2 / 26.6 | 34.1 / 28.7 / 28.8 | **63.8 / 49.5 / 41.2** | 53.2 / 42.8 / 38.5 |
| Prefill 22K / 77K / 122K, t/s | 2067 / 1924 / 1680 | 1498 / 1392 / 1256 | **2395 / 2219 / 1922** | 1365 / 1220 / 1059 |
| KLD vs. upstream (ctx 512) | 0.0049 | 0 (base) | 0.0056 | 0.0063 |
| Tool test (28 scenarios, 1 seed) | 27.5 in 4.4 min | 26.5 in 5.1 min | 27.5 in **3.2 min** | 26.5 in 4.1 min |
| Min. MemAvailable under load | 3.5 GiB | 4.5 GiB | **13.2 GiB** | (mmap) |
| + MTP (verified speculation), t/s | – | – | **84–100 / 72 / –** | – |

¹ Repeat run; upstream's first pass in phase A was an outlier (31 t/s).

- **The engines compute the same thing.** KLD between any two of them is 0.005–0.006, about the distance between
  two llama.cpp builds. PolyStrata itself is not deterministic (KL 0.005 run to run).
- **PolyStrata decodes 1.6–1.9× faster than our build with no approximation**, prefill +12–16 %, ~10 GiB more free
  RAM. The difference is expert placement (20–25 % of the experts resident in VRAM) and computing CPU and GPU
  experts in parallel, not attention. So most of our CPU-MoE bottleneck is the implementation, not the hardware.
- **llama.cpp upstream with its hybrid expert cache** (`--moe-cache-mib 3072 --moe-cache-cpu-share 0.8`, only
  with `-c 32768 -ub 1024`): decode chat/code/json/22K 59.7 / 57.5 / 52.6 / 53.6 t/s against 31.7 / 36.3 / 31.9 / 30.7
  without the cache on the same base, but prefill only ~700 t/s. `--moe-cache-cpu-share 0` gains almost nothing.
- **Capacity beats cleverness (phase F).** RustingStrata at `--ctx` 8K instead of 128K keeps 2329 instead of 1019
  experts resident: +22–31 % decode, measured. PolyStrata always holds 2551 experts because it maps KV on demand
  and resizes its cache before each request. At short context RustingStrata is faster than PolyStrata (79 vs. 66 t/s chat).
- **Smarter scheduling is worth little (phases E–G).** A trace-driven simulator predicted +15–20 % for faster
  adaptation in RustingStrata; the A/B measured +1–3 %, because at 128K it holds 1019 experts, not the 2200 the
  simulator assumed. Recalibrated (v2.1) it matches hit rates within ±1.3 points on held-out runs. The gap to a
  Bélády oracle is in eviction (reuse across tokens); next-layer prefetch adds 2–5 points; an online reuse-distance
  predictor recovers 7–38 % of the oracle gap (≈1–3 % speed).
- **Profiling (phase G).** At 8K both engines take ~12–13 ms per token. The non-expert kernels (GDN ~3.4 ms, head
  1.34 ms, rest) are the same; the difference is all expert handling: RustingStrata waits 3.5 ms on CPU experts,
  PolyStrata loses 2.4 ms to uploads. PolyStrata's host routing costs < 0.7 ms on the critical path, its Python
  layer nothing. Upload interference σ ≈ 0.4 (≈21 µs per upload) comes from PCIe / the copy engine, not DRAM.

Tail-skip in PolyStrata (approximate, skips low-ranked off-VRAM experts) is in `phase-c.md`; its quality is
unmeasured beyond KLD, so it is not in the table.

## Files

The lab notes are in German. Start with `uebersicht.md` (overview) and `findings.md` (answers to the 16 questions).

| File | Content |
|---|---|
| `hardware.md` | Phase 0: hardware and software state, PCIe bandwidth, DIMM layout |
| `methodology.md` | Evidence classes ([M] measured, [C] read in code, [E] external, [R] computed, [H] hypothesis), harness, rules |
| `engine-compatibility.md` | Builds, commits, licenses, effective configurations, missing features |
| `phase-a.md` | Main comparison 0.1K–122K |
| `phase-b.md` | PolyStrata ablations (FATTN, FDEC, freeze, swaps, cpu-share, MTP, n-gram), upstream hybrid cache |
| `phase-c.md` | Tail-skip |
| `phase-d-research.md` | Research plan after the prior-art check |
| `phase-e-scheduling-sim.md`, `phase-e-ab.md` | Scheduling simulator on routing traces (`data/moe-trace/`), A/B of the adaptation |
| `phase-f-capacity.md`, `phase-f-predictions*.json` | Context sweep, VRAM split, simulator v2/v2.1 with predictions written down before the runs |
| `phase-g-profiling.md` | CUPTI, perf, thread CPU times, delay probe, σ series |
| `quality/` | KLD parity, tool test |
| `research/` | Code and doc reading of the engines (file:line references), prior art |
| `reproducibility.md`, `scripts/`, `configurations/`, `profiles/` | Exact commands, harness, engine configs |
| `raw/` | Per-request results (JSON/JSONL) and small evaluations |

Left out: server and build logs, CUPTI traces, sampler time series, the KLD logit files (~35 GB), the prompt
corpora and workloads (built by `scripts/make_workload.py` from our own repositories' text; point it at your own),
and our internal recommendation for the production service. In JSON files every string longer than 200
characters (model output, prompts) is replaced by `[text removed, N chars]`; timings, token counts and scores
are unchanged. Paths are rewritten to `~/` and `/path/to/models/`.

No engine code is redistributed here, only measurements, configurations and notes. RustingStrata's license
(RustingStrata License 1.0) is not OSI: use and modification are allowed, selling the engine is not, and
redistributed changes must stay under the same license.
