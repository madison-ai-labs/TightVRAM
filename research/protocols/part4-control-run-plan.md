# Part 4 control run — measurement plan (pre-registration draft)

Status: **draft, not run.** To be approved by Lisa, then committed *before* the GPU run. Once committed, the
criteria and outlier rules below are not changed after seeing data; any deviation is logged as a deviation.

The original part 4 measurement (2026-11-28, PolyStrata 1.6–1.9× hist decode) stays as a historical result.
This run is an independent check of it, not an attempt to reproduce its numbers. Any outcome gets published,
including "not confirmed".

## 1. Question

With an adaptive-profile starting state that has never seen the evaluation prompts, does PolyStrata (and
RustingStrata) still decode faster than llama.cpp on the same GGUF, and by how much, measured across
independent process starts?

Known confound being removed: in the original run PolyStrata's adaptive expert profile learned on the same
prompts it was measured on. A side check with a separate calibration profile moved results by ±10 %.

## 2. Fixed setup (same as the original run)

| | |
|---|---|
| Model | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, full SHA256 recorded and verified before every process start (original starts `707a55a8`) |
| Engines | hist = llama.cpp `45b6604b2` + prefetch patch, profile `coding-pf`; upstream = llama.cpp `9c003a9` (b12765); PolyStrata `d62dfac`; RustingStrata `e3a7e43` |
| Hardware | i9-10850K, RTX 3070 8 GB, PCIe 3.0, 2 × 16 GB DDR4-3000 (XMP profile as in production) |
| Usage requirement | 128k context configured, one slot, f16 KV, greedy (temperature 0, top_k 1), thinking off, no speculation, no MTP, no draft model, no cache bias |
| Client | the same harness and streaming wall-clock timing; nonce prefix on every request (cold prompt, no prefix-cache hit) |

Binary hashes, launch command lines and the engine configs are recorded per process start.

## 3. Calibration and evaluation workloads are disjoint

- **Evaluation set E** = the original part 4 workloads (chat 92 → 256, code 94 → 512, json 3016 → 256, 6.3K, 22K,
  77K; 122K as a separate pass). Keeping E identical makes the numbers comparable with the historical run.
- **Calibration set C** = new prompts of similar type and length distribution, from different sources and topics.
  No prompt, document or code file from E appears in C. Checked before the run: no shared 50-token window
  between C and E (script output stored).
- For PolyStrata and RustingStrata the starting profile is built from C only, then frozen and hashed. Every
  evaluation process starts from that frozen file. Online adaptation during a run stays at the engine default
  (that is part of how the engine works), but because every block is a fresh process, nothing learned on E
  carries over between blocks.
- llama.cpp has no adaptive profile; its config is unchanged.

## 4. Independent instances, interleaved order

- **Unit of analysis: the process start (instance), not the request.** 5 independent instances per engine.
  Within an instance every workload runs 3 times; the instance value is the median of those 3.
- Each block: stop server → wait until GPU temperature is below the start threshold (proposal: 45 °C) → start a
  fresh process → discarded warmup (chat + code) → E in the fixed workload order → stop.
- **Engine order per round** follows a Latin square, fixed now so it can't be chosen later:

  | Round | Order |
  |---|---|
  | 1 | hist, upstream, PolyStrata, RustingStrata |
  | 2 | upstream, RustingStrata, hist, PolyStrata |
  | 3 | PolyStrata, hist, RustingStrata, upstream |
  | 4 | RustingStrata, PolyStrata, upstream, hist |
  | 5 | hist, PolyStrata, upstream, RustingStrata |

- Page cache: the GGUF is read once before round 1 and stays warm for all engines alike (state recorded with
  `fincore` or `vmtouch` before each start). This measures a warm-page-cache, cold-process start for everyone.
- 122K pass: separate, after the five rounds, 3 instances per engine, same order rule (rounds 1–3).

## 5. Recorded alongside

- GPU at 1 Hz (`nvidia-smi --query-gpu`): temperature, SM and memory clock, power draw, power limit, and the
  clock-event (throttle) reasons.
- CPU: package temperature and per-core frequency at 1 Hz (`turbostat` or `sensors` + `/proc/cpuinfo`).
- Persistence mode and power limit fixed and logged at the start; no other GPU tenant (production service
  stopped in a GPU window for the whole run).
- Per request: prompt tokens, generated tokens, TTFT, decode t/s, a hash of the output text.
- RAM: MemAvailable, and the RSS of the engine process.

## 6. Decision criteria (proposal — set by Lisa before the run)

Primary metric: decode t/s ratio PolyStrata / hist, per instance pair (same round), on chat, code and 22K.

- **Confirmed:** the median ratio over the 5 rounds is ≥ 1.4 on all three workloads, and no single round has a ratio ≤ 1.2.
- **Not confirmed:** the median ratio is < 1.2 on any of the three workloads.
- **Undecided:** anything else. It gets reported as undecided, with no extra rounds added to push it either way.

Secondary, reported with no decision: RustingStrata / hist, upstream / hist, prefill (prompt tokens / TTFT) at
6.3K–77K, the 122K pass, and the spread between instances against the spread within an instance.

## 7. Outlier and validity rules (fixed before the run)

- **No measured value is replaced, re-run selectively or dropped by hand.**
- A request is *invalid* only for reasons that are logged automatically: process crash, HTTP error, a generated
  token count different from the one requested, or an empty output.
- A request during which a thermal or power throttle reason was active is *flagged*, not removed. Results are
  reported twice: once with all valid requests (primary), and once without the flagged ones.
- If more than 1 of the 3 repetitions of a workload in an instance is invalid, that instance is invalid for
  that workload. If an engine loses 2 or more of its 5 instances, the whole round set gets repeated for every
  engine, and both sets get published.
- The historical "one-process outlier" handling from part 4 (upstream main pass) does not apply here. A slow
  instance counts.

## 8. Published output

Per engine and workload: the median of the instance values, min–max and IQR across instances, and every raw
request. Per-round ratios against hist. All throttle flags. All deviations from this plan. The raw data goes into
`data/part4-control/` in this repository, together with the prompt hashes of C and E, the hash of the frozen
profile and the Latin-square seed table above.

## 9. Effort (estimate, to be checked in a pilot)

20 main blocks (4 engines × 5) plus 12 blocks of the 122K pass, plus cool-down time. Expect most of a day in
one GPU window. Before the main run there is a one-block pilot per engine, which only checks the harness and
the logging. Its values are not part of the result.

## 10. Not part of this run

- Numerical equivalence (KLD)
- The tool test
- MTP
- Cache-policy experiments

Each of these has its own result in part 4 and stays as it is.
