# Limitations and corrections

## General

- **One machine, one card.** RTX 3070 8 GB, i9-10850K, 2x16 GB DDR4-3000 (XMP from 2026-11-05), PCIe 3.0 x16. Nothing here
  was repeated on other hardware.
- **Small n.** Many comparisons are n = 2–3 processes per arm; tool tests are 28 scenarios x 1–3 seeds. Case b4 in part 6
  is n = 1 per seed. Treat small differences as noise unless the post says otherwise.
- **Process-to-process noise.** Generation speed scatters by several t/s between processes (part 1). Differences under
  about 3 t/s from single processes mean nothing.
- **Thermals.** Some runs throttled (part 4 at 122K, part 6 at 79–81 °C). Throughput in those runs is biased low and the
  order of close configurations may shift.
- **Random-token benchmarks** (llama-bench) route differently from real text (85 % vs 98 % of experts per 4k batch);
  llama-bench numbers are about 10 % optimistic for this MoE.
- **Engines are moving targets.** PolyStrata, RustingStrata and upstream llama.cpp change daily; all results are pinned
  to the commits in `config/` and `data/inference-engine-evaluation-20261126/engine-compatibility.md`.
- **Redaction.** Prompts and model output text were removed from JSON/JSONL (lengths and hashes kept), so quality
  judgements (pass/fail, needle answers) cannot be re-graded from this repo; the scores are as recorded.
- **Missing artefacts** are listed in `EXPERIMENTS.md`.

## Corrections from the review of 2026-12-03

Blog commit `14f1762` ("Review eingearbeitet – Aussagen auf Evidenz begrenzt") narrowed claims to the evidence:

- **Part 1:** the RAM speed-up was switching the existing RAM to its own XMP profile, not an upgrade. "Nothing crosses
  PCIe" in decode corrected to "no expert weights cross PCIe; only small activations".
- **Part 2:** MTP in llama.cpp costs **+22 % prefill time** on a 32k document (25.9 → 31.7 s); it had been written as
  "-22 %". The cache-thrash delta (33 ms) is now set against the 12.4 GB/s measured in part 3 (577 MiB would need about
  49 ms): the delta is not pure transfer time, the exact split is open. The earlier "about 16 GB/s" assumption was dropped.
- **Part 3:** expert upload corrected. Without the patch, `sched_copy_experts` already uploads only the union of routed
  experts (serially, after the router ids are read back); only the prefetch patch uploads whole tensors (overlapped,
  before the ids exist). Checked in 45b6604b2. "Bit-identical output" narrowed to identical generated text and top-10
  logprobs on the tested prompt.
- **Part 4:** no "same numerics" or "exact settings": KLD 0.005–0.006 and ~96 % top-1 agreement are small differences,
  comparable to two llama.cpp builds, not identity. Each engine splits VRAM between KV and resident experts its own way,
  so the comparison answers "fastest for the same job on this card", not "most efficient at equal memory". The MTP gain
  is not isolated (the MTP GGUF is also a different quantization). PolyStrata's adaptive expert profile learned on the
  same prompts it was measured on; a run with a separate calibration profile stayed within ±10 %, a clean held-out run
  is still open.
- **Part 5:** H1.4 corrected for RustingStrata (also wrong, and worse: 4.6–4.9x, falls back to the system prompt). The
  heretic result is one abliterated variant in a handful of scenarios, not a verdict on abliteration; the permission
  boundary belongs outside the model. Keeping reasoning in the history has privacy/retention cost. Outdated conclusion
  updated: the template effect was predicted, simulated and then confirmed on the GPU for llama.cpp only.
- **Part 6:** the two q4_0 runs produced the same total token count (18,815); sequences/hashes were not compared, so
  determinism is strong evidence, not proof. Throttling that varies over a sweep can shift the order between configs.
  The b4 reading does not refute a KV-quantization effect (the two execution paths differ in too many places).
- **Part 7:** the restart keeps weights in a memfd held by systemd (not "pinned weights in systemd"). The
  `MemAvailable ≥ size + 2 GiB` guard lowers the OOM risk of `fallocate`, it does not guarantee success. PolyStrata is
  not Lisa's own engine (wording fixed).

## Known gaps in this repo

- The prefetch patch is a port of third-party work (thecodacus, branch `fable5/prefetch-experts`). The source commit
  `5e7f6271c` was verified on GitHub on 2026-12-03 (https://github.com/thecodacus/llama.cpp/tree/fable5/prefetch-experts); the build machine itself holds no git object for it,
  the port was made by hand from that branch.
- `config/hardware-software.txt` was read on 2026-12-03, after the measurements (2026-11-05 to 2026-12-01). Kernel and
  driver may have changed in between; the logs' own headers (`llama-commit.txt`, server log banners) are authoritative
  for each run. The governor reads `powersave` (part 1 kept it deliberately).
- The CUDA toolkit used for the llama.cpp builds is 12.4 (nvcc on the box); the driver reports CUDA 13.2 runtime support.
