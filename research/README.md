# research

Companion data for the 7-part blog series **Efficient inference** on lisawelsch.com: raw measurement logs,
benchmark scripts, measurement protocols and the llama.cpp patches behind the posts. Everything was measured
on one machine (RTX 3070 8 GB, i9-10850K, 2x16 GB DDR4-3000, PCIe 3.0 x16, see `../config/`). The numbers
describe that box with those builds, not yours. The protocols are mostly written in German.

| Part | Post |
|---|---|
| 1 | [A 35B model on an 8 GB card](https://lisawelsch.com/blog/35b-on-8gb) |
| 2 | [Four optimizations that made it slower](https://lisawelsch.com/blog/optimizations-that-made-it-slower) |
| 3 | [Prefill is a transport problem, not a compute problem](https://lisawelsch.com/blog/experts-as-transport) |
| 4 | [Four engines, one GGUF](https://lisawelsch.com/blog/four-engines-same-gguf) |
| 5 | [The model as an agent](https://lisawelsch.com/blog/the-model-as-agent) |
| 6 | [A ternary 27B that lives entirely in 8 GB of VRAM](https://lisawelsch.com/blog/ternary-27b-in-vram) |
| 7 | [Sharing one 8 GB card](https://lisawelsch.com/blog/sharing-an-8gb-card) |

## Layout

| Path | Content |
|---|---|
| `EXPERIMENTS.md` | Index: one row per experiment in the posts, with part, evidence class, protocol, raw data, script, status. Start here. |
| `LIMITATIONS.md` | Known limitations and the corrections made in the review of 2026-12-03. |
| `protocols/` | Measurement protocols, hypothesis notes and the lab notebook, as written (mostly German). |
| `scripts/` | Benchmark drivers (`bench/`) and the tool-calling harness (`kontrolle-tools/`). Some files share a name with `../tools/` but differ in content; both are kept. |
| `SKIPPED.tsv` | Files left out of the copy, with the reason (binary, image, size, private). |
| `../data/<experiment>/` | Raw logs, CSV, JSONL and evaluation scripts. Directory names are the original (German) ones. |
| `../patches/` | llama.cpp patches against upstream 45b6604b2; headers keep the attribution (including the thecodacus prefetch branch). |
| `../config/` | Hardware/software snapshot, build flags, systemd unit and server profiles. |

## Reading the data

- Evidence classes used in `EXPERIMENTS.md`: measured, calculated, simulated, hypothesis, reported.
- Text files were anonymised (paths, host names, addresses). In JSON/JSONL files free-text fields (prompts,
  model output, tool-call arguments) are replaced by `[redacted: N chars]`; numeric fields are untouched.
- Some prompt corpora were left out because they were built from private documents (marked MISSING (private)).
