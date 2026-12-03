# patches

Diffs against upstream ggml-org/llama.cpp **45b6604b2** (b12156). Each file starts with a header (base commit,
attribution, licence); `git apply` ignores it. All five apply cleanly to a clean 45b6604b2 checkout (`git apply --check`,
2026-12-03). They were uncommitted working-tree changes on the box, so they are plain `git diff` output, not
`git format-patch` mails (there were no commits to format).

| File | What | Author | Used in |
|---|---|---|---|
| `llama.cpp-pf.diff` | Expert prefetch on a second backend stream (`GGML_SCHED_PREFETCH_EXPERTS=3`) | port of thecodacus/llama.cpp `fable5/prefetch-experts`; port by Lisa Welsch | part 3, production |
| `llama.cpp-memfd.diff` | memfd-held pinned experts in the systemd fd store (`LLAMA_EXPERT_MEMFD=1`); **includes** the prefetch port | Lisa Welsch (+ prefetch as above) | part 7, production |
| `llama.cpp-prof.diff` | Prefill timers (`LLAMA_PREFILL_PROF`) | Lisa Welsch | part 3 |
| `llama.cpp-load.diff` | Loader timing instrumentation | Lisa Welsch | part 7 |
| `patch-allocdump.diff` | Dump live tensors at the ggml-alloc peak | Lisa Welsch | part 3 |
| `port-prefetch.py` | Script that applied the scheduler part of the port | Lisa Welsch | part 3 |

thecodacus attribution: branch `fable5/prefetch-experts` in https://github.com/thecodacus/llama.cpp/tree/fable5/prefetch-experts, head commit `5e7f6271c06b9104862ab799278a1b7f1323a449`
(author Anirban Kar / thecodacus, 2026-07-08), verified on GitHub on 2026-12-03. It matches the short hash `5e7f627` in
Lisa's notes. The fork carries llama.cpp's MIT licence.
