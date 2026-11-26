# Restarting in five seconds: experts in a memfd (2026-11-26)

`auswertung.md` (German) is the full lab note: where the 14.5 s of a `--load-mode dio` start go, three ideas, the
feasibility tests (hugetlb, write seals), the implementation, the negative tests and the deployment. Short version:

- With `--load-mode dio`, ~20 GB of expert weights sit in pinned host memory. Allocating and pinning them
  (`cudaHostAlloc`, 4.7 s) and reading them (O_DIRECT, ~6 s) happen again on every restart.
- `patches/patch-memfd.diff` puts that buffer in a memfd, registers it with `cudaHostRegister`, and hands the fd to
  systemd's file descriptor store once loading has finished. The next process gets it back, checks it, maps it,
  registers it again and skips the read.
- Restart to `/health`: **5.1–5.3 s instead of 14.5 s**. The first start after boot costs +3.2 s (17.7 s). Prefill and
  decode are unchanged (2 185 / 35.5 t/s). At no point are 2 × 20 GB in RAM.
- No write seal: on the RTX 3070, `cudaHostRegister` fails on a read-only mapping, and `cudaHostRegisterReadOnly` is
  not supported. Size and seal set are frozen, the serving process maps it read-only after registering, and every
  restore checks the header, a model identity hash, a layout hash and a sample of the content against the GGUF.
  `auswertung.md` covers what the sample does not catch (a single byte between sample blocks, test n3).

## Layout

| Path | What |
|---|---|
| `memfd/src/` | `llama-memfd.{h,cpp}` as in the patch |
| `memfd/patch-memfd.diff` | same as `patches/patch-memfd.diff` |
| `memfd/apply.py` | anchor-based script that produced the patch (on top of the prefetch port) |
| `memfd/lifecycle.py`, `memfd/auswerten.py` | lifecycle and performance test (first start, restart, profile switch, model switch, SIGKILL, stop) and its evaluation |
| `memfd/tests/memfd-inject.cpp`, `memfd/tests/negativ.py` | negative tests: change exactly one field or byte in the stored memfd (same size), then exec the server |
| `memfd/tests/dienst-check.py` | checks after each step on the real service |
| `scripts/` | step 0 and feasibility tests (`reg.cu`, `hp.cu`, `seal.cu`, ...) |
| `raw/memfd-lauf3/`, `raw/memfd-negativ/`, `raw/memfd-dienst/` | per-step JSON (timings, memory, fd store, journal lines) |

## Rerunning

The scripts expect to sit in `~/bench/laden/` and to run as a user with passwordless `sudo -n` for `systemd-run` and
`systemctl`. Nothing else may be using the GPU. Change `NEU` (patched `llama-server`) and `ALT` (unpatched) at the top of
`lifecycle.py`; the profiles come from `/etc/llama-server/profiles/*.env` (see `config/`).

```sh
g++ -O2 -std=c++17 -o ~/bench/laden/memfd-inject memfd/tests/memfd-inject.cpp
python3 -u ~/bench/laden/lifecycle.py      # transient unit llama-memfd-test on 127.0.0.1:8082
python3 -u ~/bench/laden/negativ.py        # 13 cases, writes ~/bench/laden/memfd-negativ/
```
