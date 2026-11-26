# Testmaschine – Hardware- und Softwarezustand (2026-11-26, 02:00–02:30) [M]

Erhoben ohne sudo (dmidecode, perf-Uncore-Zähler und RAPL brauchen root und wurden nicht benutzt).

| Größe | Wert | Quelle |
|---|---|---|
| OS / Kernel | Ubuntu 26.04.1 LTS, 7.0.0-43-generic | `uname`, `lsb_release` |
| CPU | i9-10850K, 10 C / 20 T, 1 Socket, 1 NUMA-Knoten (0–19), L3 20 MiB, AVX2 ja, AVX-512 nein | `lscpu`, `/proc/cpuinfo` |
| Governor | `powersave` (intel_pstate), EPP `balance_performance`, Turbo an (`no_turbo=0`) | sysfs |
| RAM | 2 × 16 GiB, Controller0-ChannelA und -ChannelB (je DIMM0, DIMM1-Slots leer) → **Dual-Channel bestätigt**, konfiguriert 3000 MT/s; theoretisch 2 × 8 B × 3000 MT/s = 48 GB/s; 31 414 MiB nutzbar | `udevadm info -e` (MEMORY_DEVICE_*), `free` |
| Swap | 8 GiB, 432 MiB belegt zu Beginn | `free` |
| memlock | `ulimit -l` 8192 kB; Unit `LimitMEMLOCK=8388608` | `ulimit`, systemd |
| GPU | RTX 3070 8192 MiB, Treiber 595.91.07, Power-Limit 270 W (=max), SM max 2100 MHz, Mem 7001 MHz | nvidia-smi |
| PCIe | Gen3 x16 unter Last (Leerlauf Gen1, normales ASPM-Verhalten); Board max Gen3 | nvidia-smi |
| CUDA | Toolkit 12.4.131 (Ubuntu-Paket `nvidia-cuda-toolkit`), NVRTC 12.4, kein `/usr/local/cuda` | `nvcc`, `ldconfig` |
| Compiler | gcc/g++ 15.2 (System), g++-13.4 (CUDA-Host-Compiler), cmake 4.2.3, kein ninja | |
| Python | 3.14.4 | |
| perf | 7.0.14, aber `perf_event_paranoid=4` → Uncore-IMC-Zähler nur mit root | |
| Disk | / 163 GB frei von 455 GB (970 EVO Plus) | `df` |
| Hintergrund | Last 0,0–0,5 vor Messungen; `llama-embed.service` (bge-m3, CPU, idle) lief die ganze Zeit mit | `uptime` |

## Modell

`Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`, 22 360 456 160 B, SHA256 `707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450`
(aus `~/models/SOURCES.txt`, `unsloth/Qwen3.6-35B-A3B-GGUF@a483e9e6`). Arch `qwen35moe`, 40 Blöcke, 256 Experten, 8 aktiv,
n_embd 2048, n_ff_exp 512, Shared Expert 512, full_attention_interval 4 (also 10 Attention-Layer, 30 Gated-DeltaNet-Layer), n_ctx_train 262 144.

Tensortypen [M, gguf-py]: Q8_0 252, F32 361, Q5_K 38, Q4_K 78, Q6_K 4.
Experten: gate/up Q4_K (39 Layer) bzw. Q5_K (1), down Q5_K (36) bzw. Q6_K (4). Expertengewichte gesamt 19,67 GB
→ **1,92 MB je Experte (gate+up+down), 614 MB Expertengewichte je Token** bei 8 × 40 [R]. RustingStrata meldet selbst 586,2 MB/Token
(MiB-Rechnung; 17,6 MB je Layer Active Set) [M-Log].

## Mikrobenchmarks [M]

PCIe (`scripts/pcie_bw.cu`, cudaMemcpyAsync, Median über Wiederholungen), GB/s:

| Block | H2D gepinnt | H2D pageable | D2H gepinnt | D2H pageable |
|--:|--:|--:|--:|--:|
| 1 MiB | 12,20 | 11,42 | 11,46 | 6,38 |
| 16 MiB | 12,42 | 11,19 | 11,61 | 8,89 |
| 256 MiB | 12,40 | 10,10 | 11,60 | 9,19 |

Deckt sich mit der früheren Messung (12,3–12,4 GB/s gepinnt, (interne Notiz, nicht veröffentlicht)).

DRAM-Lesebandbreite (`scripts/membw.c`, AVX2-Summe, 4 GiB; Gegenprobe `membw2`, skalare Reduktion mit THP-madvise):
1 Thread 16–20 GB/s, 2–20 Threads **17,6–19,9 GB/s**, keine Skalierung mit Threads, unabhängig von Bindung (cores/threads/keine).
**Dieser Wert ist nicht plausibel** und wird nicht als Hardwaregrenze verwendet: llama.cpp decodiert mit allen Experten auf der CPU
36,5 t/s, das sind ≥ 22,4 GB/s allein für die Expertengewichte, selbst wenn die CPU 100 % der Zeit läse [R]. Ursache ungeklärt.
Single-Channel ist ausgeschlossen (udev zeigt beide Kanäle). Mögliche Erklärungen [H]:
Prefetcher-/Page-Walk-Effekt meines Tests (4-KiB-Seiten, THP griff nicht: AnonHugePages 0), Takt-Governor. **Klären mit**
`sudo perf stat -a -e uncore_imc/data_reads/,uncore_imc/data_writes/` während eines tg-Laufs und `sudo dmidecode -t memory`
(braucht Freigabe).

Thread-Skalierung llama.cpp historischer Stock-Build (`llama-bench` tg64, r=2, sonst `coding`-Flags) [M]:

| -t | 4 | 6 | 8 | 10 | 12 | 16 | 20 |
|---|--:|--:|--:|--:|--:|--:|--:|
| tg t/s | 33,2 | 35,6 | 33,5 | 36,5 (tg128, r=3) | 35,8 | 37,1 | 36,9 |

Flach zwischen 6 und 20 Threads (±1,5 t/s liegt in der Streuung von ±1,25). Das passt zu einem Bandbreiten- oder
Synchronisierungslimit, nicht zu einem Rechenlimit [Interpretation, Sicherheit mittel].
