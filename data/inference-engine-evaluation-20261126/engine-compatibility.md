# Engine-Kompatibilität, Builds, effektive Konfiguration

Alle Builds isoliert unter `~/src/iee/` auf der Testmaschine, ohne sudo, ohne Änderung an `/opt/llama.cpp`, Dienst oder Profilen.
Skript: `scripts/build-all.sh` (+ PolyStrata-Neubau mit gcc-13, siehe unten). Details zu Architektur/Parametern: `research/*.md`.

| | hist (Referenz) | upstream | PolyStrata | RustingStrata |
|---|---|---|---|---|
| Repo/Commit | Dienst-Build `/opt/llama.cpp/b12156-45b6604b2-pf` (+ Prefetch-Patch) bzw. `b12156-45b6604b2` (Stock) | ggml-org/llama.cpp `9c003a97ab34` (b12765) | simplexai-labs/PolyStrata `d62dfacbe185` (v0.2.20-poly.5) | RustingStudio/RustingStrata `e3a7e43fc454` (1.3.7) |
| Lizenz | MIT | MIT | MIT | eigene „RustingStrata License 1.0“: Nutzung/Änderung/kommerzielle Nutzung erlaubt, Verkauf der Engine selbst verboten, Namensnennung, Copyleft für Weitergabe von Änderungen |
| Build | vorhanden | cmake, CUDA 12.4, sm_86, host g++-13, `GGML_NATIVE=ON`; 8:20 min, 0,8 GB RSS | cmake (Make statt Ninja), **gcc-13 für C, C++ und CUDA-Host**, `-DSTRATA_BUILD_POLY=ON -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=86`; 6:40 min. `setup.sh`/`setup.py` **nicht** benutzt (sudo apt, NVIDIA-APT-Repo) | rustup 1.100.0 in `~/src/iee/rustup` (Skript-SHA256 `d890e2fe…`), `cargo build --release --locked`; 2:08 min. Kein nvcc nötig, NVRTC 12.4 zur Laufzeit |
| Fehlversuch | – | – | 1. Versuch: C++ mit g++-15, Link mit libstdc++-13 → `undefined reference to __cxa_call_terminate` (unser Rezeptfehler) | – |
| Unser GGUF UD-Q4_K_XL | ja | ja | ja (Q4_K/Q5_K/Q6_K/Q8_0/F32 alle mit Kernels) | ja (`info` liest alle Tensoren; Typen alle unterstützt) |
| Server | llama-server | llama-server | Python-Server `terminal/serve/server.py` vor der C++-Engine, eigener Tokenizer (aus GGUF gepackt) + Jinja-Template | eigener Rust-HTTP-Server, handcodierte Qwen-Templates |
| Prompt-Token für identische Messages | 78 / 3002 / 6265 | identisch | identisch | identisch |
| Port (Test) | 8090 | 8090 | 8091 | 8092 |
| Ladezeit (warmer Page-Cache, bis erste Antwort) | 23 s (dio + mmproj) | 15 s (dio) | 6–19 s, Engine meldet 4,2 s + 2,9 s Pinned-Mirror | NVRTC-Kompilierung einmalig **96 s** (Doku: ~15 s), danach Cubin-Cache |

## Effektive Phase-A-Konfiguration (exakt, kein Approximieren)

- **hist**: `GGML_SCHED_PREFETCH_EXPERTS=3`, Args = Profil `coding-pf` unverändert (`-ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --fit off --cache-ram 4096 --load-mode dio --mmproj … --no-mmproj-offload`), nur Host/Port, ohne TLS/API-Key.
- **upstream**: wie oben ohne mmproj und ohne Prefetch (gibt es upstream nicht), `-lm dio`, `--moe-cache-mib` 0 (Default). Entspricht `coding-dio`.
- **PolyStrata** (`configurations/poly-phaseA.json`): `--max-context 131072 --kv fp16 --vram-reserve-mib 512 --tail-skip 0 --skip-weight 0 --route-top 0 --cache-bias 0 --window 1 --lookup 0 --no-draft`, Env `STRATA_ROUTE_TAIL_SKIP=0`. `--cpu-share` Default (regulär an), FATTN/FDEC Default an (Log bestätigt beide), Expert-Profil adaptiv (kein `STRATA_FREEZE_EXPERTS`, Profil-Datei startet leer). `/proc/PID/cmdline` der Engine = genau diese Args (Server hat nichts ergänzt), Environ nur `STRATA_ROUTE_TAIL_SKIP=0`. Log: „2403 of 10240 routed experts in VRAM (4,3 GiB), 14 CPU threads“, „7837 experts outside VRAM in 14,1 GiB of pinned memory in 2,9 s“.
- **RustingStrata**: `serve --gpu --backend cuda --device 0 --ctx 131072 --kv f16 --mtp 0 --parallel 1 --threads 10 --vram-margin 512 --cache-ram 1024`, `STRATA_NO_UPDATE_CHECK=1`, frisches `XDG_CACHE_HOME` je Start (kein mitgenommenes Routing-Profil), nicht kalibriert (Warnung im Log, Defaults für chunk/short). Log: „resident experts 2060/10240“ (bei 32k) bzw. 2360/10240 (perplexity, 512).

## Funktionale Lücken (aus Code, `research/`)

| | upstream | PolyStrata | RustingStrata |
|---|---|---|---|
| `/v1/completions` | ja | **nein** | ja |
| logprobs | ja | **nein** | **nein** |
| JSON-Schema/Grammar | ja | nur Prompt + Validierung | GBNF, kein `response_format` |
| Tool-Calling | ja | ja | ja |
| Prefix-Cache | ja (+ cache-ram) | ja | ja |
| TLS/API-Key | ja | Key ja | Key ja, kein TLS |
| Bilder (mmproj) | ja | Vision-Abschnitt vorhanden, nicht geprüft | nicht geprüft |
| Metriken | /metrics, timings | stderr verstreut | /metrics (Expert-Hits/Misses), stderr (Worker busy) |
| KLD-Werkzeug | llama-perplexity | `poly_logits_dump` (f32, eigener Konverter `scripts/poly_to_kldbase.py`) | `perplexity --kld-base` (llama-Format, kompatibel) |
