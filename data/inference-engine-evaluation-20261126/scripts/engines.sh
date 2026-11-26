#!/usr/bin/env bash
# Engine-Startdefinitionen (Phase A, exakt). Wird von pilot.sh gesourct.
# Jede Funktion: start_<name> LOG  → startet über srv.sh, Port fest.
IEE=$HOME/src/iee; M=/path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
CTX=${CTX:-131072}

# 4.1 Historische Referenz: Dienst-Build b12156-45b6604b2-pf mit Profil coding-pf unverändert (nur Host/Port, ohne TLS/Key)
start_hist() { GGML_SCHED_PREFETCH_EXPERTS=3 $IEE/bench/srv.sh start hist 8090 "$1" -- /opt/llama.cpp/b12156-45b6604b2-pf/llama-server \
  -m $M -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c $CTX -np 1 --fit off --cache-ram 4096 --load-mode dio \
  --mmproj /path/to/models/Qwen3.6-35B-A3B-mmproj-F16.gguf --no-mmproj-offload --host 127.0.0.1 --port 8090 --no-webui; }

# 4.1b Historischer Stock-Build ohne Prefetch, Profil coding (mmap) — das ist die Quelle der 34,8 t/s
start_histmmap() { $IEE/bench/srv.sh start histmmap 8090 "$1" -- /opt/llama.cpp/b12156-45b6604b2/llama-server \
  -m $M -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c $CTX -np 1 --fit off --cache-ram 4096 \
  --host 127.0.0.1 --port 8090 --no-webui; }

# 4.2 Upstream 9c003a9, Kontrolle ohne Hybrid-Cache (= coding-dio-Äquivalent)
start_up() { $IEE/bench/srv.sh start up 8090 "$1" -- $IEE/llama.cpp-up/build/bin/llama-server \
  -m $M -ngl 99 -ncmoe 40 -fa on -t ${UP_T:-10} -b ${UP_UB:-4096} -ub ${UP_UB:-4096} -c $CTX -np 1 --fit off --cache-ram 4096 -lm dio \
  --host 127.0.0.1 --port 8090 --no-webui ${UP_EXTRA:-}; }

# 4.4 RustingStrata, CUDA explizit, MTP aus, adaptives Expert-Management an (regulär), frischer Cache-Ordner je Start
start_rs() { export XDG_CACHE_HOME=${RS_CACHE:-$IEE/rs-cache-$(date +%H%M%S)} STRATA_NO_UPDATE_CHECK=1
  mkdir -p $XDG_CACHE_HOME/rusting_strata; cp -n $IEE/rs-cache-smoke/rusting_strata/*.cubin $XDG_CACHE_HOME/rusting_strata/ 2>/dev/null
  $IEE/bench/srv.sh start rs 8092 "$1" -- $IEE/rustingstrata-target/release/rustingstrata serve --model $M --gpu --backend cuda --device 0 \
  --addr 127.0.0.1:8092 --ctx ${RS_CTX:-$CTX} --kv f16 --mtp 0 --parallel 1 --threads 10 --vram-margin 512 --cache-ram 1024 ${RS_EXTRA:-}; }

# 4.3 PolyStrata strata-poly, exakt (Recherche §9), FATTN/FDEC regulär an
start_poly() { $IEE/bench/srv.sh start poly 8091 "$1" -- $IEE/venv-poly/bin/python -I $IEE/PolyStrata/terminal/serve/server.py \
  --engine strata --config ${POLY_CFG:-$IEE/bench/poly-phaseA.json} --port 8091; }
