#!/usr/bin/env bash
# Schritt 0 + Machbarkeitstest aus docs/idee-schnelleres-laden.md (the-box-Repo). Läuft im GPU-Fenster bei gestopptem Dienst.
set -u
O=~/bench/reg/out-$(date +%m%d-%H%M); mkdir -p $O; echo "out=$O"
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
ARGS="-m $M --alias load-test -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --fit off --cache-ram 4096 --load-mode dio"

# 2) Laden zerlegen: instrumentiert x3, Dienst-Binary x1
load(){ local bin=$1 tag=$2
  local t0=$(date +%s.%N)
  $bin $ARGS --host 127.0.0.1 --port 18081 > $O/$tag.log 2>&1 &
  local pid=$!
  for i in $(seq 1 600); do curl -sf http://127.0.0.1:18081/health >/dev/null && break; sleep 0.2; done
  local t1=$(date +%s.%N)
  echo "$tag health_after=$(echo "$t1 - $t0" | bc) s" | tee -a $O/load.txt
  grep -E "LOADPROF|load time|CUDA_Host model buffer|CUDA0 model buffer" $O/$tag.log | tee -a $O/load.txt
  kill $pid; wait $pid 2>/dev/null; sleep 3
}
for r in 1 2 3; do load ~/src/llama.cpp-load/build/bin/llama-server prof-r$r; done
echo fertig
