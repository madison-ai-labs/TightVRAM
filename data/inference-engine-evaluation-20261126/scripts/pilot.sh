#!/usr/bin/env bash
# Pilot / Phase-A-Lauf: Engines in gegebener Reihenfolge, je: Start, Workload interleaved, Stop.
#   pilot.sh OUTTAG "hist up rs poly" "chat,code,json,ctx4k" REPS
set -u
cd $HOME/src/iee; source bench/engines.sh
tag=$1; order=$2; ids=$3; reps=${4:-3}
mkdir -p raw/$tag
for e in $order; do
  echo "=== $e $(date -Is)"
  start_$e raw/$tag/$e-server.log || { echo "START FAIL $e"; continue; }
  case $e in hist|histmmap|up) port=8090;; rs) port=8092;; poly) port=8091;; esac
  pid=$(cat run/$e.pid)
  [[ $e == poly ]] && pid=$(pgrep -x strata-poly | head -1)
  [[ -r /proc/$pid/cmdline ]] && tr '\0' ' ' < /proc/$pid/cmdline > raw/$tag/$e-cmdline.txt
  # Warmup getrennt (kurze Prompts, adaptiert Expert-Caches regulär), dann Hauptlauf ohne Warmup, mit Nonce = kalte Prompts
  python3 -I bench/iee_bench.py --url http://127.0.0.1:$port --engine $e --config $tag-warmup --workload bench/workload-a.jsonl \
    --ids ${WARM_IDS:-chat,code} --reps 0 --warmup 1 --pid $pid --out raw/$tag/warmup.jsonl
  python3 -I bench/iee_bench.py --url http://127.0.0.1:$port --engine $e --config $tag --workload bench/workload-a.jsonl \
    --ids $ids --reps $reps --warmup 0 --interleave ${NONCE:+--nonce} --pid $pid --out raw/$tag/runs.jsonl
  [[ $e == rs ]] && curl -s http://127.0.0.1:8092/metrics > raw/$tag/rs-metrics.txt
  bench/srv.sh stop $e
  [[ $e == poly ]] && cp poly/phaseA-engine.log raw/$tag/poly-engine.log 2>/dev/null
  sleep 5
done
echo "=== done $(date -Is)"
