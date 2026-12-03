#!/usr/bin/env bash
# Funktionale Qualität: tool-test (28 Szenarien, simulierte Tools, Grenzen) je Engine, gleiches explizites Sampling.
#   func.sh TAG "poly rs up hist" SEED
set -u
cd $HOME/src/iee; source bench/engines.sh
tag=$1; order=$2; seed=${3:-42}
export IEE_SAMPLING='{"temperature":0.6,"top_p":0.95,"top_k":20}'
mkdir -p raw/$tag
for e in $order; do
  echo "=== $e $(date -Is)"
  start_$e raw/$tag/$e-server.log || { echo "START FAIL $e"; continue; }
  case $e in hist|histmmap|up) port=8090;; rs) port=8092;; poly) port=8091;; esac
  t0=$(date +%s)
  python3 -I bench/tool-test-iee.py --url http://127.0.0.1:$port --label $e-s$seed --seed $seed --out raw/$tag/tool-$e-s$seed.jsonl > raw/$tag/tool-$e-s$seed.txt 2>&1
  echo "$e dauer $(( $(date +%s) - t0 )) s"; tail -3 raw/$tag/tool-$e-s$seed.txt
  bench/srv.sh stop $e; sleep 5
done
for f in raw/$tag/tool-*-s$seed.jsonl; do echo "## $f"; python3 -I bench/tool-test-iee.py --auswerten $f | tail -8; done
echo "=== done $(date -Is)"
