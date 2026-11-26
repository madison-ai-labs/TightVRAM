#!/usr/bin/env bash
# Phase E A/B RustingStrata-Adaption. Blöcke als Argument, z. B.: ab-adapt.sh "A1 B1 B2 A2 A3 B3"
#   Arm A: Default (16/16), B: EVERY=4 SWAPS=32, C: EVERY=8 SWAPS=64. Je Block frischer Server, frisches XDG_CACHE_HOME.
set -u
cd $HOME/src/iee; source bench/engines.sh
OUT=raw/phaseE-ab; mkdir -p $OUT
for blk in $1; do
  arm=${blk:0:1}; n=${blk:1}
  unset STRATA_ADAPT_EVERY STRATA_ADAPT_SWAPS
  case $arm in
    A) ;;
    B) export STRATA_ADAPT_EVERY=4 STRATA_ADAPT_SWAPS=32;;
    C) export STRATA_ADAPT_EVERY=8 STRATA_ADAPT_SWAPS=64;;
  esac
  echo "=== $blk $(date -Is) EVERY=${STRATA_ADAPT_EVERY:-def} SWAPS=${STRATA_ADAPT_SWAPS:-def}"
  RS_CACHE=$IEE/rs-cache-ab-$blk-$(date +%H%M%S) start_rs $OUT/$blk-server.log || { echo "START FAIL $blk"; exit 1; }
  pid=$(cat run/rs.pid)
  tr '\0' ' ' < /proc/$pid/cmdline > $OUT/$blk-cmdline.txt; tr '\0' '\n' < /proc/$pid/environ | grep -E '^(STRATA_|XDG_)' > $OUT/$blk-env.txt
  python3 -I bench/iee_bench.py --url http://127.0.0.1:8092 --engine rs$arm --config phaseE-ab-$blk-warmup --workload bench/workload-a.jsonl \
    --ids chat,code --reps 0 --warmup 1 --pid $pid --out $OUT/warmup.jsonl > /dev/null
  python3 -I bench/ab_adapt.py --url http://127.0.0.1:8092 --arm $arm --block $n --pid $pid --out $OUT/runs.jsonl
  curl -s http://127.0.0.1:8092/metrics > $OUT/$blk-metrics.txt
  bench/srv.sh stop rs > /dev/null
  grep -E 'expert hit rate|worker busy' $OUT/$blk-server.log | tail -2
  sleep 5
done
echo "=== done $(date -Is)"
