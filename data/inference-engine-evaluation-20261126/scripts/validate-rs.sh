#!/usr/bin/env bash
# Phase F3: Validierung RS auf den moe-trace-Prompts (nicht in der Kalibrierung). validate-rs.sh REP "CTX-Liste"
#   Je Kontext frischer Server, Warmup chat+code (workload-a) verworfen, dann chat-en, code-neu, agent-tools (+ review ab 16K).
set -u
cd $HOME/src/iee; source bench/engines.sh
OUT=raw/phaseF-val; mkdir -p $OUT
rep=$1
for ctx in $2; do
  tag=rs-c$ctx-r$rep
  echo "=== $tag $(date -Is)"
  RS_CTX=$ctx RS_CACHE=$IEE/rs-cache-v-$tag start_rs $OUT/$tag-server.log || { echo "START FAIL $tag"; continue; }
  pid=$(cat run/rs.pid)
  python3 -I bench/iee_bench.py --url http://127.0.0.1:8092 --engine rs --config v-$tag-warmup --workload bench/workload-a.jsonl \
    --ids chat,code --reps 0 --warmup 1 --pid $pid --out $OUT/warmup.jsonl > /dev/null
  ids=chat-en,code-neu,agent-tools; [[ $ctx -ge 16384 ]] && ids=$ids,review
  python3 -I bench/ab_adapt.py --url http://127.0.0.1:8092 --arm c$ctx --block $rep --pid $pid --workload bench/workload-trace.jsonl \
    --ids $ids --out $OUT/rs-runs.jsonl
  bench/srv.sh stop rs > /dev/null
  grep -h -E 'resident experts|expert hit rate|worker busy' $OUT/$tag-server.log | tail -3
  sleep 5
done
echo "=== done $(date -Is)"
