#!/usr/bin/env bash
# Phase F3b: Holdout RS (agent-quelltext, doku-deutsch; Vorhersage vorab in phase-f-predictions-holdout.json). holdout-rs.sh REP "CTX-Liste"
#   Je Kontext frischer Server, Warmup chat+code (workload-a) verworfen, dann chat-en, code-neu, agent-tools (+ review ab 16K).
set -u
cd $HOME/src/iee; source bench/engines.sh
OUT=raw/phaseF-holdout; mkdir -p $OUT
rep=$1
for ctx in $2; do
  tag=rs-c$ctx-r$rep
  echo "=== $tag $(date -Is)"
  RS_CTX=$ctx RS_CACHE=$IEE/rs-cache-h-$tag start_rs $OUT/$tag-server.log || { echo "START FAIL $tag"; continue; }
  pid=$(cat run/rs.pid)
  python3 -I bench/iee_bench.py --url http://127.0.0.1:8092 --engine rs --config h-$tag-warmup --workload bench/workload-a.jsonl \
    --ids chat,code --reps 0 --warmup 1 --pid $pid --out $OUT/warmup.jsonl > /dev/null
  ids=agent-quelltext,doku-deutsch
  python3 -I bench/ab_adapt.py --url http://127.0.0.1:8092 --arm c$ctx --block $rep --pid $pid --workload bench/workload-trace.jsonl \
    --ids $ids --out $OUT/rs-runs.jsonl
  bench/srv.sh stop rs > /dev/null
  grep -h -E 'resident experts|expert hit rate|worker busy' $OUT/$tag-server.log | tail -3
  sleep 5
done
echo "=== done $(date -Is)"
