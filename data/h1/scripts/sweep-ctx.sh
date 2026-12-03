#!/usr/bin/env bash
# Phase F1: Kontext-Sweep. sweep-ctx.sh ENGINE REP "CTX-Liste"   (ENGINE = rs | poly)
#   Je Kontext frischer Server, Warmup chat+code verworfen, dann chat,code,json. Rohdaten raw/phaseF-sweep/.
set -u
cd $HOME/src/iee; source bench/engines.sh
OUT=raw/phaseF-sweep; mkdir -p $OUT
eng=$1; rep=$2; P=$HOME/src/iee/poly
for ctx in $3; do
  tag=$eng-c$ctx-r$rep
  echo "=== $tag $(date -Is)"
  if [[ $eng == rs ]]; then
    RS_CTX=$ctx RS_CACHE=$IEE/rs-cache-f-$tag start_rs $OUT/$tag-server.log || { echo "START FAIL $tag"; continue; }
    port=8092; pid=$(cat run/rs.pid)
  else
    cp $P/profile-calib.txt $P/profile-f-$tag.txt
    $IEE/venv-poly/bin/python -I - $ctx $tag <<'EOF'
import json,sys
ctx,tag=sys.argv[1],sys.argv[2]
c=json.load(open('bench/poly-calib.json')); a=c['args']
a[a.index('--max-context')+1]=ctx
a[a.index('--expert-profile')+1]=f'~/src/iee/poly/profile-f-{tag}.txt'
c['log']=f'~/src/iee/raw/phaseF-sweep/{tag}-engine.log'
json.dump(c,open(f'bench/poly-f-{tag}.json','w'),indent=1)
EOF
    POLY_CFG=$IEE/bench/poly-f-$tag.json start_poly $OUT/$tag-server.log || { echo "START FAIL $tag"; continue; }
    port=8091; pid=$(pgrep -x strata-poly | head -1)
  fi
  nvidia-smi --query-gpu=memory.used --format=csv,noheader > $OUT/$tag-vram-load.txt
  tr '\0' ' ' < /proc/$pid/cmdline > $OUT/$tag-cmdline.txt
  python3 -I bench/iee_bench.py --url http://127.0.0.1:$port --engine $eng --config f-$tag-warmup --workload bench/workload-a.jsonl \
    --ids chat,code --reps 0 --warmup 1 --pid $pid --out $OUT/warmup.jsonl > /dev/null
  if [[ $eng == rs ]]; then
    python3 -I bench/ab_adapt.py --url http://127.0.0.1:$port --arm c$ctx --block $rep --pid $pid --ids chat,code,json --out $OUT/rs-runs.jsonl
    curl -s http://127.0.0.1:$port/metrics > $OUT/$tag-metrics.txt
  else
    python3 -I bench/iee_bench.py --url http://127.0.0.1:$port --engine poly --config f-c$ctx-r$rep --workload bench/workload-a.jsonl \
      --ids chat,code,json --reps 1 --warmup 0 --nonce --pid $pid --out $OUT/poly-runs.jsonl
    curl -s http://127.0.0.1:$port/metrics > $OUT/$tag-metrics.json
  fi
  nvidia-smi --query-gpu=memory.used --format=csv,noheader > $OUT/$tag-vram-end.txt
  bench/srv.sh stop $eng > /dev/null
  grep -h -E 'plan:|resident|expert hit rate|worker busy|cache swaps|routed experts in VRAM|expert cache' $OUT/$tag-server.log $OUT/$tag-engine.log 2>/dev/null | tail -6
  sleep 5
done
echo "=== done $(date -Is)"
