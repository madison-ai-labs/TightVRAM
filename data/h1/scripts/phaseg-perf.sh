#!/usr/bin/env bash
# Phase G perf (freigegeben 3+4): RS und Poly P1 chat, während des Decodes perf stat je Thread und perf record -F 499 -g.
set -u
cd ~/src/iee; source bench/engines.sh; O=~/src/iee/raw/phaseG/perf; mkdir -p $O
unset CUDA_INJECTION64_PATH CUPTI_OUT CUPTI_CTL CUPTI_KINDS
EV=task-clock,cycles,instructions,cycle_activity.stalls_l3_miss,mem_load_retired.l3_miss
req() { python3 -I bench/phaseg_req.py --url http://127.0.0.1:$1 --engine $2 --tag perf-$2-$3 --workload bench/workload-a.jsonl --ids chat --reps $4 --warmup $5 --max-tokens 256 --pid $6 --out $O/$2-$3-runs.jsonl >/dev/null; }
for eng in rs poly; do
  if [[ $eng == rs ]]; then RS_CACHE=$HOME/src/iee/rs-cache-g-perf RS_CTX=8192 start_rs $O/rs-server.log || exit 3; port=8092; epid=$(pgrep -f "rustingstrata serve" | head -1)
  else
    cfg=$HOME/src/iee/bench/poly-g-perf.json; cp raw/profile-calib.txt poly/profile-g-perf.txt
    python3 - $cfg <<'PY'
import json, sys
c = json.load(open("~/src/iee/bench/poly-calib.json")); a = c["args"]
for f, v in (("--max-context", "8192"), ("--expert-profile", "~/src/iee/poly/profile-g-perf.txt")):
    if f in a: a[a.index(f) + 1] = v
    else: a += [f, v]
c["log"] = sys.argv[1].replace(".json", "-engine.log"); json.dump(c, open(sys.argv[1], "w"), indent=1)
PY
    POLY_CFG=$cfg start_poly $O/poly-server.log || exit 3; port=8091; spid=$(cat run/poly.pid); epid=$(pgrep -P $spid -f strata-poly | head -1)
  fi
  req $port $eng warm 1 1 $epid
  ( sleep 1.5; sudo -n timeout 20 perf stat -x, --per-thread -p $epid -e $EV -o $O/$eng-stat-thread.csv -- sleep 6 ) &
  req $port $eng stat 2 0 $epid; wait
  ( sleep 1.5; sudo -n timeout 30 perf record -F 499 -g -p $epid -o $O/$eng-perf.data -- sleep 6 2>/dev/null ) &
  req $port $eng rec 2 0 $epid; wait
  if [[ $eng == poly ]]; then ( sleep 1.5; sudo -n timeout 30 perf record -F 499 -g -p $spid -o $O/poly-python-perf.data -- sleep 6 2>/dev/null ) &
    req $port $eng recpy 2 0 $epid; wait; fi
  bench/srv.sh stop $eng
done
for f in $O/*.data; do sudo -n perf report -i $f --stdio --no-children --sort comm,dso,sym 2>/dev/null | grep -v '^$' | head -60 > ${f%.data}-report.txt; sudo -n perf report -i $f --stdio --no-children --sort comm -g none 2>/dev/null | grep -E '^ +[0-9]' | head -20 > ${f%.data}-comm.txt; done
sudo -n chown <user> $O/* ; echo PERF-DONE
