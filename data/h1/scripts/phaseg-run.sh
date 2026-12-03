#!/usr/bin/env bash
# Phase G: ein Block = frischer Serverstart einer Engine mit Instrumentierung MODE (none|gpu|full), Requests, Stopp.
#   phaseg-run.sh ENGINE(rs|poly) CTX MODE IDS REPS TAG [WORKLOAD]
# Ausgabe nach ~/src/iee/raw/phaseG/<TAG>-*. Startbefehle aus engines.sh (Phase A/F, exakt).
set -u
cd ~/src/iee
eng=$1; ctx=$2; mode=$3; ids=$4; reps=$5; tag=$6; wl=${7:-bench/workload-a.jsonl}
OUT=~/src/iee/raw/phaseG; mkdir -p $OUT
source bench/engines.sh
CTL=/tmp/cupti-on-$tag; rm -f $CTL
unset CUDA_INJECTION64_PATH CUPTI_OUT CUPTI_CTL CUPTI_KINDS
if [[ $mode != none ]]; then
  export CUDA_INJECTION64_PATH=$HOME/src/iee/bench/cupti_trace.so CUPTI_OUT=$OUT/$tag-trace CUPTI_CTL=$CTL CUPTI_KINDS=$mode
fi
log=$OUT/$tag-server.log
if [[ $eng == rs ]]; then
  RS_CACHE=$HOME/src/iee/rs-cache-g-$tag RS_CTX=$ctx start_rs $log || exit 3; port=8092
else
  cfg=$HOME/src/iee/bench/poly-g-$tag.json; prof=$HOME/src/iee/poly/profile-g-$tag.txt
  cp $HOME/src/iee/raw/profile-calib.txt $prof
  python3 - "$cfg" "$ctx" "$prof" <<'EOF'
import json, sys
c = json.load(open("~/src/iee/bench/poly-calib.json"))
a = c["args"]
for flag, val in (("--max-context", sys.argv[2]), ("--expert-profile", sys.argv[3])):
    if flag in a: a[a.index(flag) + 1] = val
    else: a += [flag, val]
c["log"] = sys.argv[1].replace(".json", "-engine.log")
json.dump(c, open(sys.argv[1], "w"), indent=1)
EOF
  POLY_CFG=$cfg start_poly $log || exit 3; port=8091
fi
name=$eng; pid=$(cat run/$name.pid)
# Engine-PID (der Prozess mit CUDA): bei Poly das Kind strata-poly
epid=$pid; [[ $eng == poly ]] && epid=$(pgrep -P $pid -f strata-poly | head -1)
[[ $eng == rs ]] && epid=$(pgrep -f "rustingstrata serve" | head -1)
echo "$tag eng=$eng ctx=$ctx mode=$mode pid=$pid epid=$epid" | tee $OUT/$tag-meta.txt
cat /proc/$epid/cmdline | tr '\0' ' ' > $OUT/$tag-cmdline.txt
ctlarg=""; [[ $mode != none ]] && ctlarg="--ctl $CTL"
python3 -I bench/phaseg_req.py --url http://127.0.0.1:$port --engine $eng --tag $tag --workload $wl --ids $ids \
  --reps $reps --warmup 1 --max-tokens 256 $ctlarg --pid $epid --out $OUT/$tag-runs.jsonl
[[ $eng == rs ]] && curl -s http://127.0.0.1:8092/metrics > $OUT/$tag-metrics.txt
[[ $eng == poly ]] && curl -s http://127.0.0.1:8091/metrics > $OUT/$tag-metrics.json
nvidia-smi --query-gpu=memory.used --format=csv,noheader > $OUT/$tag-vram-end.txt
bench/srv.sh stop $name
[[ $eng == poly ]] && cp "${cfg%.json}-engine.log" $OUT/$tag-engine.log 2>/dev/null
rm -f $CTL; ls -la $OUT/$tag-trace.* 2>/dev/null | awk '{print $5, $9}'
