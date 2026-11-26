#!/usr/bin/env bash
# Phase G σ-Reihe S1–S3: RS P1 (8K, chat, ohne Instrumentierung), Lastgenerator contend parallel zum Decode, IMC-Zähler je Bedingung.
#   phaseg-sigma.sh  -> ~/src/iee/raw/phaseG/sig/
set -u
cd ~/src/iee; source bench/engines.sh
O=~/src/iee/raw/phaseG/sig; mkdir -p $O
unset CUDA_INJECTION64_PATH CUPTI_OUT CUPTI_CTL CUPTI_KINDS
RS_CACHE=$HOME/src/iee/rs-cache-g-sig RS_CTX=8192 start_rs $O/server.log || exit 3
epid=$(pgrep -f "rustingstrata serve" | head -1); echo "epid=$epid" > $O/meta.txt
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader >> $O/meta.txt
python3 -I bench/phaseg_req.py --url http://127.0.0.1:8092 --engine rs --tag sig-warm --workload bench/workload-a.jsonl --ids chat --reps 1 --warmup 1 --max-tokens 256 --pid $epid --out $O/warm.jsonl >/dev/null
IMC="uncore_imc/data_reads/,uncore_imc/data_writes/,uncore_imc/io_requests/,uncore_imc/ia_requests/"
cond() { # name rate src cpu   (rate=-1: kein contend)
  local n=$1 r=$2 s=$3 c=$4 tag=$1-p$P
  curl -s http://127.0.0.1:8092/metrics | grep -E '^strata_(expert|cache|completion)' > $O/$tag-m0.txt
  sudo -n timeout 30 perf stat -a -x, -I 200 -e $IMC -o $O/$tag-imc.csv -- sleep 14 2>/dev/null &
  local pp=$!
  if [[ $r != -1 ]]; then bench/contend --rate-gbs $r --src-mib $s --seconds 14 --cpu-threads $c > $O/$tag-contend.json & fi
  local cp=$!
  sleep 0.5
  python3 -I bench/phaseg_req.py --url http://127.0.0.1:8092 --engine rs --tag $tag --workload bench/workload-a.jsonl --ids chat --reps 2 --warmup 0 --max-tokens 256 --pid $epid --out $O/$tag-runs.jsonl >/dev/null
  curl -s http://127.0.0.1:8092/metrics | grep -E '^strata_(expert|cache|completion)' > $O/$tag-m1.txt
  wait $pp; [[ $r != -1 ]] && wait $cp
  echo "$(date +%T) $tag done"
}
LIST="base:-1:0:0 r1L:1:2048:0 r1S:1:8:0 r2L:2:2048:0 r2S:2:8:0 r4L:4:2048:0 r4S:4:8:0 base2:-1:0:0 r6L:6:2048:0 r6S:6:8:0 r8L:8:2048:0 r8S:8:8:0 rmaxL:0:2048:0 rmaxS:0:8:0 base3:-1:0:0 cpu2:0:0:2 cpu4:0:0:4 cpu8:0:0:8 base4:-1:0:0"
for P in 1 2; do
  L=$LIST; [[ $P == 2 ]] && L=$(echo $LIST | tr ' ' '\n' | tac | tr '\n' ' ')
  for x in $L; do IFS=: read n r s c <<< "$x"; cond $n $r $s $c; done
done
# S2: Lastgenerator allein (Engine geladen, idle)
for x in r1L:1:2048 r1S:1:8 r4L:4:2048 r4S:4:8 r8L:8:2048 r8S:8:8 rmaxL:0:2048 rmaxS:0:8; do IFS=: read n r s <<< "$x"
  sudo -n timeout 20 perf stat -a -x, -I 200 -e $IMC -o $O/alone-$n-imc.csv -- sleep 6 2>/dev/null &
  bench/contend --rate-gbs $r --src-mib $s --seconds 6 > $O/alone-$n-contend.json; wait
done
sudo -n timeout 20 perf stat -a -x, -I 200 -e $IMC -o $O/idle-imc.csv -- sleep 6 2>/dev/null
bench/srv.sh stop rs
echo SIGMA-DONE
