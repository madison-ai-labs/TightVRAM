#!/usr/bin/env bash
# Phase C1 (approximativ, gekennzeichnet): PolyStrata Tail-Skip. Qualität (KLD, teacher-forced über poly_logits_dump mit
# STRATA_ROUTE_TAIL_SKIP=R) + Geschwindigkeit (Server, --tail-skip R). Wartet auf das Ende von night3 (PID als Argument).
set -u
cd $HOME/src/iee
WAIT_PID=${1:-0}; while [[ $WAIT_PID != 0 ]] && kill -0 $WAIT_PID 2>/dev/null; do sleep 15; done
echo "=== c1 start $(date -Is)"
K=$HOME/src/iee/kld; M=/path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
source ~/src/iee/venv-poly/bin/activate
for R in 6 5; do
  D=$K/chunks-ts$R; for c in $K/chunks/c*/; do n=$(basename $c); mkdir -p $D/$n; cp $c/prompt.txt $c/decode.txt $D/$n/; done
  for d in $D/c*/; do rm -f $d/*.f32
    STRATA_ROUTE_TAIL_SKIP=$R ~/src/iee/PolyStrata/build/poly_logits_dump $M --tokens-file $d/prompt.txt --decode @$d/decode.txt \
      --out $d --vocab 248320 --max-context 512 --kv fp16 > $d/top.log 2> $d/err.log || { echo "FAIL $d"; break; }
  done
  grep -h "tail" $D/c000/err.log | head -3
  python3 -I bench/poly_to_kldbase.py --base $K/up.kld --dumps $D --out $K/poly-ts$R.kld
  ~/src/iee/llama.cpp-up/build/bin/llama-perplexity -m $M -f bench/kld-corpus.txt -c 512 -b 512 --chunks 36 -ngl 99 -ncmoe 40 -fa on -t 10 \
     --kl-divergence-base $K/poly-ts$R.kld --kl-divergence > $K/up-vs-poly-ts$R.log 2>&1
  echo "== KLD tail-skip $R (llama-up liest poly-ts$R)"; grep -E 'Mean PPL|Mean    KLD|Maximum KLD|99.0%   KLD|99.9%   KLD|95.0%   KLD|Median  KLD|Same top p' $K/up-vs-poly-ts$R.log
  python3 -I bench/kld_compare.py $K/poly.kld $K/poly-ts$R.kld --json > $K/cmp-poly-vs-ts$R.json; echo "== poly exakt vs ts$R"; cat $K/cmp-poly-vs-ts$R.json
  rm -f $D/c*/*.f32
done
# Geschwindigkeit: gleiche Ablationsumgebung (kalibriertes Profil, frische Kopie)
P=$HOME/src/iee/poly
for R in 6 5; do
  cp $P/profile-calib.txt $P/profile-ts$R.txt
  ~/src/iee/venv-poly/bin/python -I - $R <<'EOF'
import json,sys
R=sys.argv[1]; c=json.load(open('bench/poly-phaseA.json')); a=c['args']
a[a.index('--tail-skip')+1]=R; a[a.index('--expert-profile')+1]=c['args'][a.index('--expert-profile')+1].replace('profile-run','profile-ts'+R)
c['env']['STRATA_ROUTE_TAIL_SKIP']=R; c['log']=c['log'].replace('phaseA-engine','abl-ts'+R+'-engine'); json.dump(c,open(f'bench/poly-ts{R}.json','w'),indent=1)
EOF
  POLY_CFG=$HOME/src/iee/bench/poly-ts$R.json NONCE=1 bench/pilot.sh abl-poly-ts$R "poly" "chat,code,json,ctx16k,ctx64k" 2
  grep -h "tail skip" poly/abl-ts$R-engine.log | head -2
done
echo "=== c1 done $(date -Is)"
