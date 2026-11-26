#!/usr/bin/env bash
# Phase B: isolierte Ablationen PolyStrata (je eine Änderung gegen die Phase-A-Konfiguration) + B6 MTP/N-Gram.
# Alle Varianten: gleiches Warmup (chat,code), Workloads chat,code,json,ctx16k,ctx64k, 2 Reps, Nonce.
set -u
cd $HOME/src/iee
IDS=${IDS:-chat,code,json,ctx16k,ctx64k}; REPS=${REPS:-2}
mkcfg() { # name  env-json  args-ersetzungen(python-Ausdruck auf liste a)  [model]
  ~/src/iee/venv-poly/bin/python -I - "$@" <<'EOF'
import json,sys
name,env,expr=sys.argv[1],json.loads(sys.argv[2]),sys.argv[3]
c=json.load(open('bench/poly-phaseA.json'))
c['env'].update(env); a=c['args']
def setarg(k,v):
    if k in a: a[a.index(k)+1]=v
    else: a.extend([k,v])
def drop(k):
    if k in a:
        i=a.index(k); del a[i:i+(1 if k.startswith('--no-') else 2)]
exec(expr)
c['log']=c['log'].replace('phaseA-engine',f'abl-{name}-engine')
c['args']=a; json.dump(c,open(f'bench/poly-{name}.json','w'),indent=1); print(name, env, ' '.join(a))
EOF
}
P=$HOME/src/iee/poly
# 1) Kalibrierprofil aus separatem Korpus (profiles/calib-corpus.txt), leer gestartet, Engine schreibt beim Beenden
[ -e $P/profile-calib.txt ] && mv $P/profile-calib.txt $P/profile-calib.old.$(date +%s)
mkcfg calib '{}' "setarg('--expert-profile','$P/profile-calib.txt')"
source bench/engines.sh
POLY_CFG=$HOME/src/iee/bench/poly-calib.json start_poly raw/abl-calib-server.log
python3 -I bench/iee_bench.py --url http://127.0.0.1:8091 --engine poly --config calib --workload bench/workload-calib.jsonl --reps 0 --warmup 1 --pid $(pgrep -x strata-poly) --out raw/abl-calib.jsonl
bench/srv.sh stop poly; sleep 3; ls -la $P/profile-calib.txt; sha256sum $P/profile-calib.txt
cp $P/profile-calib.txt $HOME/src/iee/raw/profile-calib.txt
# 2) Varianten, jede startet mit frischer Kopie (kalibriert) bzw. leer (untrained)
mk() { v=$1; env=$2; expr=$3; if [[ $v == untrained ]]; then : > $P/profile-$v.txt; else cp $P/profile-calib.txt $P/profile-$v.txt; fi
  mkcfg $v "$env" "setarg('--expert-profile','$P/profile-$v.txt'); $expr"; }
mk ref '{}' 'pass'
mk untrained '{}' 'pass'
mk fattn0 '{"STRATA_FATTN":"0"}' 'pass'
mk fdec0  '{"STRATA_FDEC":"0"}' 'pass'
mk freeze '{"STRATA_FREEZE_EXPERTS":"1"}' 'pass'
mk swaps0 '{}' 'setarg("--expert-swaps","0")'
mk cpushare0 '{}' 'setarg("--cpu-share","0")'
mk mtp '{}' 'setarg("--model","/path/to/models/Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf"); drop("--no-draft"); setarg("--window","8")'
mk ngram '{}' 'setarg("--window","8"); setarg("--lookup","3")'
for v in ${VARIANTS:-ref untrained fattn0 fdec0 freeze swaps0 cpushare0 mtp ngram}; do
  cp bench/poly-$v.json raw/ 2>/dev/null
  POLY_CFG=$HOME/src/iee/bench/poly-$v.json NONCE=1 bench/pilot.sh abl-poly-$v "poly" "$IDS" $REPS
  grep -hiE 'draft|accept|guess|mtp|fattn|fdec|frozen|swap|loaded in' poly/abl-$v-engine.log 2>/dev/null | cut -c1-200 | sort | uniq -c | sort -rn | head -15 > raw/abl-poly-$v/engine-grep.txt
done
echo "=== abl-poly done $(date -Is)"
