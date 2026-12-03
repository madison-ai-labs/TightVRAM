#!/bin/bash
# Handmessung Ternary-Bonsai-2.5-27B mit dem Prism-Build (Agent-Einmessen nimmt immer /opt/llama.cpp/current).
# Je Modell eine Leiter (ctx, ub); erster Kandidat mit >= 512 MiB frei unter Last gewinnt.
D=~/notes/neue-ggufs-20261129; BIN=/opt/llama.cpp/prism-43f31f400/llama-server; P=8090; TOTAL=7839
M=~/models; MMP="--mmproj $M/Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf --no-mmproj-offload"
python3 - > $D/prompt-tg.json <<'PY'
import json
print(json.dumps({"messages":[{"role":"user","content":"Schreibe eine Python-Funktion, die eine CSV-Datei einliest, nach einer Spalte gruppiert und Mittelwerte berechnet. Mit Docstring und kurzem Beispiel."}],"max_tokens":256,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}))
PY
run() {  # $1 tag, $2 args
  local TAG=$1 ARGS=$2
  echo "== $TAG: $ARGS"
  $BIN $ARGS --host 127.0.0.1 --port $P --no-webui > $D/bonsai-$TAG.log 2>&1 & PID=$!
  ok=0; for i in $(seq 1 300); do kill -0 $PID 2>/dev/null || break; curl -sf http://127.0.0.1:$P/health >/dev/null && { ok=1; break; }; sleep 1; done
  if [ $ok != 1 ]; then echo "start gescheitert: $(grep -m1 -i 'error\|fail\|out of memory' $D/bonsai-$TAG.log)"; kill $PID 2>/dev/null; wait $PID 2>/dev/null; return 2; fi
  echo 0 > $D/peak
  ( peak=0; while kill -0 $PID 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $u -gt $peak ] && peak=$u && echo $peak > $D/peak; sleep 0.5; done ) & SM=$!
  for J in prompt.json prompt-tg.json; do
    R=$(curl -s -m 900 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d @$D/$J)
    echo "$R" | python3 -c "import sys,json; d=json.load(sys.stdin); t=d.get('timings',{}); print('  $J: pp %.1f t/s bei %s Token, tg %.2f t/s bei %s Token, draft %s/%s'%(t.get('prompt_per_second',0),t.get('prompt_n'),t.get('predicted_per_second',0),t.get('predicted_n'),t.get('draft_n_accepted','-'),t.get('draft_n','-'))); print('  antwort:', d['choices'][0]['message']['content'][:160].replace(chr(10),' '))" 2>&1
  done
  sleep 1; kill $SM 2>/dev/null; PEAK=$(cat $D/peak); PROC=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$PID '$1==p{print $2}')
  echo "  peak $PEAK MiB, prozess $PROC MiB, total $TOTAL, frei $((TOTAL-PEAK)); pid $PID"
  kill $PID; wait $PID 2>/dev/null
  [ $((TOTAL-PEAK)) -ge 512 ]
}
ladder() {  # $1 name, $2 gguf, $3 alias, $4 extra, rest: ctx:ub
  local N=$1 G=$2 A=$3 X=$4; shift 4
  for cu in "$@"; do
    C=${cu%:*}; U=${cu#*:}
    ARGS="-m $M/$G --alias $A -ngl 99 -fa on -t 10 -b 2048 -ub $U -c $C -np 1 --fit off --cache-ram 4096 $X"
    if run $N-c$C-u$U "$ARGS"; then echo "GEWAEHLT $N: $ARGS"; return 0; fi
  done
  echo "KEIN KANDIDAT $N"
}
nvidia-smi --query-gpu=memory.used --format=csv,noheader
ladder bonsai Ternary-Bonsai-2.5-27B-PTQ1_0.gguf ternary-bonsai-2.5-27b "$MMP" 32768:512 24576:512 16384:512 16384:256 12288:256 12288:128
ladder bonsai-mtp Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf ternary-bonsai-2.5-27b-mtp "$MMP --spec-type draft-mtp" 24576:128 16384:128 12288:128
echo FERTIG
