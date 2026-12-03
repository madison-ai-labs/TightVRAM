#!/bin/bash
# Handmessung Qwen3.8-27B (dense, passt nicht ganz ins VRAM -> Agent-Einmessen geht nicht, es setzt -ngl 99).
# Leiter ueber -ngl, erster Kandidat mit >= 512 MiB frei unter Last gewinnt.
D=~/notes/neue-ggufs-20261129; BIN=/opt/llama.cpp/current/llama-server; P=8090
M=~/models/Qwen3.8-27B-UD-Q4_K_M.gguf; CTX=${CTX:-32768}; UB=${UB:-1024}
python3 - > $D/prompt.json <<'PY'
import json
body="\n".join(f"Zeile {i}: Messwert {i*7919%10007} in Einheit {i%13}, Status ok." for i in range(400))
print(json.dumps({"messages":[{"role":"user","content":body+"\n\nFasse in zwei Saetzen zusammen, was diese Zeilen enthalten."}],"max_tokens":128,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}))
PY
TOTAL=7839  # nutzbar laut Agent (box.usable_vram_mib), nicht memory.total
for NGL in ${NGLS:-28 26 24 22 20 18}; do
  ARGS="-m $M --alias qwen3.8-27b -ngl $NGL -fa on -t 10 -b 2048 -ub $UB -c $CTX -np 1 --fit off --cache-ram 4096"
  echo "== ngl $NGL ctx $CTX ub $UB"
  $BIN $ARGS --host 127.0.0.1 --port $P --no-webui > $D/27b-ngl$NGL.log 2>&1 & PID=$!
  ok=0; for i in $(seq 1 240); do kill -0 $PID 2>/dev/null || break; curl -sf http://127.0.0.1:$P/health >/dev/null && { ok=1; break; }; sleep 1; done
  if [ $ok != 1 ]; then echo "start gescheitert: $(grep -m1 -i 'error\|fail\|out of memory' $D/27b-ngl$NGL.log)"; kill $PID 2>/dev/null; wait $PID 2>/dev/null; continue; fi
  ( peak=0; while kill -0 $PID 2>/dev/null; do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits); [ $u -gt $peak ] && peak=$u && echo $peak > $D/peak; sleep 0.5; done ) & SM=$!
  R=$(curl -s -m 900 http://127.0.0.1:$P/v1/chat/completions -H 'Content-Type: application/json' -d @$D/prompt.json)
  sleep 1; kill $SM 2>/dev/null; PEAK=$(cat $D/peak); PROC=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | awk -F', ' -v p=$PID '$1==p{print $2}')
  echo "$R" | python3 -c "import sys,json; t=json.load(sys.stdin).get('timings',{}); print('pp %.1f t/s bei %s Token, tg %.2f t/s'%(t.get('prompt_per_second',0),t.get('prompt_n'),t.get('predicted_per_second',0)))"
  echo "peak $PEAK MiB, prozess $PROC MiB, total $TOTAL, frei $((TOTAL-PEAK)); pid $PID"
  kill $PID; wait $PID 2>/dev/null
  if [ $((TOTAL-PEAK)) -ge 512 ]; then echo "GEWAEHLT ngl $NGL: $ARGS"; break; fi
done
