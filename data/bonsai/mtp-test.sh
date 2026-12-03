#!/bin/bash
# Bonsai PTQ1_0-mtp auf 3070: ohne / mit draft-mtp, -ub 128. Ergebnis: ~/bench/bonsai/result-<ts>.txt
BIN=~/src/llama.cpp-prism/build/bin/llama-server
M=~/models/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf
OUT=~/bench/bonsai/result-$(date +%Y%m%d-%H%M%S).txt
PORT=18091
PROMPT='Write a Python function that parses an ISO 8601 duration string like "P3DT4H12M" into a timedelta. Include docstring, edge cases and three pytest tests.'
run_mode() {
  local name=$1; shift
  echo "== $name: $*" | tee -a $OUT
  $BIN -m $M -ngl 99 -ub 128 -c ${CTX:-8192} -np 1 -ctk q8_0 -ctv q8_0 -fa on --port $PORT --host 127.0.0.1 --no-webui "$@" > ~/bench/bonsai/server-$name.log 2>&1 &
  local pid=$!
  ( peak=0; while kill -0 $pid 2>/dev/null; do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -1); [ "$v" -gt "$peak" ] && peak=$v && echo $peak > /tmp/bonsai-peak-$name; sleep 0.5; done ) &
  for i in $(seq 1 180); do curl -sf http://127.0.0.1:$PORT/health >/dev/null && break; kill -0 $pid 2>/dev/null || break; sleep 1; done
  if ! curl -sf http://127.0.0.1:$PORT/health >/dev/null; then echo "LADEN FEHLGESCHLAGEN" | tee -a $OUT; grep -i -E 'out of memory|error|failed' ~/bench/bonsai/server-$name.log | tail -5 | tee -a $OUT; kill $pid 2>/dev/null; wait $pid 2>/dev/null; return; fi
  echo "geladen nach ${i}s" | tee -a $OUT
  for t in 0 0.6 0 0.6; do
    curl -s http://127.0.0.1:$PORT/v1/chat/completions -H 'Content-Type: application/json' \
      -d "$(jq -n --arg p "$PROMPT" --argjson t $t '{messages:[{role:"user",content:$p}],max_tokens:512,temperature:$t,top_p:0.95,top_k:20,seed:1,cache_prompt:false}')" \
      | jq -c --arg t $t '{T:$t, tg:.timings.predicted_per_second, pp:.timings.prompt_per_second, n:.timings.predicted_n, draft:.timings.draft_n, acc:.timings.draft_n_accepted}' | tee -a $OUT
  done
  grep -i -E 'draft acceptance|accept' ~/bench/bonsai/server-$name.log | tail -2 | tee -a $OUT
  kill $pid; wait $pid 2>/dev/null; sleep 2
  echo "VRAM-Peak MiB: $(cat /tmp/bonsai-peak-$name 2>/dev/null)" | tee -a $OUT
}
for i in $(seq 1 30); do v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits|head -1); [ "$v" -lt 400 ] && break; sleep 1; done; echo "VRAM vor Start: $v MiB" | tee -a $OUT
run_mode base
run_mode mtp --spec-type draft-mtp
echo "fertig: $OUT"
