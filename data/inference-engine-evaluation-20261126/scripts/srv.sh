#!/usr/bin/env bash
# Startet/stoppt einen Testserver kontrolliert. Nur eigene PIDs (Datei ~/src/iee/run/<name>.pid).
#   srv.sh start NAME PORT LOG -- cmd args...   → wartet auf Readiness (/health oder /v1/models), schreibt Ladezeit
#   srv.sh stop NAME
set -u
RUN=$HOME/src/iee/run; mkdir -p $RUN
op=$1; name=$2
if [[ $op == start ]]; then
  port=$3; log=$4; shift 5
  if ss -ltn | grep -q ":$port "; then echo "PORT $port belegt"; exit 2; fi
  t0=$(date +%s.%N)
  echo "# $(date -Is) cmd: $*" > "$log"; env | grep -E '^(STRATA_|GGML_|CUDA_|XDG_|LLAMA_)' >> "$log"
  setsid "$@" >> "$log" 2>&1 < /dev/null &
  pid=$!; echo $pid > $RUN/$name.pid
  for i in $(seq 1 900); do
    if ! kill -0 $pid 2>/dev/null; then echo "DIED after ${i}s"; tail -30 "$log"; exit 3; fi
    code=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/health)
    [[ $code == 200 ]] && break
    code2=$(curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:$port/v1/models)
    [[ $code2 == 200 ]] && break
    sleep 1
  done
  # HTTP antwortet bei manchen Engines vor dem Laden (RustingStrata). Bereit = erste 1-Token-Antwort.
  for i in $(seq 1 900); do
    kill -0 $pid 2>/dev/null || { echo "DIED"; tail -30 "$log"; exit 3; }
    code=$(curl -s -o /dev/null -w '%{http_code}' -m 900 http://127.0.0.1:$port/v1/chat/completions -H 'Content-Type: application/json' \
      -d '{"model":"m","messages":[{"role":"user","content":"Hi"}],"max_tokens":1,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}')
    [[ $code == 200 ]] && break; sleep 2
  done
  t1=$(date +%s.%N)
  echo "READY pid=$pid load_s=$(echo "$t1 - $t0" | bc)"
  echo "# READY load_s=$(echo "$t1 - $t0" | bc)" >> "$log"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader
  grep -E 'VmRSS|VmLck|VmPin' /proc/$pid/status | tr '\n' ' '; echo
elif [[ $op == stop ]]; then
  pid=$(cat $RUN/$name.pid 2>/dev/null) || { echo "kein pid"; exit 0; }
  kill -TERM -- -$pid 2>/dev/null || kill -TERM $pid 2>/dev/null
  for i in $(seq 1 60); do kill -0 $pid 2>/dev/null || break; sleep 1; done
  kill -0 $pid 2>/dev/null && { kill -KILL -- -$pid 2>/dev/null; sleep 2; }
  rm -f $RUN/$name.pid; echo "stopped $name"
  sleep 3; nvidia-smi --query-gpu=memory.used --format=csv,noheader
fi
