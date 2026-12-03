#!/bin/bash
set -u
S=~/bench/scripts; BIN=~/src/llama.cpp/build/bin; M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
OUT=~/bench/stabilitaet-vorlauf; mkdir -p "$OUT"
"$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --fit off --cache-ram 4096 \
  --host 127.0.0.1 --port 8081 --api-key-file /etc/llama-server/api-keys --no-webui > "$OUT/server.log" 2>&1 &
SP=$!
for i in $(seq 180); do curl -sf http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
( while kill -0 $SP 2>/dev/null; do echo "$(date +%T) $(grep -E 'VmHWM|RssAnon|RssFile' /proc/$SP/status | tr -s ' \t' ' ' | tr '\n' ' ') $(grep -E 'MemAvailable|^Cached|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"; sleep 10; done ) > "$OUT/mem.txt" &
LLAMA_URL=http://127.0.0.1:8081 python3 $S/replay.py alle --label vorlauf --out "$OUT/replay.jsonl" > "$OUT/replay.txt" 2>&1
tail -3 "$OUT/mem.txt"
kill $SP; wait $SP 2>/dev/null
echo VORLAUF_DONE
