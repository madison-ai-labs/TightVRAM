#!/bin/bash
# Pinning: 10 Threads auf 10 physische Kerne (--cpu-strict) gegen Scheduler. Prozessweiser Einbruch bei tg = SMT-Platzierung?
# a) llama-bench tg128 als je eigener Prozess, 12x abwechselnd  b) Server Text/Zufall, ABBA
set -u
S=~/bench/scripts; BIN=~/src/llama.cpp/build/bin; M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
OUT=~/bench/pinning; mkdir -p "$OUT"; lscpu -e=CPU,CORE > "$OUT/topologie.txt"
MASK=3ff
# Kerne 0-9 = CPU 0-9 nur wenn jede CORE-ID in den ersten 10 CPUs einmal vorkommt
[ "$(awk 'NR>1 && NR<=11 {print $2}' "$OUT/topologie.txt" | sort -un | wc -l)" = 10 ] || { echo "Topologie passt nicht"; exit 1; }
PIN="--cpu-mask $MASK --cpu-strict 1"
J="$OUT/bench.jsonl"; : > "$J"
for art in frei pin pin frei frei pin pin frei frei pin pin frei; do
  [ "$art" = pin ] && A="$PIN" || A=""
  "$BIN/llama-bench" -m "$M" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -ctk f16 -ctv f16 -t 10 $A -p 0 -n 128 -r 3 -o jsonl 2>> "$OUT/bench.log" \
   | python3 -c "import sys,json; [print(json.dumps({**json.loads(l),'art':'$art'})) for l in sys.stdin if l.strip()]" >> "$J"
done
echo "a) fertig $(date +%T)"
for art in frei pin pin frei; do
  [ "$art" = pin ] && A="$PIN -Cb $MASK --cpu-strict-batch 1" || A=""
  "$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --fit off --cache-ram 4096 $A \
    --host 127.0.0.1 --port 8081 --no-webui > "$OUT/server-$art.log" 2>&1 &
  SP=$!
  for i in $(seq 180); do curl -sf http://127.0.0.1:8081/health >/dev/null && break; kill -0 $SP 2>/dev/null || break; sleep 1; done
  LLAMA_URL=http://127.0.0.1:8081 python3 $S/server-vs-bench.py "$OUT/svb-$art.jsonl" 2 >> "$OUT/svb-$art.txt" 2>&1
  kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 2
done
echo PIN_DONE
