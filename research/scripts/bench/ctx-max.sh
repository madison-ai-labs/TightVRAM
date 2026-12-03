#!/bin/bash
# Maximaler Kontext je Konfiguration (nc 40, f16-KV, 1 Slot): llama-server mit steigendem -c starten,
# bis der Start scheitert. Erfasst VRAM nach Start. Ein Start belegt die Compute-Buffer vollständig,
# ob ein langer Prompt dann durchläuft, prüft der Replay (Szenario dokument).
# usage: ctx-max.sh <label> "<ub ...>" "<ctx ...>"     llama-server vorher stoppen.
set -u
L=${1:?label}; UBS=${2:-"1024 2048 4096"}; CTXS=${3:-"131072 163840 196608 229376 262144"}
OUT=~/bench/$L; mkdir -p "$OUT"
BIN=~/src/llama.cpp/build/bin
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
R="$OUT/ctx-max.tsv"; [ -f "$R" ] || echo -e "ub\tctx\tergebnis\tvram_mib\tcompute_buf" > "$R"
for ub in $UBS; do
  for c in $CTXS; do
    LOG="$OUT/ctx-ub$ub-c$c.log"
    "$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b $ub -ub $ub -c $c -np 1 \
      --fit off --cache-ram 0 --host 127.0.0.1 --port 8081 --no-webui > "$LOG" 2>&1 &
    SP=$!; ok=0
    for i in $(seq 180); do
      curl -sf http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }
      kill -0 $SP 2>/dev/null || break
      sleep 1
    done
    v=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    cb=$(grep -m1 -oE 'CUDA0 compute buffer size = +[0-9.]+ MiB' "$LOG" | grep -oE '[0-9.]+ MiB')
    if [ $ok = 1 ]; then echo -e "$ub\t$c\tok\t$v\t$cb" >> "$R"; else echo -e "$ub\t$c\tfail\t-\t$cb" >> "$R"; fi
    kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 2
    [ $ok = 1 ] || break
  done
done
cat "$R"
