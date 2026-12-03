#!/bin/bash
# Schritt 4: ub 1024/2048/4096 bei festem nc 40, f16, als getrennte llama-bench-Läufe in rotierender
# Reihenfolge (3 Runden → Rauschen zwischen Läufen). Danach GPU-Takt während tg (nvidia-smi 100 ms).
# usage: ub-noise.sh <label> [threads]     llama-server vorher stoppen.
set -u
L=${1:?label}; T=${2:-10}
OUT=~/bench/$L; mkdir -p "$OUT"
BIN=~/src/llama.cpp/build/bin
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"
J="$OUT/bench-ub.jsonl"; : > "$J"
for order in "1024 2048 4096" "2048 4096 1024" "4096 1024 2048"; do
  for ub in $order; do
    echo "== $(date +%T) ub=$ub t=$T" >> "$OUT/bench-ub.log"
    "$BIN/llama-bench" -m "$M" -ngl 99 -ncmoe 40 -b $ub -ub $ub -fa on -ctk f16 -ctv f16 -t $T \
      -p 512,4096,16384 -n 128 -r 5 -o jsonl >> "$J" 2>> "$OUT/bench-ub.log" || echo "FAIL ub=$ub" >> "$OUT/bench-ub.log"
  done
done

# GPU-Takt während tg: Serverkonfiguration, tg512, nvidia-smi im 100-ms-Takt
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,utilization.gpu,utilization.memory,power.draw,temperature.gpu \
  --format=csv,nounits -lms 100 > "$OUT/gpu-tg.csv" &
NS=$!
echo "$(date +%s.%N) start" > "$OUT/gpu-tg.marks"
"$BIN/llama-bench" -m "$M" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -ctk f16 -ctv f16 -t $T \
  -p 0 -n 512 -r 3 -o jsonl > "$OUT/gpu-tg.jsonl" 2> "$OUT/gpu-tg.log"
echo "$(date +%s.%N) end" >> "$OUT/gpu-tg.marks"
kill $NS
echo UB_DONE
