#!/bin/bash
set -u
BIN=~/src/llama.cpp/build/bin; M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
BASE=~/bench/nachtest/imc2; mkdir -p "$BASE"; J="$BASE/imc2.jsonl"; : > "$J"
for round in 1 2; do
for spec in "4096 4096" "4096 8192" "4096 16384" "2048 2048" "2048 16384" "1024 1024" "1024 16384"; do
  set -- $spec
  sudo -n perf stat -a -x, -e uncore_imc/data_reads/,uncore_imc/data_writes/ -o "$BASE/r$round-ub$1-p$2.csv" -- \
    "$BIN/llama-bench" -m "$M" -ngl 99 -ncmoe 40 -b "$1" -ub "$1" -fa on -ctk f16 -ctv f16 -t 10 \
    -p "$2" -n 0 -r 1 --no-warmup -o jsonl >> "$J" 2>> "$BASE/imc2.log"
done; done
echo IMC2_DONE
