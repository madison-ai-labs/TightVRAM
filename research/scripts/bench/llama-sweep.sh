#!/bin/sh
# llama-bench-Sweep: (--n-cpu-moe, ubatch)-Paare x KV-Typ (K=V), -fa on, 10 Threads, 5 Wdh.
# usage: llama-sweep.sh <label> <model.gguf> "<nc:ub> [nc:ub ...]" [extra llama-bench args]
# Jede Konfiguration läuft einzeln: ein OOM bricht sonst den ganzen llama-bench-Lauf ab.
set -u
L=${1:?label}; M=${2:?model}; CFGS=${3:?configs}; shift 3
B=~/src/llama.cpp/build/bin/llama-bench
OUT=~/bench/$L; mkdir -p "$OUT"
NAME=$(basename "$M" .gguf)
J="$OUT/bench-$NAME.jsonl"; : > "$J"
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"
for c in $CFGS; do
  NC=${c%%:*}; UB=${c##*:}
  for KV in f16 q8_0; do
    echo "== $(date +%T) nc=$NC ub=$UB kv=$KV" >> "$OUT/bench-$NAME.log"
    "$B" -m "$M" -ngl 99 -ncmoe "$NC" -b "$UB" -ub "$UB" -fa on -t 10 \
      -ctk $KV -ctv $KV -p 512,4096,16384 -n 128 -r 5 \
      "$@" -o jsonl >> "$J" 2>> "$OUT/bench-$NAME.log" || echo "FAIL nc=$NC ub=$UB kv=$KV" >> "$OUT/bench-$NAME.log"
  done
done
echo SWEEP_DONE >> "$OUT/bench-$NAME.log"
