#!/usr/bin/env bash
# Phase B1: llama.cpp upstream Hybrid-Expert-Cache (#30966) auf PCIe 3.0. 128k/ub4096 lässt keinen VRAM für einen Cache,
# daher eigene Basis: -c 32768 -ub 1024 (Kontrolle ohne Cache), Tuner-Empfehlung, feste Werte.
set -u
cd $HOME/src/iee; mkdir -p raw/abl-up-tune
M=/path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf; B=$HOME/src/iee/llama.cpp-up
IDS=${IDS:-chat,code,json,ctx16k}
echo "== tuner $(date -Is)"
( cd $B && /usr/bin/time -f '%e s' python3 -I scripts/moe-cache-tune.py --out $HOME/src/iee/raw/abl-up-tune/out --max-mib 3072 -- \
   build/bin/llama-server -m $M -ngl 99 -ncmoe 40 -fa on -t 10 -b 1024 -ub 1024 -c 32768 -np 1 -lm dio --fit off ) > raw/abl-up-tune/tuner.log 2>&1
tail -30 raw/abl-up-tune/tuner.log
REC=$(grep -oE -- '--moe-cache-mib [0-9]+ --moe-cache-cpu-share [0-9.]+' raw/abl-up-tune/tuner.log | tail -1)
echo "Empfehlung: ${REC:-keine}"
export CTX=32768 UP_UB=1024
NONCE=1 UP_EXTRA="" bench/pilot.sh abl-up-ctrl32k up "$IDS" 3
[[ -n "$REC" ]] && NONCE=1 UP_EXTRA="$REC" bench/pilot.sh abl-up-tuned up "$IDS" 3
NONCE=1 UP_EXTRA="--moe-cache-mib 2048 --moe-cache-cpu-share 0.9" bench/pilot.sh abl-up-c2048s09 up "$IDS" 3
NONCE=1 UP_EXTRA="--moe-cache-mib 2048 --moe-cache-cpu-share 0" bench/pilot.sh abl-up-c2048s0 up "$IDS" 3
for t in abl-up-ctrl32k abl-up-tuned abl-up-c2048s09 abl-up-c2048s0; do grep -h 'llama_moe_cache' raw/$t/up-server.log 2>/dev/null | tail -3; done
echo "=== abl-up done $(date -Is)"
