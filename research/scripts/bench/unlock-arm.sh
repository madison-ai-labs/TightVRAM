#!/bin/bash
# gpu-unlock A/B: ein Messarm in einem frisch gebooteten Zustand. llama-server vorher über MCP stoppen.
# Pro Boot: Zustand festhalten, GEMM, llama-bench in getrennten Prozessen (tg streut pro Prozess, siehe BENCHMARKS.md),
# Prefill bei Kontexttiefe, deterministische Ausgabe am Server-Pfad.
# usage: unlock-arm.sh <label>     Rohdaten: ~/bench/gpu-unlock/<label>/
set -u
L=${1:?label}; BIN=~/src/llama.cpp/build/bin; OUT=~/bench/gpu-unlock/$L
M35=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf; M9=~/models/Qwen3.5-9B-Q4_K_M.gguf
[ -e "$OUT" ] && { echo "$OUT existiert schon"; exit 4; }
mkdir -p "$OUT"
log() { echo "$(date +%T) $*" | tee -a "$OUT/ablauf.log"; }

{ cat /proc/cmdline; uname -r; uptime; nvidia-smi --query-gpu=driver_version,vbios_version,power.limit,clocks_throttle_reasons.active,temperature.gpu --format=csv,noheader
  sudo -n dmesg | grep -E 'gpu_unlock: |NVRM: loading|selector write|post-FLR|Xid' ; } > "$OUT/zustand.txt" 2>&1
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"

nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active --format=csv -lms 1000 > "$OUT/gpu.csv" 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT

log gemm
~/bench/scripts/gemm 4096 > "$OUT/gemm.txt" 2>&1
~/bench/scripts/gemm 4096 >> "$OUT/gemm.txt" 2>&1

# Profil coding: nc 40, ub 4096, f16. Drei Runden Prozesse, damit tg nicht an einem Prozess hängt.
for r in 1 2 3; do
  log "35B flach Runde $r"
  "$BIN/llama-bench" -m "$M35" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -t 10 -ctk f16 -ctv f16 \
    -p 512,4096,16384 -n 128 -r 3 -o jsonl >> "$OUT/35b-flach.jsonl" 2>> "$OUT/35b-flach.log" || log "FAIL 35B flach $r"
  log "9B Runde $r"
  "$BIN/llama-bench" -m "$M9" -ngl 99 -ncmoe 0 -b 512 -ub 512 -fa on -t 10 -ctk f16 -ctv f16 \
    -p 512,4096,16384 -n 128 -r 3 -o jsonl >> "$OUT/9b.jsonl" 2>> "$OUT/9b.log" || log "FAIL 9B $r"
done

# Kontexttiefe: Upstream sieht bei GGUF den Gewinn vor allem hier (FlashAttention auf f16-KV).
for r in 1 2; do
  for d in 32768 100000; do
    log "35B Tiefe $d Runde $r"
    "$BIN/llama-bench" -m "$M35" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -t 10 -ctk f16 -ctv f16 \
      -p 4096 -n 32 -d "$d" -r 2 -o jsonl >> "$OUT/35b-tiefe.jsonl" 2>> "$OUT/35b-tiefe.log" || log "FAIL Tiefe $d $r"
  done
done

{ sudo -n dmesg | grep -E 'Xid|NVRM: .*(error|fail)|hard LOCKUP|soft lockup|rcu.*stall|AER' ; } > "$OUT/fehler-dmesg.txt" 2>&1
log ARM_DONE
