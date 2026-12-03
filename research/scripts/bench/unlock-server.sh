#!/bin/bash
# gpu-unlock A/B, Server-Teil nach unlock-arm.sh im selben Boot. Dienst vorher über MCP starten (Profil coding).
# Dokument kalt bei 16k/64k/115k (tiefer Kontext: dort sieht Upstream den Gewinn bei GGUF), Agent-Replay,
# fester Nonce für Ausgaben-Vergleich zwischen den Armen.
# usage: unlock-server.sh <label>
set -u
L=${1:?label}; OUT=~/bench/gpu-unlock/$L; R="python3 -I $HOME/bench/scripts/replay.py"
mkdir -p "$OUT"
log() { echo "$(date +%T) $*" | tee -a "$OUT/ablauf.log"; }
nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active --format=csv -lms 1000 > "$OUT/gpu-server.csv" 2>/dev/null &
SMI=$!
trap 'kill $SMI 2>/dev/null' EXIT
log server dokument
$R dokument --doc-ctx 16000,64000,115000 --runs 2 --out "$OUT/server-dokument.jsonl" --label "$L" > "$OUT/server-dokument.txt" 2>&1
log server agent
$R agent --runs 2 --out "$OUT/server-agent.jsonl" --label "$L" > "$OUT/server-agent.txt" 2>&1
log server fest
$R agent --runs 1 --nonce unlock-ab --out "$OUT/server-fest.jsonl" --label "$L" > "$OUT/server-fest.txt" 2>&1
$R interaktiv --runs 3 --nonce unlock-ab --out "$OUT/server-kurz.jsonl" --label "$L" > "$OUT/server-kurz.txt" 2>&1
sudo -n dmesg | grep -E 'Xid|hard LOCKUP|soft lockup|rcu.*stall' > "$OUT/fehler-server.txt" 2>&1
log SERVER_DONE
