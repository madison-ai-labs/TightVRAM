#!/bin/bash
# Schritte 2 (Rest), 3, 4 am Stück. llama-server vorher stoppen. Governor bleibt wie er ist.
# a) --threads-batch abwechselnd  b) maximaler Kontext  c) ub-Sweep + GPU-Takt  d) Replay-Matrix
set -u
S=~/bench/scripts; BIN=~/src/llama.cpp/build/bin
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
server() { # ub ctx tb log
  "$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -tb "$3" -b "$1" -ub "$1" -c "$2" -np 1 \
    --fit off --cache-ram 4096 --host 127.0.0.1 --port 8081 --api-key-file /etc/llama-server/api-keys \
    --no-webui > "$4" 2>&1 &
  SP=$!
  for i in $(seq 180); do curl -sf http://127.0.0.1:8081/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 1; done
  return 1
}
stop() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 2; }
export LLAMA_URL=http://127.0.0.1:8081

# a) threads-batch abwechselnd, je 2 kalte 16k-Prompts
OUT=~/bench/threads-batch; mkdir -p "$OUT"
for tb in 10 20 4 20 4 10 4 10 20; do
  server 4096 32768 "$tb" "$OUT/server.log" || { echo "FAIL tb=$tb"; stop; continue; }
  for r in 1 2; do python3 $S/replay.py dokument --doc-ctx 16000 --label threads-batch --out "$OUT/tb$tb.jsonl" >> "$OUT/replay.log" 2>&1; done
  stop
done
echo "a) fertig $(date +%T)"

# b) maximaler Kontext
$S/ctx-max.sh ctx-max > ~/bench/ctx-max.out 2>&1
echo "b) fertig $(date +%T)"

# c) ub-Sweep + GPU-Takt
$S/ub-noise.sh ub-noise 10 > ~/bench/ub-noise.out 2>&1
echo "c) fertig $(date +%T)"

# d) Replay-Matrix bei 128k (Profil coding, ub variiert), 2 Runden in rotierender Reihenfolge
OUT=~/bench/replay; mkdir -p "$OUT"
for ub in 4096 1024 2048 2048 4096 1024; do
  server "$ub" 131072 10 "$OUT/server-ub$ub.log" || { echo "FAIL ub=$ub"; stop; continue; }
  python3 $S/replay.py alle --label "ub$ub" --out "$OUT/ub$ub.jsonl" >> "$OUT/ub$ub.txt" 2>&1
  stop
done
echo PHASE_REPLAY_DONE
