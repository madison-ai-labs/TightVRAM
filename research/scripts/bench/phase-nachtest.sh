#!/bin/bash
# Nachtests zu Schritt 2-4. llama-server vorher stoppen. Governor bleibt wie er ist.
# a) maximaler Kontext fein + voller Prompt nah am Maximum
# b) Bytes pro ubatch (IMC-Gesamtzählung, --no-warmup; Hypothese: fester Anteil = alle Experten je ubatch)
# c) tg128/tg512 mit und ohne nvidia-smi-Polling (ABBA)
# d) Server mit echtem Text gegen Zufallstoken
set -u
S=~/bench/scripts; BIN=~/src/llama.cpp/build/bin
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
BASE=~/bench/nachtest; mkdir -p "$BASE"
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$BASE/llama-commit.txt"
server() { # ub ctx log
  "$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b "$1" -ub "$1" -c "$2" -np 1 \
    --fit off --cache-ram 4096 --host 127.0.0.1 --port 8081 --no-webui > "$3" 2>&1 &
  SP=$!
  for i in $(seq 180); do curl -sf http://127.0.0.1:8081/health >/dev/null && return 0; kill -0 $SP 2>/dev/null || return 1; sleep 1; done
  return 1
}
stop() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 2; }

# a) ctx-max.sh hängt an dieselbe tsv an und bricht je ub beim ersten Fehlstart ab
$S/ctx-max.sh nachtest/ctx-fein 4096 "139264 147456 155648" > /dev/null 2>&1
$S/ctx-max.sh nachtest/ctx-fein 2048 "204800 212992 221184" > /dev/null 2>&1
$S/ctx-max.sh nachtest/ctx-fein 1024 "237568 245760 253952" > /dev/null 2>&1
cat ~/bench/nachtest/ctx-fein/ctx-max.tsv
MAX=$(awk -F'\t' '$1==4096 && $3=="ok" {m=$2} END {print m+0}' ~/bench/nachtest/ctx-fein/ctx-max.tsv); [ "$MAX" -gt 131072 ] || MAX=131072
# Replay braucht den Key, deshalb Server mit --api-key-file wie in phase-replay.sh
export LLAMA_URL=http://127.0.0.1:8081
for c in 131072 "$MAX"; do
  "$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c "$c" -np 1 --fit off --cache-ram 4096 \
    --host 127.0.0.1 --port 8081 --api-key-file /etc/llama-server/api-keys --no-webui > "$BASE/voll-c$c.log" 2>&1 &
  SP=$!
  for i in $(seq 180); do curl -sf http://127.0.0.1:8081/health >/dev/null && break; sleep 1; done
  python3 $S/replay.py dokument --doc-ctx $((c-6000)) --label "voll-c$c" --out "$BASE/voll.jsonl" >> "$BASE/voll.txt" 2>&1
  stop
  [ "$MAX" = 131072 ] && break
done
echo "a) fertig $(date +%T)"

# b) Bytes je Prompt. p=32 ist die Basis (Laden, Kontext). Jede Messung einzeln, Reihenfolge fest.
IMC="-e uncore_imc/data_reads/,uncore_imc/data_writes/"
J="$BASE/imc-ubatch.jsonl"; : > "$J"
imc() { # ub p
  sudo -n perf stat -a -x, $IMC -o "$BASE/imc-ub$1-p$2.csv" -- \
    "$BIN/llama-bench" -m "$M" -ngl 99 -ncmoe 40 -b "$1" -ub "$1" -fa on -ctk f16 -ctv f16 -t 10 \
    -p "$2" -n 0 -r 1 --no-warmup -o jsonl >> "$J" 2>> "$BASE/imc-ubatch.log"
}
for spec in "4096 32" "4096 512" "4096 4096" "4096 16384" "2048 32" "2048 16384" "1024 32" "1024 16384" "4096 32" "4096 16384"; do
  set -- $spec; echo "imc $1 $2 $(date +%T)"; imc "$1" "$2"
done
echo "b) fertig $(date +%T)"

# c) tg-Kreuzversuch, ABBA
J="$BASE/tg-kreuz.jsonl"; : > "$J"
for spec in "128 aus" "128 an" "512 aus" "512 an" "512 an" "512 aus" "128 an" "128 aus"; do
  set -- $spec
  NS=""
  if [ "$2" = an ]; then
    nvidia-smi --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw --format=csv,nounits -lms 100 > "$BASE/tg-kreuz-$1-an.csv" &
    NS=$!
  fi
  "$BIN/llama-bench" -m "$M" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -ctk f16 -ctv f16 -t 10 -p 0 -n "$1" -r 3 -o jsonl 2>> "$BASE/tg-kreuz.log" \
    | python3 -c "import sys,json; [print(json.dumps({**json.loads(l),'polling':'$2'})) for l in sys.stdin if l.strip()]" >> "$J"
  [ -n "$NS" ] && kill "$NS"
  sleep 1
done
echo "c) fertig $(date +%T)"

# d) Server: Text gegen Zufallstoken, Profil coding (128k, ub 4096)
server 4096 131072 "$BASE/svb-server.log" && python3 $S/server-vs-bench.py "$BASE/svb.jsonl" 3 > "$BASE/svb.txt" 2>&1
stop
echo NACHTEST_DONE
