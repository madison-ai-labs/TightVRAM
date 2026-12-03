#!/bin/bash
# RAM-Frage: Ist ~13 GB/s bei STREAM mit vielen Threads eine Systemgrenze oder ein Messfehler?
# usage: ram-check.sh <label>    llama-server vorher stoppen.
# Zählt echten DRAM-Traffic über den Client-IMC (perf uncore_imc, 64-B-Lines, gesamt über
# beide Kanäle) parallel zu: llama-bench tg (Serverkonfiguration), likwid-bench, stream.
set -u
L=${1:?label}
OUT=~/bench/$L; mkdir -p "$OUT"
B=~/src/llama.cpp/build/bin/llama-bench
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
IMC="-e uncore_imc/data_reads/,uncore_imc/data_writes/"
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"
{ date -Is; cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference;
  sudo -n dmidecode -t memory | grep -E "Configured Memory Speed" | sort | uniq -c; } > "$OUT/meta.txt"

sudo -n turbostat --quiet --interval 1 --show Time_Of_Day_Seconds,Busy%,Bzy_MHz,Avg_MHz,CPU%c1,CPU%c6,CoreTmp,PkgTmp,PkgWatt \
  --Summary > "$OUT/turbostat.txt" 2>&1 &
TS=$!
mark() { echo "$(date +%s.%N) $*" >> "$OUT/marks.txt"; }

# 1b) llama-bench tg, Serverkonfiguration, unter perf-Zeitreihe (500 ms)
mark tg-perf-start
sudo -n perf stat -a -I 500 -x, $IMC -o "$OUT/tg-imc.csv" -- \
  "$B" -m "$M" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -t 10 -ctk f16 -ctv f16 -p 0 -n 256 -r 5 -o jsonl \
  > "$OUT/tg-perf.jsonl" 2> "$OUT/tg-perf.log"
mark tg-perf-end
# dasselbe unter likwid-perfctr (MEM-Gruppe, Zeitreihe 1 s; IMC ist Socket-weit, Messung auf CPU 0)
mark tg-likwid-start
sudo -n likwid-perfctr -c 0 -g MEM -t 1s -O -- \
  "$B" -m "$M" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -t 10 -ctk f16 -ctv f16 -p 0 -n 256 -r 5 -o jsonl \
  > "$OUT/tg-likwid.jsonl" 2> "$OUT/tg-likwid.txt"
mark tg-likwid-end

# 1c) likwid-bench gepinnt: S0-Domäne listet zuerst die 10 physischen Kerne, N<=10 → ein Thread pro Kern
for k in triad_avx load_avx copy_avx; do
  for n in 1 2 4 6 8 10; do
    mark "lb $k $n"
    sudo -n perf stat -a -x, $IMC -o "$OUT/lb-$k-$n.imc" -- likwid-bench -t $k -w S0:3GB:$n > "$OUT/lb-$k-$n.txt" 2>&1
  done
done

# stream mit expliziter Platzierung
for t in 1 2 4 6 8 10 20; do
  mark "stream $t"
  sudo -n perf stat -a -I 200 -x, $IMC -o "$OUT/stream-$t.imc" -- \
    env OMP_NUM_THREADS=$t OMP_PROC_BIND=spread OMP_PLACES=cores OMP_DISPLAY_AFFINITY=TRUE \
    ~/bench/scripts/stream > "$OUT/stream-$t.txt" 2>&1
done
mark done
sudo -n kill $TS
echo RAM_CHECK_DONE
