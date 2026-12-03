#!/bin/bash
# A/B/A/B: Governor powersave (Ist-Zustand, EPP balance_performance) gegen performance.
# Anlass: turbostat zeigt bei STREAM/likwid-bench mit 10 Threads 800-1926 MHz, bei llama-tg 4300 MHz.
# Stellt den Ausgangszustand per trap wieder her, auch bei Abbruch. llama-server vorher stoppen.
# usage: gov-ab.sh <label>
set -u
L=${1:?label}
OUT=~/bench/$L; mkdir -p "$OUT"
B=~/src/llama.cpp/build/bin/llama-bench
M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
IMC="-e uncore_imc/data_reads/,uncore_imc/data_writes/"
G0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)
E0=$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)
setgov() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo "$1" | sudo -n tee $c/scaling_governor >/dev/null; done; }
setepp() { for c in /sys/devices/system/cpu/cpu[0-9]*/cpufreq; do echo "$1" | sudo -n tee $c/energy_performance_preference >/dev/null; done; }
restore() { setgov "$G0"; setepp "$E0"; }
trap restore EXIT INT TERM
echo "$(date -Is) ausgang governor=$G0 epp=$E0" > "$OUT/meta.txt"
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"

sudo -n turbostat --quiet --interval 1 --show Time_Of_Day_Seconds,Busy%,Bzy_MHz,UncMHz,CPU%c1,PkgTmp,PkgWatt,RAMWatt \
  --Summary > "$OUT/turbostat.txt" 2>&1 &
TS=$!
mark() { echo "$(date +%s.%N) $*" >> "$OUT/marks.txt"; }

i=0
for g in powersave performance powersave performance; do
  i=$((i+1)); tag="$i-$g"
  if [ "$g" = powersave ]; then setgov "$G0"; setepp "$E0"; else setgov performance; fi
  sleep 3
  echo "$tag gov=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epp=$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)" >> "$OUT/meta.txt"
  for t in 1 4 10; do
    mark "$tag stream $t"
    sudo -n perf stat -a -I 200 -x, $IMC -o "$OUT/stream-$tag-$t.imc" -- \
      env OMP_NUM_THREADS=$t OMP_PROC_BIND=spread OMP_PLACES=cores ~/bench/scripts/stream > "$OUT/stream-$tag-$t.txt" 2>&1
  done
  for k in load_avx triad_avx; do for t in 1 10; do
    mark "$tag lb-$k $t"
    sudo -n perf stat -a -I 200 -x, $IMC -o "$OUT/lb-$tag-$k-$t.imc" -- likwid-bench -t $k -w S0:3GB:$t > "$OUT/lb-$tag-$k-$t.txt" 2>&1
  done; done
  mark "$tag llama"
  sudo -n perf stat -a -I 500 -x, $IMC -o "$OUT/llama-$tag.csv" -- \
    "$B" -m "$M" -ngl 99 -ncmoe 40 -b 4096 -ub 4096 -fa on -ctk f16 -ctv f16 -t 10 -p 512,4096,16384 -n 128 -r 5 -o jsonl \
    > "$OUT/llama-$tag.jsonl" 2> "$OUT/llama-$tag.log"
done
mark done
sudo -n kill $TS
restore
echo "ende governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor) epp=$(cat /sys/devices/system/cpu/cpu0/cpufreq/energy_performance_preference)" | tee -a "$OUT/meta.txt"
echo GOV_AB_DONE
