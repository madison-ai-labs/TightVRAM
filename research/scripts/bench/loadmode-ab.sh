#!/bin/bash
# Phase 6: --load-mode auto gegen none. llama-server vorher über llama('server', op='stop') stoppen.
# Startet den Dienst nie selbst, das machen MCP oder der Watchdog.
#
#   loadmode-ab.sh load    Server-Starts mit Profilparametern, kalt/warm je ABBA: Ladezeit, IMC beim
#                          Laden, smaps, Puffertypen aus dem verbosen Log
#   loadmode-ab.sh bench   12 getrennte llama-bench-Prozesse (ABBA BAAB ABBA), warm
#   loadmode-ab.sh imc     IMC je Modus, 3 Runden, p 4096/8192/16384, --no-warmup; Auswertung über die Steigung
set -u
PHASE=${1:?load|bench|imc}
BIN=~/src/llama.cpp/build/bin; M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
D=~/bench/loadmode; mkdir -p "$D"
OUT="$D/$PHASE"; mkdir -p "$OUT"
EV="$OUT/ereignisse.txt"
BASE=(-m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096)
MIN_AVAIL=1024; MAX_SWAP=512   # MiB
log() { echo "$(date -Is) $*" | tee -a "$EV"; }
beat() { touch "$D/heartbeat"; }
swap_mib() { awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{print int((t-f)/1024)}' /proc/meminfo; }
avail_mib() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
cached_pct() { python3 -I - "$M" <<'PY'
import subprocess, sys, os
o = subprocess.run(["fincore", "-b", "-n", "-o", "RES", sys.argv[1]], capture_output=True, text=True).stdout.strip()
print(round(100 * int(o) / os.path.getsize(sys.argv[1]), 1))
PY
}
evict() { python3 -I - "$M" <<'PY'
import os, sys
fd = os.open(sys.argv[1], os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
PY
}
warm() { [ "$(cached_pct | cut -d. -f1)" -ge 99 ] || cat "$M" > /dev/null; }
vmstat_val() { awk -v k="$1" '$1==k{print $2}' /proc/vmstat; }

# Prüft Abbruchbedingungen. Rückgabe 0 = in Ordnung.
guard() { # swap0
  local av sw; av=$(avail_mib); sw=$(swap_mib)
  [ "$av" -lt "$MIN_AVAIL" ] && { log "ABBRUCH MemAvailable $av MiB"; return 1; }
  [ $((sw - $1)) -gt "$MAX_SWAP" ] && { log "ABBRUCH Swap +$((sw - $1)) MiB"; return 1; }
  sudo -n dmesg --since "-30sec" 2>/dev/null | grep -qiE "out of memory|oom-kill|NVRM: Xid" && { log "ABBRUCH Kernel: OOM/Xid"; return 1; }
  return 0
}

# Sampler für einen laufenden Prozess. Schreibt CSV, setzt bei Verletzung die Flagdatei und beendet das Ziel.
sampler() { # pid csv flag swap0
  local p=$1 c=$2 f=$3 s0=$4
  echo "t,avail_mib,swap_mib,shmem_mib,cached_mib,anon_mib,file_mib,shm_mib,hwm_mib,majflt,vram_mib,pcie_gen,pcie_w,gpu_util,cpu_mhz" > "$c"
  while kill -0 "$p" 2>/dev/null; do
    local st an fi sh hw mf
    st=$(cat "/proc/$p/status" 2>/dev/null) || break
    an=$(awk '/RssAnon/{print int($2/1024)}' <<<"$st"); fi=$(awk '/RssFile/{print int($2/1024)}' <<<"$st")
    sh=$(awk '/RssShmem/{print int($2/1024)}' <<<"$st"); hw=$(awk '/VmHWM/{print int($2/1024)}' <<<"$st")
    mf=$(awk '{print $12}' "/proc/$p/stat" 2>/dev/null)
    IFS=', ' read -r vr pg pw gu < <(nvidia-smi --query-gpu=memory.used,pcie.link.gen.current,pcie.link.width.current,utilization.gpu --format=csv,noheader,nounits)
    echo "$(date +%s.%N),$(avail_mib),$(swap_mib),$(awk '/^Shmem:/{print int($2/1024)}' /proc/meminfo),$(awk '/^Cached:/{print int($2/1024)}' /proc/meminfo),$an,$fi,$sh,$hw,$mf,$vr,$pg,$pw,$gu,$(awk '/MHz/{s+=$4;n++} END{print int(s/n)}' /proc/cpuinfo)" >> "$c"
    beat
    if ! guard "$s0"; then echo abort > "$f"; kill "$p" 2>/dev/null; return; fi
    sleep 2
  done
}

kernel_extract() { sudo -n dmesg -T 2>/dev/null | grep -iE "mce:|machine check|NVRM: Xid|out of memory|oom-kill" | tail -50 > "$OUT/kernel-auszug.txt"; }

smaps_sum() { # pid → Zusammenfassung der Mappings
  awk '/^[0-9a-f]+-[0-9a-f]+ /{name=$6" "$7; perm=$2} /^Rss:/{k=perm" "name; a[k]+=$2; n[k]++}
       /^(AnonHugePages|FilePmdMapped|ShmemPmdMapped):/{h[$1]+=$2} /^Locked:/{l+=$2}
       END{for(k in a) if(a[k]>10240) printf "%8.0f MiB  %4d x  %s\n", a[k]/1024, n[k], k; for(k in h) printf "%s %d kB\n", k, h[k]; printf "Locked: %d kB\n", l}' "/proc/$1/smaps"
}

# ── load ────────────────────────────────────────────────────────────────────────────────────
phase_load() {
  local C="$OUT/load.csv"; [ -e "$C" ] || echo "lauf,modus,temperatur,cache_vorher_pct,sekunden,imc_read_gib,imc_write_gib,avail_vorher,avail_nach,swap_vorher,swap_nach,pswpin,pswpout,majflt,anon,file,shmem,hwm,vram" > "$C"
  local n=0
  for spec in cold:auto cold:none cold:none cold:auto warm:auto warm:none warm:none warm:auto; do
    local T=${spec%%:*} MODE=${spec##*:}; n=$((n + 1)); local L="$n-$T-$MODE"
    beat
    if [ "$T" = cold ]; then sync; evict; else warm; fi
    local CP; CP=$(cached_pct); local A0 S0 PI PO
    A0=$(avail_mib); S0=$(swap_mib); PI=$(vmstat_val pswpin); PO=$(vmstat_val pswpout)
    log "$L start cache=$CP% avail=$A0 swap=$S0"
    local T0; T0=$(date +%s.%N)
    # -lv 4: verbose inklusive DEBUG, sonst bleiben Puffertypen und der Pin-Fallback unsichtbar.
    # perf zählt über das Warte-Skript genau das Fenster von Prozessstart bis /health.
    "$BIN/llama-server" "${BASE[@]}" -c 131072 -np 1 --fit off --cache-ram 4096 --load-mode "$MODE" -lv 4 \
      --host 127.0.0.1 --port 8081 --api-key-file /etc/llama-server/api-keys --no-webui > "$OUT/$L.log" 2>&1 &
    local SP=$!; echo "$SP" > "$OUT/server.pid"
    local FLAG="$OUT/$L.abort"; sampler "$SP" "$OUT/$L-verlauf.csv" "$FLAG" "$S0" &
    local SM=$!
    sudo -n perf stat -a -x, -e uncore_imc/data_reads/,uncore_imc/data_writes/ -o "$OUT/$L-imc.csv" -- \
      bash -c "for i in \$(seq 3000); do curl -sf http://127.0.0.1:8081/health >/dev/null && exit 0; kill -0 $SP 2>/dev/null || exit 1; sleep 0.1; done; exit 1"
    local RC=$? T1; T1=$(date +%s.%N)
    if [ "$RC" -ne 0 ] || [ -e "$FLAG" ]; then
      log "$L ABBRUCH rc=$RC"; cp "/proc/$SP/status" "$OUT/$L-status.txt" 2>/dev/null; kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; wait "$SM" 2>/dev/null; kernel_extract; exit 3
    fi
    sleep 3
    cp "/proc/$SP/status" "$OUT/$L-status.txt"; smaps_sum "$SP" > "$OUT/$L-smaps.txt"; cat /proc/meminfo > "$OUT/$L-meminfo.txt"
    local IR IW; IR=$(awk -F, '/data_reads/{printf "%.2f", $1/1024}' "$OUT/$L-imc.csv"); IW=$(awk -F, '/data_writes/{printf "%.2f", $1/1024}' "$OUT/$L-imc.csv")
    local MF; MF=$(awk '{print $12}' "/proc/$SP/stat")
    local R="$(awk '/RssAnon/{a=int($2/1024)} /RssFile/{f=int($2/1024)} /RssShmem/{s=int($2/1024)} /VmHWM/{h=int($2/1024)} END{print a","f","s","h}' "/proc/$SP/status")"
    local VR; VR=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)
    echo "$n,$MODE,$T,$CP,$(python3 -I -c "print(round($T1-$T0,2))"),$IR,$IW,$A0,$(avail_mib),$S0,$(swap_mib),$(( $(vmstat_val pswpin) - PI )),$(( $(vmstat_val pswpout) - PO )),$MF,$R,$VR" >> "$C"
    log "$L fertig $(tail -1 "$C")"
    kill "$SP"; wait "$SP" 2>/dev/null; wait "$SM" 2>/dev/null
    sleep 4
  done
  kernel_extract
  echo LOAD_DONE
}

# ── bench ───────────────────────────────────────────────────────────────────────────────────
phase_bench() {
  local J="$OUT/bench.jsonl"; local C="$OUT/prozesse.csv"
  [ -e "$C" ] || echo "lauf,modus,cache_vorher_pct,sekunden,avail_vorher,avail_min,swap_vorher,swap_nach,pswpin,pswpout,majflt,minflt,maxrss_mib,hwm_mib,vram_max,pcie_gen_max,pcie_w" > "$C"
  local n=0
  for MODE in auto none none auto  none auto auto none  auto none none auto; do
    n=$((n + 1)); local L="$n-$MODE"; beat; warm
    local CP A0 S0 PI PO; CP=$(cached_pct); A0=$(avail_mib); S0=$(swap_mib); PI=$(vmstat_val pswpin); PO=$(vmstat_val pswpout)
    log "$L start cache=$CP% avail=$A0 swap=$S0 governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    local T0; T0=$(date +%s)
    /usr/bin/time -f '%F %R %M' -o "$OUT/$L.time" "$BIN/llama-bench" "${BASE[@]}" -ctk f16 -ctv f16 --load-mode "$MODE" \
      -p 512,4096,16384 -n 128 -r 5 -o jsonl >> "$J" 2>> "$OUT/$L.log" &
    local TP=$!; sleep 1
    local BP; BP=$(pgrep -P "$TP" -x llama-bench | head -1)
    local FLAG="$OUT/$L.abort"; sampler "${BP:-$TP}" "$OUT/$L-verlauf.csv" "$FLAG" "$S0" &
    local SM=$!
    wait "$TP"; local RC=$?; wait "$SM" 2>/dev/null
    [ "$RC" -ne 0 ] && log "$L rc=$RC"
    read -r MJ MI RSS < "$OUT/$L.time"
    local V="$OUT/$L-verlauf.csv"
    echo "$n,$MODE,$CP,$(( $(date +%s) - T0 )),$A0,$(awk -F, 'NR>1{if(m==""||$2<m)m=$2} END{print m}' "$V"),$S0,$(swap_mib),$(( $(vmstat_val pswpin) - PI )),$(( $(vmstat_val pswpout) - PO )),$MJ,$MI,$((RSS / 1024)),$(awk -F, 'NR>1&&$9>m{m=$9} END{print m+0}' "$V"),$(awk -F, 'NR>1&&$11>m{m=$11} END{print m+0}' "$V"),$(awk -F, 'NR>1&&$12>m{m=$12} END{print m+0}' "$V"),$(awk -F, 'NR>1&&$13>m{m=$13} END{print m+0}' "$V")" >> "$C"
    log "$L fertig $(tail -1 "$C")"
    [ -e "$FLAG" ] && { log "$L ABBRUCH durch Sampler"; kernel_extract; exit 3; }
    sleep 3
  done
  kernel_extract
  echo BENCH_DONE
}

# ── imc ─────────────────────────────────────────────────────────────────────────────────────
phase_imc() {
  local J="$OUT/imc.jsonl"
  # Reihenfolge ABBAAB. Das Laden steckt in jeder Zählung, die Steigung über p rechnet es heraus.
  for spec in 1:auto 1:none 2:none 2:auto 3:auto 3:none; do
    local R=${spec%%:*} MODE=${spec##*:}
    for P in 4096 8192 16384; do
      local L="r$R-$MODE-ub4096-p$P"; beat; warm
      local S0; S0=$(swap_mib)
      log "$L start avail=$(avail_mib) cache=$(cached_pct)%"
      sudo -n perf stat -a -x, -e uncore_imc/data_reads/,uncore_imc/data_writes/ -o "$OUT/$L.csv" -- \
        sudo -n -u <user> "$BIN/llama-bench" "${BASE[@]}" -ctk f16 -ctv f16 --load-mode "$MODE" -p "$P" -n 0 -r 1 --no-warmup -o jsonl >> "$J" 2>> "$OUT/imc.log"
      local RC=$?
      [ "$RC" -ne 0 ] && { log "$L rc=$RC ABBRUCH"; kernel_extract; exit 3; }
      guard "$S0" || { kernel_extract; exit 3; }
      sleep 2
    done
  done
  kernel_extract
  echo IMC_DONE
}

PGID=$(ps -o pgid= $$ | tr -d ' '); echo "$PGID" > "$D/job.pid"; trap 'rm -f "$D/job.pid"' EXIT
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"
env | grep -E '^(GGML_|LLAMA_ARG_|CUDA_)' > "$OUT/env.txt"
{ ulimit -l; systemctl show llama-server -p LimitMEMLOCK; cat /sys/kernel/mm/transparent_hugepage/enabled /sys/kernel/mm/transparent_hugepage/shmem_enabled; } > "$OUT/limits.txt" 2>&1
log "phase $PHASE start, Job-PID $$"
case "$PHASE" in
  load) phase_load ;;
  bench) phase_bench ;;
  imc) phase_imc ;;
  *) echo "unbekannte Phase"; exit 2 ;;
esac
