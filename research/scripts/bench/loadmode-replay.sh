#!/bin/bash
# Phase 6b, Agent-Replay auto gegen none auf Port 8081. llama-server vorher über MCP stoppen, startet den Dienst nie selbst.
# Trennt Swap beim Laden (Burst bekannt, Grenze 512 MiB) von Swap unter Inferenz: Dort brechen anhaltendes Swap-Out,
# Swap-In, Major Faults oder Memory-PSI ab. Einmalige Spitzen brechen nicht ab, sie stehen im Verlauf.
# -lv 4 in beiden Modi: Nur so loggt der Build Cache-Stand und Checkpoints. Sonst Parameter wie Profil coding.
# usage: loadmode-replay.sh [label] [reihenfolge] [kern|lang|kurz|spec]    Default: replay "auto none none auto" kern
# Reihenfolge: Instanzen als modus[:cache][:moeN][:spec]
#   cache  warm   GGUF vor dem Start vollständig im Page-Cache (Default)
#          kalt   GGUF vor dem Start aus dem Page-Cache entfernt
#          evict  warm starten, GGUF direkt nach /health aus dem Page-Cache entfernen
#   moeN   --moe-cache-mib N, spec  --spec-type ngram-mod
# Das Entfernen trifft per posix_fadvise nur die GGUF, nie drop_caches. KEEP_GOING=1: Eine abgebrochene Instanz stoppt
# nicht die ganze Serie, der Abbruch steht im Ereignislog. Die Abbruchregeln selbst sind unverändert.
set -u
L=${1:-replay}; ORDER=${2:-auto none none auto}; ABLAUF=${3:-kern}
S=~/bench/scripts; BIN=~/src/llama.cpp/build/bin; M=~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
D=~/bench/loadmode; OUT="$D/$L"
[ -e "$OUT" ] && { echo "$OUT existiert schon, Abbruch"; exit 4; }
mkdir -p "$OUT"; EV="$OUT/ereignisse.txt"
MIN_AVAIL_LOAD=2048; MAX_SWAP_LOAD=512    # MiB, bis der Server bereit ist
MIN_AVAIL=3072; MAX_PSWPOUT=262144        # MiB; Seiten seit Ladeende, 1 GiB (128 MiB brach beim ersten Burst ab, ohne anhaltend zu belegen)
SO_RATE=128; SI_RATE=1024; MF_RATE=1000   # je Probe (~2 s)
PSI_SOME=500000; PSI_FULL=200000          # µs je Probe, ~25 % und ~10 %
RUNS=5                                    # Proben in Folge = ~10 s anhaltend
log() { echo "$(date -Is) $*" | tee -a "$EV"; }
vm() { awk -v k="$1" '$1==k{print $2}' /proc/vmstat; }
avail() { awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo; }
swapu() { awk '/SwapTotal/{t=$2} /SwapFree/{f=$2} END{print int((t-f)/1024)}' /proc/meminfo; }
gguf_mib() { echo $(( $(fincore -b -n -o RES "$M") / 1048576 )); }
gguf_voll() { [ "$(fincore -b -n -o RES "$M")" -ge "$(stat -c %s "$M")" ]; }
gguf_raus() { python3 -I -c 'import os,sys; fd=os.open(sys.argv[1],os.O_RDONLY); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd)' "$M"; }
SP=""; SM=""
stop_srv() { [ -n "$SM" ] && kill "$SM" 2>/dev/null; [ -n "$SM" ] && wait "$SM" 2>/dev/null; SM=""; [ -n "$SP" ] && { kill "$SP" 2>/dev/null; wait "$SP" 2>/dev/null; }; SP=""; }
cleanup() { stop_srv; rm -f "$D/job.pid"; }
trap cleanup EXIT
trap 'exit 1' INT TERM
PGID=$(ps -o pgid= $$ | tr -d ' '); echo "$PGID" > "$D/job.pid"
( cd ~/src/llama.cpp && git rev-parse HEAD ) > "$OUT/llama-commit.txt"
env | grep -E '^(GGML_|LLAMA_ARG_|CUDA_)' | grep -v KEY > "$OUT/env.txt"

# Welche Mappings residiert oder ausgelagert sind: Experten unter none liegen in /dev/zero (deleted), unter auto in der GGUF.
smaps() { # pid wann datei
  { echo "## $2"; awk '/^[0-9a-f]+-[0-9a-f]+ /{n=$6; if(n==""||n~/^\[/)c="anon"; else if(n~/gguf$/)c="gguf"; else if(n=="/dev/zero")c="dev-zero"; else if(n~/^\/dev\/nvidia/)c="nvidia"; else c="andere"; next}
    /^Size:/{z[c]+=$2} /^Rss:/{r[c]+=$2} /^Swap:/{s[c]+=$2} /^Locked:/{l[c]+=$2}
    END{for(c in z)printf "%-9s size %7d rss %7d swap %7d locked %7d MiB\n",c,z[c]/1024,r[c]/1024,s[c]/1024,l[c]/1024}' "/proc/$1/smaps" | sort
    echo "gguf-page-cache $(( $(fincore -b -n -o RES "$M") / 1048576 )) MiB, $(grep -E '^MemFree|^Inactive\(file\)|^Active\(file\)' /proc/meminfo | tr -s ' ' | tr '\n' ' ')"
    grep -E '^(pgsteal_anon|pgsteal_file|pgscan_anon|pgscan_file|pswpout|swpout_zero|workingset_refault_anon|workingset_refault_file|allocstall_normal|allocstall_movable|compact_stall|pgsteal_direct|pgsteal_kswapd) ' /proc/vmstat | tr '\n' ' '; echo; grep -E 'Normal|DMA32' /proc/buddyinfo; } >> "$3" 2>/dev/null
}

sampler() { # pid csv flag stepfile armfile smapsdatei
  local p=$1 c=$2 f=$3 st=$4 arm=$5 sm=$6 s0 po0="" po pi pl il ml=0 psl pfl so=0 si=0 mf=0 pn=0 fn=0 i=0
  local roll="${c%-verlauf.csv}-rollup.csv" av ca sh ue mk sc ia sw ps pf fr fi
  local gt gw gm gr gc gh gs th tmp_in="" h l
  # Getrennte Abfrage: Ein Feld, das der Treiber nicht kennt, darf nicht die ganze GPU-Zeile leeren.
  # sw_power_cap tickt im Leerlauf 1:1 mit der Uhr, ein Anstieg zählt also nur, wenn die Karte rechnet. Echter Cap: Flag in gpu_reason.
  gpu_cnt() { nvidia-smi --query-gpu=clocks_event_reasons_counters.hw_thermal_slowdown,clocks_event_reasons_counters.sw_thermal_slowdown,clocks_event_reasons_counters.sw_power_cap --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '$1 ~ /^[0-9]+$/ {print $1+$2, $3; exit}'; }
  for h in /sys/class/hwmon/hwmon*; do [ "$(cat "$h/name" 2>/dev/null)" = coretemp ] || continue
    for l in "$h"/temp*_label; do case "$(cat "$l" 2>/dev/null)" in Package*) tmp_in=${l%_label}_input;; esac; done; done
  psi() { awk -F'total=' '/^some/{s=$2} /^full/{f=$2} END{print s, f}' /proc/pressure/memory; }
  s0=$(swapu); pl=$(vm pswpout); il=$(vm pswpin); ml=$(awk '{print $12}' "/proc/$p/stat"); read -r psl pfl < <(psi)
  echo "t,step,avail,free,inact_file,cached,shmem_sys,unevictable,mlocked,swapcached,inact_anon,anon,file,shm,hwm,vmpin,vmlck,majflt,minflt,swap,pswpin,pswpout,pgmajfault,psi_some_us,psi_full_us,vram,pcie_gen,pcie_w,gpu_util,gpu_temp,gpu_w,gpu_sm,gpu_reasons,cpu_temp,cpu_throttle,pkg_throttle,gpu_thermal_us,gpu_powercap_us" > "$c"
  echo "t,step,rss,pss_anon,pss_file,pss_shmem,swap,swappss,locked,ms" > "$roll"
  while kill -0 "$p" 2>/dev/null; do
    local s; s=$(cat "/proc/$p/status" 2>/dev/null) || break
    local r; r=$(awk '/RssAnon/{a=int($2/1024)} /RssFile/{f=int($2/1024)} /RssShmem/{m=int($2/1024)} /VmHWM/{h=int($2/1024)} /VmPin/{n=int($2/1024)} /VmLck/{l=int($2/1024)} END{print a","f","m","h","n","l}' <<<"$s")
    local stat; stat=$(awk '{print $12","$10}' "/proc/$p/stat" 2>/dev/null)
    local pm=${stat%%,*}; po=$(vm pswpout); pi=$(vm pswpin); read -r ps pf < <(psi)
    read -r av fr fi ca sh ue mk sc ia sw < <(awk '/^MemAvailable:/{a=$2} /^MemFree:/{e=$2} /^Inactive\(file\):/{n=$2} /^Cached:/{c=$2} /^Shmem:/{h=$2} /^Unevictable:/{u=$2} /^Mlocked:/{m=$2} /^SwapCached:/{w=$2} /^Inactive\(anon\):/{i=$2} /^SwapTotal:/{t=$2} /^SwapFree:/{g=$2}
      END{printf "%d %d %d %d %d %d %d %d %d %d\n",a/1024,e/1024,n/1024,c/1024,h/1024,u/1024,m/1024,w/1024,i/1024,(t-g)/1024}' /proc/meminfo)
    IFS=', ' read -r vr pg pw gu gt gw gm gr < <(nvidia-smi --query-gpu=memory.used,pcie.link.gen.current,pcie.link.width.current,utilization.gpu,temperature.gpu,power.draw,clocks.sm,clocks_event_reasons.active --format=csv,noheader,nounits)
    th=$(cat /sys/devices/system/cpu/cpu[0-9]*/thermal_throttle/core_throttle_count 2>/dev/null | awk '{s+=$1} END{print s+0}')
    read -r gh gc < <(gpu_cnt)
    echo "$(date +%s.%N),$(cat "$st"),$av,$fr,$fi,$ca,$sh,$ue,$mk,$sc,$ia,$r,$stat,$sw,$pi,$po,$(vm pgmajfault),$ps,$pf,$vr,$pg,$pw,$gu,$gt,$gw,$gm,$gr,$(( $(cat "$tmp_in" 2>/dev/null || echo 0) / 1000 )),$th,$(cat /sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_count 2>/dev/null),$gh,$gc" >> "$c"
    touch "$D/heartbeat"
    i=$((i + 1))
    if [ $((i % 15)) -eq 0 ]; then  # smaps_rollup läuft die Seitentabellen ab, deshalb nur alle ~30 s; Dauer steht dabei
      local t0 t1 ro; t0=$(date +%s%N)
      ro=$(awk '/^Rss:/{r=$2} /^Pss_Anon:/{a=$2} /^Pss_File:/{f=$2} /^Pss_Shmem:/{h=$2} /^Swap:/{s=$2} /^SwapPss:/{p=$2} /^Locked:/{l=$2} END{printf "%d,%d,%d,%d,%d,%d,%d",r/1024,a/1024,f/1024,h/1024,s/1024,p/1024,l/1024}' "/proc/$p/smaps_rollup" 2>/dev/null)
      t1=$(date +%s%N); echo "$(date +%s.%N),$(cat "$st"),$ro,$(( (t1 - t0) / 1000000 ))" >> "$roll"
    fi
    local why=""
    sudo -n dmesg --since "-30sec" 2>/dev/null | grep -qiE "out of memory|oom-kill|NVRM: Xid" && why="Kernel OOM/Xid"
    if [ -e "$arm" ]; then
      [ -z "$po0" ] && po0=$po
      if [ $((po - pl)) -gt "$SO_RATE" ]; then so=$((so + 1)); else so=0; fi
      if [ $((pi - il)) -gt "$SI_RATE" ]; then si=$((si + 1)); else si=0; fi
      if [ $((pm - ml)) -gt "$MF_RATE" ]; then mf=$((mf + 1)); else mf=0; fi
      if [ $((ps - psl)) -gt "$PSI_SOME" ]; then pn=$((pn + 1)); else pn=0; fi
      if [ $((pf - pfl)) -gt "$PSI_FULL" ]; then fn=$((fn + 1)); else fn=0; fi
      [ "$av" -lt "$MIN_AVAIL" ] && why="MemAvailable $av MiB"
      [ $((po - po0)) -gt "$MAX_PSWPOUT" ] && why="Swap-Out seit Ladeende $(( (po - po0) / 256 )) MiB"
      [ "$so" -ge "$RUNS" ] && why="Swap-Out anhaltend"
      [ "$si" -ge "$RUNS" ] && why="Swap-In anhaltend"
      [ "$mf" -ge "$RUNS" ] && why="Thrashing, Major Faults anhaltend"
      [ "$pn" -ge "$RUNS" ] && why="PSI some anhaltend"
      [ "$fn" -ge "$RUNS" ] && why="PSI full anhaltend"
    else
      [ "$av" -lt "$MIN_AVAIL_LOAD" ] && why="Laden: MemAvailable $av MiB"
      [ $((sw - s0)) -gt "$MAX_SWAP_LOAD" ] && why="Laden: Swap +$((sw - s0)) MiB"
    fi
    pl=$po; il=$pi; ml=$pm; psl=$ps; pfl=$pf
    if [ -n "$why" ]; then
      echo "$why" > "$f"
      { cat "/proc/$p/status"; cat /proc/meminfo; cat /proc/pressure/memory; } > "${f%.abort}-abbruch-zustand.txt" 2>/dev/null
      smaps "$p" "abbruch" "$sm"
      kill "$p" 2>/dev/null; return
    fi
    sleep 2
  done
}

step() { # name szenario [args] — läuft unter Replay, prüft danach Flag und Prozess
  local n=$1; shift
  echo "$n" > "$STEP"; log "$RUNL $n zeile=$(wc -l < "$SLOG")"
  LLAMA_URL=http://127.0.0.1:8081 python3 "$S/replay.py" "$@" --label "$RUNL-$n" --out "$OUT/$RUNL.jsonl" >> "$OUT/$RUNL.txt" 2>&1
  local rc=$?
  [ -e "$FLAG" ] && { log "$RUNL ABBRUCH in $n: $(cat "$FLAG")"; return 3; }
  kill -0 "$SP" 2>/dev/null || { log "$RUNL ABBRUCH Server tot in $n"; return 2; }
  [ "$rc" -ne 0 ] && log "$RUNL $n rc=$rc"
  return 0
}

ablauf() {
  case "$ABLAUF" in
    lang) step 1-agent-kalt agent --nonce A && step 2-dokument-64k dokument --nonce D --doc-ctx 64000 && step 3-dokument-115k dokument --nonce V --doc-ctx 115000 || return $?
          smaps "$SP" nach-115k "$SMAPS"
          step 4-agent-wieder agent --nonce A && step 5-interaktiv interaktiv ;;
    kurz) step 1-interaktiv interaktiv && step 2-agent-kalt agent --nonce A ;;
    specprobe) step 1-repetitiv-json repetitiv --art json --runs 1 --spec-tokens 300 && step 2-agent agent --nonce A ;;
    dauer) step 1-dauer alle --einmalig --doc-ctx 32000 --loop "${DAUER_S:-3000}" ;;
    spec) step 1-repetitiv-json repetitiv --art json && step 2-repetitiv-code repetitiv --art code && step 3-neuartig neuartig && step 4-agent-kalt agent --nonce A && step 5-agent-warm agent --nonce A ;;
    *)    step 1-interaktiv interaktiv && step 2-agent-kalt agent --nonce A && step 3-dokument dokument --nonce D --doc-ctx 32000,64000 && step 4-agent-warm agent --nonce A || return $?
          smaps "$SP" nach-agent-warm "$SMAPS"
          step 5-agent-neu agent --nonce B && step 6-interaktiv interaktiv && step 7-agent-wieder agent --nonce A ;;
  esac
}

instanz() { # token
  local IFS_ALT=$IFS tok=$1 cache=warm extra=() teil MODE lief=0 ok=""
  IFS=: read -ra teile <<<"$tok"; IFS=$IFS_ALT; MODE=${teile[0]}
  for teil in "${teile[@]:1}"; do case "$teil" in
    warm|kalt|evict) cache=$teil ;;
    moe*) extra+=(--moe-cache-mib "${teil#moe}") ;;
    spec) extra+=(--spec-type ngram-mod) ;;
    *) log "$RUNL unbekannt: $teil"; return 5 ;;
  esac; done
  rm -f "$ARM"; echo laden > "$STEP"
  if [ "$cache" = kalt ]; then gguf_raus; else gguf_voll || { cat "$M" > /dev/null; lief=1; }; fi
  log "$RUNL start cache=$cache cat=$lief gguf_cache=$(gguf_mib) avail=$(avail) swap=$(swapu) pswpout=$(vm pswpout) extra=${extra[*]} governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
  T0=$(date +%s.%N)
  "$BIN/llama-server" -m "$M" -ngl 99 -ncmoe 40 -fa on -t 10 -b 4096 -ub 4096 -c 131072 -np 1 --fit off --cache-ram 4096 -lv "${LV:-4}" \
    --load-mode "$MODE" "${extra[@]}" --host 127.0.0.1 --port 8081 --api-key-file /etc/llama-server/api-keys --no-webui > "$SLOG" 2>&1 &
  SP=$!
  sampler "$SP" "$OUT/$RUNL-verlauf.csv" "$FLAG" "$STEP" "$ARM" "$SMAPS" &
  SM=$!
  for _ in $(seq 1800); do curl -sf http://127.0.0.1:8081/health >/dev/null && { ok=1; break; }; kill -0 "$SP" 2>/dev/null || { log "$RUNL Server beendet beim Laden: $(cat "$FLAG" 2>/dev/null)"; return 2; }; sleep 0.1; done
  [ -n "$ok" ] || { log "$RUNL ABBRUCH /health nach Timeout nicht ok"; return 2; }
  log "$RUNL bereit nach $(python3 -I -c "import time;print(round(time.time()-$T0,1))") s, avail=$(avail) swap=$(swapu) pswpout=$(vm pswpout) gguf_cache=$(gguf_mib) $(awk '/RssShmem/{printf "rssshmem=%d", $2/1024}' "/proc/$SP/status") free=$(awk '/MemFree/{print int($2/1024)}' /proc/meminfo)"
  if [ "$cache" = evict ]; then gguf_raus; log "$RUNL gguf entfernt, gguf_cache=$(gguf_mib) free=$(awk '/MemFree/{print int($2/1024)}' /proc/meminfo)"; fi
  sleep 3; touch "$ARM"; echo "bereit" > "$STEP"; smaps "$SP" bereit "$SMAPS"; sleep 4
  ablauf || return $?
  echo "ende" > "$STEP"; sleep 4
  { cat "/proc/$SP/status"; cat /proc/meminfo; cat /proc/pressure/memory; } > "$OUT/$RUNL-endzustand.txt"; smaps "$SP" ende "$SMAPS"
  log "$RUNL fertig zeile=$(wc -l < "$SLOG") avail=$(avail) swap=$(swapu) pswpout=$(vm pswpout) $(awk '/RssAnon/{a=$2} /RssShmem/{s=$2} /VmHWM/{h=$2} END{printf "anon=%d shm=%d hwm=%d", a/1024, s/1024, h/1024}' /proc/$SP/status)"
  return 0
}

n=0
for TOKEN in $ORDER; do
  n=$((n + 1)); RUNL="$n-${TOKEN//:/_}"; STEP="$OUT/$RUNL.step"; FLAG="$OUT/$RUNL.abort"; ARM="$OUT/$RUNL.arm"; SLOG="$OUT/$RUNL-server.log"; SMAPS="$OUT/$RUNL-smaps.txt"
  instanz "$TOKEN"; rc=$?
  stop_srv
  if [ "$rc" -ne 0 ]; then
    log "$RUNL rc=$rc"
    [ "${KEEP_GOING:-0}" = 1 ] || exit "$rc"
  fi
  sleep 5
done
sudo -n dmesg -T 2>/dev/null | grep -iE "mce:|machine check|NVRM: Xid|out of memory|oom-kill" | tail -50 > "$OUT/kernel-auszug.txt"
echo REPLAY_DONE
