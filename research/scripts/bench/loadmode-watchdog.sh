#!/bin/bash
# Wiederherstellung für die load-mode-Messung. Läuft als transiente systemd-Unit, überlebt also
# SSH-Abbruch und Session-Ende. Startet nie in eine laufende Messung hinein.
#
#   Messjob lebt und Heartbeat < STALE_S  → warten
#   sonst: kein Job und Heartbeat älter als GRACE_S → aufräumen, Dienst starten, Ende
#   Messjob lebt, Heartbeat älter als STALE_S → gilt als hängend → aufräumen, Dienst starten, Ende
#   done-Datei vorhanden → Ende ohne Aktion (Dienst wurde regulär über MCP gestartet)
#
# usage: loadmode-watchdog.sh <dir> [grace_s] [stale_s] [max_s]
set -u
D=${1:?dir}; GRACE_S=${2:-1200}; STALE_S=${3:-900}; MAX_S=${4:-21600}
OWNER=loadmode-ab; T0=$(date +%s)
log() { echo "$(date -Is) $*" >> "$D/watchdog.log"; }
hb_age() { echo $(( $(date +%s) - $(stat -c %Y "$D/heartbeat" 2>/dev/null || echo "$T0") )); }
job_alive() { [ -s "$D/job.pid" ] && pgrep -g "$(cat "$D/job.pid")" >/dev/null; }

restore() {
  log "wiederherstellen: $1"
  # Nur eigene Testprozesse. Die Prozessgruppe des Messjobs umfasst seine bench- und server-Kinder.
  # sudo, weil perf als root in derselben Gruppe läuft.
  if job_alive; then sudo -n kill -TERM -- "-$(cat "$D/job.pid")" 2>/dev/null; sleep 5; sudo -n kill -KILL -- "-$(cat "$D/job.pid")" 2>/dev/null; fi
  python3 -I - <<PY >> "$D/watchdog.log" 2>&1
import json, os
p = os.path.expanduser("~/.the-box/gpu.lock")
try:
    if json.load(open(p)).get("wer") == "$OWNER":
        os.remove(p); print("eigener Claim entfernt")
except Exception as e:
    print("Claim:", e)
PY
  if systemctl is-active --quiet llama-server; then log "Dienst läuft schon"; return; fi
  if ss -ltn | grep -q ':8080 '; then log "Port 8080 belegt, kein Start"; return; fi
  sudo -n /usr/local/bin/llama-profile coding >> "$D/watchdog.log" 2>&1
  for _ in $(seq 240); do curl -sf http://127.0.0.1:8080/health >/dev/null && { log "Health ok"; return; }; sleep 1; done
  log "FEHLER: Health nach 240 s nicht ok"
}

log "start grace=$GRACE_S stale=$STALE_S max=$MAX_S"
touch "$D/heartbeat"
while :; do
  sleep 10
  [ -e "$D/done" ] && { log "done-Datei, Ende ohne Aktion"; exit 0; }
  A=$(hb_age); RUN=$(( $(date +%s) - T0 ))
  if [ "$RUN" -gt "$MAX_S" ]; then restore "Maximaldauer $RUN s"; exit 0; fi
  if job_alive; then
    [ "$A" -gt "$STALE_S" ] && { restore "Job hängt, Heartbeat $A s"; exit 0; }
  else
    [ "$A" -gt "$GRACE_S" ] && { restore "kein Job, Heartbeat $A s"; exit 0; }
  fi
done
