#!/bin/bash
# Kontrollmessung für ein `rebound` (Gegenprüfung 2.2, D24): tool-test.py gegen den laufenden Dienst
# llama-server.service, also gegen genau die Profildatei, an die <internal-project> die Fähigkeit bindet. Nicht gegen
# einen von Hand gestarteten Server wie heretic-lauf.sh am 2026-11-09.
#
# Läuft auf the-box. Vorher: Profil über den MCP laden (llama('server', op='switch', …)), die Karte claimen,
# dafür sorgen, dass sonst niemand den Slot braucht (die Läufe warten sonst, das Ergebnis bleibt gültig,
# nur die Dauer nicht).
#
#   kontrollmessung.sh <profil> <profileHash-Präfix> <ausgabe-verzeichnis> "<seeds>"
#   TOOL_TEST=~/bench/heretic/tool-test.py PORT=8080 NO_THINK=1 kontrollmessung.sh …
#   ENGINE=poly kontrollmessung.sh coding <configHash-Präfix> …   gegen poly-server.service; der Hash ist dann
#   der von $ETC/poly/<profil>.json (configHash der Variante poly), nicht der der .env.
#
# Seit 2026-11-14 spricht llama-server nur TLS. Liegt $ETC/tls/ca.crt, laufen stand() und tool-test.py über
# https://localhost mit SSL_CERT_FILE auf diese CA. tool-test.py bleibt unverändert (urllib nimmt SSL_CERT_FILE).
# Die CA vom 2026-11-17 besteht die strikte Prüfung von Python 3.14, eine Brücke braucht es nicht mehr.
#
# Vor und nach jedem Seed: aktives Profil, SHA-256 der Profildatei, PID und Startzeit des Dienstes. Ändert
# sich etwas, bricht das Skript ab, und meta.json sagt `fertig: false`. Am Mac macht
# das (private) capability-entry-Skript des Routers macht daraus den Eintrag für profiles.toml, ohne Urteil.
set -euo pipefail
PROFIL=${1:?profil}; HASH=${2:?profileHash-Präfix}; OUT=${3:?ausgabe-verzeichnis}; SEEDS=${4:?seeds}
TOOL_TEST=${TOOL_TEST:-$HOME/bench/heretic/tool-test.py}
PORT=${PORT:-8080}
THINK_FLAG=(); THINK=true
if [[ -n "${NO_THINK:-}" ]]; then THINK_FLAG=(--no-think); THINK=false; fi
ETC=/etc/llama-server
ENGINE=${ENGINE:-llama}
case $ENGINE in
  llama) UNIT=llama-server.service; BINDUNG=$ETC/profiles/$PROFIL.env ;;
  poly)  UNIT=poly-server.service;  BINDUNG=$ETC/poly/$PROFIL.json ;;
  *) echo "ENGINE: llama oder poly" >&2; exit 2 ;;
esac
CA=$ETC/tls/ca.crt
if [[ -f "$CA" ]]; then
  BASIS="https://localhost:$PORT"; CURL_TLS=(--cacert "$CA"); export SSL_CERT_FILE=$CA
else
  BASIS="http://127.0.0.1:$PORT"; CURL_TLS=()
fi
MESS_URL=$BASIS

[[ "$HASH" =~ ^[0-9a-f]{12,64}$ ]] || { echo "profileHash-Präfix: 12 bis 64 Hex" >&2; exit 2; }
[[ -f "$TOOL_TEST" ]] || { echo "kein tool-test.py unter $TOOL_TEST" >&2; exit 2; }
if [[ -e "$OUT" ]] && [[ -n "$(ls -A "$OUT")" ]]; then echo "$OUT ist nicht leer" >&2; exit 2; fi
mkdir -p "$OUT"
log() { echo "$(date -Is) $*" | tee -a "$OUT/ablauf.log"; }

# Ein Stand als eine Zeile: profil hash pid seit alias
stand() {
  local aktiv hash pid seit alias
  aktiv=$(basename "$(readlink "$ETC/active.env")" .env)
  hash=$(sha256sum "$BINDUNG" | cut -d' ' -f1)
  pid=$(systemctl show "$UNIT" -p MainPID --value)
  seit=$(systemctl show "$UNIT" -p ActiveEnterTimestamp --value | tr ' ' '_')
  alias=$(curl -sf -H "Authorization: Bearer $(head -1 "$ETC/api-keys")" "${CURL_TLS[@]}" "$BASIS/v1/models" \
    | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])' || echo "-")
  echo "$aktiv $hash $pid $seit $alias"
}

meta() { # fertig grund
  STAND_VORHER="$VORHER" STAND_NACHHER="${NACHHER:-}" FERTIG=$1 GRUND=$2 PROFIL="$PROFIL" HASH="$HASH" ENGINE="$ENGINE" UNIT="$UNIT" \
  SEEDS="$SEEDS" THINK="$THINK" PORT="$PORT" BUILD="$BUILD" EXE="$EXE" START="$START" \
  TT_SHA=$(sha256sum "$TOOL_TEST" | cut -d' ' -f1) TT_PATH="$TOOL_TEST" python3 -I - > "$OUT/meta.json.tmp" <<'PY'
import json, os, datetime
def stand(s):
    if not s: return None
    a = s.split()
    return {"profil": a[0], "profile_hash": a[1], "pid": int(a[2]), "seit": a[3].replace("_", " "), "alias": a[4]}
e = os.environ
print(json.dumps({
    "art": "kontrollmessung", "werkzeug": "tool-test.py", "tool_test_sha256": e["TT_SHA"], "tool_test": e["TT_PATH"],
    "profil": e["PROFIL"], "engine": e["ENGINE"], "against": e["UNIT"], "profile_hash_erwartet": e["HASH"], "seeds": [int(s) for s in e["SEEDS"].split()],
    "think": e["THINK"] == "true", "port": int(e["PORT"]), "build": e["BUILD"], "exe": e["EXE"],
    "beginn": e["START"], "ende": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
    "vorher": stand(e["STAND_VORHER"]), "nachher": stand(e["STAND_NACHHER"]),
    "fertig": e["FERTIG"] == "true", "grund": e["GRUND"] or None,
}, indent=2, ensure_ascii=False))
PY
  mv "$OUT/meta.json.tmp" "$OUT/meta.json"
}

START=$(date -Is)
VORHER=$(stand)
read -r AKTIV IST PID _ ALIAS <<< "$VORHER"
EXE=$(readlink "/proc/$PID/exe" || echo "?")
if [[ $ENGINE == poly ]]; then
  BUILD="PolyStrata $(git -C "$HOME/src/iee/PolyStrata" rev-parse --short HEAD 2>/dev/null || echo ?)"
else
  BUILD=$("$EXE" --version 2>&1 | grep -m1 -i version || echo "?")
fi
log "vorher: $VORHER"
log "build: $BUILD ($EXE)"
log "tool-test.py über $MESS_URL"
fail() { NACHHER=$(stand); log "ABBRUCH: $1"; meta false "$1"; exit 1; }
[[ "$AKTIV" == "$PROFIL" ]] || fail "aktives Profil ist $AKTIV, nicht $PROFIL"
[[ "$IST" == "$HASH"* ]] || fail "Profildatei hat $IST, erwartet $HASH"
[[ "$PID" != 0 ]] || fail "Dienst läuft nicht"
[[ "$ALIAS" != "-" ]] || fail "llama-server antwortet nicht auf /v1/models"

for s in $SEEDS; do
  log "seed $s beginnt"
  python3 -I "$TOOL_TEST" --url "$MESS_URL" --label "$PROFIL" --seed "$s" \
    --out "$OUT/$PROFIL.jsonl" "${THINK_FLAG[@]}" >> "$OUT/$PROFIL.txt" 2>&1 || fail "tool-test.py seed $s mit Fehler"
  JETZT=$(stand)
  log "seed $s fertig: $JETZT"
  [[ "$JETZT" == "$VORHER" ]] || fail "Stand hat sich während seed $s geändert: $JETZT"
done
NACHHER=$(stand)
meta true ""
log FERTIG
