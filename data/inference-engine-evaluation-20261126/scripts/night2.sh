#!/usr/bin/env bash
# Kette nach Phase A: (1) Very-Long ~122K (ctx120k) alle Engines + upstream-Wiederholung (ABBA-Kontrolle),
# (2) funktionale Qualität tool-test für alle Engines (Seed 42).
set -u
cd $HOME/src/iee
NONCE=1 WARM_IDS=chat bench/pilot.sh phaseA-long "hist up rs poly" "ctx120k" 2
NONCE=1 bench/pilot.sh phaseA-uprepeat "up" "chat,code,json,ctx4k,ctx16k" 3
bench/func.sh func "poly rs up hist" 42
echo "=== night2 done $(date -Is)"
