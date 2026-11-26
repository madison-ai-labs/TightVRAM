#!/bin/bash
# Vision-Probe nach Sampling-Deploy: P2-Transkription 1280.jpg je Typ, 2 Durchgaenge, Server-Sampling (kein temperature).
set -euo pipefail
cd ~/bench/vision-sampling-2026-11-26
export REQUESTS_CA_BUNDLE=/etc/llama-server/tls/ca.crt
sha256sum /etc/llama-server/profiles/coding.env > raw/profil-vorher.txt
P=leiter-1280.jpg,code-1280.jpg,tabelle-1280.jpg,fehler-1280.jpg,webseite-1280.jpg,diagramm-1280.jpg
python3 -I scripts/p2_quality.py sampling-card "$P" p2_quality.jsonl
python3 -I scripts/p2_quality.py sampling-card "$P" p2_quality.jsonl
sha256sum /etc/llama-server/profiles/coding.env > raw/profil-nachher.txt
diff raw/profil-vorher.txt raw/profil-nachher.txt && echo profil-unveraendert
