#!/bin/sh
# RAM-Bandbreite auf the-box. Ausgabe: eine Zeile pro Messung, Rohlogs in $OUT.
# usage: ram-bench.sh <label>   (z.B. xmp-off / xmp-on)
set -eu
L=${1:?label}
OUT=~/bench/$L; mkdir -p "$OUT"
{
  echo "# $(date -Is) $L"
  sudo -n dmidecode -t memory | grep -E "Configured Memory Speed|Configured Voltage" | sort | uniq -c
} > "$OUT/ram-meta.txt"
# mbw: 4 GiB Puffer, 5 Läufe, MEMCPY + MCBLOCK
mbw -q -n 5 -t0 4096 > "$OUT/mbw-memcpy.txt"
mbw -q -n 5 -t2 -b 1048576 4096 > "$OUT/mbw-mcblock.txt"
# STREAM-artig (stream.c, OpenMP, 3x1 GiB). sysbench memory ist hier unbrauchbar:
# misst mit 1M-Blöcken L2/L3 und meldet selbst mit 256M-Blöcken >100 GB/s.
for t in 1 10 20; do OMP_NUM_THREADS=$t OMP_PROC_BIND=spread ~/bench/scripts/stream; done > "$OUT/stream.txt"
grep AVG "$OUT"/mbw-*.txt
cat "$OUT/stream.txt"
