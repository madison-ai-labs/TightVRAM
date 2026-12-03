#!/usr/bin/env bash
# Phase G G1–G3: je Engine und Punkt vier frische Blöcke: none(3) gpu(3) full(2) none(2). Reihenfolge Engines abwechselnd.
set -u
cd ~/src/iee
R=bench/phaseg-run.sh
for pt in P1 P2; do
  if [[ $pt == P1 ]]; then ctx=8192; ids=chat,code; wl=bench/workload-a.jsonl
  else ctx=32768; ids=doku-deutsch; wl=bench/workload-trace.jsonl; fi
  for eng in rs poly; do
    $R $eng $ctx none $ids 3 g-$eng-$pt-none1 $wl
    $R $eng $ctx gpu  $ids 3 g-$eng-$pt-gpu   $wl
    $R $eng $ctx full $ids 2 g-$eng-$pt-full  $wl
    $R $eng $ctx none $ids 2 g-$eng-$pt-none2 $wl
  done
done
echo BATCH-DONE
