#!/usr/bin/env bash
# Phase G: (a) Poly One-Shot ohne Python (H4c): strata-poly mit den Server-Argumenten, --tokens Chat-Prompt, --max-new 64 / 576,
#          Δwall / 512 = Decode ms/Token ohne Server.  (b) RS kausale Probe: STRATA_TEST_WORKER_DELAY 0/1/2 ms, STRATA_VK_PROF.
set -u
cd ~/src/iee; O=~/src/iee/raw/phaseG/probe; mkdir -p $O
unset CUDA_INJECTION64_PATH CUPTI_OUT CUPTI_CTL CUPTI_KINDS
ids=$(cat raw/phaseG/poly-chat-ids.txt)
for rep in 1 2; do for n in 64 576; do
  cp raw/profile-calib.txt poly/profile-g-oneshot.txt
  t0=$(date +%s.%N)
  (cd PolyStrata/terminal && STRATA_ROUTE_TAIL_SKIP=0 ../build/strata-poly --model ~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf --max-context 8192 --kv fp16 \
    --vram-reserve-mib 512 --expert-profile ~/src/iee/poly/profile-g-oneshot.txt --tail-skip 0 --skip-weight 0 --route-top 0 --cache-bias 0 \
    --window 1 --lookup 0 --no-draft --tokens "$ids" --max-new $n) > $O/poly-oneshot-n$n-r$rep.out 2> $O/poly-oneshot-n$n-r$rep.err
  t1=$(date +%s.%N); echo "poly n=$n rep=$rep wall=$(echo "$t1 - $t0" | bc) exit=$?" | tee -a $O/poly-oneshot.txt
done; done
for d in 0 2 1; do
  if [[ $d == 0 ]]; then unset STRATA_TEST_WORKER_DELAY; else export STRATA_TEST_WORKER_DELAY=$d; fi
  bench/phaseg-run.sh rs 8192 none chat 3 g-rs-P1-delay$d bench/workload-a.jsonl
done
unset STRATA_TEST_WORKER_DELAY
STRATA_VK_PROF=1 bench/phaseg-run.sh rs 8192 none chat 1 g-rs-P1-vkprof bench/workload-a.jsonl
echo PROBE-DONE
