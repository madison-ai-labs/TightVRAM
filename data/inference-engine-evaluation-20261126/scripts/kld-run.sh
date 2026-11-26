#!/usr/bin/env bash
# KLD-Parität auf demselben GGUF, ctx 512, 36 Chunks, Korpus kld-corpus.txt (sha256 a200ce43…).
# Basis = llama.cpp upstream 9c003a9 (-ncmoe 40, wie die Server). Danach: Rauschboden (up gegen up), hist gegen up, RustingStrata.
set -u
K=$HOME/src/iee/kld; mkdir -p $K; cd $K
M=/path/to/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf; F=$HOME/src/iee/bench/kld-corpus.txt
UP=$HOME/src/iee/llama.cpp-up/build/bin/llama-perplexity
HI=/opt/llama.cpp/b12156-45b6604b2/llama-perplexity
COMMON="-c 512 -b 512 --chunks 36 -ngl 99 -ncmoe 40 -fa on -t 10"
step=${1:-all}
if [[ $step == all || $step == base ]]; then
  echo "== base up $(date -Is)"; /usr/bin/time -f '%e s' $UP -m $M -f $F $COMMON --kl-divergence-base $K/up.kld > up-base.log 2>&1; tail -3 up-base.log; grep -E 'Final estimate' up-base.log
fi
if [[ $step == all || $step == llama ]]; then
  echo "== up vs up (Rauschboden) $(date -Is)"; $UP -m $M -f $F $COMMON --kl-divergence-base $K/up.kld --kl-divergence > up-vs-up.log 2>&1; sed -n '/KL divergence statistics/,$p' up-vs-up.log | head -30
  if [[ -x $HI ]]; then echo "== hist vs up $(date -Is)"; $HI -m $M -f $F $COMMON --kl-divergence-base $K/up.kld --kl-divergence > hist-vs-up.log 2>&1; sed -n '/KL divergence statistics/,$p' hist-vs-up.log | head -30; else echo "kein llama-perplexity im hist-Build"; fi
fi
if [[ $step == all || $step == rs ]]; then
  echo "== rs base $(date -Is)"; export XDG_CACHE_HOME=$HOME/src/iee/rs-cache-kld STRATA_NO_UPDATE_CHECK=1
  mkdir -p $XDG_CACHE_HOME/rusting_strata; cp -n $HOME/src/iee/rs-cache-smoke/rusting_strata/*.cubin $XDG_CACHE_HOME/rusting_strata/ 2>/dev/null
  /usr/bin/time -f '%e s' $HOME/src/iee/rustingstrata-target/release/rustingstrata perplexity --model $M --file $F --ctx-len 512 --chunks 36 --gpu --backend cuda --mtp 0 --kld-base $K/rs.kld > rs-base.log 2>&1; tail -6 rs-base.log
  echo "== up vs rs-basis $(date -Is)"; $UP -m $M -f $F $COMMON --kl-divergence-base $K/rs.kld --kl-divergence > up-vs-rs.log 2>&1; sed -n '/KL divergence statistics/,$p' up-vs-rs.log | head -30
  ~/src/iee/venv-poly/bin/python -I $HOME/src/iee/bench/kld_compare.py $K/up.kld $K/rs.kld --json > cmp-up-rs.json 2>&1; head -c 1500 cmp-up-rs.json; echo
fi
echo "== done $(date -Is)"; ls -la $K/*.kld; df -h ~ | tail -1
