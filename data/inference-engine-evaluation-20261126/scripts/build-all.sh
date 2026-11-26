#!/usr/bin/env bash
# Baut die drei Kandidaten isoliert unter ~/src/iee/ auf der Testmaschine. Kein sudo, keine globalen Änderungen.
# Gepinnte Commits (Stand 2026-11-26 01:00):
#   llama.cpp upstream   9c003a97ab34a69cc49243f9b02014038205ffae
#   PolyStrata           d62dfacbe185dfbb447e79c5fb1091ae189afc64 (v0.2.20-poly.5)
#   RustingStrata        e3a7e43fc454d70fb9f124164fc53f7250d54508
# Aufruf: bash build-all.sh [up|poly|rust|all]
set -uo pipefail
IEE=$HOME/src/iee; mkdir -p $IEE/logs; cd $IEE
what=${1:-all}
J=8

clone() { # dir url sha
  [ -d "$1/.git" ] || git clone -q "$2" "$1"
  git -C "$1" fetch -q origin "$3" 2>/dev/null || true
  git -C "$1" checkout -q --detach "$3" && git -C "$1" log -1 --format='%H %ci'
}

if [[ $what == up || $what == all ]]; then
  echo "=== llama.cpp upstream $(date -Is)"
  clone llama.cpp-up https://github.com/ggml-org/llama.cpp 9c003a97ab34a69cc49243f9b02014038205ffae
  cmake -S llama.cpp-up -B llama.cpp-up/build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DGGML_NATIVE=ON \
    -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF > logs/up-cmake.log 2>&1 \
    || { echo "cmake FAIL"; tail -30 logs/up-cmake.log; }
  /usr/bin/time -v cmake --build llama.cpp-up/build -j$J --target llama-server llama-bench llama-perplexity llama-cli > logs/up-build.log 2>&1 \
    && echo "up OK" || { echo "up FAIL"; tail -40 logs/up-build.log; }
  grep -E 'Elapsed|Maximum resident' logs/up-build.log
fi

if [[ $what == poly || $what == all ]]; then
  echo "=== PolyStrata $(date -Is)"
  clone PolyStrata https://github.com/simplexai-labs/PolyStrata d62dfacbe185dfbb447e79c5fb1091ae189afc64
  # setup.sh/setup.py NICHT ausführen (sudo apt, fremdes APT-Repo). Direkt cmake, ohne Ninja (nicht installiert).
  cmake -G "Unix Makefiles" -S PolyStrata/engine -B PolyStrata/build -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_POLY=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=/usr/bin/nvcc -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-13 \
    -DSTRATA_PORTABLE=OFF -DGGML_CCACHE=OFF > logs/poly-cmake.log 2>&1 || { echo "cmake FAIL"; tail -40 logs/poly-cmake.log; }
  /usr/bin/time -v cmake --build PolyStrata/build -j$J --target strata-poly poly_logits_dump > logs/poly-build.log 2>&1 \
    && echo "poly OK" || { echo "poly FAIL"; grep -m20 -E 'error|Error' logs/poly-build.log; tail -20 logs/poly-build.log; }
  grep -E 'Elapsed|Maximum resident' logs/poly-build.log
fi

if [[ $what == rust || $what == all ]]; then
  echo "=== RustingStrata $(date -Is)"
  export RUSTUP_HOME=$IEE/rustup CARGO_HOME=$IEE/cargo
  if [ ! -x $CARGO_HOME/bin/cargo ]; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o $IEE/logs/rustup-init.sh
    sha256sum $IEE/logs/rustup-init.sh
    sh $IEE/logs/rustup-init.sh -y --profile minimal --no-modify-path > logs/rustup.log 2>&1 || { echo rustup FAIL; tail logs/rustup.log; }
  fi
  export PATH=$CARGO_HOME/bin:$PATH; rustc --version; cargo --version
  clone RustingStrata https://github.com/RustingStudio/RustingStrata e3a7e43fc454d70fb9f124164fc53f7250d54508
  (cd RustingStrata && CARGO_TARGET_DIR=$IEE/rustingstrata-target CARGO_PROFILE_RELEASE_DEBUG=0 \
     /usr/bin/time -v cargo build --release --locked -j $J) > logs/rust-build.log 2>&1 \
    && echo "rust OK" || { echo "rust FAIL"; grep -m20 -E '^error' logs/rust-build.log; tail -20 logs/rust-build.log; }
  grep -E 'Elapsed|Maximum resident' logs/rust-build.log
fi
echo "=== done $(date -Is)"
