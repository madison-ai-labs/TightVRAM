# Reproduktion

Alles auf the-box unter `~/src/iee/` (Skripte aus `scripts/` nach `~/src/iee/bench/` kopieren). Vorher: GPU-Claim, `llama("server", op="stop")`.

| Schritt | Befehl |
|---|---|
| Builds (gepinnt) | `bash bench/build-all.sh all`; PolyStrata danach mit gcc-13 neu: siehe `engine-compatibility.md` (cmake-Zeile mit `-DCMAKE_C_COMPILER=/usr/bin/gcc-13 -DCMAKE_CXX_COMPILER=/usr/bin/g++-13`) |
| PolyStrata venv + Tokenizer | `python3 -m venv venv-poly && venv-poly/bin/pip install <requirements.txt-Pins>`; `venv-poly/bin/python -I PolyStrata/terminal/tools/strata_tokenizer.py --gguf <GGUF> --out poly/tokenizer` (Pack liegt in `poly/tokenizer/tokenizer`) |
| Workloads | `python3 scripts/make_workload.py configurations` (im Repo) → `workload-a.jsonl` |
| Phase 0 | `gcc -O3 -march=native -fopenmp membw.c -o membw`; `nvcc -O2 -arch=sm_86 -ccbin g++-13 pcie_bw.cu -o pcie_bw`; `/opt/llama.cpp/b12156-45b6604b2/llama-bench -m <GGUF> -ngl 99 -ncmoe 40 -fa 1 -t 10 -b 4096 -ub 4096 -p 0 -n 128 -r 3` |
| Pilot | `bench/pilot.sh pilot4k "hist up rs poly" "chat,code,json,ctx4k" 3` |
| Phase A | `NONCE=1 bench/pilot.sh phaseA "poly rs up hist" "chat,code,json,ctx4k,ctx16k,ctx64k" 3`; Very-Long: `NONCE=1 WARM_IDS=chat bench/pilot.sh phaseA-long "hist up rs poly" ctx120k 2` |
| KLD | `bash bench/kld-run.sh all`; PolyStrata: Schleife aus `scripts/KLD-README.md` (36× `poly_logits_dump`), dann `poly_to_kldbase.py`, `llama-perplexity --kl-divergence` |
| tool-test | `bench/func.sh func "poly rs up hist" 42` |
| Ablationen | `bash bench/abl-poly.sh` (Kalibrierprofil + 9 Varianten); `bash bench/abl-up.sh` (Tuner + Cache-Varianten); `bash bench/night4-c1.sh` (Tail-Skip) |
| Auswertung | `python3 bench/summarize.py raw/<tag>/runs.jsonl`; `python3 bench/sampler_summary.py raw/<tag>/runs.jsonl`; `python3 bench/abl_table.py abl-poly <varianten>` |

Ports: 8090 llama.cpp, 8091 PolyStrata, 8092 RustingStrata, alle 127.0.0.1, ohne TLS/Key.
Korpus-Prüfsummen: KLD `a200ce433db8e784…` (sha256-Präfix), Kalibrierprofil PolyStrata `b4f4793953b0…`.
Modell: `707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450`; MTP-Variante `55983c5a75a1ab96…`.
