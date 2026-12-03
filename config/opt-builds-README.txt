### /opt/llama.cpp/b12156-45b6604b2-pf/README.txt
llama.cpp 45b6604b2 (b12156) + Prefetch-Port (thecodacus fable5/prefetch-experts 5e7f627, von Hand portiert),
nur ggml/src/ggml-backend.cpp, Patch: PATCH-prefetch-port.diff. Quelle: ~/src/llama.cpp-pf.
An nur mit GGML_SCHED_PREFETCH_EXPERTS=3 im Env, ohne Variable identisch zum Dienst-Build (gemessen 2026-11-25).
Messungen: the-box-Repo bench-data/prefill-ueberlappung-20261125/ubatch-und-prefetch.md
Rollback: sudo ln -sfn b12156-45b6604b2 /opt/llama.cpp/current && Dienst neu starten.

### /opt/llama.cpp/b12156-45b6604b2-pf-memfd/README.txt
llama.cpp 45b6604b2 (b12156) + Prefetch-Port (wie b12156-45b6604b2-pf) + memfd-Experten (Idee 1, 4K-memfd).
Patches: PATCH-prefetch-port.diff, PATCH-memfd.diff. Quelle: ~/src/llama.cpp-memfd.
memfd an nur mit LLAMA_EXPERT_MEMFD=1 + --load-mode dio + unter systemd (NOTIFY_SOCKET; Drop-in fdstore.conf:
FileDescriptorStoreMax=1, NotifyAccess=main). Ohne die Variable verhaelt sich der Build wie b12156-45b6604b2-pf.
Diagnose: LLAMA_EXPERT_MEMFD_VERIFY=full prueft beim Wiederherstellen jedes Byte gegen die GGUF (~8,4 s).
Messungen/Tests: the-box-Repo docs/idee-schnelleres-laden.md, bench-data/schnelleres-laden-20261126/.
Rollback: sudo ln -sfn b12156-45b6604b2-pf /opt/llama.cpp/current && Dienst neu starten
          (Drop-in und Env-Variable koennen bleiben, der alte Build ignoriert sie).

### /opt/llama.cpp/prism-43f31f400/README.txt
PrismML-Fork von llama.cpp (github.com/PrismML-Eng/llama.cpp, Branch prism) @ 43f31f400 (2026-11-26).
Nur fuer Ternary-Bonsai (Tensortyp PTQ1_0 = 143, Prism-privat; der Dienst-Build kennt nur bis Q1_0 = 41).
Quelle/Build: ~/src/llama.cpp-prism/build (Release, CUDA sm_86, shared). Kopiert am 2026-11-29, RUNPATH per patchelf auf $ORIGIN.
Genutzt per LLAMA_BIN=/opt/llama.cpp/prism-43f31f400/llama-server im Profil-env (/usr/local/bin/llama-server-exec),
current zeigt weiter auf den Dienst-Build. Kein memfd/Prefetch-Patch.

