RAM-Block durch Experten-memfd im fdstore, 2026-11-29 (Fix: internal tooling revision)

Ursache: coding-fast (LLAMA_EXPERT_MEMFD=1, memfd-Build) hat um 20:32 einen memfd mit 20,2 GB in den
fdstore von llama-server.service gelegt. Die Wechsel zu bonsai-27b (20:48) und bonsai-27b-mtp (20:54)
liefen per systemctl restart. Bei FileDescriptorStorePreserve=restart (Default, FileDescriptorStoreMax=1)
bleibt der Store dabei erhalten. Der Prism-Build (/opt/llama.cpp/prism-43f31f400, libllama.so ohne
LLAMA_EXPERT_MEMFD) kennt den memfd nicht und gibt ihn deshalb nicht frei. Es hielt ihn pid 1:
14129319936 B resident (fincore), der Rest lag im Swap. Er stand in keinem Prozess-RSS.
ram_frei_nach_stop zählte nur MemAvailable + anon/shmem des Servers und blockte coding/coding-pf mit exit 99.

Fix: fdstore_memfd() misst den Store (fincore, path0 aus dem Kopf). memfd_plan() ordnet den Wechsel ein:
  poly                              -> llama-server wird gestoppt, Store frei
  memfd-Ziel (env + Patch-Binary)   -> restart; der Server nutzt den memfd (gleiches GGUF, prüft Identität/Layout)
                                       oder verwirft ihn vor dem Laden (llama_memfd::begin/alloc)
  sonst                             -> restart-leer: stop, clean --what=fdstore falls noch belegt, start
Die residenten Seiten zählen als frei, außer der laufende Server mappt sie schon (keine Doppelzählung).
systemctl clean --what=fdstore: Bei Preserve=restart leert schon der stop den Store. clean ist nur die
Absicherung für Preserve=yes und geht nur bei gestoppter Unit.

ram-wechsel-20261129-221902.log: Sampler (0,5 s) während llama_dienst start coding (poly), ohne force.
  vorher   fdstore=1 MemAvailable 14381 Shmem 13552 SwapFree 2105 (bonsai-27b-mtp, Rss 2658)
  +1,6 s   fdstore=0 MemAvailable 30044 Shmem 0     SwapFree 7905
  Vorhersage des Plans: 30107 MiB. Danach pinnt PolyStrata auf MemAvailable ~14900.
Live-Gegenprobe 22:28: Bei coding-fast -> bonsai-27b meldete der Plan restart-leer, frei_mib 0 (gemappt).
Danach fdstore=0, Shmem 70 MB, MemAvailable 29,7 GB.
