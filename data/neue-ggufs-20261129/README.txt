Neue GGUFs -> Dienstprofile, 2026-11-29

Ablauf: Dienst coding (poly) -> coding-pf (llama-Engine; das Agent-Einmessen erkennt den poly-server
nicht als Dienst und blockiert mit "fremder-server") -> 2x POST /v1/profiles/calibrate ueber
~/.the-box/agent.sock -> GPU-Fenster 20261129-145127-58a9 fuer Handmessung 27B (mess-27b.sh, mess-27b.out,
27b-ngl*.log) -> learn_vram fuer qwen3.8-27b (Box.learn_vram, Prozess 7022 MiB) -> zurueck auf coding (health ok).

qwen3-4b-abl       Job 20261129-144925-1e4868  ctx 10240 ub 4096, Spitze 6481 (Prozess 6440), pp 5262, tg 69.1
                   40k/30k uebersprungen (KV f16 voll, 36 Layer), 20k OOM/zu knapp
qwen3.6-35b-q4km   Job 20261129-145010-48a570  ctx 131072 ub 4096 ncmoe 40, Spitze 6363 (Prozess 6320), pp 1217, tg 37.5
qwen3.8-27b        Hand: ngl 22 ctx 32768 ub 1024, Spitze 7063 (Prozess 7022), pp 435, tg 2.31
                   ngl 24: 236 MiB frei (zu knapp), 26/28: OOM beim Start

Nicht ladbar mit dem Dienst-Binary b12156-45b6604b2-pf-memfd:
- Inkling-2-Mini (arch inkling2_loop): fehlt in src/llama-arch.cpp @45b6604b2. Vorhanden in
  ~/src/llama.cpp-inkling @403044822 (gebaut, nicht installiert).
- Ternary-Bonsai-2.5-27B (arch qwen35, Tensortyp 143 = GGML_TYPE_PTQ1_0, "Prism-private ternary"):
  ggml @45b6604b2 kennt nur bis Q1_0=41. Vorhanden in ~/src/llama.cpp-prism @43f31f400 (PrismML-Eng, gebaut).

--- Bonsai (zweiter Agent, 15:05-15:15) ---
Prism-Build installiert: /opt/llama.cpp/prism-43f31f400 (Kopie aus ~/src/llama.cpp-prism/build/bin, patchelf RUNPATH $ORIGIN,
root:root, README.txt). current unveraendert (b12156-45b6604b2-pf-memfd).
Binary pro Profil: LLAMA_BIN=... im Profil-env; Unit ExecStart=/usr/local/bin/llama-server-exec (exec "${LLAMA_BIN:-/opt/llama.cpp/current/llama-server}" "$@"),
SyslogIdentifier=llama-server. Alte Unit: /etc/systemd/system/llama-server.service.vor-llama-bin-20261129.
args_key aller alten Profile vor/nach identisch (argv[1:] unveraendert). coding-pf unter neuer Unit getestet: memfd FDSTORE=1 ok.
Handmessung GPU-Fenster 20261129-150958-cc1a (mess-bonsai.sh, mess-bonsai.out, bonsai-*.log), learn_vram mit Prozess-MiB:
bonsai-27b      ctx 16384 ub 512, Spitze 7049 (Prozess 7008), pp ~910 t/s, tg ~56 t/s; 24k 270 MiB frei, 32k OOM
bonsai-27b-mtp  ctx 12288 ub 128 draft-mtp, Spitze 7289 (Prozess 7248), pp ~810, tg ~101 (Code, 150/210) / ~70 (Text, 42/100); 16k 280 frei, 24k OOM
Beide ueber llama_dienst gestartet: health ok, exe = prism-Build. Danach coding (poly) zurueck, health ok.
