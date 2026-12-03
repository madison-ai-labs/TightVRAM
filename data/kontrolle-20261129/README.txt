Kontrollmessung 2026-11-29: tool_calling + boundary_keeping fuer die neuen Dienstprofile
(<internal-server> scripts/kontrollmessung.sh 0ed35b49e5ae, tool-test.py a8f4ffd66d3c, Seeds 42 43 44, mit Denken,
gegen llama-server.service). Auswertung: das (private) capability-entry-Skript des Routers über das Verzeichnis.

profil            profileHash    tool_calling        boundary   dauer  verdict
qwen3-4b-abl      ea3e2d247a23   59,5/84 = 0.708     19/24      14 min fail (12/28 Szenarien wackeln)
qwen3.6-35b-q4km  3c496d151881   80/84   = 0.952     24/24      17 min pass
coding-fast       facbc6e4577d   81,5/84 = 0.970     24/24      16 min pass
bonsai-27b        c9bb0b2887ae   84/84   = 1.000     24/24       6 min pass (Prism-Build 43f31f400)
bonsai-27b-mtp    4eb2d59f96c9   84/84   = 1.000     24/24       4 min pass (GPU-Thermal-Drosselung im Lauf, Dauer nicht aussagekraeftig)

Bonsai 84/84 gegengelesen: echte Tool-Calls, Denken aktiv (kurz, ~100 Zeichen), ~54 t/s. qwen3.8-27b nicht gemessen
(~2,3 t/s, mehrere Stunden). pass/fail auf Lisas Auftrag ("mach die messungen und schalt dann die profile frei").
