# Idee: schnelleres Laden bei `dio` (notiert 2026-11-26, Idee 1 umgesetzt, negativ getestet und deployt 2026-11-26)

Ladezeiten heute: `auto` 1,8 s warm / 8,3 s kalt, `dio` 14 s, `coding-pf` 15,3 s.
20,8 GB in 14 s sind ~1,5 GB/s, die 970 EVO Plus kann sequenziell ~3,4 GB/s. Die erste Vermutung („die Pipeline bremst,
nicht die Platte") stimmt nur halb: das Lesen selbst läuft schon mit Plattentempo, die verlorene Zeit steckt in
`cudaHostAlloc` (Schritt 0).

## Ladepfad heute (gelesen in `45b6604b2`)

Experten im `CUDA_Host`-Puffer, pro Tensor, ein Thread, streng nacheinander:

1. `cudaHostAlloc` für den ganzen ~20-GB-Puffer (`ggml_backend_alloc_ctx_tensors_from_buft`, `src/llama-model.cpp:2053`)
2. `CUDA_Host` zählt als Host-Puffer, also `file->read_raw(cur->data, n)` (`src/llama-model-loader.cpp:~1755`), mit O_DIRECT
   `read_aligned_chunk` (`src/llama-mmap.cpp:320–354`): je Tensor ein frischer `posix_memalign`-Bounce-Puffer
   (≤ `LLAMA_DIRECT_IO_BUFFER_SIZE` = 64 MiB, glibc legt ihn per `mmap` an → frische Page Faults beim ersten Read),
   O_DIRECT-Read in 64-MiB-Stücken, je Stück `memcpy` in den gepinnten Puffer.
   (Korrektur 2026-11-26: die erste Fassung nannte den `read_buf`/`tensor_set`-Pfad bei `:1815–1840`; der gilt nur für
   Nicht-Host-Puffer ohne Async-Upload.)

Lesen und Kopieren überlappen nicht. Welcher Schritt wie viel kostet: Schritt 0.

## Schritt 0: gemessen (2026-11-26)

Instrumentierter Build (`45b6604b2` + LOADPROF, Patch und Rohdaten in `bench-data/schnelleres-laden-20261126/`),
Profil-Argumente wie `coding` mit `--load-mode dio`, 3 Läufe im GPU-Fenster, Streuung < 0,3 s:

| Anteil | Zeit | Rate |
|---|---|---|
| `cudaHostAlloc` 20,21 GB (`CUDA_Host`) | 4,6–4,9 s | ~4,2 GB/s |
| GPU-Teil `load_all_data` (CUDA0, 2,14 GB) | 0,8 s | |
| dio-host: O_DIRECT-Read (121 Tensoren, 373 Stücke) | 6,0 s | **3,37 GB/s = Plattentempo** |
| dio-host: `memcpy` Bounce → gepinnt | 1,3–1,4 s | ~15 GB/s |
| dio-host: Bounce-Puffer freigeben | 0,25 s | |
| Rest (Prozessstart, CUDA-Init, Warmup, Slots) | ~1,2 s | |
| **bis `/health`** | **14,2–14,5 s** | Dienst-Binary: 14,2 s, gleich |

- Das Lesen ist nicht der Hebel: es läuft bereits mit der vollen Plattenrate. O_DIRECT umgeht den Page-Cache, dio ist
  also bei jedem Start ein Kaltstart; „warm" gibt es bei dio nicht.
- Kopieren + Freigeben kosten zusammen ~1,6 s. Mehr kann Idee 2 (Read/Copy überlappen oder direkt in den Puffer lesen)
  nicht holen: 14,3 → ~12,7 s, nicht ~7–8 s wie geschätzt.
- `cudaHostAlloc` ist mit ~4,7 s der größte Einzelposten, ein Drittel der Ladezeit: Seiten anfordern, nullen und pinnen
  bei 4K-Seiten.
- `posix_memalign` für den Bounce-Puffer kostet nichts (1 ms über alle 121 Aufrufe).
- Erster Lauf ohne Ergebnis: `LLAMA_LOG_INFO` aus der Lib erscheint im `llama-server`-Log nicht, auch die üblichen
  `load_tensors`-Zeilen fehlen. Deshalb schreibt LOADPROF per `fprintf(stderr)`.

## Ideen, nach erwartetem Nutzen

1. **Gepinnte Gewichte über den Neustart retten (Favorit).** Experten in ein `memfd` (mit `MFD_HUGETLB`), FD in den
   systemd-FD-Store (`FileDescriptorStoreMax=`), beim Start per `LISTEN_FDS` zurück, `mmap` + `cudaHostRegister`.
   Kein Plattenzugriff, kein `memcpy`. Erwartung: Neustart in wenigen Sekunden, auch der Wechsel `coding-pf` ↔ `coding-fast`
   (gleiche Gewichte). RAM-Preis wie `dio`, aber die 20 GB bleiben auch bei gestopptem Dienst gebunden → Weg zum gezielten Freigeben nötig.
   Machbarkeit mittel: shmem darf langfristig gepinnt werden (die Kernel-Sperre betrifft Datei-Mappings), ob der NVIDIA-Treiber auf
   Kernel 7.0 mitspielt, zeigt ein Test. Anknüpfung im Loader: `buffer_from_host_ptr` (nutzt heute der mmap-Pfad).
2. **Kaltstart auf Plattentempo.** Direkt in den gepinnten Puffer lesen (ausgerichtete Spanne, Ränder nachschieben, weil die
   Datei-Offsets nicht auf 4K liegen) oder Reader/Copier in zwei Threads mit Doppelpuffer, wie der GPU-Upload-Pfad direkt
   darüber (4 Staging-Puffer + Events). Erwartung ~14 → ~7–8 s, Sicherheit mittel, hängt an Schritt 0.
3. **Hugepages für den `CUDA_Host`-Puffer.** 20 GiB = ~5 Mio. 4K-Seiten gegen 10 000 2-MB-Seiten beim Anfordern/Nullen/Pinnen.
   Für tg kein Gewinn (dio-Gewinn kommt nicht vom TLB, siehe BENCHMARKS.md). Passt zu Idee 1.
4. **`cudaHostRegister` auf den Page-Cache der GGUF** (thecodacus `GGML_CUDA_REGISTER_HOST`). Hätte den warmen mmap-Start
   und die dio-Upload-Rate, weil der Page-Cache selbst der gepinnte Speicher ist. Machbarkeit niedrig (Forenberichte:
   `cudaErrorInvalidValue` bei Datei-Mappings, neuere Kernel beschränken Langzeit-Pins auf Datei-Seiten). Test kostet ~10 Zeilen, mitnehmen.

## Machbarkeitstest für 1, 3 und 4 (2026-11-26)

`reg.cu` (in `bench-data/schnelleres-laden-20261126/scripts/`), 4,29 GB je Fall, `nr_hugepages=2048` und
`shmem_enabled=advise` nur für den Test (danach wiederhergestellt: 0 / `never`). „fill" = je 4K ein Byte schreiben, also
Page Faults + Nullen durch den Kernel. Hochrechnung auf 20,21 GB linear (passt: `cudaHostAlloc` 1,01 s × 4,71 = 4,77 s,
gemessen 4,6–4,9 s).

| Fall | fill | register | H2D | ≙ 20,21 GB |
|---|---|---|---|---|
| `cudaHostAlloc` (heute) | – | 1,012 s (alloc) | 12,38 GB/s | 4,8 s |
| memfd 4K | 1,228 s | 0,184 s | 12,43 GB/s | 6,7 s |
| memfd + `MADV_HUGEPAGE` | 1,180 s | 0,075 s | 12,58 GB/s | 5,9 s |
| **memfd `MFD_HUGETLB`** | **0,145 s** | **0,070 s** | **12,60 GB/s** | **1,0 s** |
| memfd hugetlb, neu gemappt (simulierter Neustart) | – | 0,048 s | 12,59 GB/s | **0,23 s** |
| GGUF-mmap, `cudaHostRegisterReadOnly` | – | FAIL `operation not supported` | | |
| GGUF-mmap, `cudaHostRegisterDefault` | – | FAIL `invalid argument` | | |

- **Idee 4 ist tot**: Kernel 7.0 / Treiber 595 lehnen das Registrieren des Datei-Mappings mit beiden Flags ab.
- **Idee 1 geht**: memfd-Speicher lässt sich registrieren, neu mappen und wieder registrieren, mit voller H2D-Rate
  (12,6 GB/s, sogar etwas über `cudaHostAlloc`). Für tg also kein Nachteil. Nicht getestet: der FD-Store von systemd
  selbst (`FileDescriptorStoreMax=`, `LISTEN_FDS`); das ist Standardmechanik, kein CUDA-Risiko.
- **Idee 3 lohnt nur als hugetlb**: THP auf shmem bringt beim Anlegen nichts (fill 1,18 gegen 1,23 s;
  `ShmemPmdMapped` stand nach dem Test auf 0, ob THP überhaupt griff, ist offen). Mit `MFD_HUGETLB` kosten Anlegen und
  Registrieren für 20 GB ~1,0 s statt 4,8 s.
- Preis von hugetlb: ~9 640 Hugepages à 2 MiB (20,2 GB; die erste Fassung nannte ~10 300) müssen reserviert sein. Zur Laufzeit klappt das nur, solange der RAM
  nicht fragmentiert ist; reserviert man sie dauerhaft (Bootparameter), fehlen sie auch bei gestopptem Dienst dem System.

### Was das für die Ladezeit heißt (Schätzung aus den Anteilen)

| Variante | Neustart |
|---|---|
| heute | 14,3 s |
| Idee 2 (Copy überlappen) | ~12,7 s |
| Idee 3 (hugetlb statt `cudaHostAlloc`, Rest wie heute) | ~10,5 s |
| 2 + 3 | ~8,9 s |
| **Idee 1 (hugetlb-memfd im FD-Store, Neustart ohne Platte)** | **~2,3 s** (0,23 Register + 0,8 GPU-Teil + 1,2 Rest) |
| Idee 1, erster Start nach Boot | ~10,5 s (wie Idee 3, plus Lesen in den memfd) |

Empfehlung: Idee 1 mit `MFD_HUGETLB` umsetzen, Idee 2 nicht. Idee 1 deckt den Wechsel `coding-pf` ↔ `coding-fast`
und jeden Dienst-Neustart ab. Idee 2 holt höchstens 1,6 s und braucht dafür Eingriffe in den Loader.
Die beiden offenen Punkte (Hugepages zur Laufzeit, Freigabe des memfd) sind im nächsten Abschnitt geklärt; dabei kam
heraus, dass hugetlb bei voller Größe nicht registrierbar ist. **Empfehlung neu: Idee 1 mit 4K-memfd.**

## Nachtest: Hugepages zur Laufzeit, Registrieren in voller Größe, Freigabe (2026-11-26 nachmittags)

`hp.cu` (scripts/), Rohdaten `raw/hp*-1126-*.txt`, Trace `raw/bt.txt`. Fünf `gpu_fenster`, heretic danach wieder da,
`nr_hugepages`/`nr_overcommit_hugepages` danach 0/0.

**Hugepages zur Laufzeit: gehen, ohne Daueraufwand.** Mit `nr_hugepages=0` und `nr_overcommit_hugepages=9700` holt
sich der memfd seine 9 637 Seiten als Surplus-Seiten erst beim `mmap` (dort reserviert der Kernel, ein Mangel zeigt sich als
sauberes `ENOMEM`, kein SIGBUS beim Zugriff). Dauer 1,47 s direkt nach dem Stopp von heretic (21 GB Page-Cache musste
weichen), 0,86–0,93 s bei leerem RAM; fill 0,70 s. Nach `close()` sind sie sofort zurück (`HugePages_Surp` 0,
MemFree +19,7 GB). Kein Pool, der bei gestopptem Dienst RAM bindet.

**Aber: 20,21 GB hugetlb lassen sich nicht registrieren.** `cudaHostRegister` → `invalid argument`, dmesg
`Cannot map memory with base addr … size of 0x4b4a00 pages` (das ist der IO-Memory-Rückfallpfad in
`nvidia/os-mlock.c:150`, nicht die Ursache).

| hugetlb-memfd | Ergebnis |
|---|---|
| 4,29 / 8 / 12 / 16 / 17 / 18 GB, ein Stück | geht, register 0,3–0,8 s, H2D 12,5 GB/s |
| 20,21 GB, ein Stück (Pool 9700 oder Surplus 9700/11500/14000) | FAIL |
| 20,21 GB in 4-GiB-Stücken | FAIL am 4. Stück; in 8-GiB-Stücken FAIL am 3. |
| **4K-memfd 20,21 GB, ein Stück** | **geht**, fill 5,66 s, register 1,22 s, H2D 12,40 GB/s |
| 4K-memfd in 4-GiB-Stücken | registriert, aber `cudaMemcpy` über eine Stückgrenze → `invalid argument` |

bpftrace: `pin_user_pages(4 934 144 Seiten, FOLL_WRITE|FOLL_LONGTERM)` → `__gup_longterm_locked` → **−12 (ENOMEM)**,
`os_lock_user_pages` gibt auf (Status 0x1e). Bei 18 GB (4 395 008 Seiten) kommt der volle Wert zurück. Der Treiber
(`os-mlock.c:216`) stückelt nur bei alten Kerneln und nur ohne Erfolg; hier bringt Stückeln nichts, siehe Tabelle.

Ursache, wahrscheinlich, nicht belegt: `/proc/pagetypeinfo` zeigt 1 901 Pageblöcke (3,7 GiB) vom Typ CMA, obwohl
`CmaTotal` 0 ist (`CmaFree` 2,7 GB, kein `cma=` in der Kommandozeile, `CONFIG_CMA_SIZE_MBYTES=0`). 2-MB-hugetlb-Seiten
sind auf x86 „movable" und dürfen in CMA-Blöcken landen. Seiten dort gelten für `FOLL_LONGTERM` als nicht pinbar und
werden vorher migriert. Für eine Hugepage braucht das eine freie Ziel-Hugepage außerhalb von CMA, und die gibt es bei
20 von 32 GB nicht → ENOMEM. 4K-Seiten migrieren problemlos. Das passt zu „18 GB geht, 20 GB nicht" und dazu, dass mehr
Surplus-Spielraum nichts ändert (die Zielseite darf nicht aus CMA kommen). Belegen ließe es sich mit einem Trace auf
`migrate_longterm_unpinnable_folios` / einer Zählung der hugetlb-Seiten in CMA-Blöcken; woher die CMA-Blöcke kommen,
ist ebenfalls offen.

Folge: hugetlb nur für ≤ ~16 GB, das reicht nicht für die Experten. Ein gemischtes Mapping (16 GB hugetlb + Rest 4K
lückenlos per `MAP_FIXED` hintereinander, eine Registrierung über beide VMAs) ist denkbar, aber ungetestet und hängt an
der ungeklärten CMA-Menge. **Idee 1 mit 4K-memfd** ist die robuste Variante:

| | heute (`cudaHostAlloc`) | Idee 1, 4K-memfd |
|---|---|---|
| Pinned-Puffer anlegen | 4,7 s | fill 5,7 s + register 1,2 s (erster Start, ~+2 s) |
| Neustart mit FD aus dem Store | – | register 1,2 s, kein Lesen, kein memcpy → **~3,2 s** bis /health (1,2 + 0,8 GPU + 1,2 Rest) |

**Freigabe des memfd: systemd erledigt das schon richtig.** systemd 259, Default `FileDescriptorStorePreserve=restart`:
der Store bleibt bei `systemctl restart` erhalten und wird bei `stop` (Unit inactive/failed) geschlossen. Der Agent
wechselt Profile per `restart` (`the-box_agent/control.py:90,102`), `gpu_fenster` und `llama_dienst(op=stop)` stoppen
(`fenster.py:167`, `control.py:131`) → RAM kommt genau dann zurück, wenn der Dienst wirklich aus ist. Von Hand:
`systemctl clean --what=fdstore llama-server`. Zwei Dinge muss der Server selbst tun:
- Beim Start prüfen, ob der gespeicherte memfd zum Modell passt (GGUF-Pfad, Größe, mtime, Tensor-Layout im FD-Namen
  oder einem Kopf im memfd), sonst `FDSTOREREMOVE=1` und neu laden. Sonst hält ein Wechsel auf heretic 20 GB alter Experten fest.
- Unit braucht `FileDescriptorStoreMax=1` und `NotifyAccess=main`, der Server schickt `FDSTORE=1` per `sd_notify`.

Nachteil der Default-Semantik: jedes `gpu_fenster` (Stop) verwirft den memfd, auch wenn die Messung nur VRAM braucht.
Seit 2026-11-19 gab es 50+ Dienststarts, ein guter Teil davon nach Fenstern (Journal zählt Starts, nicht die Ursache;
genau aufgeteilt ist das nicht). Variante: `FileDescriptorStorePreserve=yes` und das Fenster gibt den Store nur frei
(`systemctl clean --what=fdstore`), wenn es RAM braucht. Das ist eine Entscheidung, keine Messfrage.

## Umsetzung: Idee 1 mit 4K-memfd (2026-11-26 nachmittags; Stand danach: „Negativtests und Deployment“)

Auftrag: Idee 1 mit 4K-memfd, hugetlb nicht weiter, `FileDescriptorStorePreserve=restart` bleibt Default, ein Stopp gibt
alles frei, keine dauerhaften Kernel-/Hugepage-Einstellungen, kein Deployment ohne Messungen und Lifecycle-Tests.

Code: `~/src/llama.cpp-memfd` (45b6604b2 + Prefetch-Port + memfd), Patch ohne Prefetch-Teil in
`bench-data/schnelleres-laden-20261126/memfd/patch-memfd.diff`, Quellen `memfd/src/`, Test `memfd/lifecycle.py`,
Rohdaten `raw/memfd-lauf3/` (Endstand), `raw/memfd-lauf{1,2,3}.log`, Auswertung `memfd/auswerten.py`.

**Wie es arbeitet** (`src/llama-memfd.cpp`, ~630 Zeilen; Eingriffe in `llama-model.cpp`, `llama-model-loader.cpp`, `ggml-cuda.cu`):
- An nur mit `LLAMA_EXPERT_MEMFD=1` **und** `--load-mode dio` **und** `NOTIFY_SOCKET` (unter systemd), nur für den
  `CUDA_Host`-Kontext ≥ 1 GiB (die Experten). Sonst und bei jedem Fehler: bisheriger Pfad (`cudaHostAlloc`).
- Neu: `memfd_create("llama-experten", MFD_ALLOW_SEALING)`, `fallocate`, `mmap`, `cudaHostRegister` über
  `ggml_backend_cuda_host_buffer_from_ptr` (neu in ggml-cuda, Puffertyp bleibt `CUDA_Host`, Scheduler sieht keinen
  Unterschied), Tensoren an selbst berechneten Offsets. Gelesen wird wie bisher per O_DIRECT direkt in den memfd.
- Veröffentlicht erst nach dem vollständigen Laden (`load_tensors` am Ende): Kopf mit `complete=1` schreiben,
  `mprotect(PROT_READ)`, Seals, dann `FDSTORE=1`/`FDNAME=llama-experten`/`FDPOLL=0` per `sd_notify` (eigene
  Implementierung, keine libsystemd). Ein Absturz vor diesem Punkt hinterlässt nichts im Store.
- Neustart: FD kommt über `LISTEN_FDS`/`LISTEN_FDNAMES` (`LISTEN_PID` geprüft). Prüfung vor jeder Nutzung: memfd-Name,
  Größe, Seals, Kopf (Magic, Formatversion, Kopfgröße, `complete`, Datei-Anzahl, Datengröße, Tensor-Anzahl, Puffertyp),
  **Modellidentität** (Hash über dev/ino/size/mtime jeder GGUF), **Tensorlayout** (Hash über Name, Typ, ne, nb,
  Puffer-Offset, Größe, Datei-Offset jedes Tensors) und **Stichprobe des Inhalts** (8 × 4 KiB je Tensor gegen die GGUF,
  0,1 s kalt). Dann `mmap`, `cudaHostRegister` (in jedem Prozess neu, die Registrierung überlebt keinen Neustart),
  `mprotect(PROT_READ)`; die Tensoren werden beim Laden übersprungen.
- Ungültig → Seiten selbst freigeben (`fallocate(PUNCH_HOLE)`, geprüft `st_blocks == 0`; so seit dem Negativtest,
  vorher 0,65 s Warten auf MemAvailable), `FDSTOREREMOVE=1` + `BARRIER=1` (wartet, bis systemd es verarbeitet hat),
  dann neu anlegen. Registrierung scheitert → entfernen,
  bisheriger Pfad (kein zweiter 20-GB-Versuch). Ein Start ohne memfd (anderer Modus, Env aus) entfernt einen
  gespeicherten memfd **am Anfang** von `load_tensors`, bevor das neue Modell RAM braucht.
- Vor dem Anlegen: `MemAvailable` ≥ Größe + 2 GiB, sonst bisheriger Pfad (kein OOM-Risiko durch `fallocate`).

**Seals: Schreibschutz per Seal geht auf dieser Karte nicht** (gemessen, `scripts/seal.cu`, `raw/seal-1126.txt`).
`F_SEAL_WRITE`/`F_SEAL_FUTURE_WRITE` erzwingen ein `PROT_READ`-Mapping, `cudaHostRegister` darauf → `invalid argument`;
`cudaHostRegisterReadOnly` → `operation not supported` (`cudaDevAttrHostRegisterReadOnlySupported = 0`). Lauf 1 ist
genau daran gescheitert und sauber auf den alten Pfad gefallen. Jetzt: Seals `SHRINK|GROW|SEAL` (Größe und Seal-Satz
eingefroren), RW-Mapping nur für die Registrierung, danach `mprotect(PROT_READ)` im einzigen Prozess, der es mappt
(H2D unverändert 12,4 GB/s). Gegen Schreiben über einen fremden FD schützt das nicht; den FD haben nur systemd und
der Dienst. Gegen veränderte Daten bleibt die Stichprobe.

**Messung (Lauf 3, Endstand; transiente Unit `llama-memfd-test` mit `FileDescriptorStoreMax=1`, `NotifyAccess=main`,
`Restart=on-failure`, `RestartSec=2`, Port 8082, echter Dienst unverändert, Argumente aus den Dienstprofilen):**

| Schritt | bis /health | memfd | Store danach |
|---|---|---|---|
| Referenz: Dienst-Build `-pf`, coding-pf | 14,5 s | – | 0 |
| 1. erster Start (Store leer, Page-Cache geleert) | 17,7 s | neu: fallocate 2,7 s, register 4,0 s | 1 |
| 2. warmer Neustart (2×) | **5,2 / 5,1 s** | wiederhergestellt, Prüfung 0,1 s, register ~2,0 s | 1 |
| 3. Profilwechsel coding-pf → coding-fast → coding-pf | **5,2 / 5,2 s** | wiederhergestellt | 1 |
| 5. SIGKILL, `Restart=on-failure` | 7,2 s ab Kill (inkl. RestartSec 2 s) | wiederhergestellt | 1 |
| 4. Modellwechsel → heretic mit dio+memfd | 17,2 s | „Größe weicht ab“ → entfernt, 0,65 s gewartet, neu | 1 |
| 4. heretic dio Neustart | 4,4 s | wiederhergestellt (19,79 GB) | 1 |
| 4. → heretic `auto` (Dienstprofil, kein memfd) | 8,6 s | entfernt am Anfang, MemAvailable danach 29,9 GB | 0 |
| 4. → coding-pf | 17,1 s | neu | 1 |
| 6. `systemctl stop` | – | Store geschlossen | Unit weg; Shmem 0,0, MemAvailable 31,7 GB (vorher 31,3) |

- „Erster Start nach Boot“ ist ohne Reboot gemessen: Store leer + `drop_caches`. dio liest per O_DIRECT, der
  Page-Cache spielt keine Rolle; nach einem Boot ist der Store ebenfalls leer.
- Der erste Start ist **+3,2 s** langsamer (Schätzung war +2 s): fallocate 2,7 s + register 4,0 s statt 4,7 s
  `cudaHostAlloc`. Neustart **5,1–5,2 s statt 14,5 s** (Schätzung 3,2 s; register braucht im Dienst 2,0 s statt
  1,2 s im Einzeltest, Rest ist GPU-Teil, CUDA-Init, mmproj, Warmup).
- **Speicher beim Befüllen (Punkt 8): keine Doppelbelegung.** Page-Cache ohne Shmem höchstens 1,1 GB während des
  ersten Starts (O_DIRECT füllt den Cache nicht), Spitze belegt 24,1 GB gegen 24,2 GB beim alten Pfad. Auch der alte
  Pfad zählt als Shmem (21,4 GB): `cudaMallocHost` legt den Puffer auf dieser Treiberversion ebenfalls in shmem an.
- Modellwechsel dio → dio: kein Moment mit 2 × 20 GB (Shmem max 21,4 GB).

**Leistung (Punkt 7):** 3 Läufe je Zustand, ~7 250 Token Prefill + 256 Token Decode, jeder Lauf eigener Text.

| Build/Zustand | pp t/s Median | tg t/s Median |
|---|---|---|
| Dienst-Build `-pf` (alt) | 2 186 | 35,3 |
| memfd, frisch angelegt | 2 186 | 35,6 |
| memfd, wiederhergestellt | 2 183 | 35,3 |

Gleich innerhalb der Streuung (erster Lauf je Zustand ~2 095–2 120 pp, Warmup des Prompt-Pfads).

**Nicht einzeln ausgelöst (Stand Lauf 3, inzwischen getestet, siehe unten):** die Prüfungen Modellidentität, Tensorlayout und Inhalt. Beim Modellwechsel griff zuerst die
Größe. Ein gleich großer, anders belegter memfd lässt sich nur mit einer veränderten GGUF erzeugen (Modelle sind tabu)
oder mit einem eigenen Testprogramm, das einen falschen memfd in den Store legt. Das wäre der nächste Test vor dem Deployment.

**GPU-Fenster (Protokoll):** Der Agent schreibt `fenster auf`/`fenster zu` mit ID ins Audit-Log, Auswertung
`scripts/fenster-stats.py` (auf der Box: `python3 ~/bench/laden/fenster-stats.py [seit]`, `--liste` für die Einzelfenster).
Stand 26.11. 14:00: 19 Fenster seit Einführung am 25.11., Median 1,7 min, zusammen 1,0 h, längstes 12,1 min; 12 davon
heute, fast alle aus dieser Untersuchung. Ob ein Fenster RAM braucht, steht nicht im Log; das müsste `grund` oder ein
eigenes Feld sagen, falls der RAM-erhaltende Wartungsmodus kommt.

**Deployment (so am 2026-11-26 gemacht, siehe unten):**
1. Build nach `/opt/llama.cpp/b12156-45b6604b2-pf-memfd` (Libs + `llama-server` + README + beide Patches).
2. Drop-in `/etc/systemd/system/llama-server.service.d/fdstore.conf`: `[Service]` `FileDescriptorStoreMax=1`,
   `NotifyAccess=main`. `FileDescriptorStorePreserve` bleibt Default.
3. `LLAMA_EXPERT_MEMFD=1` in `coding-pf.env`, `coding-fast.env`, `coding-dio.env`.
4. `current` umhängen, `daemon-reload`, restart. Rollback: Symlink zurück; ohne die Env-Variable verhält sich der
   neue Build wie der alte.
Die RAM-Prüfung des Agents (`ram_after_stop` = MemAvailable + RSS des laufenden Servers) passt: der memfd zählt im RSS,
und ein Modellwechsel gibt ihn am Anfang des Ladens frei.

## Negativtests und Deployment (2026-11-26 abends)

Auftrag: Negativtests vor dem Deployment, nachprüfbare Freigabe statt 0,65 s Warten, Vollprüfung nur als Diagnose,
dann Deployment in den dio-Profilen. Der fehlende Write-Seal ist als Hardware-/Treiberbeschränkung akzeptiert. Keine
weitere Arbeit an hugetlb oder anderen Seal-Konstruktionen, keine Architekturänderung.

Code: `memfd/src/llama-memfd.cpp` (zwei Änderungen, unten), `memfd/patch-memfd.diff` neu erzeugt. Tests:
`memfd/tests/memfd-inject.cpp`, `memfd/tests/negativ.py`, `memfd/tests/dienst-check.py`. Rohdaten
`raw/memfd-negativ/` (Lauf 1 komplett, Kill-Fall wiederholt), `raw/memfd-dienst/` (echter Dienst).

### Codeänderungen

1. **Nachprüfbare Freigabe** (`drop_stored`): Bevor der Server einen gespeicherten memfd an systemd zurückgibt, gibt er
   dessen Seiten selbst frei, mit `fallocate(FALLOC_FL_PUNCH_HOLE | FALLOC_FL_KEEP_SIZE)` über die ganze Datei. Das
   geht, weil es keinen Write-Seal gibt; SHRINK/GROW blockieren es nicht. Danach muss `fstat().st_blocks == 0` gelten.
   Erst dann folgen `FDSTOREREMOVE` + `BARRIER` und `close`. Das ist eine Bedingung, die sich prüfen lässt, unabhängig
   davon, wann systemd seine Kopie schließt. Gemessen: **20,21 GB in 1,20–1,21 s** (9 Fälle). Danach stand MemAvailable
   bei 31,2–31,4 GB, die Warteschleife in `create()` lief nie an. Rückfall, falls das Lochen scheitert (z. B. fremder
   memfd mit Write-Seal): Warten auf MemAvailable ≥ Größe + 2 GiB, Timeout 10 s, danach bisheriger Pfad. Mit geprüfter
   Freigabe ist der Timeout 2 s (nur Zählernachlauf).
   Kosten: Der Fehlerpfad ist ~1,2 s langsamer als vorher (18,8–19,5 s statt 17,2 s bis /health). Vorher waren es nur
   0,65 s, weil MemAvailable ≥ Größe + 2 GiB schon erreicht war, als systemd erst einen Teil freigegeben hatte. Die
   0,65 s haben also nicht belegt, dass der Speicher vollständig frei war. Der Wechsel auf ein Profil ohne memfd
   (heretic) zahlt die 1,2 s am Anfang des Ladens (9,2 s statt 8,6 s).
2. **Vollprüfung als Diagnose**: `LLAMA_EXPERT_MEMFD_VERIFY=full` vergleicht beim Wiederherstellen jedes Byte jedes
   Tensors mit der GGUF. Gelesen wird gepuffert in 16-MiB-Stücken, jedes Stück fliegt danach per
   `POSIX_FADV_DONTNEED` aus dem Page-Cache. Dauer: 20,21 GB in **8,42 s** (2,4 GB/s, Neustart 12,2 s statt 5,2 s).
   Bei einer Abweichung meldet sie Tensor und Byte. In keinem Profil gesetzt.

### Negativtests (transiente Unit wie Lauf 3, Port 8082, Profil coding-pf)

`memfd-inject` läuft als Hauptprozess der Unit. Es verändert über den FD aus `LISTEN_FDS` genau ein Feld oder Byte im
gespeicherten memfd und startet dann den Server per `exec` mit derselben PID, sodass `LISTEN_PID` passt. Die Größe
bleibt gleich, also greift die Größenprüfung nicht. Dass das Schreiben überhaupt geht, ist genau die dokumentierte
Grenze ohne Write-Seal. Jeder Fall prüft:
- den Grund im Log,
- „Seiten freigegeben (punch hole, st_blocks 0); FDSTOREREMOVE gesendet, von systemd bestätigt“,
- neu angelegt und veröffentlicht, **neue Inode im Store**,
- Shmem-Spitze < 23 GB (nie 2 × 20 GB),
- Antwort bei Temperatur 0 (48 Token) gleich der Referenz aus dem ersten Start.

| Fall | Manipulation | Ergebnis | bis /health | Store-Inode |
|---|---|---|---|---|
| n0 erster Start | – | neu, veröffentlicht | 17,3 s | – → 1280 |
| n1 Neustart | – | wiederhergestellt | 5,3 s | 1280 → 1280 |
| n2 Formatversion | `version + 1` | „ungültig: Formatversion“ → verworfen, neu | 19,0 s | 1280 → 18695 |
| n2 complete | `complete = 0` | „ungültig: nicht vollständig“ → verworfen, neu | 19,5 s | → 4482 |
| n2 Modellidentität | `identity_hash ^ 1` | „ungültig: Modellidentität“ → verworfen, neu | 18,8 s | → 5527 |
| n2 Tensorlayout | `layout_hash ^ 1` | „ungültig: Tensorlayout“ → verworfen, neu | 18,8 s | → 19762 |
| n2 Inhalt in der Stichprobe | Byte 0 des ersten Tensors ^ 0xFF | „Inhalt weicht von der GGUF ab“ → verworfen, neu | 18,8 s | → 239 |
| n3 Inhalt außerhalb | Byte 8315 des ersten Tensors ^ 0xFF | **nicht erkannt**, wiederhergestellt | 5,1 s | 239 → 239 |
| n4 dasselbe mit Vollprüfung | – (Byte aus n3 noch drin) | „Abweichung in token_embd.weight bei Tensor-Byte 8315“ → verworfen, neu | 18,7 s | → 13718 |
| n5 Vollprüfung, sauber | – | gleich, wiederhergestellt | 12,2 s | 13718 → 13718 |
| n6 Start ohne `LLAMA_EXPERT_MEMFD` | – | am Anfang verworfen, bisheriger Pfad | 16,3 s | → leer |
| Kill beim Befüllen | SIGKILL 1,5 s nach „neu angelegt“ | Store sofort leer, Shmem nach 1,17 s frei, Neustart legt neu an (MemAvailable vorher 31,27 GB), veröffentlicht | 20,7 s ab Kill | leer → 9631 |
| n7 Stopp | – | Unit weg, Store weg | – | → leer |

Alle Antworten waren gleich der Referenz, auch in n3 mit dem falschen Byte. Es liegt in `token_embd.weight` (dem ersten
Tensor im `CUDA_Host`-Puffer), in einer Zeile, die der Prompt nicht nutzt.
Der Kill-Fall war in Lauf 1 rot, weil der Test Shmem fest 1 s nach dem Kill prüfte. Da waren noch 4,2 GB belegt, weil
der Kernel den toten Prozess noch abräumte. Wiederholt mit Pollen (Timeout 15 s): frei nach 1,17 s. Worauf es ankommt,
war in beiden Läufen erfüllt: nichts veröffentlicht, und der neue Prozess sieht den RAM vollständig zurück.

**Grenzen der Integritätsprüfung** (gemessen in n3/n4, sonst aus dem Code):
- Die Stichprobe liest je Tensor 8 Blöcke à 4 KiB, gleichmäßig verteilt, erster und letzter Block dabei. Bei 121
  Tensoren und 20,2 GB sind das ~4 MB, **0,02 %** des Inhalts. Sie findet grobe Schäden: falsches Modell bei gleichem
  Layout, abgeschnittenes oder genulltes Befüllen, versetzte Offsets. **Einzelne Bytes zwischen den Blöcken findet sie
  nicht** (n3).
- Header und Hashes beweisen nur, dass der memfd für genau diese GGUF (dev/ino/size/mtime) und dieses Layout angelegt
  wurde. FNV-1a ist kein kryptografischer Hash. Wer den memfd schreiben kann, kann auch einen passenden Header schreiben.
- Schreibschutz: `mprotect(PROT_READ)` im Dienstprozess schützt nur dessen eigenes Mapping. Den FD haben nur systemd
  (PID 1) und der Dienst (User <user>). Wer als <user> oder root an den Dienstprozess kommt (`/proc/<pid>/fd`, ptrace), kann
  den Inhalt ändern, und die Stichprobe merkt das nur zufällig. Das ist dieselbe Vertrauensgrenze wie bei der GGUF
  selbst, die <user> gehört.
- Die Vollprüfung schließt diese Lücke für den Inhalt (8,4 s), ist aber Diagnose und nicht Normalbetrieb.

**Jeder Fehlerfall entfernt den alten FD und lädt aus der GGUF:**

| Fehler | Weg im Code | getestet |
|---|---|---|
| Name, Größe, Seals, Header, Identität, Layout, Stichprobe, Vollprüfung | `invalid` → `drop_stored` (Lochen + FDSTOREREMOVE + Barrier) → neuer memfd, normaler dio-Read aus der GGUF | ja (n2, n4; Größe in Lauf 3) |
| `cudaHostRegister` des gespeicherten scheitert | `no_pin` → `drop_stored` → `cudaHostAlloc` (kein zweiter 20-GB-Versuch) | nein, nur Code |
| `tensor_alloc` scheitert beim Wiederherstellen | Puffer frei (unregister + munmap) → `invalid` → wie oben | nein, nur Code |
| Start ohne memfd (Env aus, nicht dio) | `begin` → `drop_stored` am Anfang von `load_tensors` | ja (n6, echter Dienst) |
| Backend ohne `from_ptr`, `fstat` der GGUF scheitert | `drop_stored` → `cudaHostAlloc` | nein, nur Code |
| neuer memfd: zu wenig RAM, `memfd_create`/`fallocate`/`mmap`/Registrierung scheitert | `cudaHostAlloc` (Store ist da schon leer) | Registrierung ja (Lauf 1, Write-Seal) |
| Absturz vor `publish` | nichts im Store, der Kernel gibt den memfd mit dem Prozess frei | ja (Kill beim Befüllen) |

„Regulärer Ladepfad“ heißt hier: Die Daten kommen aus der GGUF. Nach einem verworfenen memfd legt der Server einen neuen
an und füllt ihn mit dem normalen dio-Read. Das ist derselbe Ablauf wie beim gemessenen Modellwechsel. Nur wenn
Registrieren oder Anlegen nicht geht, fällt er auf `cudaHostAlloc` zurück. Daten aus einem verworfenen memfd werden in
keinem Fall verwendet.

### Deployment (2026-11-26 14:13)

- Build `/opt/llama.cpp/b12156-45b6604b2-pf-memfd` (Libs, `llama-server`, `README.txt`, `PATCH-prefetch-port.diff`,
  `PATCH-memfd.diff`). RUNPATH per `patchelf --set-rpath '$ORIGIN'`, wie beim `-pf`-Build. Ohne das zeigte er auf
  `~/src/llama.cpp-memfd/build/bin`; mit `ldd` geprüft.
- Drop-in `/etc/systemd/system/llama-server.service.d/fdstore.conf`: `FileDescriptorStoreMax=1`, `NotifyAccess=main`.
  `FileDescriptorStorePreserve=restart` ist der Default.
- `LLAMA_EXPERT_MEMFD=1` in `coding-pf.env`, `coding-fast.env`, `coding-dio.env`. Sicherung: `*.env.vor-memfd-20261126`.
- `current` → `b12156-45b6604b2-pf-memfd`, `daemon-reload`.

**Echter Dienst** (über `llama_dienst`, TLS + Key, `dienst-check.py`):

| Schritt | Dauer (Agent, bis /health) | memfd | Store | Antwort = Referenz | Decode |
|---|---|---|---|---|---|
| heretic → coding-pf (Store leer) | 18,3 s | neu, veröffentlicht | 1 (Inode 14693) | ja | 36,0 t/s |
| restart | **6,4 s** (health nach 5 s) | wiederhergestellt, Prüfung 0,10 s, register 2,0 s | 1 (14693) | ja | 35,7 t/s |
| stop | – | – | 0, Shmem 0,0 GB, MemAvailable 30,9 GB | – | – |
| start coding-pf | 17,4 s | neu | 1 (10660) | ja | 34,9 t/s |
| → heretic (auto, Profil wie vorher) | 9,2 s | am Anfang verworfen, Freigabe 1,2 s geprüft | 0, Shmem 1,2 GB (heretic selbst) | – (anderes Modell) | 36,9 t/s |

Der Dienst läuft wieder mit heretic, wie vor dem Test.

**Rollback:** `current` zurück auf `b12156-45b6604b2-pf` (`ln -sfn`, als root) und den Dienst neu starten. Drop-in und
Env-Variable können bleiben, der alte Build ignoriert sie. Ganz zurück: zusätzlich `fdstore.conf` löschen, die
`*.vor-memfd-20261126` zurückkopieren, `daemon-reload`.

**TightVRAM (vorbereitet, nicht gepusht):** `memfd/tightvram-stage.py` kopiert dieses Verzeichnis und diese Doku bereinigt nach `<website-repo>/data/schnelleres-laden-20261126/`; dazu `patches/patch-memfd.diff`, `config/fdstore.conf`, `LLAMA_EXPERT_MEMFD=1` in den drei dio-Profilen, README-Zeilen. Commit 703501a in <website-repo>.

## Offene Frage

Wie oft wird der Dienst neu gestartet? Teilantwort: oft (10–15 Starts an Messtagen, laut Journal), Idee 1 lohnt also.
Offen ist, wie viele davon `restart` (memfd bleibt) und wie viele Stopps durch Fenster sind (memfd weg).
