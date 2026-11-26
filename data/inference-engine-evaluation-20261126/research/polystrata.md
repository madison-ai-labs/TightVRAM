# PolyStrata (simplexai-labs/PolyStrata) – Engine-Evaluation

Stand: Klon `/tmp/iee-src/PolyStrata` @ `d62dfacbe185dfbb447e79c5fb1091ae189afc64` (= Tag `v0.2.20-poly.5`, 2026-11-25, GitHub-"Latest"). Nichts gebaut, nichts ausgeführt.
Kennzeichnung: **[C]** aus Quellcode (Pfad relativ zu `engine/src/poly/` falls ohne Präfix), **[D]** aus Doku, EXTERN (Herstellerangabe, nicht von uns gemessen), **[V]** Vermutung/ungeprüft.

## 0. Wichtigste Befunde vorab

1. PolyStrata ist **kein llama.cpp-Fork**. `strata-poly` ist eine eigene C++/CUDA-Engine (`engine/src/poly/`, ~55k Zeilen), die GGUF in-place liest. Von llama.cpp stammen kopierte/zugeschnittene Teile (MMQ-Kernels, FlashAttention-MMA, ggml-Quant-Tabellen) [C: `engine/cmake/strata_poly.cmake:1-11`]. Es gibt **keinen** llama-server, kein `llama-perplexity`.
2. Der OpenAI-Endpunkt ist ein **Python-Server** (`terminal/serve/server.py`, 10,6k Zeilen, stdlib-HTTP) der die Engine als Kindprozess über ein Zeilenprotokoll (`GEN`/`T`/`DONE`) steuert [D: `docs/BACKENDS.md:199-206`, C: `main.cpp:6,624`]. Der Server bringt eigenen Tokenizer (Python-BPE), eigenes Jinja-Template, eigene Sampling-Defaults mit. Er ist Teil der Messgrösse.
3. **Drei Engines teilen sich Namen und Doku** (siehe §1). Zahlen aus `QWEN36.md`, `QUANTS.md`, `UNSLOTH_Q4.md` gehören zu `strata-q36`/`strata`, **nicht** zu `strata-poly`.
4. UD-Q4_K_XL ist für Qwen3.6 auf strata-poly **nicht im Setup-Katalog** (nur UD-Q3_K_M/Q2_K_XL/Q4_K_M) [C: `terminal/setup.py:1075-1086`]; Tiel Coder UD-Q4_K_XL (gleiche Architektur `qwen35moe`) wurde extern auf poly gemessen [D]. Es braucht deshalb Handkonfiguration (§9) und ein `gguf`-Typen-Check unseres Files (§3).
5. **Gotchas für Qualitätsgleichheit**: `STRATA_FREEZE_EXPERTS` greift bei *jedem gesetzten Wert, auch "0"* [C: `engine.cpp:3386`]; `STRATA_ROUTE_TAIL_SKIP` überschreibt `--tail-skip` [C: `main.cpp:2274`]; `--no-draft` schaltet N-Gram **nicht** ab [C: `main.cpp:392-396,575`].
6. Blocker/Risiken: kein logprobs-API und kein KLD-Format-kompatibler Dump (§5); CUDA-Toolkit (nvcc ≥ 12.0) auf der Testmaschine unbekannt, Setup würde dafür `sudo apt`/NVIDIA-Repo benutzen (§6); sehr hohe Änderungsrate (§8).

## 1. Architektur

### 1.1 Backends (nicht vermischen)

| Name | Quelle | Modelle | Qwen3.6-Pfad? |
|---|---|---|---|
| `strata` | `engine/src/program`, `core`, `kernels` (geerbt von Niko1221/Strata) | Qwen3.8-Flash-Next (`qwen4exp`) | nein |
| `strata-q36` ("Strata-Pfad Qwen3.6", `engine/src/qwen35/q36_engine.cu`) | gleiche Binary `strata`, schaltet nach `general.architecture` um | Qwen3.6 UD-Q4_K_XL/Q6_K_XL/Q8_0 mit MTP-Layer; lehnt Q3_K-Experten ab; Setup `--family qwen36-strata`, ≥32 GB RAM [D: `docs/BACKENDS.md:2319-2327`, `QWEN36.md:1-12`] | ja, **Alternative** |
| `strata-poly` (`engine/src/poly/`) | PolyStrata-eigen | 13 Modelle, u.a. Qwen3.6, Ornith, Tiel; Setup `--family qwen36` [D: `README.md`, `docs/BACKENDS.md:11-36`] | ja, **Gegenstand dieses Dokuments** |
| `strata-hy4`, `strata-split`, SYCL, Metal | Nebenpfade | Hy4-Flash, Multi-GPU, Intel, Mac | nein |

Auftrag war strata-poly. Falls die Evaluation fair sein soll: `strata-q36` hat laut [D] bei 5090/UD-Q4_K_XL Prefill kurzer Prompts 1,6x poly (`BACKENDS.md:2330-2345`), bei 31K etwa gleichauf; es nutzt eigene Parameter (`--mtp`, `--expert-vram`) und wird hier nicht weiter behandelt.

### 1.2 Basis, Sprache, Abhängigkeiten (strata-poly)
- Sprache C++20 + CUDA, CMake ≥ 3.24, Ninja [C: `engine/CMakePresets.json:3`, `engine/CMakeLists.txt:12`]. Version `project(strata VERSION 0.1.66)`.
- ggml-Basis nur für CPU-Quant-Kernels/Tabellen: vendored `engine/third_party/ggml/VERSION.txt` und `strata-llama/UPSTREAM.md` pinnen llama.cpp **`3cf03257f219afbe7334045ff7c6a06ac68c627d`** (2026-09-20) [C]. Kein Netzwerk-Download im Build (kein FetchContent/`file(DOWNLOAD)` in `engine/CMakeLists.txt`/`cmake/`) [C: grep].
- strata-poly selbst braucht "no ggml and no llama.cpp": Prompt-Produkte über eigene MMQ-Kernels `src/poly/mmq_own.cu` (aus llama.cpp-MMQ abgeleitet), Prompt-Attention über zugeschnittenes llama.cpp-FA-Kernel `fattn_mma_d256.cuh` [C: `cmake/strata_poly.cmake:1-11`]. CPU-Experten-Zeilen über `strata_quant` (bit-identisch zu ggml-cpu-Dot laut Testsuite) [C: `cpu_experts.cpp:75-110`, `CMakeLists.txt:191`].
- Laufzeit-Python (Server): numpy, jinja2, regex, pyyaml, tqdm, requests, pillow, psutil u.a., gepinnt in `terminal/requirements.txt` [C]. `jsonschema` optional.
- Lizenz MIT (`LICENSE`: Niko1221 + VecSzn "and contributors") [C]. Erstes Commit 2026-09-24, PolyStrata = Fork/Aufsatz auf Strata (Niko1221).

### 1.3 Laufzeitaufbau
Server (`python terminal/serve/server.py --engine strata --config strata-<m>.json --port N`) startet `strata-poly --model … --serve` als Kind; Konfig-JSON mit `exe,args,cwd,tokenizer,model_name,env,lib_dirs,port` [C: `serve/server.py:10073-10090`, `setup.py:10978-10990`]. Tokenizer-Verzeichnis wird aus dem GGUF per `tools/strata_tokenizer.py --gguf F --out DIR` erzeugt (nur Python+regex, [C: `setup.py:10921`]).

## 2. Parameter von strata-poly (aus Quellcode)

Parsing: `main.cpp:2145-2205`. Struct-Defaults: `engine.hpp:60-150`. Validierung: `engine.cpp:3305-3323`. "Default" gilt für Qwen3.6 (`qwen35moe`) auf CUDA/Linux.

| Parameter | Default [C] | Tatsächliche Semantik | Ändert Ergebnis? |
|---|---|---|---|
| `--max-context N` | 8192 (`engine.hpp:66`) | Länge der Attention-Caches | nein |
| `--threads N` | 70 % der nutzbaren CPUs, Rundung (n*7+5)/10 → **14** bei 20 (`engine.cpp:139-153`) | CPU-Threads für Experten ausserhalb VRAM | nein |
| `--kv fmt` | **fp16** (`engine.hpp:114`, Parser `main.cpp:2159-2172`) | K/V-Cache-Format; q8_0/q4_0 opt-in | q8_0/q4_0: ja (approximativ) |
| `--tail-skip N` | **0 = aus** (`engine.hpp:123`) | Experte *ausserhalb VRAM*, den **jeder** Token eines Aufrufs auf Rang ≥N+1 von 8 hat, wird nicht berechnet; Gewichte der übrigen unverändert (keine Renormierung) (`engine.cpp:5363-5372`). Nur Token-weise Aufrufe (Decode/Fenster), **nicht** Prompt-Batches (`engine.cpp:5347` im Host-Pfad; Doku `BACKENDS.md:1884`). Setup schreibt für Qwen3.6 `--tail-skip 6` (`setup.py:1088,10965`) | **ja, approximativ** |
| `--skip-weight F` | 0 = aus; 0≤F<1 (`engine.cpp:3320`) | ersetzt tail-skip: Experte ausserhalb VRAM mit Router-Gewicht < F·(Summe seiner Token-Experten) für jeden Token wird ausgelassen (`engine.cpp:5353-5362`); wenn >0, ist `--tail-skip` wirkungslos | ja |
| `--cache-bias F` | 0 = aus; 0..16 (`engine.cpp:3322`) | Router-Score +F für jeden Experten im VRAM vor der Top-k-Wahl bei Token-weisen Aufrufen; Gewichte = Softmax der *unverzerrten* Scores (`engine.cpp:5172-5175,5294`). Nur `qwen35moe`/Inkling2 (`engine.cpp:2083`) | ja |
| `--route-top N` | 0 = aus | Experten ab Rang N+1 jedes Tokens ausgelassen, im VRAM oder nicht, wo der Host routet (`engine.cpp:5309`) | ja |
| `--cpu-share F` | -1 = adaptiv (`engine.hpp:91`) | Nur Prompt-Aufrufe < `--stage-ahead` Token mit Experten ausserhalb VRAM: Anteil dieser Experten, den die CPU rechnet, während der Rest kopiert wird (`engine.cpp:6422,6529`). -1 lernt den Anteil (`6878`, nicht wenn Freeze aktiv); 0 = keiner | **nein** (anderes Gerät → andere Rundungsreihenfolge, keine Auslassung); 0 für Reproduzierbarkeit |
| `--expert-swaps N` | -1 → **64** (`engine.cpp:3628`); erlaubt -1..64 (`3311`) | Während einer Antwort bis zu N Experten gleichzeitig in VRAM unterwegs, ersetzt selten genutzte; 0 = Cache bleibt wie geladen | nein, aber ändert die GPU/CPU-Aufteilung → Rundung |
| `--stage-ahead N` | 1024 (`engine.hpp:86`) | ab N Tokens im Aufruf werden Experten vor dem Routing kopiert; 0 = nie | nein (Leistung) |
| `--lock-experts` | aus | Experten ausserhalb VRAM im RAM halten: gepinnter Spiegel (`cudaHostRegister Portable|Mapped`, sonst `cudaMallocHost`; `engine.cpp:6098,6081`), wo der Spiegel nicht möglich ist mlock der Mapping-Seiten (limitiert durch `ulimit -l`, `engine.cpp:4323`). Inkompatibel mit `--ram-experts-mib ≥0` (Fehler `engine.cpp:3315`) | nein |
| `--ram-experts-mib N` | -2 = auto: alle, wenn sie in freien RAM passen, sonst (frei − 4 GiB) (`engine.cpp:3580-3593`); -1 = alle | RAM-Budget für Experten ausserhalb VRAM; Rest bleibt im File-Cache | nein |
| `--window N` | 0 → **8** für Qwen3.6 (`engine.cpp:3522`, `qwen35.hpp:29`); 1..8 | max. Tokens pro Modelldurchlauf beim Antworten: bekannter + Raten; **1 = keine Spekulation** | verifizierte Spekulation; nicht bitgleich (anderes Batch-Layout), kein Skip |
| `--lookup N` | **3** (`main.cpp:2118`) ; 0 = nie | N-Gram/Wiederholungs-Raten: rät, was nach früherem Vorkommen der letzten ≥N Tokens folgte | s.o. |
| `--no-draft` | Draft-Block an, wenn im GGUF und window>1 (`engine.hpp:118`) | lädt den MTP-Block nicht (`engine.cpp:1915-1926`); **N-Gram bleibt** (`main.cpp:392-396`: `look = lookup>0 && most>1`) | s.o. |
| `--prompt-cache N` | 6 Checkpoints (`conversations.hpp:35`) | Checkpoints pro Unterhaltung (≈150 MB RAM je) | Prefix-Reuse ändert Prompt-Batchgrenzen → Rundung |

**Env-Variablen (strata-poly-relevant)**
- `STRATA_FATTN` [C: `qwen35.cpp:434`]: **an per Default**, wenn Karte/Form passen (Ampere+, Head-Dim 256, `buf_rows_>=kStageRows`); nur `atoi==0` schaltet ab; `=1` erzwingt Log. Wirkung: Prompt-Attention über llama.cpp-FA-Kernel (fp16-Tensorcore). Mathematisch exakt, aber andere Rundung (Fehler ≤7,7e-3 gegen Double, alt 2,3e-3 [D: `DETAILS.md:1664-1676`]).
- `STRATA_FDEC` [C: `qwen35.cpp:445`]: an per Default **ab 4096 Positionen Kontext**; `=0` aus; `=1` ab erster Position. Decode-Attention-Kernel eigener Bauart, ≤1,8e-3 gegen Double [D].
- `STRATA_FREEZE_EXPERTS` [C: `engine.cpp:3386`]: `getenv != nullptr` → **jeder Wert inkl. "0" friert ein**. Friert die GPU/CPU-Expertenaufteilung für den ganzen Engine-Lauf ein (nach dem Laden); Uploads werden nicht mehr belegt (`engine.cpp:3378-3410,4189-4195`). Greedy-Antwort = Funktion der Anfrage allein. Mit Spekulation zusätzlich `--window 1` (Hilfetext `main.cpp:2060-2063`).
- `STRATA_ROUTE_TAIL_SKIP=N` [C: `main.cpp:2274`]: **überschreibt `--tail-skip`**, `0` schaltet aus. Der Python-Server setzt sie für poly *nicht* (`serve/server.py:4168` `if not poly_engine(cfg)`).
- `STRATA_GDN_MMA` [C: `gdn_mma_control.hpp:10`]: Chunked-GDN-Prefill auf Tensorcores, **an per Default** auf sm_86; `=0` aus. fp16-Tensorcore-Rundung, kein Skip [D: `DETAILS.md:2019-2040`].
- `STRATA_BLOCK_GUESS=1` [C: `engine.cpp:3503`]: nur für Modelle mit *eigenem* Block-Draft; für Qwen3.6 irrelevant.
- `STRATA_BATCH_MTP=1` [C: `main.cpp:2253`]: nur mit `--batch`; Default aus.
- `STRATA_SLOTS_WARP=1` setzt `main()` selbst auf 1 (`main.cpp:2112ff`); gleiche Bits laut Kommentar.
- `STRATA_POLY_MIRROR=0` schaltet gepinnten Spiegel ab (`engine.cpp:5972`); `STRATA_GPU_EXPERTS=N` friert Cache auf die ersten N Experten ein, `expert_swaps=0` (`engine.cpp:3392-3410`) – Testwerkzeug.
- ~700 weitere `STRATA_*`-Env-Namen existieren im Gesamtbaum (grep); die meisten gehören zu `strata`/`strata-q36`/HIP/Inkling (z. B. `STRATA_EXPERT_I8` ist in `src/poly/` **nicht** referenziert [C: grep]). Für poly-Qwen3.6 habe ich keine weitere Env gefunden, die Experten auslässt oder approximiert; vollständige Gewissheit nur per `ps`/`/proc/PID/environ`-Prüfung zur Laufzeit [V].

**Approximative Mechanismen** (für qualitätsgleich müssen aus): `--tail-skip`, `--skip-weight`, `--route-top`, `--cache-bias`, `--kv q8_0|q4_0|…`, `--attn-requant`/`--prompt-int8` (nur Inkling2), Env `STRATA_ROUTE_TAIL_SKIP>0`. Server-seitig: `reasoning_budget_tokens`, `drop_oldest`, `truncate_middle` (alle default aus [C: `server.py:4334-4335,9771`]); `REPEAT_STOP_TOKENS=256` (Antwort mit 256x demselben Token wird beendet, Default **an**, `server_parts/base.py:95`, Opt-out `repeat_stop_tokens: 0`); `fit_max_tokens` (Default an: kürzt zu grosses `max_tokens`).

**Sampling-Defaults des Servers**: Modellkarten-Werte (`qwen35moe` thinking: T=1.0/top_p .95/top_k 20/presence_penalty 1.5; instruct T=0.7 …) werden angewendet, wenn die Anfrage nichts sagt [C: `server_parts/http_api.py:614-655`, `server.py:10360`]. Bei `temperature<=0` werden die Penalties entfernt (greedy bleibt greedy). **Jede Eval-Anfrage muss `temperature` explizit senden.** MTP-Drafts laufen nur bei Greedy (`http_api.py:648-650`).

**Vollständig exakter Lauf** (keine Spekulation, kein Skip, mit FATTN/FDEC/cpu-share an):
```
--tail-skip 0 --skip-weight 0 --route-top 0 --cache-bias 0 --kv fp16
--window 1 --lookup 0 --no-draft          # window 1 allein reicht; die anderen zwei sind Gürtel+Hosenträger
env: STRATA_ROUTE_TAIL_SKIP=0  STRATA_FREEZE_EXPERTS=1
(optional für Bit-Wiederholbarkeit: --cpu-share 0 --prompt-cache 0)
```
`--cpu-share` darf adaptiv bleiben (rechnet nur anders, lässt nichts aus); Freeze verhindert das Nachlernen (`engine.cpp:6878`). FATTN/FDEC/GDN_MMA unverändert an = Standard-Numerik der Engine; für einen *maximal* konservativen Vergleich zusätzlich `STRATA_FATTN=0 STRATA_FDEC=0 STRATA_GDN_MMA=0` (alte, genauere Pfade) [V: ob nötig, hängt vom Toleranzbudget ab]. Server-seitig: Chat-Anfragen mit `temperature:0`, `reasoning_effort`/`enable_thinking` bewusst setzen.

**Wo die effektive Konfiguration geloggt wird** [C: `main.cpp:2278-2330`, `engine.cpp:3405-3410,3503`, `qwen35.cpp:438,452`]: Engine-stderr (Serverlog `terminal/strata-<m>.log`): "loaded in … s; X of Y routed experts in VRAM, T CPU threads"; "tail skip N …" nur wenn >0; "skip weight"/"cache bias" nur wenn >0; "STRATA_FATTN: prompt attention through …", "STRATA_FDEC: …", "the experts' split is frozen …", "STRATA_BLOCK_GUESS". **Es gibt keine Gesamt-Dump-Zeile**: `window`, `lookup`, `kv`, `cpu-share`, `expert-swaps` werden nicht zurückgemeldet. Zusätzlich `INFO context=… expert_slots=… engine=<version>` (`main.cpp:1028`). Verifikation daher: Server-Startzeile `[strata]` mit Argumentliste + `/proc/PID/cmdline` + `/proc/PID/environ`.

## 3. Quant-Unterstützung, Hybridlayer, MTP

- **Gemischte Typen pro Tensor**: ja. Dense-Tensoren bleiben "as is", wenn `native_mmvq_supported(type)`, sonst Umwandlung nach BF16 (`engine.cpp:2268-2283`). Experten pro Layer mit eigenen `gu_type`/`u_type`/`d_type` (gate und up dürfen verschieden sein, `engine.hpp`-Struct `Layer`).
- **CUDA-Decode (MMVQ)** ggml-IDs 2,6,7,8 (Q4_0,Q5_0,Q5_1,Q8_0), 10-14 (Q2_K..Q6_K), 16-19,21,22,29 (IQ-Familie), 20 (IQ4_NL), 23 (IQ4_XS), 39 (MXFP4), 40 (NVFP4), 42 [C: `engine/src/kernels/cuda/native_mmvq.cu:4618-4623`]. **Q4_1 (3) fehlt**; Doku nennt Typ-3-Experten (Q4_0/Q4_1-Files) "ausserhalb des nativen GPU-Cache-Pfads" (`setup.py:1060`).
- **CUDA-Prompt (MMQ)**: Q4_0,Q4_1,Q5_0,Q5_1,Q8_0, Q2_K..Q6_K, IQ1_S..IQ4_XS, MXFP4 [C: `mmq_own.cu:26-27`].
- **CPU (AVX2)**: Dot-Kernels aus `strata_quant`, ISA-Dispatch per `Q::default_arith()` (AVX2 auf unserer CPU; kein AVX-512 nötig) [C: `cpu_experts.cpp:75-110`]. F32/F16/BF16 eigene Dots.
- Folgerung: UD-Q4_K_XL von Qwen3.6 enthält laut Unsloth-Schema typischerweise Q4_K/Q5_K/Q6_K/Q8_0 + F32/BF16 [V] – alles abgedeckt. **Prüfen**: `gguf-dump`/`llama('inventory')` auf tatsächliche Tensortypen, v. a. ob Q4_1/Q5_1/IQ4_NL/BF16-Experten vorkommen. Kein Repacking beim Laden (in-place, mmap, "GGUF read in place"); einzige Konvertierung: Dense-Typen ohne Kernel → BF16, plus optionaler gepinnter Experten-Spiegel (Kopie, kein Umformat) [C].
- **Hybrid GDN (Gated DeltaNet)**: ja, `Qwen35` hat GDN-Layer (`ssm.*`-Metadaten, `ssm_conv1d`, Checks `qwen35.cpp:88-100,142-149`) mit eigenen Kernels `kernels.cu:5325ff` + MMA-Prefill. Spekulation braucht pro Raten Kopie des rekurrenten Zustands → Fenster-Default 8 mit `snaps_spread` (`qwen35.hpp:29`).
- **MTP-Head aus GGUF**: ja, aber nur aus dem File mit `nextn_predict_layers==1` und Tensor `blk.N.nextn.eh_proj.weight` (`engine.cpp:1915-1926`), oder per `--draft-model FILE` aus einem anderen File desselben Modells. Unser **UD-Q4_K_XL ohne MTP** läuft ohne Block (draft_=false); die MTP-Variante `Qwen3.6-35B-A3B-MTP-UD-Q4_K_XL.gguf` aktiviert ihn. Raten nur bei Greedy-Anfragen [C].
- mmproj: Bild-Pfad über separaten `strata-vision` (eigener Reader `terminal/tools/vision/own`); für Text-Evaluation nicht nötig und nicht zu bauen.

## 4. Expertenmanagement und Server

- **Profil**: Textdatei, Zeilen `layer expert count`; fehlende Datei = kein Fehler (`engine.cpp:527-536`). Ordnet den initialen VRAM-Cache (häufigste Experten zuerst); wird beim Beenden und von `--serve` nach einer Antwort (max. alle 10 s) zurückgeschrieben, Zähler **addiert** (`engine.cpp:4156-4180`, `main.cpp:1050ff,2368`). Setup kopiert eine mitgelieferte Startdatei (`terminal/data/expert-profile*.bin/txt`) oder startet leer; Qwen3.6 hat dort kein erkennbares eigenes Profil [C/V]. Kalibrieren: `terminal/tools/calibrate.py`, `make_profile.py` (Strata-Format `STRP`-Header ≠ poly-Textformat! [C: `server_parts/engines.py:883-895`] → nicht mischen).
- **Reproduzierbares Profil**: Datei nach dem Warm-Up kopieren und pro Lauf eine frische Kopie übergeben (der Lauf überschreibt sonst). Mit Freeze bleibt die Aufteilung ab erstem Token fix; zwischen Läufen nur durch dieselbe Profil-Datei gleich [C-Folgerung].
- **Swapping**: §2 `--expert-swaps`; Einfrieren §2 FREEZE.
- **Gepinnter Spiegel**: unter Linux per Default gebaut, wenn `ram_experts_mib==-1`, Spiegel-Voraussetzungen erfüllt und `Kopie + 4 GiB ≤ freier RAM` (`engine.cpp:5976-6030`); sonst Log "prompts are staged from the mapped files". Pinning über CUDA-Treiber umgeht `RLIMIT_MEMLOCK` (`engine.cpp:5963-5968`); `ulimit -l` zählt nur im mlock-Fallback (`4323-4327`). Auf der Testmaschine (32 GB, ~22 GB Modell, Dienste) ist die 4-GiB-Reserve knapp [V] → Log prüfen.
- **VRAM-Reserve**: Default 1/32 Karte, 256..768 MiB; bei RAM-Knappheit (Modell ≈ RAM) 1/16, 512..1024 (`engine.cpp:784-787`) → bei 8 GB/32 GB wahrscheinlich 512 MiB [C+V].
- **Server** [C: `serve/server.py`, `server_parts/*`]: `/v1/chat/completions` (Streaming SSE, Tools, `tool_choice`, `response_format` json_object/json_schema), `/v1/messages` (Anthropic), `/v1/responses`, `/v1/models`, `/health`, `/metrics`, `/props`, `/slots`. **Kein** `/v1/completions`, `/v1/embeddings`. JSON-Schema = "prompt + validate", **keine Grammatik** (`serve/structured.py:3-5`); Fehlversuch = Fehler. `logit_bias` ja (`docs/LOGIT_BIAS.md`). **`logprobs`**: Server fragt `logprobs=k` an, aber die poly-Engine sendet keine `LP`-Zeilen (kein `logprobs` in `main.cpp`) → Feld bleibt leer [C].
- **Prefix-Reuse**: Checkpoints pro Unterhaltung (Default 6, alle 2048 Tokens + Prompt-Ende), optionaler RAM-Park (`--conversation-cache-mib`), `warm_start`, `--pinned-session` (`main.cpp:1950-1990`). Eine Wiederaufnahme ab Checkpoint ist exakter Zustandskopie, aber verschiebt Batchgrenzen → numerisch nicht bitgleich zu Neu-Lesen [V].
- **Chat-Template**: Jinja (Python, `serve/chat_template.jinja` bzw. `chat_template.jinja` im Tokenizer-Verzeichnis aus dem GGUF); `enable_thinking`, `reasoning_effort`; `reasoning_content` getrennt im Ergebnis [C: `server.py:5999-6021,6335-6345`]. Eigener Tokenizer (Python) – Abweichungen zu llama.cpp-Tokenisierung sind eine eigene Fehlerquelle [V].
- Parallelität: `parallel`/`--batch N` (bis 16), Default 1 [C].

## 5. Qualitätswerkzeuge

- **llama-perplexity-kompatibles KLD-Basisformat: nein** [C: keine Treffer; Tools unter `terminal/tools/` sind `quant_quality.py`, `kv_agree.py`, `force_check.py` für die Strata-Engine / Textvergleich].
- **Vorhanden für poly**:
  - `strata-poly --tokens IDS [--max-new N] --top-probs K --follow IDS|@FILE`: Teacher-Forcing; gibt je Schritt die K wahrscheinlichsten Token-IDs mit Softmax-Wahrscheinlichkeit auf **stderr** aus (`main.cpp:1741-1754,2029-2035`). Nur Top-K, normiert über volle Verteilung.
  - `poly_logits_dump MODEL.gguf --tokens … --decode IDS|@FILE | --greedy N --out DIR`: schreibt **volle Vokabular-Logits als rohe f32** (`prompt_logits.f32` = letzte Prompt-Zeile; `decode_logits.f32` = je ein Decode-Token einzeln, teacher-forced) (`logits_dump.cpp:1-75`). Eigenes Build-Target `poly_logits_dump` (`cmake/strata_poly.cmake:256`). Für Prompt-Teil nur die letzte Zeile → PPL/KLD über einen Text erfordert, den **ganzen Text als `--decode`** durchzuschieben (Einzel-Token-Pfad, Decode-Geschwindigkeit, mit `STRATA_GPU_EXPERTS=N` fürs Einfrieren/Identität, `logits_dump.cpp:9-10`) [C+V]. Eigener Vergleichs-/KLD-Code gegen llama.cpp-Logits (`llama-perplexity --kl-divergence-base` oder eigener Dump) wäre nötig.
  - `STRATA_LOGITS_DUMP`/`tools/logits_dump.py` gehören zur Strata-Engine, **nicht** zu poly (steht in `src/core/verify.cpp`).
- Server-`logprobs` für Evaluation unbrauchbar (s. §4).

## 6. Build

**Anforderungen** [C: `setup.py:10350-10421`]: CMake ≥3.24 + Ninja, C++20-Compiler (gcc), CUDA-Toolkit nvcc ≥ 12.0 (≥12.8 nur für sm_120); Setup bevorzugt 13.0. Treiber 595.91 erfüllt `min-driver 580.65` des cuda13-Release-Builds [C: `tools/packaging/build_cuda_linux.sh`]. Keine Netz-Downloads im CMake.

**Skripte – was sie tun (markiert)**
| Skript | Wirkung | Bewertung |
|---|---|---|
| `setup.sh` | wenn kein Python≥3.10+venv: `sudo apt-get install python3 python3-venv python3-pip` (`setup.sh:60`); erzeugt `terminal/.venv`; ruft `setup.py` | **sudo**, global (apt) |
| `terminal/setup.py` (`install_build_tools`, `7340-7400`) | fehlt gcc: `sudo apt-get install build-essential`; fehlt nvcc: lädt `cuda-keyring_1.1-1_all.deb` von developer.download.nvidia.com nach `/tmp`, `sudo dpkg -i`, `sudo apt-get update`, `sudo apt-get install cuda-toolkit-13-0` | **sudo, globale Installs, fremdes APT-Repo**; fragt vorher "Install them now? y/n". Ubuntu 26.04 ist in `cuda_apt_repo()` evtl. nicht vorgesehen (`cuda_apt_repo`, `setup.py:7304-7309`: nur ubuntu2204/2404, debian12/13 → auf 26.04 bricht Setup mit "fail" ab, kein Install) [C] |
| `setup.py` weiter | lädt GGUF/mmproj von HuggingFace, vorgefertigte Engine aus "Feed"/GitHub-Release, pip-Pakete in `.venv`; kann TheRock-ROCm-Wheels (AMD, nicht relevant) laden | Netz, nur in venv |
| `tools/packaging/install.sh` | **nicht gelesen** [V: Installer-Pipe-Muster; nicht verwenden] |
| `curl\|bash` in Setup/Doku | in `setup.sh` selbst keiner (nur macOS-Python-Download mit SHA-256); README-Einzeiler für Installer nicht geprüft |

**Sicheres Bau-Rezept ohne sudo, eigenes Verzeichnis** (nichts davon ausgeführt):
```
# Quelle auf die Testmaschine bringen (Commit gepinnt), z.B. Mac: git -C /tmp/iee-src/PolyStrata archive d62dfac | ssh … tar -x -C ~/iee/PolyStrata-d62dfac
SRC=$HOME/iee/PolyStrata-d62dfac ; B=$HOME/iee/build/polystrata-d62dfac
nvcc --version ; g++ --version ; cmake --version ; ninja --version     # vorab klären (CUDA-Toolkit evtl. nicht installiert)
cmake -G Ninja -S $SRC/engine -B $B -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=OFF -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_POLY=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=$(command -v nvcc) \
  -DSTRATA_PORTABLE=OFF -DGGML_CCACHE=OFF            # wie setup.py:10393-10397
cmake --build $B --target strata-poly poly_logits_dump -j10
```
Die Defines entsprechen exakt `build_engine_poly` (`setup.py:10393-10398`); Target heisst `strata-poly` (nicht `strata`, das nur die Strata-Engine baut). Fehlt Toolkit/Compiler ohne sudo: NVIDIA-Runfile mit `--silent --toolkit --toolkitpath=$HOME/cuda --no-drm` (userspace, kein Treiber) [V; nicht geprüft]; Host-Compiler-Kompatibilität nvcc↔gcc von Ubuntu 26.04 unklar [V] → ggf. `-DCMAKE_CUDA_HOST_COMPILER`. **Alternative ohne Kompilieren**: Release-Asset `strata-poly-linux-x64-cuda13-f05645dc3b8f77a0.tar.gz` (81 MB, GitHub-Digest `sha256:780bf3d2…8bc`), enthält fertige Binary (Fremdbinary, Quellbezug des Hashes ungeprüft) [D].
Server separat: `python3 -m venv ~/iee/venv-polystrata && ~/iee/venv-polystrata/bin/pip install -r $SRC/terminal/requirements.txt` (nur PyPI in venv; kein sudo). Tokenizer: `python -I $SRC/terminal/tools/strata_tokenizer.py --gguf <GGUF> --out ~/iee/polystrata/pack` (nutzt nur eingebautes GGUF-Lesen, `STRATA_GGUF_PY` nicht setzen).

## 7. Externe Benchmarks (alles EXTERN [D], nicht von uns gemessen)

Nächste Hardware zur Testmaschine (RTX 3070 8 GB, PCIe 3.0 x16, DDR4): **`docs/DETAILS.md:1664-1700`** (Fremdmessung, Ryzen 5 2600X, 32 GB DDR4-3200, Cyber-Tiel-Coder 35B-A3B **UD-Q4_K_XL**, `--max-context 262144`, **KV q8_0**, `STRATA_FATTN=1`, Coding-Agent-Konversation wachsender Turns; Spekulations-/tail-skip-Status **nicht angegeben**; `docs/Q8_KV.md:55-70` nennt für die 3070 `--vram-reserve-mib 512`, Server `--engine strata --config … --port 8099`):
| Kontext | Prefill ohne→mit FATTN (t/s) | Decode ohne→mit FDEC (t/s) |
|---|---|---|
| 32K | 1437 → 1824 | 53,8 → 63,9 |
| 103K | 749 → 1268 | 35,1 → 53,0 |
| 143K | 610 → 1066 | 29,3 → 48,7 |
| 174K | – | 26,6 → 45,6 |
Kurze Prompts: Decode 62-78 t/s unverändert. fp16-Cache bei 128K (1 Lauf): 53,0 → 62,6 @32K, 32,5 → 43,2 @103K. 3 von 3 Recall-Tests bei 107K.
**Achtung**: Tiel Coder ≠ Qwen3.6 (anderes Finetune, gleiche Architektur), anderes CPU/RAM-Profil, q8_0-KV, 256K-Context; nicht 1:1 übertragbar.

Weitere 8-GB-Karten (nicht 3070):
- RTX 4070 Laptop 8 GB, i7-14700HX (AVX2), 32 GB, Windows 10, `README`-Pass 24k-Prompt [D: `BACKENDS.md:798-825`], Qwen3.6 mit `--tail-skip 6`, Draft/Spekulation **an** (Setup-Default), Kontext 32768: UD-Q3_K_M 94 t/s kurz / 78 nach 31,5K-Prompt, Prefill 1598-1604; UD-Q2_K_XL 119-121 / 88-92, 1503; **UD-Q4_K_M 80-81 / 62-63, Prefill 974-982** (54 % Experten aus VRAM, RAM 31,1 GiB).
- Tiel Coder **UD-Q4_K_XL** auf demselben Laptop: 66-75 kurz / 57-58 nach Prompt, Prefill 1483-1488, 38-39 % Experten im VRAM, RAM 30,2 GiB [D: gleiche Tabelle] – näheste Konfiguration zu unserem File, aber Windows/anderes Finetune.
- RTX 5090 auf 8 GB gedrosselt (`--vram-reserve-mib 24400`), Qwen3.6, 300-Token-Antworten, ohne/mit Raten: 157-162 / 213-230 t/s [D: `BACKENDS.md:521-540`] – Mischung aus 5090-Bandbreite und CPU, **nicht übertragbar**.
- RTX 4060 Laptop 8 GB (Issue 107): Qwen3.6 UD-Q3_K_M, `--kv q8_0 --tail-skip 6`, 118K-Prompt: Prefill 814 → 1318 (`STRATA_FATTN=1`), Decode 32,1 → 51,0 (`STRATA_FDEC=1`) [D: `COMMUNITY_BENCHMARKS.md`].
- RTX 3080 10 GB, Tiel UD-Q4_K_XL, MTP an: 77 kurz, 1420 @4K / 2527 @16K Prefill; RTX 2080 8 GB, Gemma 4: 46,6 [D: Community-Tabelle].
- Gegen llama.cpp b11540 (4070 Laptop, Qwen3.6 UD-Q3_K_M): Prefill 2,7-3,5x, Decode 1,5-1,8x schneller [D: `COMMUNITY_BENCHMARKS.md:177-181`, `BACKENDS.md`-Verweis]; Herstellervergleich, llama.cpp mit `--fit on`, nicht von uns reproduziert.

**Tail-Skip-Qualitätstabelle** [D: `BACKENDS.md:1893-1920`; RTX 4070 Laptop, 1 GiB VRAM frei, 6 Prompts bis 400 Token greedy, KL der Top-40 gegen die Antwort ohne Skip, Teacher-Forcing]:
| Qwen3.6 UD-Q3_K_M | t/s (Median) | vs 0 | KL | gleiches Top-Token |
|---|---|---|---|---|
| 0, zweiter Lauf (Rauschen) | 91,2 | | 0,0013 | 99,3 % |
| `--tail-skip 7` | 93,1 | ×1,041 | 0,0038 | 98,5 % |
| `--tail-skip 6` (Setup-Default) | 95,6 | ×1,089 | 0,0059 | 97,8 % |
| `--tail-skip 5` | 97,8 | ×1,116 | 0,0096 | 97,4 % |
(Tiel UD-Q3_K_XL: Rauschen 0,0110/97,6 %, bei 6: 0,0342/94,7 %, ×1,03. Ornith/Gemma: Skip vom Hersteller deshalb auf 0 gelassen.) Keine Messung für UD-Q4_K_XL.

**Cache-Bias-Tabelle** [D: `BACKENDS.md:1949-1963`] Qwen3.6 UD-Q3_K_M, RTX PRO 6000 auf 12 GB, Setup-Flags, Experten-Split eingefroren, Median 3 (kurz / nach 4,8K-Prompt), Top-Token gegen F=0-Greedy (128 Schritte):
| F | t/s | Top-Token gleich |
|---|---|---|
| 0 | 196 / 165 | – |
| 0,5 | 234 / 227 | 126 / 121 von 128 |
| 1 | 259 / 202 | 124 / 120 von 128 |
Autor-Fremdmessung (Issue 81, anderes System): F=0,5 ≈ +0,09 % PPL, F=1 ≈ +1,5 %.
`--skip-weight` (nur GLM gemessen): 0,06 → KL 0,0174; 0,095 → 0,0430 [D].

Nicht auf Qwen3.6/UD-Q4_K_XL bei 8 GB/PCIe 3.0 gemessen: keine Herstellerzahl für unseren genauen Fall.

## 8. Lizenz, Aktivität, Tests, Codequalität
- Lizenz **MIT** [C]. Neuer Fork: erstes Commit 2026-09-24; 9953 Commits gesamt; **3995 Nicht-Merge-Commits in den letzten 30 Tagen** (Autoren: Niko1221 3724, VecSzn 739, Sonstige <170), Spitzen 224-268 Commits/Tag am 22./23.11. [C: git log]. Release-Takt täglich (`poly.3`…`poly.5` 23.-25.11.). Das spricht für stark automatisierte/agentische Entwicklung [V] (`AGENTS.md` vorhanden); Konsequenz: **Commit pinnen**, Verhalten ändert sich täglich (Defaults, z. B. tail-skip-Politik: 0.2.17 "Off by default" für Strata-Engine, Qwen3.6-poly bleibt 6 im Setup).
- Tests: 43 C++/CUDA-Testdateien in `engine/src/poly/` (u. a. fattn/GDN-MMA/Guesses/Conversation), 751 `test_*.py` im Python-Server (`serve/test_server.py` 8,4k Zeilen), 11 GitHub-Workflows (`check.yml` = CPU-Check-Preset, kein GPU-Lauf in CI erkennbar) [C]. Modell-/GPU-Tests laufen von Hand (z. B. `poly_logits_dump`, Hinweis in `strata_poly.cmake:255`).
- Codequalität grob: sehr ausführlich kommentiert (Messbegründungen im Code), aber Monolithen (`engine.cpp` 9026, `kernels.cu` 5402, `server.py` 10653 Zeilen), ~700 Env-Schalter, Modell-Familienwissen im Setup-Katalog hartkodiert, Doku/Setup-Defaults teils widersprüchlich zwischen Engines (§1.1). Server ist stdlib-`http.server`-basiert, FIFO, "one resident sequence" (`server.py:7`).

## 9. Phase-A-Startbefehl (exakt, kein Approximieren, Port 8091)

Voraussetzung: gebaute Binary `$B/strata-poly` (§6), venv mit Requirements, Tokenizer-Verzeichnis, GPU frei, Ports/TLS: Server bindet standardmässig an `127.0.0.1` und hat eigene Schlüssel-/Host-Logik (`api_key`, `allowed_hosts`) – für Messung lokal vom selben Host aus ansprechen.

Run-Config `~/iee/polystrata/phaseA.json` (Pfade anpassen):
```json
{
  "exe": "~/iee/build/polystrata-d62dfac/strata-poly",
  "cwd": "~/iee/PolyStrata-d62dfac/terminal",
  "tokenizer": "~/iee/polystrata/pack/tokenizer",
  "model_name": "qwen3.6-35b-a3b-ud-q4_k_xl",
  "port": 8091, "host": "127.0.0.1", "mtp": false,
  "log": "~/iee/polystrata/phaseA.log",
  "lib_dirs": ["<CUDA-Toolkit>/lib64"],
  "env": {"STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_FREEZE_EXPERTS": "1"},
  "args": ["--model", "~/models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
           "--max-context", "32768", "--kv", "fp16",
           "--vram-reserve-mib", "512",
           "--expert-profile", "~/iee/polystrata/profile-qwen36-q4kxl.txt",
           "--tail-skip", "0", "--skip-weight", "0", "--route-top", "0", "--cache-bias", "0",
           "--window", "1", "--lookup", "0", "--no-draft",
           "--cpu-share", "0", "--prompt-cache", "0"]
}
```
Start:
```
~/iee/venv-polystrata/bin/python -I ~/iee/PolyStrata-d62dfac/terminal/serve/server.py \
  --engine strata --config ~/iee/polystrata/phaseA.json --port 8091
```
(`--engine strata` ist der Server-Name für "echter Engine-Prozess", nicht die Strata-Engine; `exe` bestimmt strata-poly, `serve/server.py:803-805`.)
Anmerkungen:
- **KV**: fp16 ist Default (`engine.hpp:114`); `--kv fp16` nur zur Klarheit. q8_0 wäre approximativ ("slightly different answers", Hilfetext `main.cpp:1961`) – ausserhalb Phase A. KV-Grösse ≈ 22,5 KiB/Token fp16 (Tiel/Qwen3.6-Geometrie, `Q8_KV.md`-Tabelle: 11 Attention-Layer) → 32K ≈ 0,7 GiB, 128K ≈ 2,75 GiB [D].
- `--vram-reserve-mib 512` = Doku-Empfehlung gegen `cudaGraphInstantiate: out of memory` auf 3070 (`Q8_KV.md`, `Q8_KV.md:255`) [D]; ohne Angabe bestimmt die Engine ~512 oder 256 selbst.
- Profil-Datei: erstmals leer (Engine schreibt sie zurück); danach **eine Kopie als festes Ausgangsprofil je Lauf** verwenden, sonst driftet die Expertenordnung. Wegen Freeze ändert sich die Aufteilung nach dem Laden nicht.
- `--window 1` → kein MTP-Block geladen (`engine.cpp:1915`), keine Spekulation; `--prompt-cache 0` verhindert Checkpoint-Wiederaufnahme (optional, kostet Latenz bei Mehrfach-Turn).
- Anfragen: immer `"temperature": 0`, `"max_tokens"` setzen, Thinking-Modus bewusst (`"chat_template_kwargs":{"enable_thinking":false}` oder `reasoning_effort`), da Server sonst Modellkarten-Sampling nimmt (§2). Antwort-Abbruch bei 256x identischem Token ist Server-Default (§2).
- Direkter Engine-Test ohne Server (Teacher-Forcing/Top-Probs, keine HTTP-Schicht): `STRATA_FREEZE_EXPERTS=1 STRATA_ROUTE_TAIL_SKIP=0 $B/strata-poly --model <GGUF> --tokens @ids.txt --max-new 64 --window 1 --lookup 0 --no-draft --tail-skip 0 --cpu-share 0 --top-probs 20`.

## 10. Offene Prüfpunkte vor Phase A
1. `nvcc`/Toolkit auf der Testmaschine vorhanden? Version, gcc-Kompatibilität (Ubuntu 26.04). Sonst Entscheidung: Runfile ohne sudo oder Release-Binary.
2. Tensortypen von `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` listen (Q4_1/BF16-Experten?).
3. Beim ersten Start im Log kontrollieren: "STRATA_FATTN…", "STRATA_FDEC…", "experts' split is frozen", **kein** "tail skip", **kein** "cache bias", "N of M routed experts in VRAM", Spiegel-Meldung (gepinnt ja/nein), und `/proc/PID/environ` auf unerwartete `STRATA_*`.
4. Referenz zur Prüfung von Server/Tokenizer-Treue: gleiches Prompt-ID-Array über `--tokens` (Engine) vs. HTTP vergleichen (Tokenizer-/Template-Abweichung gegenüber llama.cpp ausschliessen).
