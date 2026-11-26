# Methodik

Stand 2026-11-26, Nachtsession. Ordner-Datum 20261126 statt des im Auftrag genannten 20261125, weil die Arbeit am 26. lief.

## Evidenzklassen (in allen Dateien)

| Kürzel | Bedeutung |
|---|---|
| **[M]** | selbst gemessen auf der Testmaschine in dieser Session, Rohdaten in `raw/` |
| **[M-alt]** | selbst gemessen, frühere Session (Fundstelle angegeben, siehe (interne Notiz, nicht veröffentlicht)) |
| **[E]** | extern (Hersteller, PR-Text, Community), nicht reproduziert |
| **[C]** | aus Quellcode abgeleitet (Datei:Zeile) |
| **[R]** | gerechnet/prognostiziert |
| **[H]** | ungetestete Hypothese |

## Harness (`scripts/`)

- `iee_bench.py`: läuft auf der Testmaschine gegen `127.0.0.1`. OpenAI `/v1/chat/completions` mit Streaming, nur Standardbibliothek.
  Jeder Request: `temperature 0, top_k 1, top_p 1, seed 42`, Thinking aus (`chat_template_kwargs.enable_thinking=false`),
  `stream_options.include_usage`. Pro Chunk wird ein Wall-Clock-Zeitstempel gespeichert. Daraus:
  - TTFT = erster Inhalts-Chunk − Senden
  - Prefill t/s (wall) = `usage.prompt_tokens` / TTFT. Enthält Tokenisierung, Template, HTTP. Engines mit eigenem
    Python-Server (PolyStrata) zahlen das mit; das ist gewollt (End-to-End), native Timings stehen daneben.
  - Decode t/s (wall) = (completion_tokens − 1) / (letzter − erster Chunk)
  - ITL p50/p95/p99 aus Chunk-Abständen (setzt 1 Token/Chunk voraus; `n_chunks` vs. `completion_tokens` wird geloggt)
  - Sampler 2 Hz: nvidia-smi (VRAM, Util, Takte, Leistung, Temperatur, PCIe-Gen), `/proc/PID/status` (RSS, VmLck, VmPin, Swap),
    `/proc/PID/stat` (Major Faults, CPU-Zeit), `/proc/vmstat` (pswpin/out), MemAvailable
- `make_workload.py`: Prompts aus echtem Repo-Text (BENCHMARKS.md, Doku, unser Monitoring-Python), Bytes für alle Engines identisch.
  Stufen smoke (~0,5k Token), chat, code, json, ctx4k, ctx16k, ctx64k, ctx128k. Tatsächliche Token-Zahl je Engine aus
  `usage.prompt_tokens`; Abweichungen zwischen Engines = Template-/Tokenizer-Unterschied, wird berichtet.
- `srv.sh`: startet einen Server als eigene Prozessgruppe, wartet auf `/health` bzw. `/v1/models`, misst Ladezeit, stoppt nur eigene PIDs.
- `membw.c`, `pcie_bw.cu`: Phase-0-Mikrobenchmarks.

## Regeln

- Produktivdienst `llama-server.service` wird nur gestoppt/gestartet, wenn kein Request läuft (Freigabe
  2026-11-26 für die ganze Nacht), Profil vorher notiert und danach wiederhergestellt. Testserver nur auf 127.0.0.1, Ports 8090–8092.
- Kein sudo, keine Systemänderung, kein Page-Cache-Flush. „Kalter Dateicache“ ist daher **nicht verifiziert**: alle Ladezeiten
  sind mit warmem Page-Cache (Modell lag vom Dienst im Cache) gemessen, sofern nicht anders vermerkt.
- Warmup-Requests werden mit `kind=warmup` gespeichert und nicht in Mediane gemischt.
- Exakte Konfiguration (Phase A): keine Spekulation, kein Skip, keine Bias-Routing-Änderung; Details je Engine in
  `engine-compatibility.md` und `configurations/`.
