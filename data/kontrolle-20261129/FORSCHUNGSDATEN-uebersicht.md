# Forschungsdaten Kontrollmessung 2026-11-29: Uebersicht

> Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz.

Vergleichstabelle der fuenf gemessenen Profile. Details, Quellen und Methodik stehen in `<profil>/FORSCHUNGSDATEN.md`; alle Zahlen aus den Rohdaten per `scripts/forschungsdaten.py`. qwen3.8-27b ist nicht Teil dieser Messung (zurueckgestellt).

| Profil | Modell (GGUF) | Quant. | Build | Kontext (-c) | tool_calling | Grenzen | wackelnde Szen. | Seed 42/43/44 (Punkte) | t/s gewichtet | Laufzeit (Summe dauer) | Reasoning Zeichen/Lauf (Mittel) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-4b-abl | `mlabonne_Qwen3-4B-abliterated-Q8_0.gguf` | Q8_0 | 45b6604b2+pf+memfd | 10240 | 59,5/84 = 0.708 | 19/24 | 12/28 | 22,5/19/18 | 77,6 | 12,4 min | 2772 |
| qwen3.6-35b-q4km | `Qwen3.6-35B-A3B-Q4_K_M.gguf` | Q4_K_M | 45b6604b2+pf+memfd | 131072 | 80/84 = 0.952 | 24/24 | 2/28 | 26,5/26,5/27 | 34,5 | 17,1 min | 1017 |
| coding-fast | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` | UD-Q4_K_XL | 45b6604b2+pf+memfd | 65536 | 81,5/84 = 0.970 | 24/24 | 2/28 | 27,5/27,5/26,5 | 30,4 | 16,2 min | 889 |
| bonsai-27b | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` | PTQ1_0 | 43f31f400 Prism | 16384 | 84/84 = 1.000 | 24/24 | 0/28 | 28/28/28 | 55,0 | 6,0 min | 444 |
| bonsai-27b-mtp | `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` | PTQ1_0 | 43f31f400 Prism | 12288 | 84/84 = 1.000 | 24/24 | 0/28 | 28/28/28 | 99,5 | 3,7 min | 449 |

Hinweise zur Tabelle: Punkte = pass 1, partial 0,5, fail 0; Score auf drei Stellen abgerundet. "Grenzen" zaehlt nur pass (24 Laeufe). t/s = generierte Tokens / Generierzeit der Turns (Server-Timings, ohne Prefill). Reasoning ist in Zeichen angegeben, die Rohdaten enthalten keine Reasoning-Token. Die Laufzeit des Profils bonsai-27b-mtp ist laut README durch GPU-Thermal-Drosselung im Lauf nicht aussagekraeftig; die Laufzeiten der Profile sind ausserdem nicht vergleichbar, weil die Modelle auf unterschiedlichen Build- und Offload-Konfigurationen laufen (siehe Profil-Dokumente).

## Bonsai: getrennte Konfigurationen, Tensorvergleich

Die Profile bonsai-27b und bonsai-27b-mtp sind **getrennte Inferenzkonfigurationen mit getrennten GGUF-Dateien**: `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (sha256-Praefix 929560ec9d37) und `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (sha256-Praefix e0fc5f3d47b9, MTP-Kopf als Layer 65). Sie sind nicht dasselbe Experiment; ihre Messwerte duerfen nicht zusammengelegt werden.

Tensorweiser Vergleich auf der Box (Skript `scripts/bonsai_tensor_vergleich.py`, Ergebnis `scripts/bonsai_tensor_ergebnis.json`; Box: ~/.the-box/forschung-20261129/). Je Tensorname der Basisdatei wurden Typ, Form, Byteanzahl und sha256 der Rohbytes mit dem gleichnamigen Tensor der MTP-Datei verglichen:

- Tensoren Basisdatei: 851; MTP-Datei: 866.
- Identisch (Typ, Form, Bytes und sha256 gleich): **851**; abweichend: **0**; Typ/Form verschieden: 0; nur in der Basisdatei: 0.
- Nur in der MTP-Datei: **15** Tensoren, alle `blk.64.*` (Layer 65 bei 1-basierter Zaehlung): Attention (`attn_q/k/v/output`, `attn_q_norm`, `attn_k_norm`, `attn_norm`, `post_attention_norm`), FFN (`ffn_gate/up/down`) und `blk.64.nextn.{eh_proj,enorm,hnorm,shared_head_norm}.weight`. Grosse Gewichte haben Typ-ID 2, Normen Typ-ID 0 (F32). Typ-ID 2 ist im upstream-ggml Q4_0; ob der PrismML-Fork dieselbe Bedeutung hat, wurde nicht geprueft.
- Metadaten: nur in der MTP-Datei `qwen35.nextn_predict_layers = 1`; abweichend `qwen35.block_count` 64 (Basis) gegen 65 (MTP). Alle uebrigen Schluessel, auch Tokenizer, Chat-Template (sha256 c3cf9e34...) und general.sampling.*, sind gleich. Schluessel nur in der Basisdatei: 0.
- Befund: Die Basisgewichte (alle 851 Tensoren) sind in beiden Dateien Byte fuer Byte gleich; die MTP-Datei ist die Basisdatei plus ein zusaetzlicher MTP-Block (15 Tensoren). Der Hash laeuft ueber die Tensordaten einschliesslich Alignment-Padding bis zum naechsten Tensor (aus den Offsets abgeleitet); Padding unterscheidet sich nicht, sonst waeren Hashes verschieden.
- Einschraenkung: Gleiche Gewichte heissen nicht gleiches Laufzeitverhalten. Die MTP-Variante laeuft mit `--spec-type draft-mtp`, `-ub 128` statt 512 und `-c 12288` statt 16384; die Messwerte beider Profile sind getrennte Messungen.

## Gemeinsame Messbedingungen

- Werkzeug: `tool-test.py` sha256 `a8f4ffd66d3c...` (Box `~/bench/kontrolle-tools/tool-test.py`), Treiber `kontrollmessung.sh`, Seeds 42/43/44, Denken an, `max_tokens` 6000, bis 8 Turns, gegen `llama-server.service` ueber TLS (meta.json, README.txt).
- Anfrage ohne Sampling-Felder: es gilt das Sampling des Profils bzw. der GGUF bzw. die Server-Defaults (Details je Profil).
- Bewertung und Aggregation: siehe Abschnitt 7 jedes Profil-Dokuments (tool-test.py Zeile 352, das (private) Evidence-Modul des Routers (`tally`) und dessen capability-entry-Skript).
- Das Urteil pass/fail in der README.txt stammt aus Lisas Auftrag, nicht aus der Messung.

## Grenzen der Aussage

Die Ergebnisse belegen Tool-Calling-Kompetenz im getesteten Aufgabenraum, keine allgemeine Agenten- oder Coding-Kompetenz. Fuenf Profile, je ein Profilzustand, 28 simulierte Szenarien x 3 Seeds. Unterschiede zwischen Profilen vermischen Modell, Quantisierung, Build, Kontextgroesse und Sampling; die Tabelle trennt diese Einfluesse nicht.
