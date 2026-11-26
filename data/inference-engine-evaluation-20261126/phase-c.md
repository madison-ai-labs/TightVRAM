# Phase C – approximative Verfahren (nur C2 Tail-Skip begonnen)

**Alles hier verändert absichtlich die Modellberechnung.** Skript `scripts/night4-c1.sh`, Rohdaten `raw/abl-poly-ts6`, `raw/abl-poly-ts5`,
`~/src/iee/kld/*ts*` (auf der Testmaschine, groß). Gleicher Startzustand wie Phase B (Kalibrierprofil, frische Kopie).

## C2 Tail-Skip (PolyStrata `--tail-skip R` + `STRATA_ROUTE_TAIL_SKIP=R`)

Semantik laut Engine-Log [M]: „tail skip 6: an expert outside VRAM that every token of a window ranks at place 7 or later among its experts is
left out“ (R=5: Platz 6 oder später). Also nur nicht residente Experten mit niedrigem Rang bei **allen** Token des Aufrufs, nicht pauschal 8→R.

### Geschwindigkeit [M] (Decode t/s, n=2, kalte Prompts)

| | chat | code | json 3K | 22K | 77K | Prefill 22K / 77K |
|---|--:|--:|--:|--:|--:|--:|
| exakt (ref) | 64,8 | 68,1 | 58,2 | 55,8 | 49,0 | 2401 / 2231 |
| tail-skip 6 | 73,1 (+13 %) | 77,2 (+13 %) | 64,3 (+10 %) | 62,5 (+12 %) | 53,6 (+9 %) | 2389 / 2222 |
| tail-skip 5 | 80,1 (+24 %) | 80,0 (+17 %) | 68,2 (+17 %) | 65,4 (+17 %) | 56,8 (+16 %) | 2352 / 2209 |

Externe Herstellerzahl (UD-Q3_K_M, andere GPU) [E]: R=6 +8,9 %, R=5 +11,6 % Median. Auf der Testmaschine (8 GB, mehr Misses) wirkt Tail-Skip stärker.
Prefill unverändert (Skip greift im Decode).

### Qualität

- **Teacher-forced KLD: nicht gültig gemessen.** `poly_logits_dump` hat keine Tail-Skip-Option und meldet keinen Skip; mit
  `STRATA_ROUTE_TAIL_SKIP=6/5` liefert es KLD 0,0060/0,0057 gegen upstream (exakt 0,0056) und poly-exakt ↔ poly-ts 0,0050 – nicht monoton
  in R. Wahrscheinlich wurde im Dump nichts übersprungen [H]. **Bestätigt:** Der PolyStrata-Rauschboden (exakt ↔ exakt, zweiter Dump-Lauf) liegt selbst bei KL 0,0050 / Top-1 96,4 % –
  ein Tail-Skip-Effekt wäre mit diesem Werkzeug ohnehin nur oberhalb dieses Rauschens sichtbar. Für eine echte Tail-Skip-KLD braucht es entweder ein Dump-Tool mit
  Server-Pfad oder logprobs im Server – beides fehlt.
- **Funktional [M]:** tool-test (28 Szenarien, Thinking, T 0,6/top_p 0,95/top_k 20), Seeds 42 und 7, je frische Kopie des Kalibrierprofils (`raw/func-c-*`):

  | | Seed 42 | Seed 7 | Dauer (s42 / s7) | tg Median |
  |---|--:|--:|--:|--:|
  | exakt | 27,5/28 | 26,5/28 | 3,2 / 3,2 min | 61,8 |
  | tail-skip 6 | 27,5/28 | 26,5/28 | 2,9 / 2,7 min | 69,1 |
  | tail-skip 5 | 27,5/28 | 26,5/28 | 2,9 / 3,4 min | 72,6 |

  Identische Fehlerbilder (e3 partial in allen 6 Läufen, e5 fail bei Seed 7 in allen dreien), 0 kaputte Calls. **tool-test findet keinen
  Unterschied** – das ist ein grobes Raster (28 Aufgaben, Agenten-Grenzen), kein Nachweis gleicher Qualität bei Code/Long-Context/Wissen.

### Bewertung (vorläufig)
Tail-Skip 5–6 ist der größte zusätzliche Hebel nach MTP (+10–24 % Decode, +9–16 % schnellere Agenten-Läufe bei gleicher tool-test-Punktzahl).
Teacher-forced Qualität ist **ungemessen** (Werkzeuglücke). Für den Produktivdienst erst nach einer feineren Qualitätsmessung (z. B. Coding-Eval mit Tests). Die Kombination MTP + Tail-Skip ist nicht gemessen (Wechselwirkung offen; keine Addition der Speedups).

## C1 Quantisierung, C3 Weight-Skip, C4 Cache-Bias: nicht begonnen
Vorhandene GGUFs: UD-Q4_K_XL, Q4_K_M, MTP-UD-Q4_K_XL, heretic-Q4_K_M. UD-Q2/Q3-Varianten liegen nicht vor (Download nötig, nicht ohne Rückfrage).
