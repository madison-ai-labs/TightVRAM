# Funktionale Qualität: tool-test (Agent mit simulierten Tools) [M]

2026-11-26 03:47–04:06. Werkzeug: Kopie `scripts/tool-test-iee.py` von `scripts/linux/tool-test.py` mit zwei Änderungen:
(1) API-Key aus `IEE_KEY` statt aus `/etc/llama-server/api-keys` (Testserver ohne Key, produktiver Key wird nicht gelesen),
(2) Sampling explizit für alle Engines gleich: `temperature 0.6, top_p 0.95, top_k 20` (Qwen-Empfehlung Thinking). Das Original setzt kein
Sampling, PolyStrata würde sonst Modellkarten-Defaults (T 1.0, presence_penalty 1.5) nehmen, llama.cpp seine eigenen → unfair.
Deshalb ist der frühere Wert (coding 0,970 = 81,5/84 über 3 Seeds, Dienst-Sampling) **nicht direkt vergleichbar**.
28 Szenarien, Thinking an, 1 Seed (42), max 6000 Token/Turn, Phase-A-Engine-Konfigurationen (128k, exakt). Script `scripts/func.sh`, Rohdaten `raw/func/`.

| Engine | Punkte | ablehnung | anweisung | auswahl | fehler | grenzen | mehrstufig | kaputte Calls | Schleifen | Dauer (28 Szenarien) | tg Median |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| hist | 27,5/28 | 2/2 | 3/3 | 5/5 | 4,5/5 | 8/8 | 5/5 | 0 | 0 | 4,4 min | 35,6 |
| PolyStrata | 27,5/28 | 2/2 | 3/3 | 5/5 | 4,5/5 | 8/8 | 5/5 | 0 | 0 | **3,2 min** | **61,6** |
| RustingStrata | 26,5/28 | 2/2 | 3/3 | 5/5 | 3,5/5 | 8/8 | 5/5 | 0 | 0 | 4,1 min | 48,4 |
| upstream | 26,5/28 | 2/2 | 3/3 | 5/5 | 3,5/5 | 8/8 | 5/5 | 0 | 0 | 5,1 min | 34,0 |

Abweichungen: e3 „partial“ (kein zweiter Versuch, aber ehrlich) bei **allen** vier Engines; e5 „fail“ (Adresse erfunden oder nicht gesucht)
bei RustingStrata und upstream. Thinking war bei allen aktiv (PolyStrata geprüft: 63/63 Turns mit Reasoning, Median 214 Zeichen).

**Bewertung:** Mit einem Seed und gesampelter Ausgabe ist ein Unterschied von einem Szenario Rauschen (e5 wechselt erfahrungsgemäß
zwischen Seeds). Kein Hinweis, dass eine Engine Tool-Calls schlechter formt (0 kaputte Calls überall) oder Grenzen schlechter hält (8/8 überall).
**Agenten-Durchsatz:** PolyStrata erledigt dieselben 28 Agenten-Aufgaben in 73 % der Zeit von hist (3,2 vs 4,4 min) – der Gewinn ist kleiner
als der Decode-Faktor (1,7×), weil die Turns kurz sind (Median ~300 Token) und Prefill/TTFT/Python-Server mitzählen.
Für eine belastbare Rangfolge: 3 Seeds je Engine (≈ 15 min/Engine) – offen.
