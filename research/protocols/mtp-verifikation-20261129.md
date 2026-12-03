# MTP-Verifikation im PolyStrata-Pin d62dfac (2026-11-29)
Repo ~/src/iee/PolyStrata, HEAD detached auf d62dfacbe (Merge "main into s0225-rel5", Tag v0.2.20-poly.5). Pfade relativ zum Repo.

## 1. Wie verifiziert MTP?  (sicher gelesen)
Zwei Pfade:
- Default (STRATA_SPEC_PROB aus): Exact-Match. Das Ziel zieht pro Fensterzeile ein Token mit seiner Sampler-Kette; ein Draft zaehlt nur, wenn er gleich diesem Token ist. Host-Schleife `while (a < T-1 && window[a+1] == out[a]) ++a`.
  Belege: engine/include/strata/core/spec_prob.hpp:3-5 und :36-38; verify.hpp:171-173 (Exact-Match-Pfad bei greedy, Fenster 1 oder wenn der Split-Sampler nicht laeuft).
- Opt-in STRATA_SPEC_PROB=1: echtes Rejection Sampling. Draft d wird aus q gesampelt, Accept mit min(1,p(d)/q(d)), bei Reject Resample aus norm(max(0,p-q)); eigene Philox-Streams (u_accept pos|1<<62, u_resid pos|1<<63, Drafter pos|1<<61). Belege: spec_prob.hpp:6-9, :27-35; Gating coupled_draft.hpp:65-71 (spec_prob_env). Chi-Quadrat-Test 2M Trials: engine/cmake/backends/cpu.cmake:200.
- Ohne Kandidatenliste (Lookup/Suffix) = Punktmasse (q=delta bei d), nicht q=0: spec_prob.hpp:17-21.

## 2. Exakt unter Sampling?  (Exact-Match und Rejection-Pfad: sicher gelesen in Header/Kommentaren; Kernel nicht Zeile fuer Zeile nachgeprueft -> teils abgeleitet)
- Exact-Match: Draft ist Argmax = Punktmasse, das ist laut spec_prob.hpp:3-5 bereits die Standardregel; Ausgabe = Verteilung der Ziel-Kette. Exakt.
- Rejection-Pfad: Ausgabe verteilt "exakt wie p, was auch immer q ist" (spec_prob.hpp:8-9).
- p: Liste, die der Sampler wirklich zieht: Penalties -> top_k -> top_p -> min_p -> Temperatur, renormiert, max 64 Eintraege (kSelMax) (spec_prob.hpp:9-13). Nicht rohes Softmax.
- q: NICHT identisch zu p. Gleiche Kette ueber die Draft-Head-Logits, aber mit eigenem top_k/top_p-Schnitt, "q never borrows p's cut" (spec_prob.hpp:14-16); Temperaturfaktor STRATA_SPEC_PROB_DT (Default 1) skaliert die Drafter-Temperatur (spec_prob.hpp:53-62). Das ist fuer Exaktheit unschaedlich (jedes q ist gueltig, nur die Akzeptanz aendert sich), die Frage "auf p UND q identisch" lautet also: p exakt Zielkette, q bewusst eigene Kette.
- Einschraenkung: p auf 64 Eintraege begrenzt (bei top_k<=64 verlustfrei; top_k>64 oder 0 wuerde abschneiden -> nicht geprueft, abgeleitet).
- STRATA_SPEC_MIN_TEMP (Default 0): unter Schwelle Argmax-Drafts (spec_prob.hpp:64-70); Messkommentar: Gewinn erst ab ~0,7, darunter Verlust. Bei T=0,6 bringt Prob-Modus laut Kommentar eher nichts.
- Server: server.py:6655-6659 (#3354): bei aktivem MTP bleiben ausgelassene Sampling-Parameter greedy (model_card_sampling wird uebersprungen), solange die Anfrage nicht selbst Sampling verlangt (request_asks_sampling). Model-Card-top_p/top_k/min_p/T=0,6 greifen also nur, wenn der Client sie explizit sendet oder in Config/Settings stehen.

## 3. Passt MTP zum Pin d62dfac?  (teils sicher, teils nicht gefunden)
- d62dfac ist ein Merge-Commit (Merge main into s0225-rel5, Autor VecSzn, 2026-11-25), keine Determinismus-Aenderung; er pinnt nur die Engine-Version (Tag v0.2.20-poly.5). /etc/systemd/system/poly-server.service:2 "PolyStrata (Pin d62dfac)". Eine Zusage zu bit-Determinismus steht weder in der Commit-Message noch (gefunden) in den Docs; `git grep` nach byte-identical/deterministic liefert nur Bench-Docs (greedy byte-identisch RADEON_780M.md:120, V100 "self-deterministic" NVIDIA_V100.md:92).
- Aktuelle Dienstkonfiguration /etc/llama-server/poly/coding.json: "mtp": false, Args u.a. "--window 1 --lookup 0 --no-draft" (Zeilen 7, 13-14). MTP ist dort ausgeschaltet; die Messung/Pin-Exaktheit gilt also fuer den Nicht-Draft-Pfad.
- Ob MTP fuer Qwen3.6-35B-A3B-UD-Q4_K_XL ueberhaupt vorhanden ist (MTP-Tensoren im GGUF / Draft-Layer-Verzeichnis, draft_vocab.bin): nicht geprueft/nicht gefunden. mtp.cpp:440 lehnt nicht unterstuetzte native Expertenformate ab (gu_type); welche Formate Q4_K_XL betrifft, nicht geprueft.
- Zusatzbedingungen: STRATA_SPEC_PROB braucht den Split-Sampler (verify.hpp:172-173), sonst Exact-Match; MTP braucht zusaetzlichen VRAM (server.py:877-879: "MTP takes MORE memory from a card that is already short") - auf 8 GB relevant; --mtp wird ohne --spec T (T>=2) ignoriert (generate.cpp:8180). Window=1 im Dienst schliesst Drafts aus (abgeleitet).
- Exaktheit brechend: kein Flag gefunden, das den Exact-Match-Pfad inexakt macht. Optionale Flags mit Naeherung: --mtp-q4 (Q4_0-Requantisierung von Draft-Layer/Head, mtp.hpp:72) und --mtp-draft-vocab (Teilvokabular des Draft-Heads, mtp.hpp:77) aendern nur q/Akzeptanz, nicht p. Kein Bruch der Zielverteilung, aber Ergebnisse sind pro Lauf mit anderem Batch/Fenster numerisch nicht bitgleich zu Nicht-MTP (Floating-Point, abgeleitet; Verteilung bleibt gleich).

## Offen
- Kernel-Verifikation (GPU-Verifier gegen Host-Referenz: engine/cmake/strata_gpu_engine.cmake:1047) nicht gelesen.
- GGUF-MTP-Tensoren des Modells am Pin ungeprueft.

## Nachtrag (Hauptsession, gelesen)
terminal/serve/server.py:6658-6664 (#3354): bei has_mtp und ohne explizites Sampling im Request/Config/Settings
wird `card = {}` -> Request läuft greedy statt Model-Card (T 0,6). Weder ~/bench/heretic/tool-test.py noch
/etc/llama-server/poly/coding.json setzen temperature/top_p/top_k/min_p. Eine MTP-Variante braucht daher einen
Sampling-Block in der Config (sampling_defaults), sonst misst die Kontrollmessung greedy+MTP gegen T0,6 ohne MTP.
