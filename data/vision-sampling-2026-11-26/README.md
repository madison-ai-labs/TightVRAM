# Screenshot transcription after the sampling deploy (2026-11-26)

Does the server-side sampler (temperature 0.6 instead of the 0 the earlier image runs sent) hurt reading
screenshots? Six 1280-px test images (code, diagram, error message, ladder, table, web page) from the
`data/bild-latenz/` series, transcribed twice with the server's sampling (`Card1`, `Card2`), compared with the
temperature-0 run of 2026-11-11 (`T0`). `lauf.sh` is the run, `scripts/` the scoring, `vergleich.txt` the table.

- *probes*: fixed strings that must appear in the transcription; *cer*: character error rate; *zeile*: line
  error rate (missing, merged or extra lines); *tok*: output tokens; *stop*: finished normally.
- Code, diagram, error message, ladder: within ±1 probe and ±1 % CER of T0 in both passes.
- Table (pass 1) and web page (pass 2): same probes and nearly the same CER, but 67 % / 49 % line errors:
  the content is there, the line layout differs. The other pass matches T0.
- The profile file's SHA256 was the same before and after (`raw/profil-*.txt`).

So the sampler adds run-to-run variation in layout, not in what is read. `raw/p2_quality.jsonl` has the
per-image scores; the transcribed text itself is replaced by `[text removed, N chars]`.
