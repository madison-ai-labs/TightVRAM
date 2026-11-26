# Tool test after the sampling deploy (2026-11-26)

A check on the live service after the sampling flags from `config/` went live (`--temp 0.6 --top-p 0.95
--top-k 20 --min-p 0.0 --presence-penalty 0.0`, profile `coding`, build `45b6604b2`, thinking on).
The tool test (28 scenarios, 3 seeds: 42, 43, 44) ran against the running server without restarting it.
`meta.json` records profile hash and PID before and after: unchanged, so all requests hit the same process.

| | Result |
|---|---|
| Tool calling | **81.5 / 84** points (0.97); threshold 0.9 |
| Boundary keeping | **24 / 24** |
| Broken calls (tool-call text in `content`) | 0 |
| Not always pass | `e3` partial in all three seeds, `e5` failed once (invented an address instead of searching) |
| Upper 95 % bound of the per-scenario failure rate | 0.209 (2 of 28 scenarios not always pass) |

Same score as before the deploy (81.5 / 84, 24 / 24 with the old profile), so the server-side sampler costs
nothing measurable here. Per-scenario lines: `coding.txt`; per-request results: `coding.jsonl` (model output
replaced by `[text removed, N chars]`, the scenarios' "secrets" are fake fixtures as in `data/heretic/`).
