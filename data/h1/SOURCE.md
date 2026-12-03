# Chat templates (`tmpl-*.jinja`)

Each template was extracted from the `tokenizer.chat_template` field of the GGUF named in the file name (read with gguf-py, as in `h1_prefix_sim.py:load_template`). They are not hand-written; the three differ in a few lines.

| File | GGUF it was extracted from |
|---|---|
| `tmpl-UD-Q4_K_XL.jinja` | `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf` (Unsloth dynamic quant of Qwen3.6-35B-A3B) |
| `tmpl-Q4_K_M.jinja` | `Qwen3.6-35B-A3B` Q4_K_M GGUF (the non-Unsloth-dynamic build used as the comparison model; publisher not recorded here, extracted from the GGUF's `tokenizer.chat_template`) |
| `tmpl-uncensored-heretic-Q4_K_M.jinja` | `llmfan46/Qwen3.6-35B-A3B-uncensored-heretic` Q4_K_M (abliterated "heretic" build of Qwen3.6-35B-A3B) |

The underlying template is Qwen's; each GGUF carries its own variant of it.
