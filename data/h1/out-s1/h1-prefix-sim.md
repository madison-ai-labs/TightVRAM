# H1 – Neuverarbeitung je Variante (gerechnet, Token)

Session: https://github.com/ggml-org/llama.cpp @ a866b4ade, seed 1, 73 Nachrichten, 8 User-Nachrichten. Template aus `Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf`. n_batch 4096, n_ubatch 4096.

Untergrenze (nur Anhängen, Thinking an): **42638** neue Token über die Session.

| Variante | Engine | verarbeitet gesamt | davon neu | davon Checkpoint-Verlust | nach User-Nachricht | nach Tool-Ergebnis | max. Prompt | × Untergrenze |
|---|---|---|---|---|---|---|---|---|
| think_on-client_reasoning_no-preserve_no | llama_cms8192 | 78351 | 78218 | 133 | 34682 | 43669 | 45236 | 1.84 |
| think_on-client_reasoning_no-preserve_no | llama_cms2048 | 78346 | 78218 | 128 | 34677 | 43669 | 45236 | 1.84 |
| think_on-client_reasoning_no-preserve_no | poly | 115011 | 78218 | 36793 | 71426 | 43585 | 45236 | 2.70 |
| think_on-client_reasoning_no-preserve_no | rs | 196340 | 78218 | 118519 | 152643 | 43697 | 45236 | 4.60 |
| think_on-client_reasoning_yes-preserve_no | llama_cms8192 | 76613 | 76599 | 14 | 34647 | 41966 | 46353 | 1.80 |
| think_on-client_reasoning_yes-preserve_no | llama_cms2048 | 76648 | 76599 | 49 | 34682 | 41966 | 46353 | 1.80 |
| think_on-client_reasoning_yes-preserve_no | poly | 115440 | 76599 | 38841 | 73474 | 41966 | 46353 | 2.71 |
| think_on-client_reasoning_yes-preserve_no | rs | 206800 | 76599 | 130598 | 152643 | 54157 | 46353 | 4.85 |
| think_on-client_reasoning_yes-preserve_yes | llama_cms8192 | 42638 | 42638 | 0 | 672 | 41966 | 57956 | 1.00 |
| think_on-client_reasoning_yes-preserve_yes | llama_cms2048 | 42638 | 42638 | 0 | 672 | 41966 | 57956 | 1.00 |
| think_on-client_reasoning_yes-preserve_yes | poly | 42638 | 42638 | 0 | 672 | 41966 | 57956 | 1.00 |
| think_on-client_reasoning_yes-preserve_yes | rs | 57734 | 42638 | 15493 | 3577 | 54157 | 57956 | 1.35 |
| think_on-client_reasoning_no-preserve_yes | llama_cms8192 | 45504 | 45399 | 105 | 1835 | 43669 | 45364 | 1.07 |
| think_on-client_reasoning_no-preserve_yes | llama_cms2048 | 45504 | 45399 | 105 | 1835 | 43669 | 45364 | 1.07 |
| think_on-client_reasoning_no-preserve_yes | poly | 45399 | 45399 | 0 | 1814 | 43585 | 45364 | 1.06 |
| think_on-client_reasoning_no-preserve_yes | rs | 45142 | 45399 | 140 | 1445 | 43697 | 45364 | 1.06 |
| think_off | llama_cms8192 | 76671 | 76671 | 0 | 34649 | 42022 | 45238 | 1.80 |
| think_off | llama_cms2048 | 76708 | 76671 | 37 | 34686 | 42022 | 45238 | 1.80 |
| think_off | poly | 113464 | 76671 | 36793 | 71442 | 42022 | 45238 | 2.66 |
| think_off | rs | 196412 | 76671 | 120138 | 152659 | 43753 | 45238 | 4.61 |
