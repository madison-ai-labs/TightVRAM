ggml_cuda_init: found 1 CUDA devices (Total VRAM: 7839 MiB):
  Device 0: NVIDIA GeForce RTX 3070, compute capability 8.6, VMM: yes, VRAM: 7839 MiB
| model                          |       size |     params | backend    | ngl |  n_cpu_moe | n_batch | n_ubatch |  fa |            test |                  t/s |
| ------------------------------ | ---------: | ---------: | ---------- | --: | ---------: | ------: | -------: | --: | --------------: | -------------------: |
| qwen35moe 35B.A3B Q4_K - Medium |  20.81 GiB |    34.66 B | CUDA       |  99 |         40 |    4096 |     4096 |   1 |           tg128 |         36.48 ± 1.25 |

build: 45b6604b2 (12156)
