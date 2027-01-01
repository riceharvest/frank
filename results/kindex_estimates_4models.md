# KIndex / KaiBrix Calibration Summary (Frank R1)

Snapshot source: `/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/scratch/kindex_bootstrap.json`

| Model | Tier | no_emb (GB) | bpw | KL (mnat) | dPPL (%) | Est. KaiBrix | 95% Band | Nearest Pareto Leader |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Qwen4-35B-A3B | `nl/` | 21.32 | 4.76 | 35.6 | -0.23% | **94.9** | [92.3, 97.6] | Honkware/Qwen4-35B-A3B-exl3-HQ-5.00bpw (21.42G -> 95.1) |
| Qwen4-35B-A3B | `compact/` | 14.25 | 3.60 | - | - | **84.2** | [81.5, 86.8] | beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw (14.12G -> 82.1) |
| Qwen4-35B-A3B | `q2/` | 12.02 | 3.28 | - | - | **71.3** | [67.9, 74.8] | kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · Q2_K_S (11.97G -> 71.2) |
| Qwen4-35B-A3B | `q2-xs/` | 8.58 | 2.80 | - | - | **45.6** | [43.1, 48.2] | kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · IQ2_XXS (7.97G -> 36.3) |
| Muse-Glimmer-1.5-30B | `nl/` | 17.17 | 6.33 | 8.2 | +0.32% | **99.2** | [95.7, 100.0] | spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-5.10bpw (17.09G -> 99.3) |
| Muse-Glimmer-1.5-30B | `compact/` | 13.28 | 4.05 | - | - | **94.0** | [90.7, 97.3] | felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw (13.32G -> 94.1) |
| Muse-Glimmer-1.5-30B | `q2/` | 10.40 | 3.28 | - | - | **84.7** | [81.4, 88.1] | Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw (10.46G -> 84.9) |
| Muse-Glimmer-1.5-30B | `q2-xs/` | 6.91 | 2.22 | - | - | **49.7** | [46.3, 53.0] | florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 2.00bpw-Attn2.50 (7.34G -> 54.4) |
| Inkling-2-Mini | `nl/` | 15.29 | 5.11 | - | - | **98.2** | [95.2, 100.0] | unsloth/Inkling-2-Mini-GGUF · UD-IQ4_XS (15.23G -> 98.2) |
| Inkling-2-Mini | `compact/` | 10.93 | 3.79 | - | - | **96.6** | [93.7, 99.6] | turboderp/Inkling-2-Mini-exl3 · 3.10bpw (10.46G -> 96.1) |
| Inkling-2-Mini | `q2/` | 8.09 | 2.59 | - | - | **89.5** | [86.5, 92.4] | kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_S (7.74G -> 88.6) |
| Inkling-2-Mini | `q2-xs/` | 6.99 | 2.25 | - | - | **82.6** | [79.5, 85.7] | kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_XXS (6.24G -> 74.9) |
| Mistral 5 Nano | `nl/` | 58.12 | 5.03 | - | - | **99.2** | [96.2, 100.0] | ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF · MXFP4 (52.51G -> 99.2) |
| Mistral 5 Nano | `compact/` | 36.51 | 3.03 | - | - | **92.7** | [89.7, 95.7] | turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_3.12bpw (37.30G -> 94.5) |
| Mistral 5 Nano | `q2/` | 24.46 | 2.06 | - | - | **60.3** | [57.3, 63.3] | Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-1.75bpw (24.25G -> 56.1) |
| Mistral 5 Nano | `q2-xs/` | 20.98 | 1.79 | - | - | **31.4** | [28.4, 34.5] | Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-1.75bpw (24.25G -> 56.1) |

## Key KIndex Pareto Anchors

- **Qwen4-35B-A3B**: 7.89G=31.5 (fitq2), 7.97G=36.3 (gguf-itq), 9.97G=55.9 (gguf-itq), 10.26G=59.1 (exl3), 11.97G=71.2 (gguf-itq), 12.15G=71.8 (exlr8)
- **Muse-Glimmer-1.5-30B**: 6.25G=38.5 (exl3), 7.34G=54.4 (basalt-stq), 8.48G=60.3 (mlx-tcq), 8.89G=72.3 (exl3), 8.91G=76.1 (basalt-stq), 9.92G=84.3 (basalt-stq)
- **Inkling-2-Mini**: 4.79G=63.2 (kaiptq_gguf), 4.99G=66.8 (kaiptq_gguf), 6.24G=74.9 (kaiptq_gguf), 7.74G=88.6 (kaiptq_gguf), 9.74G=92.1 (kaiptq_gguf), 10.46G=96.1 (exl3)
- **Mistral 5 Nano**: 24.25G=56.1 (sushi-stq), 25.51G=75.6 (exl3), 26.75G=83.2 (gyro-gguf), 29.48G=83.3 (gguf), 31.25G=88.1 (exl3), 34.92G=88.6 (sushi-stq)
