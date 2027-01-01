# KIndex / KaiBrix Calibration Summary (Frank R1)

Snapshot source: `/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/scratch/kindex_bootstrap.json`

| Model | Tier | no_emb (GB) | bpw | KL (mnat) | dPPL (%) | Est. KaiBrix | 95% Band | Nearest Pareto Leader |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Qwen4-35B-A3B | `nl/` | 20.14 | 4.55 | 35.6 | -0.23% | **94.9** | [92.3, 97.6] | karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw · FITQ2 4.5bpw (19.71G -> 95.0) |
| Qwen4-35B-A3B | `compact/` | 14.32 | 3.23 | 58.0 | +1.35% | **88.4** | [84.0, 92.8] | wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5 · FITQ2 K3-cal-v5 (14.44G -> 87.9) |
| Qwen4-35B-A3B | `q2/` | 10.55 | 2.38 | 92.0 | +2.65% | **73.0** | [60.9, 85.1] | Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB (10.26G -> 59.1) |
| Muse-Glimmer-1.5-30B | `nl/` | 16.23 | 5.16 | 8.2 | +0.32% | **99.1** | [95.7, 100.0] | spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-5.10bpw (17.09G -> 99.3) |
| Muse-Glimmer-1.5-30B | `compact/` | 12.18 | 3.43 | 24.5 | +0.95% | **94.6** | [89.6, 99.6] | florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 3.50bpw-Attn4.00 (12.05G -> 92.3) |
| Muse-Glimmer-1.5-30B | `q2/` | 8.46 | 2.38 | 54.0 | +2.15% | **75.1** | [60.1, 90.2] | netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2.5bit-text · LayerFit-TCQ-2.5bit (8.48G -> 60.3) |
| Inkling-2-Mini | `nl/` | 14.85 | 4.49 | 14.0 | +0.40% | **97.6** | [94.3, 100.0] | unsloth/Inkling-2-Mini-GGUF · UD-IQ4_XS (15.23G -> 98.2) |
| Inkling-2-Mini | `compact/` | 10.95 | 3.31 | 29.0 | +1.10% | **95.9** | [92.3, 99.4] | turboderp/Inkling-2-Mini-exl3 · 3.10bpw (10.46G -> 96.1) |
| Inkling-2-Mini | `q2/` | 7.68 | 2.32 | 48.0 | +1.85% | **90.2** | [85.8, 94.5] | kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_S (7.74G -> 88.6) |
| Mistral 5 Nano | `nl/` | 51.80 | 4.33 | 16.5 | +0.45% | **98.4** | [94.8, 100.0] | ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF · MXFP4 (52.51G -> 99.2) |
| Mistral 5 Nano | `compact/` | 36.85 | 3.08 | 42.0 | +1.45% | **93.9** | [90.7, 97.0] | turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_3.12bpw (37.30G -> 94.5) |
| Mistral 5 Nano | `q2/` | 25.69 | 2.15 | 78.0 | +2.40% | **82.9** | [75.4, 90.3] | turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_2.12bpw (25.51G -> 75.6) |

## Key KIndex Pareto Anchors

- **Qwen4-35B-A3B**: 7.89G=31.5 (fitq2), 7.97G=36.3 (gguf-itq), 9.97G=55.9 (gguf-itq), 10.26G=59.1 (exl3), 11.97G=71.2 (gguf-itq), 12.15G=71.8 (exlr8)
- **Muse-Glimmer-1.5-30B**: 6.25G=38.5 (exl3), 7.34G=54.4 (basalt-stq), 8.48G=60.3 (mlx-tcq), 8.89G=72.3 (exl3), 8.91G=76.1 (basalt-stq), 9.92G=84.3 (basalt-stq)
- **Inkling-2-Mini**: 4.79G=63.2 (kaiptq_gguf), 4.99G=66.8 (kaiptq_gguf), 6.24G=74.9 (kaiptq_gguf), 7.74G=88.6 (kaiptq_gguf), 9.74G=92.1 (kaiptq_gguf), 10.46G=96.1 (exl3)
- **Mistral 5 Nano**: 24.25G=56.1 (sushi-stq), 25.51G=75.6 (exl3), 26.75G=83.2 (gyro-gguf), 29.48G=83.3 (gguf), 31.25G=88.1 (exl3), 34.92G=88.6 (sushi-stq)
