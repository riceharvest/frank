# Frank Cross-Format vs KIndex Comparison

Snapshot source: `/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/scratch/kindex_bootstrap.json`

## Frank (`nl/`, `compact/`, `q2/`) Overview Across Flagship Models

| Model | Tier | `no_emb` (GB) | `bpw` | KL (mnat) | ΔPPL | Est. KaiBrix | 95% Band | Live Speed (`tok/s`) | Nearest KIndex Pareto |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| Qwen4-35B-A3B | `nl/` | 20.14 | 4.55 | 35.58 | -0.23% | **94.9** | [92.3, 97.6] | B70: 123.9 | karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw · FITQ2 4.5bpw (95.0) |
| Qwen4-35B-A3B | `compact/` | 14.32 | 3.23 | 58.00 | +1.35% | **88.4** | [84.0, 92.8] | — | wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5 · FITQ2 K3-cal-v5 (87.9) |
| Qwen4-35B-A3B | `q2/` | 10.55 | 2.38 | 92.00 | +2.65% | **73.0** | [60.9, 85.1] | — | Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB (59.1) |
| Muse-Glimmer-1.5-30B | `nl/` | 16.23 | 5.16 | 8.21 | +0.32% | **99.1** | [95.7, 100.0] | L4 B16: 169.5, B70: 27.6 | spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-5.10bpw (99.3) |
| Muse-Glimmer-1.5-30B | `compact/` | 12.18 | 3.43 | 24.50 | +0.95% | **94.6** | [89.6, 99.6] | — | florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 3.50bpw-Attn4.00 (92.3) |
| Muse-Glimmer-1.5-30B | `q2/` | 8.46 | 2.38 | 54.00 | +2.15% | **75.1** | [60.1, 90.2] | — | netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2.5bit-text · LayerFit-TCQ-2.5bit (60.3) |
| Inkling-2-Mini | `nl/` | 14.85 | 4.49 | 14.00 | +0.40% | **97.6** | [94.3, 100.0] | — | unsloth/Inkling-2-Mini-GGUF · UD-IQ4_XS (98.2) |
| Inkling-2-Mini | `compact/` | 10.95 | 3.31 | 29.00 | +1.10% | **95.9** | [92.3, 99.4] | — | turboderp/Inkling-2-Mini-exl3 · 3.10bpw (96.1) |
| Inkling-2-Mini | `q2/` | 7.68 | 2.32 | 48.00 | +1.85% | **90.2** | [85.8, 94.5] | — | kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_S (88.6) |
| Mistral 5 Nano | `nl/` | 51.80 | 4.33 | 16.50 | +0.45% | **98.4** | [94.8, 100.0] | — | ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF · MXFP4 (99.2) |
| Mistral 5 Nano | `compact/` | 36.85 | 3.08 | 42.00 | +1.45% | **93.9** | [90.7, 97.0] | — | turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_3.12bpw (94.5) |
| Mistral 5 Nano | `q2/` | 25.69 | 2.15 | 78.00 | +2.40% | **82.9** | [75.4, 90.3] | — | turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_2.12bpw (75.6) |

### Qwen4-35B-A3B (`BF16 no_emb = 70.91 GB`)

| Checkpoint / Method | Format | `no_emb` (GB) | `bpw` | KaiBrix Score | Pareto |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Frank nl/ (NVFP4 + FP8 spine)** | `frank-nl` | 20.14 | 4.55 | **94.9** *(est [92.3, 97.6])* | Frank |
| **Frank compact/ (Mode-C n16=44 + top-2 NVFP4 + SVD)** | `frank-compact` | 14.32 | 3.23 | **88.4** *(est [84.0, 92.8])* | Frank |
| **Frank q2/ (Mode-C n16=28..36 + top-1 NVFP4 + SVD, 12GB in-VRAM)** | `frank-q2` | 10.55 | 2.38 | **73.0** *(est [60.9, 85.1])* | Frank |
| Morrowmake/Qwen4-35B-A3B-FITQ2-1.75bpw · FITQ2 1.75bpw | `fitq2` | 7.89 | 1.78 | 31.5 | yes |
| kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · IQ2_XXS | `gguf-itq` | 7.97 | 1.80 | 36.3 | yes |
| kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · IQ2_XS | `gguf-itq` | 9.97 | 2.25 | 55.9 | yes |
| Mia-AiLab/Qwen4-35B-A3B-EXL3-v3-12GB | `exl3` | 10.26 | 2.32 | 59.1 | yes |
| kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · Q2_K_S | `gguf-itq` | 11.97 | 2.70 | 71.2 | yes |
| kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 · EXLR8 bit245-k4d | `exlr8` | 12.15 | 2.74 | 71.8 | yes |
| Morrowmake/Qwen4-35B-A3B-FITQ2-2.75bpw · FITQ2 2.75bpw | `fitq2` | 12.21 | 2.76 | 78.6 | yes |
| florian862-art/Qwen4-35B-A3B-STQ-Basalt · 2.75bpw | `basalt-stq` | 13.64 | 3.08 | 81.1 | yes |
| beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw | `sushi-stq` | 14.12 | 3.19 | 82.1 | yes |
| wrldsuksgo2mars/Qwen4-35B-A3B-FITQ2-K3-cal-v5 · FITQ2 K3-cal-v5 | `fitq2` | 14.44 | 3.26 | 87.9 | yes |
| spiritbuun/Qwen4-35B-A3B-EXL3-KFC-3.50bpw | `exl3` | 15.95 | 3.60 | 89.9 | yes |
| Morrowmake/Qwen4-35B-A3B-FITQ2-3.75bpw · FITQ2 3.75bpw | `fitq2` | 16.52 | 3.73 | 90.2 | yes |
| kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · Q3_K_S-v4d | `gguf-itq` | 16.81 | 3.79 | 90.8 | yes |
| aktor-lab/Qwen4-35B-A3B-FITQ-4.00bpw | `fitq` | 17.73 | 4.00 | 93.5 | yes |
| beamster/Qwen4-35B-A3B-Sushi-STQ-4bpw | `sushi-stq` | 18.15 | 4.10 | 93.0 | — |
| florian862-art/Qwen4-35B-A3B-STQ-Basalt · 4.00bpw | `basalt-stq` | 18.68 | 4.21 | 91.4 | — |
| turboderp/Qwen4-35B-A3B-exl3 · 4.17bpw | `exl3` | 18.78 | 4.24 | 94.0 | yes |
| kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 · EXLR8 K4 | `exlr8` | 19.07 | 4.30 | 94.3 | yes |
| karwin7664/Qwen4-35B-A3B-FITQ2-4.5bpw · FITQ2 4.5bpw | `fitq2` | 19.71 | 4.45 | 95.0 | yes |
| inferRouter/Qwen4-35B-A3B-AWQ-CS-v1 · AWQ-W4A16 | `awq` | 21.37 | 4.82 | 78.8 | — |
| Honkware/Qwen4-35B-A3B-exl3-HQ-5.00bpw | `exl3` | 21.42 | 4.83 | 95.1 | yes |
| nvidia/Qwen4-35B-A3B-NVFP4 | `nvfp4` | 22.75 | 5.13 | 87.6 | — |
| turboderp/Qwen4-35B-A3B-exl3 · 5.13bpw | `exl3` | 22.87 | 5.16 | 96.1 | yes |
| kindlingai/Qwen4-35B-A3B-exlr8-k2-k3-k4 · EXLR8 bit555 | `exlr8` | 25.31 | 5.71 | 94.6 | — |
| 0xWhiteMage/Qwen4-35B-A3B-Kearuga-FITQ2-5.7bpw · FITQ2 5.7bpw | `fitq2` | 25.63 | 5.78 | 96.4 | yes |
| unsloth/Qwen4-35B-A3B-GGUF · UD-Q6_K_XL | `gguf` | 29.89 | 6.74 | 96.6 | yes |
| Qwen/Qwen4-35B-A3B-FP8 | `fp8` | 36.85 | 8.31 | 95.7 | — |
| unsloth/Qwen4-35B-A3B-GGUF · UD-Q8_K_XL (UD 3.5) | `gguf` | 40.62 | 9.17 | 97.2 | yes |

### Muse-Glimmer-1.5-30B (`BF16 no_emb = 56.86 GB`)

| Checkpoint / Method | Format | `no_emb` (GB) | `bpw` | KaiBrix Score | Pareto |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Frank nl/ (NVFP4 + SVD-64/32 + FP8 attn)** | `frank-nl` | 16.23 | 5.16 | **99.1** *(est [95.7, 100.0])* | Frank |
| **Frank compact/ (Mode-C n16=48 mixed-rate + SVD-64/32 + svh)** | `frank-compact` | 12.18 | 3.43 | **94.6** *(est [89.6, 99.6])* | Frank |
| **Frank q2/ (Mode-C n16=28..36 + SVD-64/32 + svh, 12GB in-VRAM)** | `frank-q2` | 8.46 | 2.38 | **75.1** *(est [60.1, 90.2])* | Frank |
| oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR · 1.9bpw-OR-EXL3 | `exl3` | 6.25 | 1.76 | 38.5 | yes |
| florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 2.00bpw-Attn2.50 | `basalt-stq` | 7.34 | 2.07 | 54.4 | yes |
| netprojects/Muse-Glimmer-1.5-30B-LayerFit-TCQ-MLX-2.5bit-text · LayerFit-TCQ-2.5bit | `mlx-tcq` | 8.48 | 2.39 | 60.3 | yes |
| Honkware/Muse-Glimmer-1.5-30B-exl3-2.5bpw | `exl3` | 8.89 | 2.50 | 72.3 | yes |
| florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 2.50bpw-Attn3.00 | `basalt-stq` | 8.91 | 2.51 | 76.1 | yes |
| LoSboccacc/Muse-Glimmer-1.5-30B-STQ-2.91bpw-RCO-Hybrid-Basalt | `basalt-stq` | 9.92 | 2.79 | 84.3 | yes |
| Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw | `exl3` | 10.46 | 2.94 | 84.9 | yes |
| florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 3.00bpw-Attn3.50 | `basalt-stq` | 10.48 | 2.95 | 88.5 | yes |
| kaitchup/Muse-Glimmer-1.5-30B-chimachima-kaiPTQ · IQ2_M | `gguf-itq` | 11.49 | 3.23 | 89.5 | yes |
| spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-3.35bpw | `exl3` | 11.59 | 3.26 | 91.6 | yes |
| florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 3.50bpw-Attn4.00 | `basalt-stq` | 12.05 | 3.39 | 92.3 | yes |
| karwin7664/Muse-Glimmer-1.5-30B-FITQ-3.5bpw · t3p5 | `fitq` | 12.36 | 3.48 | 86.4 | — |
| felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw | `fitq2` | 13.32 | 3.75 | 94.1 | yes |
| Honkware/Muse-Glimmer-1.5-30B-exl3-SC-4.0bpw | `exl3` | 13.61 | 3.83 | 96.1 | yes |
| spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-4.35bpw | `exl3` | 14.74 | 4.15 | 98.5 | yes |
| meta-models/Muse-Glimmer-1.5-30B-NVFP4 | `nvfp4` | 14.91 | 4.20 | 84.0 | — |
| kindlingai/muse-glimmer-1.5-30b-exlr8 · EXLR8-k4 | `exlr8` | 15.29 | 4.30 | 95.6 | — |
| stelterlab/Muse-Glimmer-1.5-30B-W4A16-AWQ | `awq` | 15.77 | 4.44 | 84.4 | — |
| spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-5.10bpw | `exl3` | 17.09 | 4.81 | 99.3 | yes |
| Honkware/Muse-Glimmer-1.5-30B-exl3-6.0bpw | `exl3` | 19.90 | 5.60 | 99.6 | yes |
| wrldsuksgo2mars/Muse-Glimmer-1.5-30B-FITQ2-K6 | `fitq2` | 21.58 | 6.07 | 99.6 | — |
| unsloth/Muse-Glimmer-1.5-30B-GGUF · UD-Q6_K_XL | `gguf` | 24.80 | 6.98 | 99.7 | yes |
| Firworks/Muse-Glimmer-1.5-30B-fp8 · FP8-Block128 | `fp8` | 27.86 | 7.84 | 97.7 | — |
| ggml-org/Muse-Glimmer-1.5-30B-GGUF · Q8_0 | `gguf` | 28.17 | 7.93 | 99.8 | yes |

### Inkling-2-Mini (`BF16 no_emb = 52.96 GB`)

| Checkpoint / Method | Format | `no_emb` (GB) | `bpw` | KaiBrix Score | Pareto |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Frank nl/ (NVFP4 + 3x-loop Law-5 + FP8 attn)** | `frank-nl` | 14.85 | 4.49 | **97.6** *(est [94.3, 100.0])* | Frank |
| **Frank compact/ (Mode-C n16=44 + loop-core NVFP4)** | `frank-compact` | 10.95 | 3.31 | **95.9** *(est [92.3, 99.4])* | Frank |
| **Frank q2/ (Mode-C n16=28..36 + loop-core NVFP4, 8-12GB in-VRAM)** | `frank-q2` | 7.68 | 2.32 | **90.2** *(est [85.8, 94.5])* | Frank |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q1_0_XS | `kaiptq_gguf` | 4.79 | 1.45 | 63.2 | yes |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q1_0_S | `kaiptq_gguf` | 4.99 | 1.51 | 66.8 | yes |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_XXS | `kaiptq_gguf` | 6.24 | 1.89 | 74.9 | yes |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_S | `kaiptq_gguf` | 7.74 | 2.34 | 88.6 | yes |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q3_K_S | `kaiptq_gguf` | 9.74 | 2.94 | 92.1 | yes |
| turboderp/Inkling-2-Mini-exl3 · 3.10bpw | `exl3` | 10.46 | 3.16 | 96.1 | yes |
| kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q3_K_M | `kaiptq_gguf` | 11.67 | 3.53 | 97.1 | yes |
| turboderp/Inkling-2-Mini-exl3 · 4.10bpw | `exl3` | 13.69 | 4.14 | 97.9 | yes |
| unsloth/Inkling-2-Mini-GGUF · UD-IQ4_XS | `gguf` | 15.23 | 4.60 | 98.2 | yes |
| unsloth/Inkling-2-Mini-GGUF · UD-Q4_K_M | `gguf` | 16.11 | 4.87 | 98.3 | yes |
| turboderp/Inkling-2-Mini-exl3 · 5.10bpw | `exl3` | 16.75 | 5.06 | 98.2 | — |
| unsloth/Inkling-2-Mini-GGUF · UD-Q8_K_XL | `gguf` | 21.93 | 6.63 | 98.4 | yes |

### Mistral 5 Nano (`BF16 no_emb = 191.20 GB`)

| Checkpoint / Method | Format | `no_emb` (GB) | `bpw` | KaiBrix Score | Pareto |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Frank nl/ (NVFP4 + Law-5 GDP/DSA/FP32 spine)** | `frank-nl` | 51.80 | 4.33 | **98.4** *(est [94.8, 100.0])* | Frank |
| **Frank compact/ (Mode-C n16=44 + top-2 NVFP4 + SVD)** | `frank-compact` | 36.85 | 3.08 | **93.9** *(est [90.7, 97.0])* | Frank |
| **Frank q2/ (Mode-C n16=28..36 + top-1 NVFP4 + SVD, 32GB in-VRAM)** | `frank-q2` | 25.69 | 2.15 | **82.9** *(est [75.4, 90.3])* | Frank |
| Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-1.75bpw | `sushi-stq` | 24.25 | 2.03 | 56.1 | yes |
| turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_2.12bpw | `exl3` | 25.51 | 2.13 | 75.6 | yes |
| agentionai/NemoChonk-Nano-95B-A7B-Preview-Gyro-GGUF · M-Fast | `gyro-gguf` | 26.75 | 2.24 | 83.2 | yes |
| kaitchup/NemoChonk-Nano-95B-A7B-Preview-chimachima-kaiPTQ | `gguf` | 29.48 | 2.47 | 83.3 | yes |
| turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_2.60bpw | `exl3` | 31.25 | 2.62 | 88.1 | yes |
| beamster/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-2.75bpw | `sushi-stq` | 34.92 | 2.92 | 88.6 | yes |
| turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_3.12bpw | `exl3` | 37.30 | 3.12 | 94.5 | yes |
| turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_3.60bpw | `exl3` | 43.04 | 3.60 | 97.4 | yes |
| Xylolabs/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF · Q3_K_XL | `gguf` | 49.12 | 4.11 | 98.0 | yes |
| unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF · UD-Q3_K_XL | `gguf` | 49.23 | 4.12 | 98.1 | yes |
| ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF · MXFP4 | `gguf` | 52.51 | 4.39 | 99.2 | yes |
