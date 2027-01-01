# Frank Cross-Format vs KIndex Comparison

Snapshot source: `/home/dario/.gemini/antigravity-cli/brain/67130376-b474-42e6-965b-b1c99d406b85/scratch/kindex_bootstrap.json`

## Frank Shipped Tiers (`nl/`, `compact/`, `q2/`, `q2-xs/`) Across Flagship Models

| Model | Tier | Disk (`GB` / `GiB`) | `no_emb` (GB) | `bpw` | KL (mnat) | ΔPPL | Est. KaiBrix | 95% Band | Live Speed (`tok/s`) | Nearest KIndex Pareto |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| Qwen4-35B-A3B | `nl/` | 33.79G / 31.47GiB | 21.316 | 4.7568 | 35.58 | -0.23% | **94.94** | [92.27, 97.61] | B70: 123.89 | Honkware/Qwen4-35B-A3B-exl3-HQ-5.00bpw (95.1) |
| Qwen4-35B-A3B | `compact/` | 25.54G / 23.79GiB | 14.246 | 3.5963 | — | — | **84.18** | [81.54, 86.83] | — | beamster/Qwen4-35B-A3B-Sushi-STQ-3bpw (82.1) |
| Qwen4-35B-A3B | `q2/` | 23.32G / 21.72GiB | 12.023 | 3.2833 | — | — | **71.35** | [67.92, 74.78] | — | kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · Q2_K_S (71.2) |
| Qwen4-35B-A3B | `q2-xs/` | 19.87G / 18.51GiB | 8.577 | 2.7981 | — | — | **45.64** | [43.08, 48.20] | — | kaitchup/Qwen4-35B-A3B-chimachima-kaiPTQ · IQ2_XXS (36.3) |
| Muse-Glimmer-1.5-30B | `nl/` | 23.57G / 21.95GiB | 17.171 | 6.3319 | 8.21 | +0.32% | **99.18** | [95.72, 100.00] | L4 B16: 169.51, B70: 27.58 | spiritbuun/Muse-Glimmer-1.5-30B-EXL3-KFC-5.10bpw (99.3) |
| Muse-Glimmer-1.5-30B | `compact/` | 15.09G / 14.05GiB | 13.283 | 4.0541 | — | — | **94.00** | [90.65, 97.35] | — | felix86lee/Muse-Glimmer-1.5-30B-FITQ2-3.8bpw (94.1) |
| Muse-Glimmer-1.5-30B | `q2/` | 12.21G / 11.37GiB | 10.399 | 3.2793 | — | — | **84.74** | [81.39, 88.09] | — | Honkware/Muse-Glimmer-1.5-30B-exl3-3.0bpw (84.9) |
| Muse-Glimmer-1.5-30B | `q2-xs/` | 8.26G / 7.69GiB | 6.910 | 2.2179 | — | — | **49.69** | [46.34, 53.04] | — | florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt · 2.00bpw-Attn2.50 (54.4) |
| Inkling-2-Mini | `nl/` | 16.86G / 15.70GiB | 15.295 | 5.1109 | — | — | **98.21** | [95.25, 100.00] | — | unsloth/Inkling-2-Mini-GGUF · UD-IQ4_XS (98.2) |
| Inkling-2-Mini | `compact/` | 12.49G / 11.63GiB | 10.928 | 3.7869 | — | — | **96.64** | [93.68, 99.60] | — | turboderp/Inkling-2-Mini-exl3 · 3.10bpw (96.1) |
| Inkling-2-Mini | `q2/` | 8.54G / 7.95GiB | 8.093 | 2.5876 | — | — | **89.47** | [86.51, 92.43] | — | kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_S (88.6) |
| Inkling-2-Mini | `q2-xs/` | 7.43G / 6.92GiB | 6.990 | 2.2532 | — | — | **82.60** | [79.52, 85.67] | — | kaitchup/Inkling-2-Mini-chimachima-kaiPTQ · Q2_K_XXS (74.9) |
| Mistral 5 Nano | `nl/` | 63.01G / 58.68GiB | 58.124 | 5.0325 | — | — | **99.20** | [96.20, 100.00] | — | ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF · MXFP4 (99.2) |
| Mistral 5 Nano | `compact/` | 37.88G / 35.28GiB | 36.507 | 3.0257 | — | — | **92.69** | [89.69, 95.70] | — | turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 · sc_3.12bpw (94.5) |
| Mistral 5 Nano | `q2/` | 25.84G / 24.06GiB | 24.463 | 2.0638 | — | — | **60.29** | [57.29, 63.29] | — | Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-1.75bpw (56.1) |
| Mistral 5 Nano | `q2-xs/` | 22.36G / 20.82GiB | 20.983 | 1.7858 | — | — | **31.45** | [28.44, 34.45] | — | Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Sushi-STQ-1.75bpw (56.1) |

## Live Consumer CUDA Verification (`NVIDIA GeForce RTX 3060 12 GiB`)

- Source: `Qwen/Qwen2.5-1.5B` (`compact`, `761.41 MiB`, `4.138 bpw`, `3.87x` vs BF16)
- `vLLM` live CUDA-graph (`35` full CG): **`102.0 tok/s`**
- `transformers` (`load_frank_model`): **`3.14 tok/s`**

### Qwen4-35B-A3B (`BF16 no_emb = 70.91 GB`)

| Checkpoint / Method | Format | `no_emb` (GB) | `bpw` | KaiBrix Score | Pareto |
| :--- | :--- | ---: | ---: | ---: | :---: |
| **Frank nl/ (near-lossless)** | `frank-nl` | 21.316 | 4.7568 | **94.94** *(est [92.27, 97.61])* | Frank |
| **Frank compact/ (compact)** | `frank-compact` | 14.246 | 3.5963 | **84.18** *(est [81.54, 86.83])* | Frank |
| **Frank q2/ (q2)** | `frank-q2` | 12.023 | 3.2833 | **71.35** *(est [67.92, 74.78])* | Frank |
| **Frank q2-xs/ (q2-xs)** | `frank-q2-xs` | 8.577 | 2.7981 | **45.64** *(est [43.08, 48.20])* | Frank |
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
| **Frank nl/ (near-lossless)** | `frank-nl` | 17.171 | 6.3319 | **99.18** *(est [95.72, 100.00])* | Frank |
| **Frank compact/ (compact)** | `frank-compact` | 13.283 | 4.0541 | **94.00** *(est [90.65, 97.35])* | Frank |
| **Frank q2/ (q2)** | `frank-q2` | 10.399 | 3.2793 | **84.74** *(est [81.39, 88.09])* | Frank |
| **Frank q2-xs/ (q2-xs)** | `frank-q2-xs` | 6.910 | 2.2179 | **49.69** *(est [46.34, 53.04])* | Frank |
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
| **Frank nl/ (near-lossless)** | `frank-nl` | 15.295 | 5.1109 | **98.21** *(est [95.25, 100.00])* | Frank |
| **Frank compact/ (compact)** | `frank-compact` | 10.928 | 3.7869 | **96.64** *(est [93.68, 99.60])* | Frank |
| **Frank q2/ (q2)** | `frank-q2` | 8.093 | 2.5876 | **89.47** *(est [86.51, 92.43])* | Frank |
| **Frank q2-xs/ (q2-xs)** | `frank-q2-xs` | 6.990 | 2.2532 | **82.60** *(est [79.52, 85.67])* | Frank |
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
| **Frank nl/ (near-lossless)** | `frank-nl` | 58.124 | 5.0325 | **99.20** *(est [96.20, 100.00])* | Frank |
| **Frank compact/ (compact)** | `frank-compact` | 36.507 | 3.0257 | **92.69** *(est [89.69, 95.70])* | Frank |
| **Frank q2/ (q2)** | `frank-q2` | 24.463 | 2.0638 | **60.29** *(est [57.29, 63.29])* | Frank |
| **Frank q2-xs/ (q2-xs)** | `frank-q2-xs` | 20.983 | 1.7858 | **31.45** *(est [28.44, 34.45])* | Frank |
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
