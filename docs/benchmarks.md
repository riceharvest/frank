# Frank (`FRK1`) Detailed Benchmarks, Live 16-Tier Quality Receipts & H2H Comparisons

All numbers below derive directly from verified ground-truth receipts in [`results/`](../results/):
- Finalized 4-model Mode-C v2 FRK1 receipts: [`muse_glimmer_30b_frank_receipt.json`](../results/muse_glimmer_30b_frank_receipt.json), [`qwen4_35b_a3b_frank_receipt.json`](../results/qwen4_35b_a3b_frank_receipt.json), [`inkling2_mini_frank_receipt.json`](../results/inkling2_mini_frank_receipt.json), [`mistral_5_nano_frank_receipt.json`](../results/mistral_5_nano_frank_receipt.json)
- Live 16-tier Intel Arc Pro B70 quality & coherence matrix: [`b70_all_16_tiers_quality.json`](../results/b70_all_16_tiers_quality.json)
- Live B70 H2H comparisons: [`b70_quantsep_2m_muse_h2h.json`](../results/b70_quantsep_2m_muse_h2h.json), [`b70_xe_serve_qwen4_quantsep_2m.json`](../results/b70_xe_serve_qwen4_quantsep_2m.json), [`b70_xe_serve_qwen4_h2h_microbenches.json`](../results/b70_xe_serve_qwen4_h2h_microbenches.json), [`b70_h2h_inkling_and_mistral_nl.json`](../results/b70_h2h_inkling_and_mistral_nl.json)
- Live NVIDIA CUDA receipts: [`colab_l4_muse_glimmer_30b_v2_marlin_svd.json`](../results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json), [`colab_l4_qwen4_35b_a3b_e2e.json`](../results/colab_l4_qwen4_35b_a3b_e2e.json), [`rtx3060_vllm_frk1_live.json`](../results/rtx3060_vllm_frk1_live.json)

---

## 1. All 16 Shipped Tiers — Live Intel Arc Pro B70 Quality Matrix

Measured live on Intel Arc Pro B70 (`xe-serve --eval-prefill-logits` across 4 held-out `QuantSep-2m` domains: `code_ast`, `comp_math`, `agent_30t`, `rare_long_ctx`, plus live greedy Python decode smoke gate). Receipt: [`b70_all_16_tiers_quality.json`](../results/b70_all_16_tiers_quality.json).

| Model | Tier | Target GPU | Disk (`GiB`) | LM GPU VRAM | `bpw` | Comp. vs BF16 | B70 PPL (↓) | ΔPPL vs `nl/` | KL vs `nl/` (↓) | JSD (↓) | Top-1 / Top-5 (↑) | Conf. Flips ≥1n (↓) | CVaR 5% / 1% (↓) | Live B70 Gate |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- | :--- |
| **Inkling-2-Mini** (`1,020` tok) | `nl/` | `24–32 GB` | `15.70` | `15.70 GiB` | `5.11` | `3.13×` | `5.0553` | `ref` | `0.0` | `0.0` | `100.0% / 100.0%` | `0.00%` | `9.23 / 12.02` | PASS (`72.9 tok/s`) |
| **Inkling-2-Mini** | `compact/` | `16 GB` | `11.63` | `11.63 GiB` | `3.79` | `4.23×` | `5.3398` | `+5.63%` | `59.4 mnat` | `14.8` | `90.8% / 100.0%` | `1.13%` | `8.92 / 11.11` | PASS (`173.7 tok/s`) |
| **Inkling-2-Mini** | `q2/` | `12 GB` | `7.89` | `7.89 GiB` | `2.57` | `6.23×` | `5.9578` | `+17.85%` | `199.5 mnat` | `48.8` | `85.0% / 98.0%` | `4.23%` | `8.90 / 10.83` | PASS (`47.4 tok/s`) |
| **Inkling-2-Mini** | `q2-xs/` | `8 GB` | `5.85` | `5.85 GiB` | `1.93` | `8.40×` | `9.9013` | `+95.86%` | — | — | — | — | `9.68 / 11.76` | PASS (`44.8 tok/s`) |
| **Muse-30B** (`2,044` tok) | `nl/` | `24–32 GB` | `21.95` | `20.90 GiB` | `6.33` | `2.53×` | `4.0344` | `ref` | `0.0` | `0.0` | `100.0% / 100.0%` | `0.00%` | `8.60 / 11.12` | PASS (`27.6 tok/s` `tg256`) |
| **Muse-30B** | `compact/` | `16 GB` | `14.93` | `13.88 GiB` | `4.60` | `3.72×` | `4.3532` | `+7.90%` | `82.6 mnat` | `18.6` | `89.6% / 98.9%` | `1.71%` | `8.71 / 10.97` | PASS (`5.4 tok/s`) |
| **Muse-30B** | `q2/` | `12 GB` | `10.32` | `9.27 GiB` | `3.18` | `5.37×` | `6.5666` | `+62.77%` | `468.6 mnat` | `93.8` | `77.2% / 91.6%` | `11.70%` | `9.31 / 11.36` | PASS (`25.0 tok/s`) |
| **Muse-30B** | `q2-xs/` | `10–12 GB` | `9.85` | `8.80 GiB` | `2.84` | `5.63×` | `6.7786` | `+68.02%` | — | — | — | — | `9.45 / 11.56` | PASS (`7.2 tok/s`) |
| **Qwen4-35B-A3B** (`1,020` tok) | `nl/` | `24–32 GB` | `31.47` | `21.63 GiB` (+`9.84G` PLE) | `4.76` | `3.36×` | `4.1949` | `ref` | `0.0` | `0.0` | `100.0% / 100.0%` | `0.00%` | `9.32 / 11.43` | PASS (`123.9 tok/s` `tg256`) |
| **Qwen4-35B-A3B** | `compact/` | `16 GB` | `23.79` | `13.95 GiB` (+PLE) | `3.60` | `4.45×` | `4.7531` | `+13.31%` | `349.1 mnat` | `65.8` | `81.2% / 96.1%` | `8.60%` | `9.12 / 10.93` | PASS (`208.2 tok/s`) |
| **Qwen4-35B-A3B** | `q2/` | `16 GB` | `22.30` | `12.46 GiB` (+PLE) | `3.37` | `4.75×` | `4.6930` | `+11.87%` | `299.4 mnat` | `55.5` | `80.9% / 96.7%` | `8.47%` | `9.42 / 11.55` | PASS (`102.2 tok/s`) |
| **Qwen4-35B-A3B** | `q2-xs/` | `12 GB` | `19.58` | `9.74 GiB` (+PLE) | `2.96` | `5.41×` | `5.4693` | `+30.38%` | `484.0 mnat` | `90.7` | `76.2% / 94.3%` | `12.17%` | `9.62 / 12.54` | PASS (`45.9 tok/s`) |
| **Mistral 5 Nano** (`252` tok) | `nl/` | `64 GB+` | `58.68` | `57.68 GiB` | `5.03` | `3.18×` | `12.1951` | `ref` | `0.0` | `0.0` | `100.0% / 100.0%` | `0.00%` | `11.05 / 12.87` | PASS (`5.1 tok/s`) |
| **Mistral 5 Nano** | `compact/` | `48 GB` | `39.15` | `38.15 GiB` | `3.36` | `4.77×` | `12.7614` | `+4.64%` | `97.8 mnat` | `23.8` | `85.5% / 98.0%` | `3.25%` | `11.14 / 13.54` | PASS (`4.6 tok/s`) |
| **Mistral 5 Nano** | `q2/` | `32 GB` | `28.24` | `27.24 GiB` | `2.42` | `6.61×` | `20.5290` | `+68.34%` | `537.2 mnat` | `112.8` | `70.7% / 89.8%` | `12.99%` | `11.73 / 14.46` | PASS (`6.4 tok/s`) |
| **Mistral 5 Nano** | `q2-xs/` | `28–32 GB` | `27.79` | `26.79 GiB` | `2.38` | `6.71×` | `20.6598` | `+69.41%` | `561.2 mnat` | `117.0` | `68.0% / 87.1%` | `14.29%` | `12.10 / 14.76` | PASS (`4.8 tok/s`) |

---

## 2. Dense 30B: `meta-models/Muse-Glimmer-1.5-30B`

![Muse-Glimmer-1.5-30B Pure-VRAM Quant Ladder](../assets/fig_muse_30b_ladder_card.png)

### 2.1 Single NVIDIA L4 (24 GB) — Quality, Ablations & Live Stock `vLLM 0.36.0` Marlin PTX

Receipts: [`colab_l4_muse_glimmer_30b_v2_marlin_svd.json`](../results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json) & [`colab_l4_muse_glimmer_30b_e2e.json`](../results/colab_l4_muse_glimmer_30b_e2e.json). Exact `O(1 layer)` BF16 teacher (`ppl_ref = 2.5334`) across 6 held-out domains (`1,536` tok) + 100-turn agentic trajectory (`1,600` tok, `ppl_ref = 1.0745`).

| Method (`meta-models/Muse-Glimmer-1.5-30B`) | `no_emb` GB | Mean KL (↓) | Mean TV (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | Top-1 / Top-5 (↑) | Geomean LDD (↓) | Live L4 `vLLM` `B=1 / 4 / 8 / 16` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (noise floor) | `50.33` | `0.17 mnat` | `0.0034` | `0.0336` | `0.000%` | `99.35% / 100.0%` | `5.85` | **OOM** on 24 GB L4 (`55.7 GB` text) |
| `FP8` (row E4M3) | `25.16` | `1.35 mnat` | `0.0100` | `0.0923` | `0.000%` | `98.57% / 100.0%` | `16.20` | **OOM** on 24 GB L4 (`30.5 GB` text) |
| **`Frank nl/` (Marlin + SVD-64/32)** | `17.17` (`6.33 bpw`) | **`8.21 mnat`** *(1.30 100t)* | **`0.0248`** | **`0.2289`** | **`0.000%`** | **`97.40% / 100.0%`** *(99.75% 100t)* | **`38.03`** | **`12.01 / 44.91 / 89.07 / 169.51`** *(260/260 Marlin PTX, `142.8s` boot)* |
| `Frank nl/` *(v1, no SVD comp)* | `15.73` | `11.34 mnat` *(0.81 100t)* | `0.0291` | `0.2696` | `0.000%` | `97.07% / 100.0%` | `45.36` | *(Triton v1: `8.45 / 31.35 / 60.26 / 112.71`)* |
| `RTN NVFP4` ($U=I$ baseline) | `14.15` | `15.56 mnat` | `0.0350` | `0.2799` | `0.158%` | `96.35% / 99.93%` | `52.05` | — |
| `Law-1 Violation` (`H32 → G=16 NVFP4`) | `14.15` | `17.91 mnat` | `0.0364` | `0.3422` | `0.236%` | `96.35% / 99.81%` | `53.23` | *(blocked by `frank/laws.py`)* |
| `AWQ-W4A16` (`stelterlab`, KIndex `84.4`) | `15.77` | `19.80 mnat` | `0.0393` | `0.3256` | `0.158%` | `96.75% / 99.87%` | `57.60` | `15.56 / 59.21 / 115.52 / 214.61` *(Marlin PTX, `304.4s` boot)* |

- **Direct `with_comp` vs `no_comp` hidden-state cosine error (`1 - cos`):** `L02: 0.00525 → 0.00142` (`3.70×`), `L03: 0.00487 → 0.00162` (`3.01×`), `L05: 0.00415 → 0.00142` (`2.92×`), `L10: 0.00212 → 0.00126` (`1.68×`).
- **100-turn trajectory (`1,600` tok, `ppl_ref = 1.0745`):** `mean KL = 1.30 mnat`, `median KL = 0.002 mnat`, `p99 KL = 11.71 mnat`, `mean TV = 0.00145`, `CVaR 1% = 0.0960`, `Top-1 = 99.75%`, `Top-5 = 100.0%`, `0.000%` confident flips, `ΔPPL = +0.065%` (`1.0752`).

### 2.2 Native Intel Arc Pro B70 `xe-serve` 3-Way H2H (`QuantSep-2m`)

Receipt: [`b70_quantsep_2m_muse_h2h.json`](../results/b70_quantsep_2m_muse_h2h.json) (`--kv-quant bf16 --no-vision`).

| Metric (`Muse QuantSep-2m`, `--kv-quant bf16`) | **`Muse Frank nl/`** | `SergiioB KroQ-v1` (`4.0bpw`) | `Meta INT4 QAT` |
| :--- | :---: | :---: | :---: |
| **Part 1 Overall PPL (`V=202,048`, `9,212` tok, ↓)** | **`2.4726` (`-4.41%` vs QAT)** *(in-SWA `2.5583` / post-SWA `1.8802`)* | **`2.4707`** *(in-SWA `2.5567` / post-SWA `1.8773`)* | `2.5867` *(in-SWA `2.6784` / post-SWA `1.9557`)* |
| **Per-Domain PPL (`code` / `math` / `agent_30t` / `rare_ctx`, ↓)** | **`1.3314` (#1) / `1.4269` (#1) / `4.1761` (#1, `-9.9%`)** / `4.7110` | `1.3317` / `1.4333` / `4.1846` / **`4.6653` (#1)** | `1.3550` / `1.4461` / `4.6363` / `4.9282` |
| Worst-5% / Worst-1% Tail NLL (↓) | `7.7896` / `11.0096` | **`7.7829`** / `10.9943` | `7.8587` / **`10.6916`** |
| **Full-Vocab Pairwise vs `Frank nl/` (`V=202,048`)** | *(reference)* | **`JSD 6.13 mnat` · `95.76%` Top-1 · `0.61%` CF@1n** | `JSD 15.36 mnat` · `92.92%` Top-1 · `1.43%` CF@1n |
| Part 2 Discriminative Suite (`51` items, vs KroQ `p=1.0`, vs QAT `p=0.25`) | `37 / 51` (`72.55%`) | `38 / 51` (`74.51%`) | `40 / 51` (`78.43%`) |
| **GPU Weights VRAM + 36K KV / Boot Load** | `18.37 GiB` + `0.84 GiB` / **`6.66s–7.07s`** | `16.75 GiB` + `0.84 GiB` / `8.22s–11.24s` | **`13.38 GiB`** + `0.84 GiB` / **`5.60s–6.05s`** |
| **Decode `tg256` / Prefill `16K` & `32K` (`tok/s`)** | **`27.58` (`+13.5%` > KroQ)** / `1,095` & `1,223` | `24.31` / `2,152` & `2,308` | **`40.48`** / **`2,580` & `2,727`** |

---

## 3. Hybrid 35B MoE: `Qwen/Qwen4-35B-A3B` (30 GDN + 10 QSA + 256E/8A MoE + 4× HC + 41 GB PLE)

![Qwen4-35B-A3B Pure-VRAM Quant Ladder](../assets/fig_qwen4_35b_ladder_card.png)

### 3.1 Single NVIDIA L4 (24 GB) — Streaming Quantization (`4.34 GB` peak VRAM) & Quality

Receipt: [`colab_l4_qwen4_35b_a3b_e2e.json`](../results/colab_l4_qwen4_35b_a3b_e2e.json) (`ppl_ref = 2.7858`, `761s` end-to-end).

| Method (`Qwen/Qwen4-35B-A3B`) | `no_emb` GB | PLE / Engram | 6-Domain KL (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | ΔPPL | 100-Turn KL (↓) | 100-Turn Top-1 / cflip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (exact teacher) | `68.03` | `40.96 GB` (BF16) | `0.00 mnat` | `0.0000` | `0.000%` | `+0.00%` | `0.00 mnat` | `100.0%` / `0.000%` |
| `FP8-row` (`E4M3`) | `34.17` | `20.48 GB` (FP8) | `23.06 mnat` | `0.4087` | `0.561%` | `+0.16%` | `2.61 mnat` | `99.50%` / `0.000%` |
| **`Frank nl/` (`4.76 bpw`, `4.34 GB` peak)** | `21.32` | **`10.24 GB` (`GateRQ 4b`)** | **`35.58 mnat`** | **`0.4751`** | **`0.561%`** | **`-0.23%`** | **`1.82 mnat`** | **`99.63%` / `0.000%`** |
| `RTN NVFP4 uniform` *(Law-5 violation)* | `19.14` | `40.96 GB` (BF16) | `112.04 mnat` | `0.7342` | `2.965%` | `+5.38%` | `5.94 mnat` | `99.44%` / `0.190%` |

### 3.2 Intel Arc Pro B70 Native `xe-serve` (`QuantSep-2m`, 53-Task H2H & `--moe-cache-slots`)

Receipts: [`b70_xe_serve_qwen4_quantsep_2m.json`](../results/b70_xe_serve_qwen4_quantsep_2m.json), [`b70_xe_serve_qwen4_h2h_microbenches.json`](../results/b70_xe_serve_qwen4_h2h_microbenches.json).

| Metric (`Qwen4 QuantSep-2m`, `--kv-quant bf16`) | **`Frank nl/`** | `XeBit4.9` (`4.9 bpw`) | `XeBit4.2-Rung4` (`4.2 bpw`) |
| :--- | :---: | :---: | :---: |
| **Part 1 Overall PPL (`n=4,092`, ↓)** | **`1.8595`** *(dense `2.1340` / sparse `1.6172`)* | `1.8417` *(`2.1067` / `1.6070`)* | `1.8794` *(`2.1548` / `1.6362`)* |
| **Worst-5% / Worst-1% Tail NLL (↓)** | `6.3146` / **`9.9914` (#1)** | `6.3005` / `10.0439` | `6.4558` / `10.2158` |
| **Full-Vocab `JSD` vs `XeBit4.9` (`V=248K`, ↓)** | **`8.72 mnat`** *(`94.5–94.6%` Top-1)* | `0.00 mnat` *(anchor)* | `9.78 mnat` *(`94.3–94.4%` Top-1)* |
| **Part 2 Hard Code Assertions (`73` asserts, `10` tasks)** | **`51 / 73` (`69.9%`, #1)** | `45 / 73` (`61.6%`) | `41 / 73` (`56.2%`) |
| Part 2 Math & CoT CSP (`9` tasks) | `3 / 9` *(`cot 2/3`)* | `4 / 9` | `5 / 9` |
| Part 2 16K + 32K Multi-Hop (`12` sub-tasks) | `8 / 12` (`66.7%`) | `8 / 12` (`66.7%`) | `8 / 12` (`66.7%`) |
| Part 2 4×5-Turn Agentic (`20` turns / `66` fields) | **`20 / 20` (`66 / 66`)** | `20 / 20` (`66 / 66`) | `20 / 20` (`66 / 66`) |
| **Part 2 Overall Binary (`51` items, McNemar `p=1.0`)** | **`36 / 51` (`70.6%`)** | `37 / 51` (`72.5%`) | `36 / 51` (`70.6%`) |
| **GPU Weights VRAM / Host RAM PLE** | **`19.33 GiB`** / **`9.83 GiB`** *(4b `GateRQ`, embedded)* | `18.29 GiB` / `19.37 GiB` | `17.70 GiB` / `19.37 GiB` |
| **Decode `tg256` / Prefill `16K` & `32K` (`tok/s`)** | **`123.89`** / `6,854` & `7,186` | `129.42` / `8,202` & `9,361` | `149.27` / `8,680` & `9,572` |

- **53-Task H2H (`--kv-quant int8`):** `Frank nl/` hits **`53/53` (`100.0%`, #1)** (vs `52/53` for `XeBit4.9` and `XeBit4.2-Rung4`) at **`127.07 tok/s`** HTTP (`128.9–131.0 tok/s` CLI decode), **`8,206 tok/s`** 15K prefill, `15.07s` cold boot.
- **MoE Cache Residency (`nl/`):** All-GPU `19.33 GiB` (`128.9–129.5 tok/s`); `--moe-cache-slots 128` (`11.27 GiB`, `97.42 tok/s`, `64/64` exact); `--moe-cache-slots 64` (`7.16 GiB`, `13.13 tok/s`, `64/64` exact).

---

## 4. Looped-Core 26.4B MoE & 95B-A7B Megatron Hybrid MoE — Live B70 H2H

Receipt: [`b70_h2h_inkling_and_mistral_nl.json`](../results/b70_h2h_inkling_and_mistral_nl.json).

![Inkling-2-Mini Pure-VRAM Quant Ladder](../assets/fig_inkling_2_mini_ladder_card.png)

### 4.1 `thinkingmachines/Inkling-2-Mini` (`QuantSep-2m` `S=4×128`, `--no-vision`)

| Checkpoint | Weight Files | Overall PPL (↓) | ΔPPL vs Official | KL vs Official (↓) | Top-1 / Top-5 (↑) | Conf. Flips ≥1n (↓) | Tail-1% NLL (↓) | B70 Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `thinkingmachines/Inkling-2-Mini` (Official ModelOpt) | `18.78 GiB` | `5.0366` | `+0.00%` | `0.00 mnat` | `100.0% / 100.0%` | `0.000%` | `11.97` | `70.71` |
| **Frank `nl/` (`FRK1`, 1 file)** | **`16.29 GiB`** (`-2.49 GiB`) | **`5.0553`** | **`+0.37%`** | **`6.72 mnat`** (`2.25` med.) | **`97.27% / 100.0%`** | **`0.000%`** | `12.02` | **`72.32`** |

![Mistral 5 Nano Pure-VRAM Quant Ladder](../assets/fig_mistral_5_nano_ladder_card.png)

### 4.2 `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`QuantSep-2m` `S=4×64`, `--no-vision --no-mtp`)

| Checkpoint | Weight Files | Overall PPL (↓) | ΔPPL vs Official | KL vs Official (↓) | Top-1 / Top-5 (↑) | Conf. Flips ≥1n (↓) | Tail-1% NLL (↓) | B70 Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Official MXFP4) | `58.94 GiB` | `11.9973` | `+0.00%` | `0.00 mnat` | `100.0% / 100.0%` | `0.000%` | `12.46` | `4.53` |
| **Frank `nl/` (`FRK1`, 1 file)** | **`58.68 GiB`** | **`12.1951`** | **`+1.65%`** | **`26.02 mnat`** (`17.75` med.) | **`92.97% / 100.0%`** | **`0.000%`** | `12.87` | **`4.98`** (`+9.9%`) |

---

## 5. Cross-Vendor Kernels, Mass-Quantizer Speed & `ManifoldKV v5`

- **Mode-C v2 (`n16 ∈ {128, 130, 132, 148, 150}`, `H_32` + SplitMix32 + Inline UE4M3 + Lloyd-Max):**
  - **Woodbury Block-16 Schur-Replay LDLQ:** **`17.3×` faster** (`3.57s` vs `61.89s` on Muse `[6656, 19968]`, `61–66%` output MSE drop).
  - **Intel Arc Pro B70 (`xe-serve`, `bmg_g21` & `bmg_g31`):** `0` spills and `0` FP64 across all FRK1 OpenCL modules (`qwen4_frk1_nvfp4`, `muse_glimmer_frk1`, and `decode128` variants); pre-rotated Mode-C v2 M=1 GEMV (`mg_frk1_mcv2_prep_x_f32` + `mg_frk1_mc_gemv_2r_xrot_bf16`) boosted `muse/q2` from `2.4 → 25.02 tok/s` (`10.4×`); all 5 specs bit-exact across 8 CPU/GPU/XMX kernels (`cpu <= 1.77e-7`, `GPU/XMX <= 3.15e-3`).
  - **NVIDIA RTX 3060 12 GB CUDA (`Triton 3.9`):** 10/10 Mode-C v2 kernel tests pass bit-exact with CUDA-graph capture/replay and **`0.0` Law-6 diff** (`M=1..16`).
- **Live Consumer CUDA Verification (`results/rtx3060_vllm_frk1_live.json`, NVIDIA RTX 3060 12 GiB):**
  - `Qwen/Qwen2.5-1.5B` (`compact`, `761.41 MiB`, `4.138 bpw`, `3.87×` vs BF16, `95.98s` quantize): **`102.0 tok/s`** live `vLLM` (`35` full CG + `51` piecewise, `112 × FrankLinearMethod`, `1 × FrankZipfLMHeadMethod`), **`3.14 tok/s`** `transformers`, Law-6 diff **`0.0`**, `rel_L2 = 4.3e-7`.
- **17-Stage Vectorized GPU Mass-Quantizer:**
  - **Intel Arc Pro B70 XPU:** `15,266.6 → 4,644.9 ms` (`3.29×` faster); dense 30B MLP `NVFP4` **`31.0–47.7×` faster** (`1,456.4 → 30.5 ms`) and `4.78–4.95×` lower peak VRAM (`4,750 → 960 MB`); 256E MoE `NVFP4` **`6.36–7.92×` faster**; `GateRQ 4-bit` PLE **`2.66×` faster**.
  - **NVIDIA RTX 3060 12 GB CUDA:** eliminated baseline OOMs (**`OOM → 8,065.2 ms`** total).
- **Stage 2 vLLM CUDA Kernels (RTX 3060 12 GB CUDA):**
  - Native `Zipf-MCKP` `lm_head`: `Muse-30B` **`0.752 GiB` vs `2.505 GiB` BF16 (`-1.753 GiB`)**, `5.42 ms` (`M=1`); `Qwen4-35B` **`0.282 GiB` vs `0.947 GiB` (`-0.665 GiB`)**, `1.98 ms` (`M=1`); `CUDAGraph` `0.0` diff.
  - Marlin PTX vs Portable Triton (`[6656×6656]`, Law-6 `M=1..16` diff `0.0`): `NVFP4` `212 → 82 µs` (`2.59×`), `MXFP4+H_32` `183 → 94 µs` (`1.94×`), `INT4-G128` `104 → 76 µs` (`1.37×`), `FP8-row` `161 → 147 µs` (`1.10×` at `M=8`).
- **Co-designed `ManifoldKV v5` (`Muse-30B` activations, `seq=1600`):** `manifold_4b_s4d2b` (`4.0×` compression) achieves `0.0532` mean attention rel-L2 (`0.9974` cosine) — **`4.66×` lower error than `KIVI-2b`** (`0.2482`).

---

## 6. Exact Receipt Accounting & KIndex Size-Curve Reference

Reproduce [`results/kindex_cross_format_comparison.json`](../results/kindex_cross_format_comparison.json) and [`results/kindex_estimates_4models.json`](../results/kindex_estimates_4models.json) with `python scripts/bench_kindex_compare.py --format table`. (Live Intel Arc Pro B70 quality receipts in Section 1 are authoritative; KaiBrix figures below are size-curve reference anchors.)

| Model | Tier | Disk (`GiB`) | `no_emb` (GB) | `bpw` | Comp. vs BF16 | Est. KaiBrix | 95% Band |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| **Muse-Glimmer-1.5-30B** | `nl/` | `21.95` | `17.171` | `6.3319` | `2.53×` | `99.18` | `[95.72, 100.00]` |
| **Muse-Glimmer-1.5-30B** | `compact/` | `14.93` | `13.283` | `4.6028` | `3.72×` | `94.00` | `[90.65, 97.35]` |
| **Muse-Glimmer-1.5-30B** | `q2/` | `10.32` | `10.399` | `3.1840` | `5.37×` | `84.74` | `[81.39, 88.09]` |
| **Muse-Glimmer-1.5-30B** | `q2-xs/` | `9.85` | `6.910` | `2.8426` | `5.63×` | `49.69` | `[46.34, 53.04]` |
| **Qwen4-35B-A3B** | `nl/` | `31.47` | `21.316` | `4.7568` | `3.36×` | `94.94` | `[92.27, 97.61]` |
| **Qwen4-35B-A3B** | `compact/` | `23.79` | `14.246` | `3.5963` | `4.45×` | `84.18` | `[81.54, 86.83]` |
| **Qwen4-35B-A3B** | `q2/` | `22.30` | `12.023` | `3.3709` | `4.75×` | `71.35` | `[67.92, 74.78]` |
| **Qwen4-35B-A3B** | `q2-xs/` | `19.58` | `8.577` | `2.9594` | `5.41×` | `45.64` | `[43.08, 48.20]` |
| **Inkling-2-Mini** | `nl/` | `15.70` | `15.295` | `5.1109` | `3.13×` | `98.21` | `[95.25, 100.00]` |
| **Inkling-2-Mini** | `compact/` | `11.63` | `10.928` | `3.7869` | `4.23×` | `96.64` | `[93.68, 99.60]` |
| **Inkling-2-Mini** | `q2/` | `7.89` | `8.093` | `2.5687` | `6.23×` | `89.47` | `[86.51, 92.43]` |
| **Inkling-2-Mini** | `q2-xs/` | `5.85` | `6.990` | `1.9271` | `8.40×` | `82.60` | `[79.52, 85.67]` |
| **Mistral 5 Nano** | `nl/` | `58.68` | `58.124` | `5.0325` | `3.18×` | `99.20` | `[96.20, 100.00]` |
| **Mistral 5 Nano** | `compact/` | `39.15` | `36.507` | `3.3572` | `4.77×` | `92.69` | `[89.69, 95.70]` |
| **Mistral 5 Nano** | `q2/` | `28.24` | `24.463` | `2.4220` | `6.61×` | `60.29` | `[57.29, 63.29]` |
| **Mistral 5 Nano** | `q2-xs/` | `27.79` | `20.983` | `2.3831` | `6.71×` | `31.45` | `[28.44, 34.45]` |
