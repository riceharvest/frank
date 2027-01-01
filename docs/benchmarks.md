# Frank (`FRK1`) Detailed Benchmarks, Telemetry & KIndex Cross-Format Comparison

All numbers below derive directly from the verified ground-truth receipts in [`results/`](../results/) and [`benchmarks/`](../benchmarks/):
- Finalized 4-model FRK1 receipts: [`muse_glimmer_30b_frank_receipt.json`](../results/muse_glimmer_30b_frank_receipt.json), [`qwen4_35b_a3b_frank_receipt.json`](../results/qwen4_35b_a3b_frank_receipt.json), [`inkling2_mini_frank_receipt.json`](../results/inkling2_mini_frank_receipt.json), [`mistral_5_nano_frank_receipt.json`](../results/mistral_5_nano_frank_receipt.json)
- KIndex calibration & cross-format tables: [`kindex_estimates_4models.json`](../results/kindex_estimates_4models.json), [`kindex_cross_format_comparison.json`](../results/kindex_cross_format_comparison.json)
- Live GPU receipts: [`colab_l4_muse_glimmer_30b_v2_marlin_svd.json`](../results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json), [`colab_l4_qwen4_35b_a3b_e2e.json`](../results/colab_l4_qwen4_35b_a3b_e2e.json), [`b70_quantsep_2m_muse_h2h.json`](../results/b70_quantsep_2m_muse_h2h.json), [`b70_xe_serve_qwen4_quantsep_2m.json`](../results/b70_xe_serve_qwen4_quantsep_2m.json), [`b70_xe_serve_qwen4_h2h_microbenches.json`](../results/b70_xe_serve_qwen4_h2h_microbenches.json), [`rtx3060_vllm_frk1_live.json`](../results/rtx3060_vllm_frk1_live.json)

---

## 1. Dense 30B: `meta-models/Muse-Glimmer-1.5-30B`

Shipped tiers (`results/muse_glimmer_30b_frank_receipt.json`):
- `nl/` (`near-lossless`): `23.57 GB` (`21.95 GiB`) disk, `no_emb = 17.171 GB`, **`6.3319 bpw`** (`2.5269×` vs BF16), Est. KaiBrix **`99.18`** `[95.72, 100.00]`.
- `compact/` (`compact`): `15.09 GB` (`14.05 GiB`) disk, `no_emb = 13.283 GB`, **`4.0541 bpw`** (`3.9466×`), Est. KaiBrix **`94.00`** `[90.65, 97.35]`.
- `q2/` (`q2`): `12.21 GB` (`11.37 GiB`) disk, `no_emb = 10.399 GB`, **`3.2793 bpw`** (`4.8792×`), Est. KaiBrix **`84.74`** `[81.39, 88.09]`.
- `q2-xs/` (`q2-xs`): `8.26 GB` (`7.69 GiB`) disk, `no_emb = 6.910 GB`, **`2.2179 bpw`** (`7.2141×`), Est. KaiBrix **`49.69`** `[46.34, 53.04]`.

### 1.1 Single NVIDIA L4 (24 GB) — Quality, Ablations & Live Stock `vLLM 0.36.0` Marlin PTX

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

### 1.2 Native Intel Arc Pro B70 `xe-serve` 3-Way H2H (`QuantSep-2m`)

Receipt: [`b70_quantsep_2m_muse_h2h.json`](../results/b70_quantsep_2m_muse_h2h.json) (`xe-serve` `feat/frk1-qwen4` @ `4d0f309d`, 20/20 0-spill kernels, `--kv-quant bf16 --no-vision`).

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

## 2. Hybrid 35B MoE: `Qwen/Qwen4-35B-A3B` (30 GDN + 10 QSA + 256E/8A MoE + 4× HC + 41 GB PLE)

Shipped tiers (`results/qwen4_35b_a3b_frank_receipt.json`):
- `nl/` (`near-lossless`): `33.79 GB` (`31.47 GiB`) disk, `no_emb = 21.316 GB`, **`4.7568 bpw`** (`3.3636×` vs BF16), Est. KaiBrix **`94.94`** `[92.27, 97.61]`.
- `compact/` (`compact`): `25.54 GB` (`23.79 GiB` disk; `13.95 GiB` GPU + `9.84 GiB` PLE), `no_emb = 14.246 GB`, **`3.5963 bpw`** (`4.4491×`), Est. KaiBrix **`84.18`** `[81.54, 86.83]`.
- `q2/` (`q2`): `23.32 GB` (`21.72 GiB` disk; `11.88 GiB` GPU + `9.84 GiB` PLE), `no_emb = 12.023 GB`, **`3.2833 bpw`** (`4.8732×`), Est. KaiBrix **`71.35`** `[67.92, 74.78]`.
- `q2-xs/` (`q2-xs`): `19.87 GB` (`18.51 GiB` disk; `8.67 GiB` GPU + `9.84 GiB` PLE), `no_emb = 8.577 GB`, **`2.7981 bpw`** (`5.7182×`), Est. KaiBrix **`45.64`** `[43.08, 48.20]`.

### 2.1 Single NVIDIA L4 (24 GB) — Streaming Quantization (`4.34 GB` peak VRAM) & Quality

Receipt: [`colab_l4_qwen4_35b_a3b_e2e.json`](../results/colab_l4_qwen4_35b_a3b_e2e.json) (`ppl_ref = 2.7858`, `761s` end-to-end).

| Method (`Qwen/Qwen4-35B-A3B`) | `no_emb` GB | PLE / Engram | 6-Domain KL (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | ΔPPL | 100-Turn KL (↓) | 100-Turn Top-1 / cflip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (exact teacher) | `68.03` | `40.96 GB` (BF16) | `0.00 mnat` | `0.0000` | `0.000%` | `+0.00%` | `0.00 mnat` | `100.0%` / `0.000%` |
| `FP8-row` (`E4M3`) | `34.17` | `20.48 GB` (FP8) | `23.06 mnat` | `0.4087` | `0.561%` | `+0.16%` | `2.61 mnat` | `99.50%` / `0.000%` |
| **`Frank nl/` (`4.76 bpw`, `4.34 GB` peak)** | `21.32` | **`10.24 GB` (`GateRQ 4b`)** | **`35.58 mnat`** | **`0.4751`** | **`0.561%`** | **`-0.23%`** | **`1.82 mnat`** | **`99.63%` / `0.000%`** |
| `RTN NVFP4 uniform` *(Law-5 violation)* | `19.14` | `40.96 GB` (BF16) | `112.04 mnat` | `0.7342` | `2.965%` | `+5.38%` | `5.94 mnat` | `99.44%` / `0.190%` |

### 2.2 Intel Arc Pro B70 Native `xe-serve` (`QuantSep-2m`, 53-Task H2H & `--moe-cache-slots`)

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

- **53-Task H2H (`a245ef51`, `--kv-quant int8`):** `Frank nl/` hits **`53/53` (`100.0%`)** (vs `52/53` for `XeBit4.9` and `XeBit4.2-Rung4`) at **`127.07 tok/s`** HTTP (`128.9–131.0 tok/s` CLI decode), **`8,206 tok/s`** 15K prefill, `15.07s` cold boot, `19.33 GiB` GPU weights, `9.83 GiB` embedded `GateRQ` PLE.
- **MoE Cache Residency (`e05db55a`, `nl/`):** All-GPU `19.33 GiB` (`128.9–129.5 tok/s`); `--moe-cache-slots 128` (`11.27 GiB`, `97.42 tok/s`, 64/64 exact); `--moe-cache-slots 64` (`7.16 GiB`, `13.13 tok/s`, 64/64 exact).
- **Native 0-Spill `Mode-C 0x3600` OpenCL Parity (`e05db55a`):** `qwen4_frk1_nvfp4` (`16/16` 256-GRF + `10/10` 128-GRF) and `muse_glimmer_frk1` (`13/13` 256-GRF + `11/11` 128-GRF) compile with `0` spills and `0` FP64; live GPU GEMV & MoE kernels achieve `rel_err = 0.00144–0.00184` (`<< 0.005` gate) and `rel_err = 0.000000` on strip-dequant across `n16 = 40, 44, 48, 56`.

---

## 3. GPU Mass-Quantizer Speed, Consumer CUDA `vLLM` & `ManifoldKV v5`

- **Live Consumer CUDA Verification (`results/rtx3060_vllm_frk1_live.json`, NVIDIA RTX 3060 12 GiB):**
  - `Qwen/Qwen2.5-1.5B` (`compact`, `761.41 MiB`, `4.138 bpw`, `3.87×` vs BF16, `95.98s` quantize):
  - **`vLLM` live CUDA-graph (`35` full CG + `51` piecewise):** **`102.0 tok/s`** (`112 × FrankLinearMethod`, `1 × FrankZipfLMHeadMethod`, `0.44 GiB` CG pool, `1.19 GiB` load).
  - **`transformers` (`load_frank_model`):** **`3.14 tok/s`** (`2,738.23 MiB` peak VRAM); `frank verify` Law-6 `M=1..16` diff **`0.0`**, `rel_L2 = 4.3e-7`.
- **17-Stage Vectorized GPU Mass-Quantizer (`2728528`):**
  - **Intel Arc Pro B70 XPU:** `15,266.6 → 4,644.9 ms` (`3.29×` faster); dense 30B MLP `NVFP4` **`31.0–47.7×` faster** (`1,456.4 → 30.5 ms`) and `4.78–4.95×` lower peak VRAM (`4,750 → 960 MB`); 256E MoE `NVFP4` **`6.36–7.92×` faster**; `GateRQ 4-bit` PLE **`2.66×` faster**.
  - **NVIDIA RTX 3060 12 GB CUDA:** eliminated baseline OOMs (**`OOM → 8,065.2 ms`** total).
- **Stage 2 vLLM CUDA Kernels (`28050ef`, RTX 3060 12 GB CUDA):**
  - Native `Zipf-MCKP` `lm_head`: `Muse-30B` **`0.752 GiB` vs `2.505 GiB` BF16 (`-1.753 GiB`)**, `5.42 ms` (`M=1`); `Qwen4-35B` **`0.282 GiB` vs `0.947 GiB` (`-0.665 GiB`)**, `1.98 ms` (`M=1`); `CUDAGraph` `0.0` diff.
  - Fused `Mode-C 0x3600` (`M=0..32`): `n16=44` MoE `394.6 µs` (`M=1`), `n16=48` MoE `300.5 µs` / dense `[4096×2048]` `94.5 µs`, `CUDAGraph` `0.0` diff.
- **Marlin PTX vs Portable Triton (`[6656×6656]`, Law-6 `M=1..16` diff `0.0`):** `NVFP4` `212 → 82 µs` (`2.59×`), `MXFP4+H_32` `183 → 94 µs` (`1.94×`), `INT4-G128` `104 → 76 µs` (`1.37×`), `FP8-row` `161 → 147 µs` (`1.10×` at `M=8`).
- **Co-designed `ManifoldKV v5` (`Muse-30B` activations, `seq=1600`):** `manifold_4b_s4d2b` (`4.0×` compression) achieves `0.0532` mean attention rel-L2 (`0.9974` cosine) — **`4.66×` lower error than `KIVI-2b`** (`0.2482`).

---

## 4. Cross-Format KIndex / KaiBrix Calibration (All 4 Flagship Models)

> *Note:* KaiBrix scores for `q2/` and experimental `q2-xs/` ultra-compression tiers are KIndex Pareto size-curve estimates (`95%` band) pending full `QuantSep-2m` KL/ΔPPL runs.

Reproduce [`results/kindex_cross_format_comparison.json`](../results/kindex_cross_format_comparison.json) and [`results/kindex_estimates_4models.json`](../results/kindex_estimates_4models.json) with:

```bash
python scripts/bench_kindex_compare.py --format table
```

| Model | Tier | Disk (`GB` / `GiB`) | `no_emb` (GB) | `bpw` | Comp. vs BF16 | Est. KaiBrix | 95% Band | Nearest KIndex Pareto Anchor |
| :--- | :--- | :---: | ---: | ---: | :---: | ---: | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | `nl/` | `23.57G` / `21.95GiB` | `17.171` | `6.3319` | `2.53×` | **99.18** | `[95.72, 100.00]` | `EXL3-KFC 5.10bpw` (`17.09G = 99.3`) |
| **Muse-Glimmer-1.5-30B** | `compact/` | `15.09G` / `14.05GiB` | `13.283` | `4.0541` | `3.95×` | **94.00** | `[90.65, 97.35]` | `FITQ2 3.8bpw` (`13.32G = 94.1`) |
| **Muse-Glimmer-1.5-30B** | `q2/` | `12.21G` / `11.37GiB` | `10.399` | `3.2793` | `4.88×` | **84.74** | `[81.39, 88.09]` | `EXL3 3.0bpw` (`10.46G = 84.9`) |
| **Muse-Glimmer-1.5-30B** | `q2-xs/` | `8.26G` / `7.69GiB` | `6.910` | `2.2179` | `7.21×` | **49.69** | `[46.34, 53.04]` | `STQ-Basalt 2.00bpw` (`7.34G = 54.4`) |
| **Qwen4-35B-A3B** | `nl/` | `33.79G` / `31.47GiB` | `21.316` | `4.7568` | `3.36×` | **94.94** | `[92.27, 97.61]` | `EXL3-HQ 5.00bpw` (`21.42G = 95.1`) |
| **Qwen4-35B-A3B** | `compact/` | `25.54G` / `23.79GiB` | `14.246` | `3.5963` | `4.45×` | **84.18** | `[81.54, 86.83]` | `EXL3-KFC 3.50bpw` (`15.95G = 89.9`) |
| **Qwen4-35B-A3B** | `q2/` | `23.32G` / `21.72GiB` | `12.023` | `3.2833` | `4.87×` | **71.35** | `[67.92, 74.78]` | `EXLR8` (`12.15G = 71.8`) |
| **Qwen4-35B-A3B** | `q2-xs/` | `19.87G` / `18.51GiB` | `8.577` | `2.7981` | `5.72×` | **45.64** | `[43.08, 48.20]` | `GGUF-ITQ` (`7.97G = 36.3`) |
| **Inkling-2-Mini** | `nl/` | `16.86G` / `15.70GiB` | `15.295` | `5.1109` | `3.13×` | **98.21** | `[95.25, 100.00]` | `Unsloth UD-IQ4_XS` (`15.23G = 98.2`) |
| **Inkling-2-Mini** | `compact/` | `12.49G` / `11.63GiB` | `10.928` | `3.7869` | `4.23×` | **96.64** | `[93.68, 99.60]` | `EXL3 3.10bpw` (`10.46G = 96.1`) |
| **Inkling-2-Mini** | `q2/` | `8.54G` / `7.95GiB` | `8.093` | `2.5876` | `6.18×` | **89.47** | `[86.51, 92.43]` | `kaiPTQ Q2_K_S` (`7.74G = 88.6`) |
| **Inkling-2-Mini** | `q2-xs/` | `7.43G` / `6.92GiB` | `6.990` | `2.2532` | `7.10×` | **82.60** | `[79.52, 85.67]` | `kaiPTQ Q2_K_XXS` (`6.24G = 74.9`) |
| **Mistral 5 Nano** | `nl/` | `63.01G` / `58.68GiB` | `58.124` | `5.0325` | `3.18×` | **99.20** | `[96.20, 100.00]` | `GGUF MXFP4` (`52.51G = 99.2`) |
| **Mistral 5 Nano** | `compact/` | `37.88G` / `35.28GiB` | `36.507` | `3.0257` | `5.29×` | **92.69** | `[89.69, 95.70]` | `EXL3 sc_3.12bpw` (`37.30G = 94.5`) |
| **Mistral 5 Nano** | `q2/` | `25.84G` / `24.06GiB` | `24.463` | `2.0638` | `7.75×` | **60.29** | `[57.29, 63.29]` | `Sushi-STQ 1.75bpw` (`24.25G = 56.1`) |
| **Mistral 5 Nano** | `q2-xs/` | `22.36G` / `20.82GiB` | `20.983` | `1.7858` | `8.96×` | **31.45** | `[28.44, 34.45]` | `Sushi-STQ 1.75bpw` (`24.25G = 56.1`) |
