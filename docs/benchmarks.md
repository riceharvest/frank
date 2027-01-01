# Frank (`FRK1`) Detailed Benchmarks, Telemetry & KIndex Cross-Format Comparison

All numbers below come directly from verified JSON receipts in [`results/`](../results/) and [`benchmarks/`](../benchmarks/), or from the live KIndex Pareto snapshot via [`scripts/bench_kindex_compare.py`](../scripts/bench_kindex_compare.py) (estimated KaiBrix scores are explicitly labeled as calibrated estimates).

---

## 1. Dense 30B: `meta-models/Muse-Glimmer-1.5-30B`

### 1.1 Single NVIDIA L4 (24 GB) — Quality, Ablations & Live Stock `vLLM 0.36.0` Marlin PTX

Receipts: [`results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json`](../results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json), [`results/colab_l4_muse_glimmer_30b_e2e.json`](../results/colab_l4_muse_glimmer_30b_e2e.json), [`benchmarks/muse_glimmer_30b_v2_marlin_svd_l4.json`](../benchmarks/muse_glimmer_30b_v2_marlin_svd_l4.json).
Hardware: **NVIDIA L4** (`sm_89`, `23.66 GB / 22.03 GiB`), PyTorch `2.14.1+cu130`, Triton `3.8.0`, `transformers 5.24.1`, stock `vllm 0.36.0`. Exact `O(1 layer)` BF16 teacher (`ppl_ref = 2.5334`) across 6 held-out domains (`1,536` tok: code, math proof, JSON tools, systems arch, debug RCA, reasoning prose) + 100-turn agentic trajectory (`1,600` tok, `ppl_ref = 1.0745`).

| Method (`meta-models/Muse-Glimmer-1.5-30B`) | `no_emb` GB (`bpw`) | Mean KL (↓) | Mean TV (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | Top-1 / Top-5 (↑) | Geomean LDD (↓) | Live L4 `vLLM` `B=1 / 4 / 8 / 16` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (noise floor) | `50.33` (`16.00`) | `0.17 mnat` | `0.0034` | `0.0336` | `0.000%` | `99.35% / 100.0%` | `5.85` | **OOM** on 24 GB L4 (`55.7 GB` text) |
| `FP8` (row E4M3) | `25.16` (`8.00`) | `1.35 mnat` | `0.0100` | `0.0923` | `0.000%` | `98.57% / 100.0%` | `16.20` | **OOM** on 24 GB L4 (`30.5 GB` text) |
| **`Frank near-lossless` (`FRK1` + Marlin + SVD)** | **`16.23` (`5.16`)** | **`8.21 mnat`** *(1.30 100t)* | **`0.0248`** | **`0.2289`** | **`0.000%`** | **`97.40% / 100.0%`** *(99.75% 100t)* | **`38.03`** | **`12.01 / 44.91 / 89.07 / 169.51`** *(260/260 Marlin PTX, `142.8s` boot)* |
| `Frank near-lossless` *(v1, no SVD comp)* | `15.73` (`5.00`) | `11.34 mnat` *(0.81 100t)* | `0.0291` | `0.2696` | `0.000%` | `97.07% / 100.0%` | `45.36` | *(Triton v1: `8.45 / 31.35 / 60.26 / 112.71`)* |
| `RTN NVFP4` ($U=I$ baseline) | `14.15` (`4.50`) | `15.56 mnat` | `0.0350` | `0.2799` | `0.158%` | `96.35% / 99.93%` | `52.05` | — |
| `Law-1 Violation` (`H32 → G=16 NVFP4`) | `14.15` (`4.50`) | `17.91 mnat` | `0.0364` | `0.3422` | `0.236%` | `96.35% / 99.81%` | `53.23` | *(blocked by `frank/laws.py`)* |
| `AWQ-W4A16` (`stelterlab`, KIndex `84.4`) | `15.77` (`4.21`) | `19.80 mnat` | `0.0393` | `0.3256` | `0.158%` | `96.75% / 99.87%` | `57.60` | `15.56 / 59.21 / 115.52 / 214.61` *(Marlin PTX, `304.4s` boot)* |

- **~97% HBM-bandwidth parity with AWQ Marlin at `2.41×` lower KL:** `Frank near-lossless` (`5.16 bpw` = `FP8-row` attn/edge + `NVFP4` interior MLP + `200` fused BF16 SVD compensators = `375.19 MB`) reads `1.225×` more weight bytes per token than `4.21 bpw` `AWQ-W4A16` (`81.6%` theoretical bandwidth ceiling vs `79.0%` measured `169.51 / 214.61 tok/s`), boots **`2.13×` faster** (`142.84s` vs `304.4s`), captures `4/4 FULL_DECODE_ONLY` CUDA graphs (`0.14 GiB`, `20.94 GiB` alloc, `7,723` KV tokens), scales **`14.1×`** from `B=1` to `B=16`, and eliminates confident token flips (`0.000%` vs `0.158%`).
- **Component ablation ladder:** uniform zero-calib `MXFP4+H32` (`4.25 bpw`) = `46.53 mnat` → `Frank near-lossless` v1 (`5.00 bpw`, `MXFP6` attn/edge + `NVFP4` MLP) = `11.34 mnat` (**`4.10×` drop**) → `Frank near-lossless` (`5.16 bpw`, `FP8` attn/edge + `NVFP4` MLP + `200` SVD compensators) = **`8.21 mnat`** (**`5.67×` total drop**).
- **Direct `with_comp` vs `no_comp` hidden-state cosine error (`1 - cos`):** `L02: 0.00525 → 0.00142` (`3.70×`), `L03: 0.00487 → 0.00162` (`3.01×`), `L05: 0.00415 → 0.00142` (`2.92×`), `L10: 0.00212 → 0.00126` (`1.68×`).
- **100-turn agentic trajectory (`1,600` tok, `ppl_ref = 1.0745`):** `mean KL = 1.30 mnat`, `median KL = 0.002 mnat`, `p99 KL = 11.71 mnat`, `mean TV = 0.00145`, `CVaR 1% = 0.0960`, `Top-1 = 99.75%`, `Top-5 = 100.0%`, `0.000%` confident flips (`≥1 nat` and `≥2 nat`), `ΔPPL = +0.065%` (`1.0752`).

### 1.2 Native Intel Arc Pro B70 `xe-serve` 3-Way H2H (`QuantSep-2m`)

Receipt: [`results/b70_quantsep_2m_muse_h2h.json`](../results/b70_quantsep_2m_muse_h2h.json) · Harness: [`scripts/bench_muse_quantsep_2m.py`](../scripts/bench_muse_quantsep_2m.py).
Verified on a single **Intel Arc Pro B70** (`30.30 GiB` usable L0 VRAM, `xe-serve` `feat/frk1-qwen4` @ `4d0f309d`, 20/20 0-spill FRK1 kernels, `--kv-quant bf16 --no-vision`).

| Metric (`Muse QuantSep-2m`, `--kv-quant bf16`) | **`Muse Frank NL` (`nl/model.frk1`, `5.16 bpw`)** | `SergiioB KroQ-v1` (`4.0bpw`, FKL-healed) | `Meta INT4 QAT` (`Muse-Glimmer-1.5-30B-INT4`) |
| :--- | :---: | :---: | :---: |
| **Part 1 Overall PPL (`V=202,048`, `9,212` tok, ↓)** | **`2.4726` (`-4.41%` vs QAT)** *(in-SWA `2.5583` / post-SWA `1.8802`)* | **`2.4707`** *(in-SWA `2.5567` / post-SWA `1.8773`)* | `2.5867` *(in-SWA `2.6784` / post-SWA `1.9557`)* |
| **Per-Domain PPL (`code` / `math` / `agent_30t` / `rare_ctx`, ↓)** | **`1.3314` (#1) / `1.4269` (#1) / `4.1761` (#1, `-9.9%`)** / `4.7110` | `1.3317` / `1.4333` / `4.1846` / **`4.6653` (#1)** | `1.3550` / `1.4461` / `4.6363` / `4.9282` |
| Worst-5% / Worst-1% Tail NLL (↓) | `7.7896` / `11.0096` | **`7.7829`** / `10.9943` | `7.8587` / **`10.6916`** |
| **Full-Vocab Pairwise vs `Frank NL` (`V=202,048`)** | *(reference)* | **`JSD 6.13 mnat` · `95.76%` Top-1 · `0.61%` CF@1n** | `JSD 15.36 mnat` · `92.92%` Top-1 · `1.43%` CF@1n |
| Part 2 Discriminative Suite (`51` items, vs KroQ `p=1.0`, vs QAT `p=0.25`) | `37 / 51` (`72.55%`) | `38 / 51` (`74.51%`) | `40 / 51` (`78.43%`) |
| **GPU Weights VRAM + 36K KV / Boot Load** | `18.37 GiB` + `0.84 GiB` / **`6.66s–7.07s`** | `16.75 GiB` + `0.84 GiB` / `8.22s–11.24s` | **`13.38 GiB`** + `0.84 GiB` / **`5.60s–6.05s`** |
| **Decode `tg256` / Prefill `16K` & `32K` (`tok/s`)** | **`27.58` (`+13.5%` > KroQ)** / `1,095` & `1,223` | `24.31` / `2,152` & `2,308` | **`40.48`** / **`2,580` & `2,727`** |

---

## 2. Hybrid 35B MoE: `Qwen/Qwen4-35B-A3B` (30 GDN + 10 QSA + 256E/8A MoE + 4× HC + 41 GB PLE)

### 2.1 Single NVIDIA L4 (24 GB) — Streaming Quantization & Exact BF16-Teacher Quality

Receipts: [`results/colab_l4_qwen4_35b_a3b_e2e.json`](../results/colab_l4_qwen4_35b_a3b_e2e.json), [`benchmarks/qwen4_35b_a3b_l4_real.json`](../benchmarks/qwen4_35b_a3b_l4_real.json).
Streamed in **`4.34 GB` peak VRAM** (`761s` end-to-end) against the exact `O(1 layer)` BF16 teacher (`68.03 GB no_emb`, `40.96 GB` PLE, `ppl_ref = 2.7858`).

| Method (`Qwen/Qwen4-35B-A3B`) | `no_emb` GB (`bpw`) | PLE / Engram | 6-Domain KL (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | ΔPPL | 100-Turn KL (↓) | 100-Turn Top-1 / cflip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (exact teacher) | `68.03` (`16.00`) | `40.96 GB` (BF16) | `0.00 mnat` | `0.0000` | `0.000%` | `+0.00%` | `0.00 mnat` | `100.0%` / `0.000%` |
| `FP8-row` (`E4M3`) | `34.17` (`7.71`) | `20.48 GB` (FP8) | `23.06 mnat` | `0.4087` | `0.561%` | `+0.16%` | `2.61 mnat` | `99.50%` / `0.000%` |
| **`Frank near-lossless` (`FRK1`, `4.34 GB` peak)** | **`20.14` (`4.55`)** | **`10.24 GB` (`GateRQ 4b`)** | **`35.58 mnat`** | **`0.4751`** | **`0.561%`** | **`-0.23%`** | **`1.82 mnat`** | **`99.63%` / `0.000%`** |
| `RTN NVFP4 uniform` *(Law-5 violation)* | `19.14` (`4.32`) | `40.96 GB` (BF16) | `112.04 mnat` | `0.7342` | `2.965%` | `+5.38%` | `5.94 mnat` | `99.44%` / `0.190%` |

### 2.2 Intel Arc Pro B70 Native `xe-serve` (`QuantSep-2m`, 53-Task H2H & 12 GB / 8 GB MoE Cache)

Receipts: [`results/b70_xe_serve_qwen4_quantsep_2m.json`](../results/b70_xe_serve_qwen4_quantsep_2m.json), [`results/b70_xe_serve_qwen4_h2h_microbenches.json`](../results/b70_xe_serve_qwen4_h2h_microbenches.json).

| Metric (`Qwen4 QuantSep-2m`, `--kv-quant bf16`) | **`Frank NL` (`4.55 bpw`, `nl/`)** | `XeBit4.9` (`4.9 bpw`) | `XeBit4.2-Rung4` (`4.2 bpw`) |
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

- **53-Task H2H Suite (`a245ef51`, `--kv-quant int8`):** `Frank NL` hits **`53/53` (`100.0%`)** (vs `52/53` for both `XeBit4.9` and `XeBit4.2-Rung4`) at **`127.07 tok/s`** HTTP e2e (`128.9–131.0 tok/s` CLI decode), **`8,206 tok/s`** 15K needle prefill, `15.07s` cold boot, `19.33 GiB` GPU weights, and `9.83 GiB` embedded `GateRQ` PLE. On the 256-token `README.md[:2500]` `--kv-quant bf16` probe: `PPL = 6.2117` (`had128`; `6.0886` BF16 spine with `0.0000 mnat` bit-exact fused vs unfused W2) vs `XeBit4.9` (`6.4782`) and `XeBit4.2-Rung4` (`6.2194`).
- **Live `12 GB` & `8 GB` GPU Residency (`--moe-cache-slots`, `e05db55a`, `--max-tokens 64`):**
  - All-GPU (`24–32 GB+`): `19.33 GiB` weights, **`128.9–129.5 tok/s`** decode, `1,308.3 tok/s` prefill.
  - `--moe-cache-slots 128` (`12 GB` budget): **`11.27 GiB`** GPU VRAM, **`97.42 tok/s`** decode, `93.0–95.1%` cache hit, **64/64 tokens 100% bit-exact**.
  - `--moe-cache-slots 64` (`8 GB` budget): **`7.16 GiB`** GPU VRAM, **`13.13 tok/s`** decode, `83.8–84.1%` cache hit, **64/64 tokens 100% bit-exact**.
- **Native 0-Spill `Mode-C 0x3600` OpenCL Parity (`e05db55a`):** `qwen4_frk1_nvfp4` (`16/16` 256-GRF + `10/10` 128-GRF) and `muse_glimmer_frk1` (`13/13` 256-GRF + `11/11` 128-GRF) compile with `0` spills and `0` FP64; live GPU GEMV & MoE kernels achieve `rel_err = 0.00144–0.00184` (`<< 0.005` gate) and `rel_err = 0.000000` on strip-dequant across `n16 = 40, 44, 48, 56`.

---

## 3. GPU Mass-Quantizer Speed, Serving Kernels & `ManifoldKV v5`

- **17-Stage Vectorized GPU Mass-Quantizer (`2728528`):**
  - Receipts: [`results/bench_quant_speed_before_xpu.json`](../results/bench_quant_speed_before_xpu.json), [`results/bench_quant_speed_after_xpu.json`](../results/bench_quant_speed_after_xpu.json), [`results/bench_quant_speed_after_cuda.json`](../results/bench_quant_speed_after_cuda.json).
  - **Intel Arc Pro B70 XPU:** `15,266.6 → 4,644.9 ms` (`3.29×` faster end-to-end); dense 30B MLP `NVFP4` **`31.0–47.7×` faster** (`1,456.4 → 30.5 ms`) and `4.78–4.95×` lower peak VRAM (`4,750 → 960 MB`); 256-expert MoE `NVFP4` **`6.36–7.92×` faster**; `GateRQ 4-bit` PLE **`2.66×` faster** (`278.8 → 104.9 ms`).
  - **NVIDIA RTX 3060 12 GB CUDA:** eliminated baseline OOMs (**`OOM → 8,065.2 ms`** total across all 17 stages).
- **Stage 2 vLLM CUDA Kernels (`28050ef`, RTX 3060 12 GB CUDA):**
  - Native `Zipf-MCKP` `lm_head`: `Muse-30B` **`0.752 GiB` vs `2.505 GiB` BF16 (`-1.753 GiB`)**, `rel_err = 0.00166`, `5.42 ms` (`M=1`); `Qwen4-35B` **`0.282 GiB` vs `0.947 GiB` (`-0.665 GiB`)**, `1.98 ms` (`M=1`); `CUDAGraph` `0.0` diff.
  - Fused `Mode-C 0x3600` (`M=0..32`): `n16=44` MoE `394.6 µs` (`M=1`), `n16=48` MoE `300.5 µs` / dense `[4096×2048]` `94.5 µs`, `CUDAGraph` `0.0` diff (`rel_err = 0.00165–0.00172`).
- **Marlin PTX vs Portable Triton (`[6656×6656]`, Law-6 `M=1..16` diff `0.0`):**
  - `NVFP4`: `212 → 82 µs` (`2.59×`, `M=1`), `197 → 86 µs` (`2.30×`, `M=16`).
  - `MXFP4+H_32`: `183 → 94 µs` (`1.94×`, `M=1`), `192 → 94 µs` (`2.04×`, `M=16`).
  - `INT4-G128`: `104 → 76 µs` (`1.37×`, `M=1`), `113 → 76 µs` (`1.49×`, `M=8`).
  - `FP8-row`: `161 → 147 µs` (`1.10×`, `M=8`), `147 → 143 µs` (`1.03×`, `M=16`).
- **Co-designed `ManifoldKV v5` (`Muse-30B` activations, `seq=1600`):** `manifold_4b_s4d2b` (`4.0×` compression) achieves `0.0532` mean attention rel-L2 (`0.9974` cosine) — **`4.66×` lower error than `KIVI-2b`** (`0.2482`, `0.9672` cosine).

---

## 4. Cross-Format KIndex / KaiBrix Pareto Comparison

Reproduce with:

```bash
python scripts/bench_kindex_compare.py --format table
```

| Model | Tier | `no_emb` (GB) | `bpw` | Measured KL / ΔPPL | Est. KaiBrix (95% Band) | Nearest KIndex Pareto Leader |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **Muse-Glimmer-1.5-30B** | `nl/` | `16.23` | `5.16` | `8.21 mnat` / `+0.32%` | **99.1** `[95.7, 100.0]` | `EXL3-KFC 5.10bpw` (`99.3`) |
| **Muse-Glimmer-1.5-30B** | `compact/` | `12.18` | `3.43` | *(projected)* | **94.6** `[89.6, 99.6]` | `STQ-Basalt 3.50bpw` (`12.05G = 92.3`) |
| **Muse-Glimmer-1.5-30B** | `q2/` | `8.46` | `2.38` | *(projected)* | **75.1** `[60.1, 90.2]` | `LayerFit-TCQ 2.5bit` (`8.48G = 60.3`) |
| **Qwen4-35B-A3B** | `nl/` | `20.14` | `4.55` | `35.58 mnat` / `-0.23%` | **94.9** `[92.3, 97.6]` | `FITQ2 4.5bpw` (`19.71G = 95.0`) |
| **Qwen4-35B-A3B** | `compact/` | `14.32` | `3.23` | *(projected)* | **88.4** `[84.0, 92.8]` | `FITQ2 K3-cal-v5` (`14.44G = 87.9`) |
| **Qwen4-35B-A3B** | `q2/` | `10.55` | `2.38` | *(projected)* | **73.0** `[60.9, 85.1]` | `EXL3-v3-12GB` (`10.26G = 59.1`) |
| **Inkling-2-Mini** | `nl/` | `14.85` | `4.49` | *(projected)* | **97.6** `[94.3, 100.0]` | `EXL3 4.10bpw` (`13.69G = 97.9`) |
| **Inkling-2-Mini** | `compact/` | `10.95` | `3.31` | *(projected)* | **95.9** `[92.3, 99.4]` | `EXL3 3.10bpw` (`10.46G = 96.1`) |
| **Inkling-2-Mini** | `q2/` | `7.68` | `2.32` | *(projected)* | **90.2** `[85.8, 94.5]` | `kaiPTQ Q2_K_S` (`7.74G = 88.6`) |
| **Mistral 5 Nano** | `nl/` | `51.80` | `4.33` | *(projected)* | **98.4** `[94.8, 100.0]` | `GGUF MXFP4` (`52.51G = 99.2`) |
| **Mistral 5 Nano** | `compact/` | `36.85` | `3.08` | *(projected)* | **93.9** `[90.7, 97.0]` | `EXL3 sc_3.12bpw` (`37.30G = 94.5`) |
| **Mistral 5 Nano** | `q2/` | `25.69` | `2.15` | *(projected)* | **82.9** `[75.4, 90.3]` | `EXL3 sc_2.12bpw` (`25.51G = 75.6`) |
