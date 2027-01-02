# Frank (`FRK1`): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall

[![HF Muse-30B](https://img.shields.io/badge/HuggingFace-Muse--30B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)
[![HF Qwen4-35B](https://img.shields.io/badge/HuggingFace-Qwen4--35B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)
[![HF Inkling-2-Mini](https://img.shields.io/badge/HuggingFace-Inkling--2--Mini--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Inkling-2-Mini-Frank)
[![HF Mistral-5-Nano](https://img.shields.io/badge/HuggingFace-Mistral--5--Nano--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Mistral-5-Nano-Frank)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0E8A72.svg)](docs/format_spec.md)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-C53030.svg)](frank/laws.py)
[![License](https://img.shields.io/badge/License-Apache%202.0-0B4F8A.svg)](LICENSE)

[Install](#install) · [Supported Models](#supported-models) · [Quick Start](#quick-start) · [How Frank Works](#how-frank-works) · [Benchmarks](#benchmarks) · [Verification](#verification)

**Frank** is a multi-regime `FRK1` weight quantizer and serving runtime for **NVIDIA CUDA (`vLLM`)**, **Intel Arc Pro B70/B580 (`xe-serve`)**, and **`transformers`** across all four flagship architectures — **`Muse-Glimmer-1.5-30B`**, **`Qwen4-35B-A3B`**, **`thinkingmachines/Inkling-2-Mini`**, and **`Mistral 5 Nano`** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) — plus general dense, MoE, hybrid, and pre-quantized HuggingFace checkpoints. Rather than forcing one format onto every layer or stacking conflicting rotations, Frank assigns each precision primitive strictly to its legal lane inside one SHA-256-verified **`FRK1`** container, enforces a **6-Law Non-Composition Firewall** at build and load time, streams 30B–95B checkpoints in **`O(1 layer)` host/VRAM**, and steps cleanly down a **pure-VRAM downward ladder (`nl/` → `compact/` → `q2/` → `q2-xs/`)** across **`8 GB` to `64 GB+`** GPUs without CPU weight offloading. Every single one of the **16 shipped tiers (`4 models × 4 tiers`)** is verified live on Intel Arc Pro B70 (`xe-serve`) with full-vocab PPL/KL/Top-1%/Top-5% and coherent greedy Python decode.

<p align="center">
  <img src="figs/fig0_headline_card.png" alt="Frank (FRK1) Headline Results — 2.41x Lower KL vs AWQ, Beats FP8 on 100-Turn Drift, 169.5 tok/s Live vLLM Marlin PTX, 4.34 GB Peak VRAM" width="100%">
</p>

<p align="center">
  <img src="figs/fig1_pareto_frontier.png" alt="Frank FRK1 Rate-Distortion Pareto Frontier and Live Stock vLLM Speed-Quality Pareto" width="100%">
</p>

---

## Install

```bash
# Core + HuggingFace + Triton + stock vLLM plugin (auto-registers `--quantization frank`)
pip install "git+https://github.com/riceharvest/frank.git#egg=frank[hf,triton,vllm]"

# Or from a local checkout:
git clone https://github.com/riceharvest/frank.git && cd frank
pip install -e ".[hf,triton,vllm]"

# Verify your local environment offline in <5s (zero model downloads):
frank verify --self-test
```

- **NVIDIA CUDA (`vLLM`):** `frank` registers via `vllm.general_plugins` (no custom vLLM fork needed), repacking `NVFP4`, `INT4`, `MXFP4`, and `FP8` on the fly into stock vLLM **Marlin PTX** kernels (`0 B` extra VRAM, `FULL` CUDA graphs, native `Zipf-MCKP` `lm_head`, pinned-host `FrankMoECache`, bit-exact Mode-C v2 Triton kernels).
- **Intel Arc Pro B70 / B580 (`xe-serve`):** native `0`-spill OpenCL `FRK1` kernels (`NVFP4`, pre-rotated `Mode-C v2` `0x3600`, `GateRQ` 4-bit host-mmap PLE, `--moe-cache-slots` / `--expert-vram-slots`) on [`riceharvest/xe-serve` (`feat/frk1-qwen4`)](https://github.com/riceharvest/xe-serve/tree/feat/frk1-qwen4) (PR pending upstream `SergiioB/xe-serve`).
- **`transformers` / PyTorch:** `FrankModel.from_pretrained(...)` / `load_frank_model(...)` instantiates the model skeleton on `meta` and streams `model.frk1` directly onto GPU/CPU with zero BF16 peak spike.

---

## Quick Start

Three steps from install to serving (`--preset auto` detects local GPU VRAM and model architecture automatically):

```bash
# 1. Inspect the downward pure-VRAM ladder & serve matrix for any model
frank ladder muse-glimmer-30b --serve-matrix
frank ladder mistral-5-nano --serve-matrix

# 2. Quantize (O(1 layer) streaming) or pull a verified tier from HuggingFace:
frank quantize meta-models/Muse-Glimmer-1.5-30B --out ./muse-frank/nl --preset auto --streaming
hf download darioooooo0o/Muse-Glimmer-1.5-30B-Frank --include "config.json" --include "export_receipt.json" --include "nl/*" --local-dir ./muse-frank

# 3. Serve on NVIDIA CUDA (vLLM) or Intel Arc (xe-serve)
frank serve ./muse-frank/nl --backend auto --profile agent-parallel-longctx
```

<details>
<summary><b>Python `transformers` Loader & Manual `vllm` / `xe-serve` One-Liners</b></summary>

```python
from frank.hf_loader import FrankModel

model = FrankModel.from_pretrained("darioooooo0o/Muse-Glimmer-1.5-30B-Frank", subfolder="nl", device="cuda")
```

```bash
# Stock vLLM (zero fork required):
vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only

# Intel Arc Pro B70/B580 (xe-serve):
xe-serve --model ./muse-frank/nl --max-seq 65536 --kv-quant bf16 --no-vision
```

</details>

---

## Supported Models

### Pick Your Model & Pure-VRAM Tier (`8 / 10–12 / 16 / 24–32 / 48 / 64+ GB`)

Frank uses a **pure-VRAM downward ladder** (`nl/` → `compact/` → `q2/` → `q2-xs/`) derived from one verified ground truth (`results/*_frank_receipt.json` + `results/b70_all_16_tiers_quality.json`) so every shipped tier matches its HuggingFace repo byte-for-byte with zero documentation drift.

| Model | `nl/` (Disk / LM GPU / `bpw`) | `compact/` (Disk / LM GPU / `bpw`) | `q2/` (Disk / LM GPU / `bpw`) | `q2-xs/` (Disk / LM GPU / `bpw`) | Pure-VRAM GPU Brackets |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **[`Inkling-2-Mini`](https://huggingface.co/darioooooo0o/Inkling-2-Mini-Frank)** | `15.70 GiB` / `15.70G` / `5.11` | `11.63 GiB` / `11.63G` / `3.79` (`+5.6%` PPL) | `7.89 GiB` / `7.89G` / `2.57` (`+17.9%` PPL) | `5.85 GiB` / `5.85G` / `1.93` | `8 / 12 / 16 / 24–32 GB` |
| **[`Muse-Glimmer-1.5-30B`](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)** | `21.95 GiB` / `20.90G` / `6.33` | `14.93 GiB` / `13.88G` / `4.60` (`+7.9%` PPL) | `10.32 GiB` / `9.27G` / `3.18` (`25.0 tok/s`) | `9.85 GiB` / `8.80G` / `2.84` | `10–12 / 12 / 16 / 24–32 GB` |
| **[`Qwen4-35B-A3B`](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)** | `31.47 GiB` / `21.63G`+`9.84G` PLE / `4.76` | `23.79 GiB` / `13.95G`+PLE / `3.60` | `22.30 GiB` / `12.46G`+PLE / `3.37` (`+11.9%` PPL) | `19.58 GiB` / `9.74G`+PLE / `2.96` | `12 / 16 / 24–32 GB` (`0`-VRAM PLE) |
| **[`Mistral 5 Nano`](https://huggingface.co/darioooooo0o/Mistral-5-Nano-Frank)** | `58.68 GiB` / `57.68G` / `5.03` | `39.15 GiB` / `38.15G` / `3.36` (`+4.6%` PPL) | `28.24 GiB` / `27.24G` / `2.42` | `27.79 GiB` / `26.79G` / `2.38` | `28–32 / 32 / 48 / 64 GB+` |

> **Notes:** (1) On `Muse-30B` and `Mistral 5 Nano`, `--no-vision` drops the `~1.05 GiB` / `~1.00 GiB` vision tower to reach the listed LM GPU VRAM. (2) On `Qwen4-35B-A3B`, the `40.96 GB` BF16 PLE/Engram table is compressed `4.0×` into `9.84 GiB` embedded `GateRQ` 4-bit host-mmap (`0 GiB` GPU VRAM); `q2/` (`n16=130` Mode-C v2) beats `compact/` in both PPL (`4.69` vs `4.75`) and KL (`299` vs `349 mnat`) while saving `1.49 GiB` VRAM. (3) On `Mistral 5 Nano`, smaller GPUs (`<= 24 GB`) use `xe-serve --expert-vram-slots <N> --moe-cpu-cold auto --moe-host-gb <GiB>` (never `--moe-cache-slots`).

```bash
# Inkling-2-Mini (12 GB q2/ or 8 GB q2-xs/ pure-VRAM on xe-serve):
xe-serve --model ./Inkling-2-Mini-Frank/q2 --max-seq 32768 --no-vision
xe-serve --model ./Inkling-2-Mini-Frank/q2-xs --max-seq 16384 --no-vision

# Muse-Glimmer-1.5-30B (24 GB nl/ via vLLM, or 12 GB q2/ pure-VRAM on xe-serve):
vllm serve ./Muse-Glimmer-1.5-30B-Frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only
xe-serve --model ./Muse-Glimmer-1.5-30B-Frank/q2 --max-seq 16384 --kv-quant bf16 --no-vision

# Qwen4-35B-A3B (16 GB q2/ or 12 GB q2-xs/ pure-VRAM core + 9.84 GiB host-mmap GateRQ PLE):
FRANK_HOST_MMAP_PLE=1 vllm serve ./Qwen4-35B-A3B-Frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only
xe-serve --model ./Qwen4-35B-A3B-Frank/q2-xs --max-seq 32768 --kv-quant bf16 --no-vision

# Mistral 5 Nano (48 GB compact/ pure-VRAM, or 32 GB q2/ with --expert-vram-slots):
xe-serve --model ./Mistral-5-Nano-Frank/compact --max-seq 65536 --no-vision
xe-serve --model ./Mistral-5-Nano-Frank/q2 --max-seq 32768 --no-vision --expert-vram-slots 256 --moe-cpu-cold auto --moe-host-gb 8
```

---

## How Frank Works

Modern LLMs break under naive low-bit quantization because they force one scalar or trellis grid everywhere, or compose incompatible tricks (such as Hadamard rotation into `G=16 NVFP4` or crushing MoE routers and recurrent indexers into 4 bits). Frank executes six deterministic stages:

```text
HF / ModelOpt / MXFP / params.json Checkpoint
  │
  ▼  1. 6-Law Firewall (frank/laws.py)
  │     Locks Law-5 spine (FP32 routers/attn_res, BF16 controllers/indexers/sconv, >=FP8 GDP/GDN/L0)
  │     and blocks illegal compositions (no H_32 -> G=16 NVFP4, no Mode-C before native MMA).
  ▼  2. Zero-Byte Norm Folding & Hessians (frank/calibrate.py)
  │     svh-equivalent RMSNorm/post-scale folding (Law-3 + R141 exact FP16 in_scales),
  │     17.3x faster Woodbury Block-16 Schur-Replay LDLQ, and 3x loop-core sensitivity weighting.
  ▼  3. Partitioned Precision Lanes (mode_n.py · mode_m.py · mode_c.py)
  │     • Mode-N (NVFP4 G=16 + 4/6 + ScaleSearch ±2 ULP + QUASAR snap, U=I) -> Marlin PTX / xe-serve
  │     • Mode-M (OCP MXFP4/6 + block-local H_32 + Midmax + Block-LDLQ) -> Marlin / Triton
  │     • Mode-C v2 (0x3600 4 KiB slabs, n16 ∈ {128,130,132,148,150}, H_32 + SplitMix32 + inline UE4M3
  │       + Lloyd-Max, 1.75–3.125 bpw, M < 32) -> compact/ · q2/ · q2-xs/
  ▼  4. X-Weighted BF16 SVD Residual Compensators (frank/compensator.py)
  │     Closed-form randomized SVD of (W - W_q) * diag(s_k) with dead-channel RMS floor
  │     (ranks 64/32 or 16 on dense MLPs, up to 3.70x lower per-layer error, <15 us cuBLAS).
  ▼  5. Zipf-MCKP lm_head & GateRQ 4-Bit PLE (zipf_mckp.py · hf_quantize.py)
  │     Native 2-tier FP8 + NVFP4 lm_head (-1.75 GiB GPU on Muse) + non-Zipf GateRQ 4-bit host-mmap PLE.
  ▼  6. FRK1 SHA-256 Container & export_receipt.json (container.py · cli.py)
        128 B / 4 KiB aligned single-file container, O(1 layer) fadvise-capped RAM, 0 uncounted bytes.
```

<details>
<summary><b>The Six Non-Composition Laws (`frank/laws.py`) & Quantization Presets</b></summary>

1. **Law 1 (`NO_GLOBAL_HADAMARD_INTO_NVFP4`):** `Mode-N NVFP4` requires $U=I$ (`rot_seed=0`); `Mode-M` permits strictly block-local $H_{32}$ aligned to `G=32` `UE8M0` blocks. Measured cost of violating Law 1 on Muse-30B: `+15.1%` KL, `+22.3%` CVaR 1%, `+49%` confident flips, `3.03×` ΔPPL.
2. **Law 2 (`NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA`):** `Mode-C 0x3600` is restricted to `M < 32` cold MoE experts or `dense_mlp_mode_c` local capacity tiers (`compact`, `q2`, `q2-xs`).
3. **Law 3 (`NO_UNCOUPLED_SMOOTHQUANT_INTO_E2M1` + `R141`):** Uncoupled SmoothQuant into E2M1 is rejected; diagonal scaling folds into RMSNorm with exact FP16/FP32 `in_scales` (never binarized `{-1, +1}`).
4. **Law 4 (`SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS`):** Fused `QKV`, `GateUp`, and `GDN in_proj_qkvz` share one identical positive finite FP32 `s_global`.
5. **Law 5 (`NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION`):** `FP32` routers/`attn_res`, strict `BF16` (`controllers.*`, `indexer.*`, `sconv`, `ple_{key,value}`, `wide_residual_*`), and `>=FP8+EF` GDP/GDN recurrence. Measured cost of violating Law 5 on Qwen4-35B: `3.15×` KL collapse.
6. **Law 6 (`BIT_CONSISTENT_VERIFY_M1_TO_M16` + `NO_PTQ_W4A4`):** `0.0` diff between `M=1` decode and `M=2..16` speculative verify; sub-8b activations require `--native-qat`.

| Preset | Spine & Attention | Interior Weights | Serving Path |
| :--- | :--- | :--- | :--- |
| `near-lossless` (`nl/`) | `FP8-row` + Law-5 spine | `NVFP4` + BF16 SVD-64/32 | 100% Marlin PTX + `xe-serve` |
| `compact` (`compact/`) | `FP8-row` + Law-5 spine | `Mode-C v2` (`n16=148`, `3.125b`) or `2.75b` MoE + LDLQ + SVD-64 | CUDA-graph Triton + 0-spill B70 OpenCL |
| `q2` (`ultra-compact`) | `FP8` / `NVFP4` attn + Law-5 spine | `Mode-C v2` (`n16=130`, `2.125b`) + LDLQ + SVD-64 | Pure-VRAM `12 GB` (`Muse`, `Inkling`), `16 GB` (`Qwen4`), `32 GB` (`Mistral`) |
| `q2-xs` (`q2-xs/`) | `NVFP4` attn + Law-5 spine | `Mode-C v2` (`n16=128` MoE / `n16=130` dense+Mistral) + SVD-16 + 2-tier Zipf | Pure-VRAM `8 GB` (`Inkling`), `10–12 GB` (`Muse`), `12 GB` (`Qwen4`), `28–32 GB` (`Mistral`) |
| `lossless-max` | `FP8-row` + Law-5 spine | `MXFP6+H_32` + `FP8` `lm_head` | Maximum fidelity |

</details>

---

## Benchmarks

Full telemetry, per-domain PPL tables, ablations, and competitor comparisons live in **[`docs/benchmarks.md`](docs/benchmarks.md)** and on each model's HuggingFace card.

### Head-to-Head vs Official Checkpoints & Competitor Formats (All 4 Flagship Models)

| Model & Hardware | Method / Tier | Size / `bpw` | Quality (Exact Shared Probe) | Live Throughput |
| :--- | :--- | :---: | :--- | :--- |
| **Muse-Glimmer-1.5-30B** (L4 24G, `vLLM 0.36.0`) | **`Frank nl/`** vs `AWQ-W4A16` | `17.17G no_emb` / `6.33` | **`8.21 mnat` KL** (`2.41×` < AWQ `19.80`), **`1.30 mnat` 100t**, **`0.000%` cflip** | **`12.01` (`B=1`) → `169.51` (`B=16`) `tok/s`** (`142.8s` boot) |
| **Muse-Glimmer-1.5-30B** (B70 32G, `xe-serve`) | **`Frank nl/`** vs `KroQ-v1` / `Meta INT4 QAT` | `18.37 GiB` GPU | `PPL 2.4726` (**#1** in 3/4 domains; `-4.4%` vs QAT, `-9.9%` agent PPL) | **`27.58 tok/s`** (`+13.5%` > KroQ `24.31`, `6.7s` boot) |
| **Qwen4-35B-A3B** (L4 24G streaming `4.34G`) | **`Frank nl/`** vs `RTN NVFP4` / `FP8` | `21.32G no_emb` / `4.76` | **`35.58 mnat`** (`3.15×` < RTN `112.0`), **`1.82 mnat` 100t** (beats FP8 `2.61`!) | Streams `113.6 GB` BF16 in `4.34 GB` peak VRAM |
| **Qwen4-35B-A3B** (B70 32G, `xe-serve`) | **`Frank nl/`** vs `XeBit4.9` / `XeBit4.2` | `19.33 GiB` GPU + `9.83G` PLE | **`53/53` H2H (`100%`, #1)**, #1 worst-1% tail (`9.991`), #1 code (`51/73`) | **`123.89 tok/s`** (`QuantSep-2m`), **`127–131 tok/s`** (`H2H`) |
| **Inkling-2-Mini** (B70 32G, `xe-serve`) | **`Frank nl/`** vs Official ModelOpt | `16.29 GiB` (`-2.49 GiB`) | **`6.72 mnat` KL**, **`97.27%` Top-1 / `100.0%` Top-5**, **`0.000%` cflip**, `+0.37%` PPL | **`72.32 tok/s`** (beats Official `70.71 tok/s`) |
| **Mistral 5 Nano** (B70 32G, `xe-serve`) | **`Frank nl/`** vs Official MXFP4 | `58.68 GiB` (1 file) | **`26.02 mnat` KL** (`17.75` med.), **`92.97%` Top-1 / `100.0%` Top-5**, **`0.000%` cflip** | **`4.98 tok/s`** (`+9.9%` > Official `4.53 tok/s`) |
| **Qwen2.5-1.5B** (RTX 3060 12G, `vLLM` + `transformers`) | **`Frank compact`** (`4.138 bpw`) | `761.41 MiB` (`3.87×`) | Law-6 `M=1..16` diff **`0.0`**, `rel_L2 = 4.3e-7` | **`102.0 tok/s`** (`vLLM` 35 full CG), **`3.14 tok/s`** (`transformers`) |

### All 16 Shipped Tiers — Live Intel Arc Pro B70 Quality Receipts (`results/b70_all_16_tiers_quality.json`)

| Model | `nl/` PPL (ref) | `compact/` PPL (ΔPPL / KL / Top-1) | `q2/` PPL (ΔPPL / KL / Top-1) | `q2-xs/` PPL (ΔPPL / KL / Top-1) | Coherent Gate |
| :--- | :---: | :--- | :--- | :--- | :---: |
| **Inkling-2-Mini** (`1,020` tok) | `5.0553` (`72.9 tok/s`) | `5.3398` (`+5.63%` · `59.4 mnat` · `90.8%` · `173.7 tok/s`) | `5.9578` (`+17.85%` · `199.5 mnat` · `85.0%`) | `9.9013` (`+95.86%` · `5.85 GiB` 8 GB!) | **4/4 PASS** |
| **Muse-Glimmer-1.5-30B** (`2,044` tok) | `4.0344` | `4.3532` (`+7.90%` · `82.6 mnat` · `89.6%`) | `6.5666` (`+62.77%` · `468.6 mnat` · `77.2%` · `25.0 tok/s`) | `6.7786` (`+68.02%` · `8.80 GiB` LM!) | **4/4 PASS** |
| **Qwen4-35B-A3B** (`1,020` tok) | `4.1949` | `4.7531` (`+13.31%` · `349.1 mnat` · `81.2%` · `208.2 tok/s`) | `4.6930` (`+11.87%` · `299.4 mnat` · `80.9%` · `102.2 tok/s`) | `5.4693` (`+30.38%` · `484.0 mnat` · `76.2%`) | **4/4 PASS** |
| **Mistral 5 Nano** (`252` tok) | `12.1951` | `12.7614` (`+4.64%` · `97.8 mnat` · `85.5%` · 48 GB!) | `20.5290` (`+68.34%` · `537.2 mnat` · `70.7%`) | `20.6598` (`+69.41%` · `561.2 mnat` · `68.0%`) | **4/4 PASS** |

---

## Verification

Every Frank artifact and CLI release includes standalone offline verification with zero network access required:

```bash
# 1. Offline synthetic FRK1 round-trip + 6-Law firewall rejection self-test (<5s):
frank verify --self-test

# 2. Verify a local or downloaded checkpoint (FRK1 SHA-256, 6 Laws, R141, export_receipt.json, 1-layer forward parity + runtime diagnostics):
frank verify ./Muse-Glimmer-1.5-30B-Frank/nl --json

# 3. Inspect byte accounting, Law-5 spine checks, and unified VRAM budgets (ManifoldKV + UniSpec):
frank inspect ./Muse-Glimmer-1.5-30B-Frank/nl --vram-gb 8,12,16,24,32,48,64

# 4. Evaluate KIndex / KaiBrix estimate or held-out KL/agentic drift:
frank eval ./Muse-Glimmer-1.5-30B-Frank/nl --suite kindex
```

Full wire-format details (`FRK1` 88-byte preamble, 128 B / 4 KiB alignments, Law 1–6 predicates, and the canonical `export_receipt.json` v1 schema) are documented in **[`docs/format_spec.md`](docs/format_spec.md)**.

---

## Repository Layout & Attribution

- **Core library (`frank/`):** `laws.py` (6-Law Firewall), `container.py` (`FRK1`), `mode_n.py` / `mode_m.py` / `mode_c.py` (precision lanes + Mode-C v2), `calibrate.py` (`17.3×` Woodbury Block-16 Schur-Replay LDLQ, `svh` norm folding, KL polish), `compensator.py` (SVD compensators), `zipf_mckp.py` (`lm_head`), `kindex.py` (KaiBrix Pareto estimator), `arch_adapters.py` (`Inkling2` & `Mistral 5 Nano`), `hf_quantize.py` (`O(1 layer)` streaming), `vram_ladder.py` (ladder solver), `hf_loader.py` (`transformers`), `vllm_quant.py` (vLLM Marlin PTX), `cli.py` (`frank` / `frank-serve`).
- **Docs, Assets & Scripts (`docs/`, `assets/`, `scripts/`, `tests/`):** [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/format_spec.md`](docs/format_spec.md), [`assets/`](assets/) (4 unified hero ladder cards), [`scripts/eval_all_16_tiers_b70.py`](scripts/eval_all_16_tiers_b70.py), [`scripts/render_ladder_cards.py`](scripts/render_ladder_cards.py), [`scripts/sync_unified_hf_readmes.py`](scripts/sync_unified_hf_readmes.py), and pytest suite in [`tests/`](tests/).
- **Upstream primitives credited:** NVIDIA (`NVFP4`), Four Over Six (`4/6`), ScaleSearch (`±2 ULP`), QUASAR (`vincentcounathe`), OCP MX + QuTLASS/MR-GPTQ, Marlin/vLLM, KroQ/`xe-serve` (`SergiioB`), ExLlamaV3 + EXL3-KFC (`turboderp`, `spiritbuun`), kaiPTQ/kaiLLM & KIndex (`the-kaitchup`), MACaQ (`jundot`), Schur Replay/GPTAQ/Qronos/FEED, EXLR8, Unsloth Dynamic, GateRQ, FITQ 2.0, OptiQ, and ManifoldKV/UniSpec (`riceharvest`).

```bibtex
@misc{albers2026frank,
  title  = {Frank (FRK1): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/frank}
}
```
