# Frank (`FRK1`): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall

[![HF Muse-30B](https://img.shields.io/badge/HuggingFace-Muse--30B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)
[![HF Qwen4-35B](https://img.shields.io/badge/HuggingFace-Qwen4--35B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)
[![HF Inkling-2-Mini](https://img.shields.io/badge/HuggingFace-Inkling--2--Mini--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Inkling-2-Mini-Frank)
[![HF Mistral-5-Nano](https://img.shields.io/badge/HuggingFace-Mistral--5--Nano--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Mistral-5-Nano-Frank)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0E8A72.svg)](docs/format_spec.md)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-C53030.svg)](frank/laws.py)
[![License](https://img.shields.io/badge/License-Apache%202.0-0B4F8A.svg)](LICENSE)

[Install](#install) · [Supported Models](#supported-models) · [Quick Start](#quick-start) · [How Frank Works](#how-frank-works) · [Benchmarks](#benchmarks) · [Verification](#verification)

**Frank** is a multi-regime `FRK1` weight quantizer and serving runtime for **NVIDIA CUDA (`vLLM`)**, **Intel Arc Pro B70/B580 (`xe-serve`)**, and **`transformers`** across all four KIndex flagship architectures — **`Muse-Glimmer-1.5-30B`**, **`Qwen4-35B-A3B`**, **`thinkingmachines/Inkling-2-Mini`**, and **`Mistral 5 Nano`** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) — plus general dense, MoE, hybrid, and pre-quantized HuggingFace checkpoints. Rather than forcing one format onto every layer or stacking conflicting rotations, Frank assigns each precision primitive strictly to its legal lane inside one SHA-256-verified **`FRK1`** container, enforces a **6-Law Non-Composition Firewall** at build and load time, streams 30B–95B checkpoints in **`O(1 layer)` host/VRAM (`< 8 GiB` peak)**, and steps cleanly down a **pure-VRAM downward ladder (`nl/` → `compact/` → `q2/` → `q2-xs/`)** across **`8 GB` to `64 GB+`** GPUs without CPU weight offloading.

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

- **NVIDIA CUDA (`vLLM`):** `frank` registers via `vllm.general_plugins`, repacking `NVFP4`, `INT4`, `MXFP4`, and `FP8` on the fly into stock vLLM **Marlin PTX** kernels (`0 B` extra VRAM, `FULL` CUDA graphs, native `Zipf-MCKP` `lm_head`, pinned-host `FrankMoECache`).
- **Intel Arc Pro B70 / B580 (`xe-serve`):** native `0`-spill OpenCL `FRK1` kernels (`NVFP4`, `Mode-C 0x3600`, `GateRQ` 4-bit host-mmap PLE, `--moe-cache-slots` / `--expert-vram-slots`).
- **`transformers` / PyTorch:** `load_frank_model(...)` instantiates the model skeleton on `meta` and streams `model.frk1` directly onto GPU/CPU with zero BF16 peak spike.

---

## Quick Start

Three steps from install to serving (`--preset auto` detects local GPU VRAM and model architecture automatically):

```bash
# 1. Inspect the downward pure-VRAM ladder & serve matrix for any model
frank ladder muse-glimmer-30b --serve-matrix
frank ladder mistral-5-nano --serve-matrix

# 2. Quantize (O(1 layer) streaming) or pull a verified tier from HuggingFace:
frank quantize meta-models/Muse-Glimmer-1.5-30B --out ./muse-frank/nl --preset auto --streaming
hf download darioooooo0o/Muse-Glimmer-1.5-30B-Frank --include "config.json" --include "nl/*" --local-dir ./muse-frank

# 3. Serve on NVIDIA CUDA (vLLM) or Intel Arc (xe-serve)
frank serve ./muse-frank/nl --backend auto --profile agent-parallel-longctx
```

<details>
<summary><b>Python `transformers` Loader & Manual `vllm` / `xe-serve` One-Liners</b></summary>

```python
from transformers import AutoTokenizer
from frank.hf_loader import load_frank_model

model = load_frank_model("./muse-frank/nl", device="cuda")
tok = AutoTokenizer.from_pretrained("./muse-frank/nl")
```

```bash
# Stock vLLM (zero fork required):
vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9

# Intel Arc Pro B70/B580 (xe-serve):
xe-serve --model ./muse-frank/nl --max-seq 65536 --no-vision
```

</details>

---

## Supported Models

### Pick Your Model & VRAM Tier (`8 / 12 / 16 / 24 / 32 / 48 / 64+ GB`)

Frank uses a **pure-VRAM downward ladder** (`nl/` → `compact/` → `q2/` → `q2-xs/`) derived from one verified ground truth (`results/*_frank_receipt.json` + `frank ladder`) so models run **in GPU VRAM** across consumer & workstation brackets (`Muse-30B` and `Inkling-2-Mini` across `8–64+ GB`; `Qwen4-35B-A3B` across `12–64+ GB` with host-mmap `GateRQ` PLE; `Mistral 5 Nano` across `24–64+ GB` — `64 GB+ nl/`, `48 GB compact/` at `37.88 GB / 3.03 bpw`, `32 GB q2/` at `25.84 GB / 2.06 bpw`, `24 GB q2-xs/` at `22.36 GB / 1.79 bpw`). Explicit host offload is used only when a model physically exceeds small-GPU VRAM (`<= 16 GB` for 95B `Mistral 5 Nano`, `8 GB` for 35B `Qwen4`).

| Model | Shipped Tiers (`Disk / no_emb / bpw`) | `48–64+ GB` | `32 GB` | `24 GB` | `16 GB` | `12 GB` | `8 GB` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[`Muse-Glimmer-1.5-30B`](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)** | `nl/` (`23.57G` / `17.17G` / `6.33`) · `compact/` (`15.09G` / `13.28G` / `4.05`) · `q2/` (`12.21G` / `10.40G` / `3.28`) · `q2-xs/` (`8.26G` / `6.91G` / `2.22`) | `nl/` all-GPU (`23.14G`, `64K bf16`) | `nl/` all-GPU (`23.14G`, `64K bf16`) | `nl/` `vis→off` (`19.55G`, `64K bf16`) | `compact/` `vis→off` (`12.71G`, `64K bf16`) | `q2/` `vis→off` (`10.80G`, `16K / 36K`) | `q2-xs/` `vis→off` (`7.20G`, `28K / 60K`) |
| **[`Qwen4-35B-A3B`](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)** | `nl/` (`33.79G` / `21.32G` / `4.76`) · `compact/` (`25.54G` / `14.25G` / `3.60`) · `q2/` (`23.32G` / `12.02G` / `3.28`) · `q2-xs/` (`19.87G` / `8.58G` / `2.80`) | `nl/` `PLE→host` (`23.21G`, `64K bf16`) | `nl/` `PLE→host` (`23.21G`, `64K bf16`) | `nl/` `PLE→host, vis→off, emb→CPU` (`21.43G`) | `compact/` `PLE→host, vis→off` (`13.72G` W, `64K`) *(or `q2/` `11.9G` long-ctx)* | `q2-xs/` `PLE→host` (`8.44G` W, `347K` ctx) | `q2-xs/` fallback (`6.49G` W, `moe_cache=70%`) |
| **[`Inkling-2-Mini`](https://huggingface.co/darioooooo0o/Inkling-2-Mini-Frank)** | `nl/` (`16.86G` / `15.30G` / `5.11`) · `compact/` (`12.49G` / `10.93G` / `3.79`) · `q2/` (`8.54G` / `8.09G` / `2.59`) · `q2-xs/` (`7.43G` / `6.99G` / `2.25`) | `nl/` all-GPU (`17.08G`, `64K bf16`) | `nl/` all-GPU (`17.08G`, `64K bf16`) | `nl/` all-GPU (`17.08G`, `64K bf16`) | `compact/` all-GPU (`13.01G`, `64K bf16`) | `q2/` all-GPU (`8.82G`, `32K bf16`) | `q2-xs/` `vis→off` (`7.19G`, `32K manifold_4b3b 0.13G`) |
| **[`Mistral 5 Nano`](https://huggingface.co/darioooooo0o/Mistral-5-Nano-Frank)** | `nl/` (`63.01G` / `58.12G` / `5.03`) · `compact/` (`37.88G` / `36.51G` / `3.03`) · `q2/` (`25.84G` / `24.46G` / `2.06`) · `q2-xs/` (`22.36G` / `20.98G` / `1.79`) | `64G+`: `nl/` (`56.86G`); `48G`: `compact/` (`36.09G` all-GPU) | `q2/` all-GPU (`24.06G` W, `64K bf16`, **100% VRAM**) | `q2-xs/` all-GPU (`20.59G` W, `64K`, **100% VRAM**) | `q2-xs/` fallback (`--expert-vram-slots 270 --moe-cpu-cold auto --moe-host-gb 12`) | `q2-xs/` fallback (`--expert-vram-slots 128 --moe-cpu-cold auto --moe-host-gb 16`) | *Exceeds `7.20 GiB` at `1.79 bpw`* |

> **Notes:** (1) On `Mistral 5 Nano` `24 GB` (`q2-xs/`), `32 GB` (`q2/`), `48 GB` (`compact/`), and `64 GB+` (`nl/`), all weights run in VRAM; `<= 16 GB` fallbacks require `xe-serve --expert-vram-slots <N> --moe-cpu-cold auto --moe-host-gb <GiB>` (never `--moe-cache-slots`). (2) `Qwen4` `compact/` (`3.60 bpw`, `13.72 GiB` GPU) and `q2/` (`3.28 bpw`, `11.88 GiB` GPU) fit `16 GB` pure-VRAM, while `q2-xs/` (`2.80 bpw`, `8.44 GiB` GPU) fits `12 GB` pure-VRAM (`+3.6 GiB` KV). (3) Run `frank ladder <model> --serve-matrix` for exact per-GPU commands.

```bash
# Muse-Glimmer-1.5-30B (24 GB nl/ via vLLM, or 12 GB q2/ via xe-serve --max-seq):
vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only
xe-serve --model ./muse-frank/q2 --max-seq 16384 --no-vision

# Qwen4-35B-A3B (16 GB q2-xs/ pure-VRAM core + 9.84 GiB host-mmap GateRQ PLE):
FRANK_HOST_MMAP_PLE=1 vllm serve ./qwen4-frank/q2-xs --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536

# Inkling-2-Mini (12 GB q2/ all-GPU, or 8 GB q2-xs/ w/ ManifoldKV 3-bit on xe-serve):
xe-serve --model ./inkling-frank/q2 --max-seq 32768
xe-serve --model ./inkling-frank/q2-xs --max-seq 32768 --kv-quant manifold_3b --no-vision

# Mistral 5 Nano (32 GB q2-xs/ all-GPU in-VRAM, or 24 GB fallback via --expert-vram-slots):
xe-serve --model ./mistral5-frank/q2-xs --max-seq 65536
xe-serve --model ./mistral5-frank/q2-xs --max-seq 65536 --expert-vram-slots 358 --moe-cpu-cold auto --moe-host-gb 8 --no-vision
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
  │     f64 Woodbury Schur-Replay / GPTAQ / Block-512 LDLQ, and 3x loop-core sensitivity weighting.
  ▼  3. Partitioned Precision Lanes (mode_n.py · mode_m.py · mode_c.py)
  │     • Mode-N (NVFP4 G=16 + 4/6 + ScaleSearch ±2 ULP + QUASAR snap, U=I) -> Marlin PTX
  │     • Mode-M (OCP MXFP4/6 + block-local H_32 + Midmax + Block-LDLQ) -> Marlin / Triton
  │     • Mode-C (0x3600 4 KiB slabs, n16 ∈ {24..56}, 1.50–3.50 bpw, M < 32) -> compact/ · q2/ · q2-xs/
  ▼  4. X-Weighted BF16 SVD Residual Compensators (frank/compensator.py)
  │     Closed-form randomized SVD of (W - W_q) * diag(s_k) with dead-channel RMS floor
  │     (ranks 64/32 or 32/16 on dense MLPs, up to 3.70x lower per-layer error, <15 us cuBLAS).
  ▼  5. Zipf-MCKP lm_head & GateRQ 4-Bit PLE (zipf_mckp.py · hf_quantize.py)
  │     Tier-0 FP8 + Tier-1 NVFP4 lm_head (-1.75 GiB GPU on Muse) + non-Zipf GateRQ 4-bit host-mmap PLE.
  ▼  6. FRK1 SHA-256 Container & export_receipt.json (container.py · cli.py)
        128 B / 4 KiB aligned single-file container, strict counted-byte accounting, 0 uncounted bytes.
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
| `compact` (`compact/`) | `FP8-row` + Law-5 spine | `Mode-C 0x3600` (`n16=44..48`) + top-K `NVFP4` + SVD | CUDA-graph Triton + 0-spill B70 OpenCL |
| `q2` (`ultra-compact`) | `NVFP4` attn + Law-5 spine | `Mode-C 0x3600` (`n16=32..36`) + SVH + SVD-64/32 | Pure-VRAM 12 GB (`Muse`, `Inkling`) |
| `q2-xs` (`q2-xs/`) | `NVFP4` attn + Law-5 spine | `Mode-C 0x3600` (`n16=24..28`) + SVH + SVD-32/16 | Pure-VRAM `8 GB` (25–30B), `12 GB` (35B), `32 GB` (95B) |
| `lossless-max` | `FP8-row` + Law-5 spine | `MXFP6+H_32` + `FP8` `lm_head` | Maximum fidelity |

</details>

---

## Benchmarks

Full telemetry, ablations, B70 `QuantSep-2m` tables, and KIndex breakdowns live in **[`docs/benchmarks.md`](docs/benchmarks.md)**.

### Measured Hardware Highlights (NVIDIA L4, RTX 3060 12 GB & Intel Arc Pro B70)

| Model & Hardware | Method / Tier | Size / `bpw` | Quality (Same Teacher / Suite) | Live Throughput |
| :--- | :--- | :---: | :--- | :--- |
| **Muse-Glimmer-1.5-30B** (L4 24G, `vLLM 0.36.0`) | **`Frank nl/` (Marlin + SVD)** | `17.17G no_emb` / `6.33` | **`8.21 mnat` KL** (`1.30` 100t), **`0.000%` cflip**, `97.4%` Top-1 | **`12.01` (`B=1`) → `169.51` (`B=16`) `tok/s`** (`142.8s` boot) |
| **Muse-Glimmer-1.5-30B** (L4 24G, `vLLM 0.36.0`) | `AWQ-W4A16` (`stelterlab`) | `15.77G no_emb` / `4.21` | `19.80 mnat` KL (**`2.41×` worse**), `0.158%` cflip | `15.56` (`B=1`) → `214.61` (`B=16`) `tok/s` (`304.4s` boot) |
| **Muse-Glimmer-1.5-30B** (B70 32G, `xe-serve`) | **`Frank nl/`** vs `KroQ-v1 4.0` / `Meta INT4` | `18.37 GiB` GPU | `PPL 2.4726` (**#1** in 3/4 domains; `-9.9%` agent PPL vs QAT) | **`27.58 tok/s`** (`+13.5%` vs KroQ `24.31`, `6.7s` boot) |
| **Qwen4-35B-A3B** (L4 24G streaming `4.34G`) | **`Frank nl/`** vs `RTN NVFP4` / `FP8` | `21.32G no_emb` / `4.76` | **`35.58 mnat`** (`3.15×` < RTN `112.0`), **`1.82 mnat` 100t** (< FP8 `2.61`) | Streams 113.6 GB BF16 in `4.34 GB` peak VRAM |
| **Qwen4-35B-A3B** (B70 32G, `xe-serve`) | **`Frank nl/`** vs `XeBit4.9` / `XeBit4.2` | `19.33 GiB` GPU + `9.83G` PLE | **`53/53` H2H (`100%`)**, #1 worst-1% tail (`9.991`), #1 code (`51/73`) | **`123.89 tok/s`** (`QuantSep-2m`), **`127–131 tok/s`** (`H2H`) |
| **Qwen2.5-1.5B** (RTX 3060 12G, `vLLM` + `transformers`) | **`Frank compact`** (`4.138 bpw`) | `761.41 MiB` (`3.87×`) | Law-6 `M=1..16` diff **`0.0`**, `rel_L2 = 4.3e-7` | **`102.0 tok/s`** (`vLLM` 35 full CG), **`3.14 tok/s`** (`transformers`) |

### Cross-Format KIndex / KaiBrix Calibration (`scripts/bench_kindex_compare.py`)

| Model | `nl/` (`no_emb` / `bpw` / Est.) | `compact/` (`no_emb` / `bpw` / Est.) | `q2/` & `q2-xs/` (`no_emb` / `bpw` / Est.) | Closest KIndex Pareto Anchor |
| :--- | :---: | :---: | :---: | :--- |
| **Muse-Glimmer-1.5-30B** | `17.17G` / `6.33` → **99.18** | `13.28G` / `4.05` → **94.00** | `q2`: `10.40G` / `3.28` → **84.74** · `q2-xs`: `6.91G` / `2.22` → **49.69** | `EXL3-KFC 5.10` (`99.3`), `FITQ2 3.8` (`94.1`), `EXL3 3.0` (`84.9`) |
| **Qwen4-35B-A3B** | `21.32G` / `4.76` → **94.94** | `14.25G` / `3.60` → **84.18** | `q2`: `12.02G` / `3.28` → **71.35** · `q2-xs`: `8.58G` / `2.80` → **45.64** | `EXL3-HQ 5.00` (`95.1`), `EXL3-KFC 3.50` (`89.9`), `EXLR8` (`71.8`) |
| **Inkling-2-Mini** | `15.30G` / `5.11` → **98.21** | `10.93G` / `3.79` → **96.64** | `q2`: `8.09G` / `2.59` → **89.47** · `q2-xs`: `6.99G` / `2.25` → **82.60** | `UD-IQ4_XS` (`98.2`), `EXL3 3.10` (`96.1`), `kaiPTQ Q2_K_S` (`88.6`) |
| **Mistral 5 Nano** | `58.12G` / `5.03` → **99.20** | `36.51G` / `3.03` → **92.69** | `q2`: `24.46G` / `2.06` → **60.29** · `q2-xs`: `20.98G` / `1.79` → **31.45** | `GGUF MXFP4` (`99.2`), `EXL3 sc_3.12` (`94.5`), `Sushi-STQ 1.75` (`56.1`) |

> *Note:* KaiBrix scores for `q2/` and experimental `q2-xs/` ultra-compression tiers are KIndex Pareto size-curve estimates (`95%` band) pending full `QuantSep-2m` KL/ΔPPL runs.

---

## Verification

Every Frank artifact and CLI release includes standalone offline verification with zero network access required:

```bash
# 1. Offline synthetic FRK1 round-trip + 6-Law firewall rejection self-test (<5s):
frank verify --self-test

# 2. Verify a local or downloaded checkpoint (FRK1 SHA-256, 6 Laws, R141, export_receipt.json, 1-layer forward parity + runtime diagnostics):
frank verify ./muse-frank/nl --json

# 3. Inspect byte accounting, Law-5 spine checks, and unified VRAM budgets (ManifoldKV + UniSpec):
frank inspect ./muse-frank/nl --vram-gb 12,16,24,32

# 4. Evaluate KIndex / KaiBrix estimate or held-out KL/agentic drift:
frank eval ./muse-frank/nl --suite kindex
```

Full wire-format details (`FRK1` 88-byte preamble, 128 B / 4 KiB alignments, Law 1–6 predicates, and the canonical `export_receipt.json` v1 schema) are documented in **[`docs/format_spec.md`](docs/format_spec.md)**.

---

## Repository Layout & Attribution

- **Core library (`frank/`):** `laws.py` (6-Law Firewall), `container.py` (`FRK1`), `mode_n.py` / `mode_m.py` / `mode_c.py` (precision lanes), `calibrate.py` (`f64` Woodbury Schur-Replay, Block-512 LDLQ, `svh` norm folding, KL polish), `compensator.py` (SVD compensators), `zipf_mckp.py` (`lm_head`), `kindex.py` (KaiBrix Pareto estimator), `arch_adapters.py` (`Inkling2` & `Mistral 5 Nano`), `hf_quantize.py` (`O(1 layer)` streaming), `vram_ladder.py` (ladder solver), `hf_loader.py` (`transformers`), `vllm_quant.py` (vLLM Marlin PTX), `cli.py` (`frank` / `frank-serve`).
- **Docs & Scripts (`docs/`, `scripts/`, `tests/`):** [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/format_spec.md`](docs/format_spec.md), [`scripts/bench_kindex_compare.py`](scripts/bench_kindex_compare.py), [`scripts/estimate_kindex.py`](scripts/estimate_kindex.py), and pytest suite in [`tests/`](tests/).
- **Upstream primitives credited:** NVIDIA (`NVFP4`), Four Over Six (`4/6`), ScaleSearch (`±2 ULP`), QUASAR (`vincentcounathe`), OCP MX + QuTLASS/MR-GPTQ, Marlin/vLLM, KroQ/`xe-serve` (`SergiioB`), ExLlamaV3 + EXL3-KFC (`turboderp`, `spiritbuun`), kaiPTQ/kaiLLM & KIndex (`the-kaitchup`), MACaQ (`jundot`), Schur Replay/GPTAQ/Qronos/FEED, EXLR8, Unsloth Dynamic, GateRQ, FITQ 2.0, OptiQ, and ManifoldKV/UniSpec (`riceharvest`).

```bibtex
@misc{albers2026frank,
  title  = {Frank (FRK1): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/frank}
}
```
