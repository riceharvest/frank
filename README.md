# Frank (`FRK1`): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall

[![HF Muse-30B](https://img.shields.io/badge/HuggingFace-Muse--30B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)
[![HF Qwen4-35B](https://img.shields.io/badge/HuggingFace-Qwen4--35B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)
[![HF Inkling-2-Mini](https://img.shields.io/badge/HuggingFace-Inkling--2--Mini--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Inkling-2-Mini-Frank)
[![HF Mistral-5-Nano](https://img.shields.io/badge/HuggingFace-Mistral--5--Nano--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Mistral-5-Nano-Frank)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0E8A72.svg)](docs/format_spec.md)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-C53030.svg)](frank/laws.py)
[![License](https://img.shields.io/badge/License-Apache%202.0-0B4F8A.svg)](LICENSE)

[Install](#install) · [Supported Models](#supported-models) · [Quick Start](#quick-start) · [How Frank Works](#how-frank-works) · [Benchmarks](#benchmarks) · [Verification](#verification)

**Frank** is a multi-regime `FRK1` weight quantizer and serving runtime for **NVIDIA CUDA (`vLLM`)**, **Intel Arc Pro B70/B580 (`xe-serve`)**, and **`transformers`** across all four KIndex flagship architectures — **`Muse-Glimmer-1.5-30B`**, **`Qwen4-35B-A3B`**, **`thinkingmachines/Inkling-2-Mini`**, and **`Mistral 5 Nano`** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) — as well as standard dense, MoE, hybrid, and pre-quantized HuggingFace checkpoints. Rather than forcing one format onto every layer or stacking conflicting rotations, Frank assigns each precision primitive strictly to its legal lane inside one SHA-256-verified **`FRK1`** container, enforces a **6-Law Non-Composition Firewall** at build and load time, streams 30B–95B checkpoints in **`O(1 layer)` host/VRAM (`< 8 GiB` peak)**, and steps cleanly down a **pure-VRAM downward ladder (`nl/` → `compact/` → `q2/` → `q2-xs/`)** across **`8 GB` to `48 GB+`** GPUs without CPU weight offloading.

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

- **NVIDIA CUDA (`vLLM`):** `frank` registers via `vllm.general_plugins`, repacking `NVFP4`, `INT4`, `MXFP4`, and `FP8` on-the-fly into stock vLLM **Marlin PTX** kernels (`0 B` extra VRAM, `4/4 FULL CG`, native `Zipf-MCKP` `lm_head`, pinned-host `FrankMoECache`).
- **Intel Arc Pro B70 / B580 (`xe-serve`):** native `0`-spill OpenCL `FRK1` kernels (`NVFP4`, `Mode-C 0x3600`, `GateRQ` 4-bit host-mmap PLE, `--moe-cache-slots` / `--expert-vram-slots`).
- **`transformers` / PyTorch:** `load_frank_model(...)` instantiates the model skeleton on `meta` and streams `model.frk1` directly onto GPU/CPU with zero BF16 peak spike.

---

## Quick Start

Three steps from install to serving (`--preset auto` detects local GPU VRAM and model architecture automatically):

```bash
# 1. Inspect the 5-bracket VRAM ladder & serve commands for any model
frank ladder muse-glimmer-30b --serve-matrix

# 2. Quantize (or download a pre-quantized repo) — O(1 layer) streaming
frank quantize meta-models/Muse-Glimmer-1.5-30B --out ./muse-frank/nl --preset auto --streaming
# Or pull pre-quantized nl/ weights directly from HuggingFace:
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

### Pick Your Model & VRAM Tier (`8 / 12 / 16 / 24 / 32+ GB`)

Frank uses a **pure-VRAM downward ladder** (`nl/` → `compact/` `~3.0–3.5 bpw` → `q2/` / `q2-xs/` `~1.75–2.38 bpw`) so **every model runs 100% in GPU VRAM** at every bracket where the quantized weights physically fit (`Muse-30B` and `Inkling-2-Mini` fit in-VRAM from `8 GB` to `32+ GB`; `Qwen4-35B-A3B` fits in-VRAM from `12 GB` to `32+ GB` with host-mmap PLE; `Mistral 5 Nano` 95B fits **100% in-VRAM on `32+ GB`** at `q2-xs/` `26.76/28.80 GiB`). Host offload (`--moe-cache-slots` / `--expert-vram-slots`) is used **only** as an explicit fallback when a model physically exceeds GPU capacity even at `1.50–1.75 bpw` (`Qwen4` on `8 GB`, `Mistral 5 Nano` on `<= 24 GB`).

| Model | Arch & Pre-Quant | `32 GB+` | `24 GB` | `16 GB` | `12 GB` | `8 GB` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **[`Muse-Glimmer-1.5-30B`](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)** | 30B Dense + Vision (13 Full + 39 SWA) | `nl/` `5.67 bpw` (`23.1G`, `64K BF16`, 100% VRAM) | `nl/` `5.67 bpw` (`19.6G`, `vis→off`, 100% VRAM) | `compact/` `3.94 bpw` (`13.35G`, `64K BF16`, 100% VRAM) | `q2/` `2.83 bpw` (`9.94G`, `32K BF16`, 100% VRAM) | `q2-xs/` `2.17 bpw` (`7.20G`, `25K FP8`, 100% VRAM) |
| **[`Qwen4-35B-A3B`](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)** | 35B Hybrid MoE (30 GDN + 10 QSA + 256E + PLE) | `nl/` `4.98 bpw` (`23.2G`, `PLE→host`, 100% VRAM) | `nl/` `4.82 bpw` (`21.4G`, `PLE→host`, 100% VRAM) | `compact/` `3.33 bpw` (`14.36G`, `64K 4b4b`, 100% VRAM) | `q2-xs/` `2.35 bpw` (`10.75G`, `32K BF16`, 100% VRAM) | `q2-xs/` `2.69 bpw` (`7.08G`, fallback `moe_cache=55%`) |
| **[`Inkling-2-Mini`](https://huggingface.co/darioooooo0o/Inkling-2-Mini-Frank)** | 25B 3× Looped MoE (`NVFP4`+`MXFP8` + MTP) | `nl/` `4.95 bpw` (`17.0G`, `64K BF16`, 100% VRAM) | `nl/` `4.95 bpw` (`17.0G`, `64K BF16`, 100% VRAM) | `compact/` `3.59 bpw` (`12.85G`, `64K BF16`, 100% VRAM) | `compact/` `3.36 bpw` (`10.62G`, `32K FP8`, 100% VRAM) | `q2-xs/` `2.15 bpw` (`7.18G`, `32K FP8`, 100% VRAM) |
| **[`Mistral 5 Nano`](https://huggingface.co/darioooooo0o/Mistral-5-Nano-Frank)** | 95B-A7B Megatron (`params.json`, 32 GDP + 8 DSA + 28×512E) | `q2-xs/` `2.24 bpw` (`26.76G`, `64K BF16`, **100% VRAM**) | `q2-xs/` fallback: `--expert-vram-slots 384 --moe-cpu-cold auto --moe-host-gb 7` | `q2-xs/` fallback: `--expert-vram-slots 179 --moe-cpu-cold auto --moe-host-gb 15` | `q2-xs/` fallback: `--expert-vram-slots 77 --moe-cpu-cold auto --moe-host-gb 18` | *Exceeds `7.2 GiB` even at `1.75 bpw`* |

> **Important (`Mistral 5 Nano`):** On `32+ GB` GPUs, `q2-xs/` runs **100% in VRAM (`26.76 / 28.80 GiB`)**. On `<= 24 GB` fallback tiers, always launch `xe-serve` with `--expert-vram-slots <N> --moe-cpu-cold auto --moe-host-gb <GiB>` (never `--moe-cache-slots`). Generate exact hardware commands anytime via `frank ladder mistral-5-nano --serve-matrix`.

```bash
# Muse-Glimmer-1.5-30B (24 GB nl/ or 12 GB q2/, 100% in-VRAM):
vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only
vllm serve ./muse-frank/q2 --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 32768 --language-model-only

# Qwen4-35B-A3B (12 GB q2-xs/ 100% weights in-VRAM, host-mmap PLE 9.84 GiB):
FRANK_HOST_MMAP_PLE=1 vllm serve ./qwen4-frank/q2-xs --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 32768 --language-model-only

# Inkling-2-Mini (16 GB compact/ or 8 GB q2-xs/, 100% in-VRAM):
xe-serve --model ./inkling-frank/compact --max-seq 65536

# Mistral 5 Nano (32 GB+ 100% in-VRAM q2-xs/, or 24 GB fallback via --expert-vram-slots):
xe-serve --model ./mistral5-frank/q2-xs --ctx-len 65536
xe-serve --model ./mistral5-frank/q2-xs --ctx-len 65536 --expert-vram-slots 384 --moe-cpu-cold auto --moe-host-gb 7 --no-vision
```

---

## How Frank Works

Most low-bit quantizers fail on modern LLMs because they force one scalar or trellis scheme everywhere, or compose incompatible tricks (such as Hadamard rotation into `G=16 NVFP4` or crushing MoE routers and recurrent indexers into 4 bits). Frank is a six-stage deterministic pipeline:

```text
HF / ModelOpt / MXFP / params.json Checkpoint
  │
  ▼  1. 6-Law Firewall (frank/laws.py)
  │     Locks Law-5 spine (FP32 routers/attn_res, BF16 controllers/indexers/sconv, >=FP8 GDP/GDN/L0)
  │     and blocks illegal compositions (no H_32 -> G=16 NVFP4, no Mode-C before native MMA).
  ▼  2. Zero-Byte Norm Folding & Hessians (frank/calibrate.py)
  │     svh-equivalent RMSNorm/post-scale folding (Law-3 + R141 exact FP16 in_scales),
  │     f64 Woodbury Schur-Replay / GPTAQ, and 3x loop-amplification sensitivity weighting.
  ▼  3. Partitioned Precision Lanes (mode_n.py · mode_m.py · mode_c.py)
  │     • Mode-N (NVFP4 G=16 + 4/6 + ScaleSearch ±2 ULP + QUASAR snap, U=I) -> Marlin PTX
  │     • Mode-M (OCP MXFP4/6 + block-local H_32 + Midmax + Block-LDLQ) -> Marlin / Triton
  │     • Mode-C (0x3600 4 KiB slabs, n16 ∈ {24..56}, 1.50–3.50 bpw, M < 32) -> compact/ · q2/ · q2-xs/
  ▼  4. X-Weighted BF16 SVD Residual Compensators (frank/compensator.py)
  │     Closed-form randomized SVD of (W - W_q) * diag(s_k) with dead-channel RMS floor
  │     (ranks 64/32 on dense MLPs, +0.11 bpw, up to 3.70x lower per-layer error, <15 us cuBLAS).
  ▼  5. Zipf-MCKP lm_head & GateRQ 4-Bit PLE (zipf_mckp.py · hf_quantize.py)
  │     Tier-0 FP8 + Tier-1 NVFP4 lm_head (-1.75 GiB GPU on Muse) + non-Zipf GateRQ 4-bit host-mmap PLE.
  ▼  6. FRK1 SHA-256 Container & export_receipt.json (container.py · cli.py)
        128 B / 4 KiB aligned single-file container, strict counted-byte accounting, 0 uncounted bytes.
```

<details>
<summary><b>The Six Non-Composition Laws (`frank/laws.py`) & Quantization Presets</b></summary>

1. **Law 1 (`NO_GLOBAL_HADAMARD_INTO_NVFP4`):** `Mode-N NVFP4` requires $U=I$ (`rot_seed=0`); `Mode-M` permits strictly block-local $H_{32}$ aligned to `G=32` `UE8M0` blocks. Measured cost of violating Law 1 on Muse-30B: `+15.1%` KL, `+22.3%` CVaR 1%, `+49%` confident flips, `3.03×` ΔPPL.
2. **Law 2 (`NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA`):** `Mode-C 0x3600` is restricted to `M < 32` cold MoE experts or `dense_mlp_mode_c` local capacity tiers (`--preset compact`).
3. **Law 3 (`NO_UNCOUPLED_SMOOTHQUANT_INTO_E2M1` + `R141`):** Uncoupled SmoothQuant into E2M1 is rejected; diagonal scaling must fold into RMSNorm with exact FP16/FP32 `in_scales` (never binarized `{-1, +1}`).
4. **Law 4 (`SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS`):** Fused `QKV`, `GateUp`, and `GDN in_proj_qkvz` share one identical positive finite FP32 `s_global`.
5. **Law 5 (`NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION`):** `FP32` routers/`attn_res`, strict `BF16` (`controllers.*`, `indexer.*`, `sconv`, `ple_{key,value}`, `wide_residual_*`), and `>=FP8+EF` GDP/GDN recurrence. Measured cost of violating Law 5 on Qwen4-35B: `3.15×` KL collapse.
6. **Law 6 (`BIT_CONSISTENT_VERIFY_M1_TO_M16` + `NO_PTQ_W4A4`):** `0.0` diff between `M=1` decode and `M=2..16` speculative verify; sub-8b activations require `--native-qat`.

| Preset | Spine & Attention | Interior Weights | `bpw` (`no_emb`) | Serving Path |
| :--- | :--- | :--- | :---: | :--- |
| `near-lossless` (`nl/`) | `FP8-row` + Law-5 spine | `NVFP4` + BF16 SVD-64/32 | `~4.3–5.2` | 100% Marlin PTX + `xe-serve` |
| `compact` (`compact/`) | `FP8-row` + Law-5 spine | Mixed `Mode-C 0x3600` (`n16=44..48`) + top-K `NVFP4` + SVD | `~3.1–3.5` | CUDA-graph Triton + 0-spill B70 OpenCL |
| `q2` (`ultra-compact`) | `NVFP4` attn + Law-5 spine | `Mode-C 0x3600` (`n16=32..36`) + SVH + SVD-64/32 | `~2.0–2.4` | Pure-VRAM 12 GB (`Muse`, `Inkling`, `Qwen4`) |
| `q2-xs` (`q2-xs/`) | `NVFP4` attn + Law-5 spine | `Mode-C 0x3600` (`n16=24..28`) + SVH + SVD-32/16 | `~1.5–2.2` | Pure-VRAM `8 GB` (25–30B) & `32 GB+` (95B) |
| `lossless-max` | `FP8-row` + Law-5 spine | `MXFP6+H_32` + `FP8` `lm_head` | `~6.3` | Maximum fidelity |

</details>

---

## Benchmarks

Full hardware telemetry, ablation tables, B70 `QuantSep-2m` logs, and KIndex Pareto breakdowns live in **[`docs/benchmarks.md`](docs/benchmarks.md)**.

### Measured Head-to-Head Summary (NVIDIA L4 & Intel Arc Pro B70)

| Model & Hardware | Method / Tier | `no_emb` (`bpw`) | Quality (Same Teacher / Suite) | Live Throughput |
| :--- | :--- | :---: | :--- | :--- |
| **Muse-Glimmer-1.5-30B** (L4 24G, `vLLM 0.36.0`) | **`Frank nl/` (Marlin + SVD)** | **`16.23G` (`5.16`)** | **`8.21 mnat` KL** (`1.30` 100t), **`0.000%` cflip**, `97.4%` Top-1 | **`12.01` (`B=1`) → `169.51` (`B=16`) `tok/s`** (`142.8s` boot) |
| **Muse-Glimmer-1.5-30B** (L4 24G, `vLLM 0.36.0`) | `AWQ-W4A16` (`stelterlab`) | `15.77G` (`4.21`) | `19.80 mnat` KL (**`2.41×` worse**), `0.158%` cflip | `15.56` (`B=1`) → `214.61` (`B=16`) `tok/s` (`304.4s` boot) |
| **Muse-Glimmer-1.5-30B** (B70 32G, `xe-serve`) | **`Frank nl/`** vs `KroQ-v1 4.0` / `Meta INT4 QAT` | `18.37 GiB` GPU | `PPL 2.4726` (**#1** in 3/4 domains; `-9.9%` agent PPL vs QAT) | **`27.58 tok/s`** (`+13.5%` vs KroQ `24.31`, `6.7s` boot) |
| **Qwen4-35B-A3B** (L4 24G streaming `4.34G`) | **`Frank nl/`** vs `RTN NVFP4` / `FP8` | **`20.14G` (`4.55`)** | **`35.58 mnat`** (`3.15×` < RTN `112.0`), **`1.82 mnat` 100t** (< FP8 `2.61`) | Streams 113.6 GB BF16 in `4.34 GB` peak VRAM |
| **Qwen4-35B-A3B** (B70 32G, `xe-serve`) | **`Frank nl/`** vs `XeBit4.9` / `XeBit4.2` | `19.33 GiB` GPU + `9.83G` PLE | **`53/53` H2H (`100%`)**, #1 worst-1% tail (`9.991`), #1 code (`51/73`) | **`127–131 tok/s`** (all-GPU), **`97.4 tok/s`** (`12 GB`), **`13.1 tok/s`** (`8 GB`, 64/64 exact) |

### Cross-Format KIndex / KaiBrix Calibration (`scripts/bench_kindex_compare.py`)

| Model | Frank `nl/` (`no_emb` / Est. KaiBrix) | Frank `compact/` (`no_emb` / Est. KaiBrix) | Frank `q2/` (`no_emb` / Est. KaiBrix) | Closest KIndex Pareto Anchors |
| :--- | :---: | :---: | :---: | :--- |
| **Muse-Glimmer-1.5-30B** | `16.23G` (`5.16 bpw`) → **99.1** *(8.21 mnat)* | `12.18G` (`3.43 bpw`) → **94.6** | `8.46G` (`2.38 bpw`) → **75.1** | `EXL3-KFC 4.35` (`98.5`), `STQ 3.5` (`92.3`) |
| **Qwen4-35B-A3B** | `20.14G` (`4.55 bpw`) → **94.9** *(35.58 mnat)* | `14.32G` (`3.23 bpw`) → **88.4** | `10.55G` (`2.38 bpw`) → **73.0** | `FITQ2 4.5` (`95.0`), `FITQ2 K3` (`87.9`) |
| **Inkling-2-Mini** | `14.85G` (`4.49 bpw`) → **97.6** | `10.95G` (`3.31 bpw`) → **95.9** | `7.68G` (`2.32 bpw`) → **90.2** | `EXL3 4.10` (`97.9`), `kaiPTQ Q2_K_S` (`88.6`) |
| **Mistral 5 Nano** | `51.80G` (`4.33 bpw`) → **98.4** | `36.85G` (`3.08 bpw`) → **93.9** | `25.69G` (`2.15 bpw`) → **82.9** | `GGUF MXFP4` (`99.2`), `EXL3 sc_2.12` (`75.6`) |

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

- **Core library (`frank/`):** `laws.py` (6-Law Firewall), `container.py` (`FRK1`), `mode_n.py` / `mode_m.py` / `mode_c.py` (precision lanes), `calibrate.py` (`f64` Woodbury Schur-Replay, Block-LDLQ, `svh` norm folding, KL polish), `compensator.py` (SVD compensators), `zipf_mckp.py` (`lm_head`), `kindex.py` (KaiBrix Pareto estimator), `arch_adapters.py` (`Inkling2` & `Mistral 5 Nano`), `hf_quantize.py` (`O(1 layer)` streaming), `vram_ladder.py` (ladder solver), `hf_loader.py` (`transformers`), `vllm_quant.py` (vLLM Marlin PTX), `cli.py` (`frank` / `frank-serve`).
- **Docs & Scripts (`docs/`, `scripts/`, `tests/`):** [`docs/benchmarks.md`](docs/benchmarks.md), [`docs/format_spec.md`](docs/format_spec.md), [`scripts/bench_kindex_compare.py`](scripts/bench_kindex_compare.py), [`scripts/estimate_kindex.py`](scripts/estimate_kindex.py), and full pytest suite in [`tests/`](tests/).
- **Upstream primitives credited:** NVIDIA (`NVFP4`), Four Over Six (`4/6`), ScaleSearch (`±2 ULP`), QUASAR (`vincentcounathe`), OCP MX + QuTLASS/MR-GPTQ, Marlin/vLLM, KroQ/`xe-serve` (`SergiioB`), ExLlamaV3 + EXL3-KFC (`turboderp`, `spiritbuun`), kaiPTQ/kaiLLM & KIndex (`the-kaitchup`), MACaQ (`jundot`), Schur Replay/GPTAQ/Qronos/FEED, EXLR8, Unsloth Dynamic, GateRQ, FITQ 2.0, OptiQ, and ManifoldKV/UniSpec (`riceharvest`).

```bibtex
@misc{albers2026frank,
  title  = {Frank (FRK1): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/frank}
}
```
