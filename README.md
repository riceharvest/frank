# Frank (`FRK1`): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall, Marlin PTX Serving, and X-Weighted BF16 SVD Compensators

[![HF Muse-30B](https://img.shields.io/badge/HuggingFace-Muse--30B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)
[![HF Qwen4-35B](https://img.shields.io/badge/HuggingFace-Qwen4--35B--Frank-FFB000.svg)](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0E8A72.svg)](frank/container.py)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-C53030.svg)](frank/laws.py)
[![vLLM Plugin](https://img.shields.io/badge/vLLM-Stock%20V1%20Marlin%20PTX%20%2B%20FULL%20CG-5A4FCF.svg)](frank/vllm_quant.py)
[![License](https://img.shields.io/badge/License-Apache%202.0-0B4F8A.svg)](LICENSE)

**Frank** is Frankenstein's monster stitching together every real, non-slop quantization primitive from late 2026 — **a meme that actually tries**.

Hardware-native FP4 formats (`NVFP4`, `MXFP4`) keep falling off cliffs on real 30B–35B checkpoints when applied uniformly or composed illegally (rotating weights into `G=16`, uncoupled SmoothQuant into `E2M1`, or crushing routers, QSA indexers, GDN, and PLE tables into 4-bit). **Frank** assigns each proven primitive strictly to its legal lane inside one aligned, SHA-256-verified **`FRK1`** container, blocks illegal combinations at build time with a **6-Law Non-Composition Firewall**, quantizes 30B–35B checkpoints in **`O(1 layer)` streaming VRAM (`4.3–10.0 GB`)**, and serves directly in **stock `vLLM 0.36.0` V1 via built-in CUDA Marlin PTX + native `Zipf-MCKP` `lm_head` + CUDA-graph-safe `Mode-C 0x3600` + pinned-host offload** (as well as native **Intel Arc Pro B70 `xe-serve`**) across **single `8–48 GB+` GPUs** where Stock BF16 OOMs.

- **Dense 30B (`meta-models/Muse-Glimmer-1.5-30B`, single 24 GB L4 + native Intel Arc Pro B70):** **`Frank near-lossless`** (`16.23 GB no_emb`, `5.16 bpw`, `FP8-row` attn/edge + `NVFP4` MLP + `200` X-weighted BF16 SVD compensators) cuts 6-domain KL **`2.41×` below KIndex `AWQ-W4A16`** (`8.21` vs `19.80 mnat`) and **`1.90×` below `RTN NVFP4`** (`15.56 mnat`), hits **`97.40%` Top-1 (`100.0%` Top-5)** with **`0.000%` confident flips** (`+0.32%` ΔPPL), and runs live on **stock `vLLM 0.36.0` Marlin PTX** (`260/260` Marlin layers, `4/4 FULL CG`) at **`12.01 / 44.91 / 89.07 / 169.51 tok/s`** (`B=1/4/8/16`, **`1.50×` faster** than pure Triton, **`2.13×` faster boot** than AWQ `143s` vs `304s`, **`~97%` HBM-bandwidth parity** with AWQ Marlin; native `Zipf-MCKP` `lm_head` cuts `lm_head` GPU VRAM **`-1.75 GiB`** from `2.51 → 0.75 GiB`). On native **Intel Arc Pro B70 `xe-serve`** (`4d0f309d`, 20/20 0-spill kernels), `Muse Frank NL` beats **`SergiioB KroQ-v1 4.0bpw`** on **decode (`27.58` vs `24.31 tok/s`, `+13.5%`)**, **boot (`6.66–7.07s` vs `8.22–11.24s`)**, and **3/4 `QuantSep` domains** (`JSD = 6.13 mnat`, `95.76%` Top-1, overall PPL `2.4726` vs `2.4707`), while beating official `Meta INT4 QAT` across **all 4/4 domains & both SWA regimes** (`-4.41%` overall PPL `2.4726` vs `2.5867`, **`-9.9%` agentic PPL**).
- **Hybrid 35B MoE (`Qwen/Qwen4-35B-A3B`, 30 GDN + 10 QSA + 256E/8A MoE + 4× HC + 41 GB PLE, streamed in `4.34 GB` peak VRAM):** **`Frank near-lossless`** (`20.14 GB no_emb`, `4.55 bpw`, `GateRQ 4-bit PLE` `10.24 GB` host-mmap) cuts 6-domain KL **`3.15×` below uniform `RTN NVFP4`** (`35.58` vs `112.04 mnat`), **`5.29×` fewer confident flips** (`0.561%` vs `2.965%`), eliminates perplexity collapse (`-0.23%` vs `+5.38%` ΔPPL), and hits **`1.82 mnat` on 100-turn trajectories** (`99.63%` Top-1, `0.000%` cflip — **beating `FP8-row` `2.61 mnat`**).
- **Native Intel Arc Pro B70 (`xe-serve` `a245ef51` → `e05db55a`, 0-spill FRK1 + `12 GB` / `8 GB` MoE Cache):** `Qwen4-35B-A3B-Frank` (`nl/`) hits **`53/53` (`100.0%`)** on the live B70 H2H suite (beating both `XeBit4.9` and `XeBit4.2-Rung4` at `52/53`) at **`127.07 tok/s`** HTTP / **`128.9–131.0 tok/s`** CLI decode (`1.93–1.99×` faster than first-pass `65.93 tok/s`), **`8,206 tok/s`** 15K prefill (`11.9×` faster), **`19.33 GiB`** VRAM (`dense=8b`), and **`9.83 GiB`** embedded host-mmap `GateRQ` 4-bit PLE (`1.97×` less host RAM than XeBit's `19.37 GiB` sidecar). With `--moe-cache-slots` (`e05db55a`), the exact same `nl/` checkpoint runs live on **`12 GB`** (`--moe-cache-slots 128`: **`11.27 GiB` VRAM, `97.42 tok/s`**) and **`8 GB`** (`--moe-cache-slots 64`: **`7.16 GiB` VRAM, `13.13 tok/s`**) GPU budgets with **64/64 tokens 100% bit-exact vs all-GPU**. On the non-saturated **`QuantSep-2m`** suite (`--kv-quant bf16`, `V=248,320`), `Frank NL` ranks **#1 in worst-1% tail NLL (`9.9914`)** and **#1 in hard bug-fix code (`51/73` = `69.9%`)**, and sits closer in full-vocab `JSD` to `XeBit4.9` (`8.72 mnat`) than `XeBit4.2` does (`9.78 mnat`) — see [Section 3](#3-intel-arc-pro-b70-native-xe-serve-head-to-head-qwen4-35b-a3b).
- **Stage 2 vLLM CUDA Kernel Unlocks (`28050ef`) & High-Throughput GPU Mass Quantizer (`2728528`):** Native compressed `Zipf-MCKP` `lm_head` (`-1.75 GiB` Muse / `-0.67 GiB` Qwen4 GPU VRAM, `CUDAGraph` `0.0` diff), zero-sync CUDA-graph-safe `Mode-C 0x3600` MoE + dense Triton kernels (`M=0..32`, `CUDAGraph` `0.0` diff), and pinned-host `FrankMoECache` (`FRANK_MOE_CACHE_FRAC`) + `FRANK_CPU_OFFLOAD_LAYERS` (`0 B` permanent GPU VRAM, `0.0` diff) let one **`nl/`** artifact serve every GPU from **`8 GB` to `48 GB+`**. Meanwhile, vectorized GPU `NVFP4`/`MXFP4`/`MXFP6`/`INT4` packing + batched 256E MoE + async `StreamingFRK1Writer` cut 17-stage B70 XPU quantization time **`3.29×`** (`15,266.6 → 4,644.9 ms`, `31.0–47.7×` dense `NVFP4`, `6.36–7.92×` 256E MoE) and eliminate RTX 3060 12 GB CUDA OOMs (`OOM → 8,065.2 ms`).

<p align="center">
  <img src="figs/fig0_headline_card.png" alt="Frank (FRK1) Headline Results Showcase — 2.41x Lower KL vs AWQ, Beats FP8 on 100-Turn Drift, 169.5 tok/s Live vLLM Marlin PTX, 4.34 GB Peak VRAM" width="100%">
</p>

<p align="center">
  <img src="figs/fig1_pareto_frontier.png" alt="Frank FRK1 Dual-Model Rate-Distortion Pareto Frontier (Dense 30B & Hybrid 35B MoE) and Live Stock vLLM 0.36.0 Speed-Quality Pareto on Single 24 GB L4" width="100%">
</p>

---

## Pre-Quantized Repos & 5-Bracket Serve Matrix (Strictly Downward-Only Ladder)

Frank uses a **strictly downward-only quant ladder**: **`nl/` (`near-lossless`) is the single verified quality ceiling**, and one **`nl/`** artifact serves **all 5 GPU brackets (`32 GB+ / 24 GB / 16 GB / 12 GB / 8 GB`)** at **zero extra weight KL loss** via native compressed `Zipf-MCKP` `lm_head`, host-mmap `GateRQ` PLE, and pinned-host expert/layer residency (`FRANK_MOE_CACHE_FRAC` / `xe-serve --moe-cache-slots` / `FRANK_CPU_OFFLOAD_LAYERS`). Obsolete upward/bloated `48gb/`, `32gb/`, `24gb/` folders have been retired from HuggingFace; an optional local downward `--preset compact` (`Mode-C 0x3600`, `frank ladder --no-shippable-only`) exists for pure-VRAM `16 GB` builds once KL-verified.

Install once (`frank` auto-registers `--quantization frank` and `--load-format frank` via `vllm.general_plugins`, zero vLLM fork required):

```bash
pip install git+https://github.com/riceharvest/frank.git git+https://github.com/riceharvest/manifold-kv.git
# Or from a local checkout:
pip install -e ".[hf,triton,vllm]"

# Inspect the exact 0.90-util downward ladder & serve matrix for any model:
frank ladder muse-glimmer-30b --serve-matrix
frank ladder qwen4-35b-a3b --serve-matrix
```

> **Note:** Including `--include "config.json"` alongside `--include "nl/*"` pulls the root `config.json` (~2 KB) so HuggingFace counts downloads accurately.

### 1. [`darioooooo0o/Muse-Glimmer-1.5-30B-Frank`](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank)

Shipped artifact on `main`: **[`nl/`](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank/tree/main/nl)** (`21.95 GiB` disk / `5.16 bpw` no-emb, `FP8-row` attn & edge + `NVFP4` interior MLP + `200` BF16 SVD-64/32 compensators + native `Zipf-MCKP` `lm_head` `0.75 GiB` GPU, vision included; `KL = 8.21 mnat`, `0.000%` cflip). Because `Muse-30B` has `13` full-attention + `39` `SWA=2048` layers (`H_kv = 2`), `64K BF16 KV` is only **`0.89 GiB`** (`128K FP8 = 0.87 GiB`, `1M manifold_4b4b = 3.47 GiB`), and Frank enforces a **`>= FP8` KV floor** on Muse.

| GPU Bracket (`0.90` util) | Artifact (`bpw`) | Residency (`B=1`, `Zipf` `lm_head`) | Default Context & KV (`max_mkv`) | GPU Est. (`W` + KV) |
| :--- | :---: | :--- | :--- | :---: |
| **`32 GB+`** (`28.8–43.2G`) | `nl/` (`5.67` eff.) | All-GPU (vision included, 100% Marlin) | `64K` `bf16` (`0.89G`, `max_mkv=1024K`) | `23.14G` (`W=21.96G`) |
| **`24 GB`** (`21.6G`) | `nl/` (`5.67` eff.) | All-GPU LM-only (`vis→off`, 100% Marlin) | `64K` `bf16` (`0.89G`, `max_mkv=863K`) | `19.56G` (`W=18.38G`) |
| **`16 GB`** (`14.4G`) | `nl/` (`5.14` eff.) | `vis→off`, `emb→CPU`, `cpu_offload_layers=8` *(or local `compact` `3.94 bpw` pure-VRAM `13.35G`)* | `64K` `fp8` (`0.45G`, `max_mkv=159K`) | `14.30G` (`W=13.55G`) |
| **`12 GB`** (`10.8G`) | `nl/` (`5.13` eff.) | `vis→off`, `emb→CPU`, `cpu_offload_layers=20` | `32K` `fp8` (`0.25G`, `max_mkv=126K`) | `10.60G` (`W=10.06G`) |
| **`8 GB`** (`7.2G`) | `nl/` (`5.12` eff.) | `vis→off`, `emb→CPU`, `cpu_offload_layers=32` | `32K` `fp8` (`0.25G`, `max_mkv=94K`) | `7.11G` (`W=6.57G`) |

```bash
# Download once (nl/ ceiling serves all 5 brackets):
hf download darioooooo0o/Muse-Glimmer-1.5-30B-Frank --include "config.json" --include "nl/*" --local-dir ./muse-frank

# 32 GB+ GPU (all-GPU, vision included, 64K BF16 KV):
vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536

# 24 GB GPU (all-GPU text-only, 64K BF16 KV; verified live on B70 xe-serve at 18.37 GiB / 27.58 tok/s):
vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only
# Native Intel Arc (xe-serve):
xe-serve --model ./muse-frank/nl --max-seq 65536 --no-vision

# 16 GB / 12 GB / 8 GB GPU (zero extra KL loss via pinned-host layer streaming; set 8 / 20 / 32 layers):
FRANK_OFFLOAD_EMBED_TOKENS=1 FRANK_CPU_OFFLOAD_LAYERS=20 \
  vllm serve ./muse-frank/nl --quantization frank --load-format frank --gpu-memory-utilization 0.9 --max-model-len 32768 --language-model-only --kv-cache-dtype fp8
```

### 2. [`darioooooo0o/Qwen4-35B-A3B-Frank`](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank)

Shipped artifact on `main`: **[`nl/`](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank/tree/main/nl)** (`31.47 GiB` disk / `4.55 bpw` no-emb, `9.84 GiB` embedded `GateRQ` 4-bit PLE host-mmapped at `0 B` GPU VRAM via `FRANK_HOST_MMAP_PLE=1`, Law-5 spine protected, native `Zipf-MCKP` `lm_head` `0.28 GiB` GPU; `KL = 35.58 mnat`, **`1.82 mnat` 100-turn** beating `FP8-row`).

| GPU Bracket (`0.90` util) | Artifact (`bpw`) | Residency (`PLE→host 9.84G`, `Zipf` `lm_head`) | Default Context & KV (`max_mkv`) | GPU Est. / **Live B70 `xe-serve`** |
| :--- | :---: | :--- | :--- | :---: |
| **`32 GB+`** (`28.8–43.2G`) | `nl/` (`4.98` eff.) | All-GPU experts (vision included, 100% Marlin) | `64K` `bf16` (`1.25G`, `max_mkv=1024K`) | `23.21G` (`W=21.63G`) |
| **`24 GB`** (`21.6G`) | `nl/` (`4.82` eff.) | All-GPU experts (`vis→off`, `emb→CPU`) | `64K` `bf16` (`1.25G`, `max_mkv=274K`) | `21.43G` / **`19.33 GiB`, `129 tok/s`** |
| **`16 GB`** (`14.4G`) | `nl/` (`5.00` eff.) | `vis→off`, `emb→CPU`, `moe_cache=60%` (`154` slots) *(or local `compact` `3.33 bpw` pure-VRAM `14.36G`)* | `64K` `fp8` (`0.64G`, `max_mkv=177K`) | `14.12G` (`W=13.16G`) |
| **`12 GB`** (`10.8G`) | `nl/` (`5.20` eff.) | `vis→off`, `emb→CPU`, `moe_cache=40%` (`102–128` slots) | `32K` `bf16`/`int8` (`0.62G`, `max_mkv=128K`) | `10.76G` / **`11.27 GiB`, `97.42 tok/s`** *(128s, 64/64 exact)* |
| **`8 GB`** (`7.2G`) | `nl/` (`5.65` eff.) | `vis→off`, `emb→CPU`, `moe_cache=20%` (`51–64` slots) | `32K` `fp8`/`int8` (`0.32G`, `max_mkv=80K`) | `7.10G` / **`7.16 GiB`, `13.13 tok/s`** *(64s, 64/64 exact)* |

```bash
# Download once (nl/ ceiling serves all 5 brackets):
hf download darioooooo0o/Qwen4-35B-A3B-Frank --include "config.json" --include "nl/*" --local-dir ./qwen4-frank

# 32 GB+ GPU (all-GPU experts + vision, host-mmap PLE):
FRANK_HOST_MMAP_PLE=1 vllm serve ./qwen4-frank/nl --quantization frank --load-format frank --trust-remote-code --gpu-memory-utilization 0.9 --max-model-len 65536

# 24 GB GPU (all-GPU experts, text-only, host-mmap PLE + CPU embed):
FRANK_HOST_MMAP_PLE=1 FRANK_OFFLOAD_EMBED_TOKENS=1 \
  vllm serve ./qwen4-frank/nl --quantization frank --load-format frank --trust-remote-code --gpu-memory-utilization 0.9 --max-model-len 65536 --language-model-only

# 16 GB / 12 GB / 8 GB GPU in stock vLLM (pinned-host FrankMoECache, 0 KL loss; set 0.60 / 0.40 / 0.20):
FRANK_HOST_MMAP_PLE=1 FRANK_OFFLOAD_EMBED_TOKENS=1 FRANK_MOE_CACHE_FRAC=0.40 \
  vllm serve ./qwen4-frank/nl --quantization frank --load-format frank --trust-remote-code --gpu-memory-utilization 0.9 --max-model-len 32768 --language-model-only

# Native Intel Arc (xe-serve) — All-GPU (19.33 GiB, 129 tok/s), 12 GB (11.27 GiB, 97.42 tok/s), 8 GB (7.16 GiB, 13.13 tok/s):
xe-serve --model ./qwen4-frank/nl --max-seq 65536 --no-vision
xe-serve --model ./qwen4-frank/nl --max-seq 32768 --kv-quant int8 --moe-cache-slots 128 --no-vision
xe-serve --model ./qwen4-frank/nl --max-seq 32768 --kv-quant int8 --moe-cache-slots 64 --no-vision
```

---

## How It Works (30-Second Intuition)

Most quantization repos try to force one 4-bit hammer onto every weight in a 30B–35B model — or stack incompatible tricks (like Hadamard rotation + `G=16` microscaling + uncoupled SmoothQuant) that silently fight each other. Real modern LLMs (dense GQA, 256-expert MoE, Gated DeltaNet, QSA indexers, Hyper-Connections, and 41 GB PLE/Engram tables) fail at four very specific fracture points:

1. **Illegal compositions amplify error instead of reducing it.** Rotating weights with `H_32` into `G=16 NVFP4` smears heavy-tailed outliers *across* two 16-element `UE4M3` micro-blocks (empirically degrading `Muse-30B` KL by `+15.1%`, tail CVaR 1% by `+22.3%`, confident flips by `+49%`, and ΔPPL by `3.03×`). Frank's **6-Law Firewall** (`frank/laws.py`) makes illegal compositions a build-time error.
2. **Scalar 4-bit grids lose a handful of high-energy activation-outlier directions in MLP `down_proj` / `gate_proj` / `up_proj`.** Rather than abandoning hardware-fast MMA layouts for slow stateful trellis VQ, Frank pairs `NVFP4` (`4/6` + `ScaleSearch ±2 ULP` + `QUASAR` `ct_divisor_snap`) with a **closed-form X-weighted low-rank BF16 SVD residual compensator** (`y += (x @ A.T) @ B.T`, `+0.11 bpw` total, `2.9–3.7×` lower error per compensated layer, `<15 µs` cuBLAS, 100% CUDA-graph safe, with an adversarial dead-channel RMS floor so held-out prompts never spike).
3. **Architecture spines break catastrophically in 4-bit.** Putting MoE routers, QSA indexers, GDN/mHC mixers, attention projections, or edge layers into uniform 4-bit causes `3.15×` KL collapse on `Qwen4-35B-A3B`. Frank enforces strict precision floors (`FP32` routers, `BF16` QSA/PLE/`ssm_beta_alpha`, `FP8-row` attention/edge/spine) while compressing huge PLE/Engram tables `4.0×` via non-Zipf `GateRQ` 4-bit.
4. **Portable Triton dequant leaves ~2× serving speed on the table on Ampere/Ada/Hopper.** Stock `vLLM` already ships hand-tuned CUDA **Marlin PTX** kernels for `NVFP4`, `INT4`, `MXFP4`, and `FP8`. Frank's out-of-tree plugin repacks every layer on the fly into Marlin PTX format (`0 B` extra VRAM, `frank::marlin_linear` opaque custom op, `4/4 FULL CUDA graphs`, Law-6 `0.0` `M=1..16` bit-exactness) — delivering **`~97%` HBM-bandwidth parity with AWQ Marlin** at `2.41×` lower KL.

### Minimal Python Example (Runs on CPU or GPU)

```python
import torch
from frank.laws import FrankConfig, FrankMode, LayerQuantSpec, NonCompositionLawError, validate_frank_config
from frank.mode_n import quantize_nvfp4
from frank.compensator import fit_linear_svd_compensator
from frank.kernels import spec_verify_linear

# 1. Build-time 6-Law Firewall: trying to compose H_32 rotation into G=16 NVFP4 is rejected immediately!
try:
    validate_frank_config(FrankConfig(layers=(
        LayerQuantSpec(name="mlp.down_proj", mode=FrankMode.MODE_N_NVFP4, rotation_kind="block_local_h32", rotation_block_size=32),
    )))
except NonCompositionLawError as exc:
    print(f"Firewall caught illegal composition: {exc}")

# 2. Quantize a heavy-tailed MLP weight [256 x 512] with Mode-N NVFP4 (4/6 + ScaleSearch + QUASAR)
#    and fit a closed-form X-weighted BF16 SVD residual compensator (with dead-channel floor guard).
torch.manual_seed(0)
W = torch.randn(256, 512) * 0.04
W[:, :8] *= 6.0                                  # heavy-tailed weight outlier channels
X_cal = torch.randn(128, 512)
X_cal[:, :8] *= 8.0                              # heavy-tailed activation outlier channels
X_cal[:, -16:] = 0.0                             # adversarial dead channels during calibration

q = quantize_nvfp4(W)                            # legal Mode-N (U = I, G = 16, 4.50 bpw)
W_q = q.dequantize(dtype=torch.float32)
comp, stats = fit_linear_svd_compensator(W, W_q, x_cal=X_cal, rank=16, dtype=torch.bfloat16)

# 3. Verify held-out output MSE reduction & Law-6 bit-exactness across M=1 decode vs M=16 spec-verify
X_test = torch.randn(16, 512)
X_test[:, :8] *= 8.0
y_ref = X_test @ W.T
mse_base = (y_ref - X_test @ W_q.T).pow(2).mean().item()
mse_comp = (y_ref - (X_test @ W_q.T + comp(X_test))).pow(2).mean().item()

y_m1 = spec_verify_linear(X_test[:1], q)
y_m16 = spec_verify_linear(X_test, q)
print(f"Held-out MSE: {mse_base:.5f} -> {mse_comp:.5f} ({mse_base / mse_comp:.2f}x reduction)")
print(f"Law-6 M=1 vs M=16 max_abs_diff: {(y_m1[0] - y_m16[0]).abs().max().item():.1f}")
```

---

## Quantize Your Own Checkpoints (`O(1 Layer)` Streaming VRAM)

```bash
# Quality-first 100% Marlin-PTX checkpoint (FP8 attn/edge + NVFP4 MLP + X-weighted BF16 SVD compensators)
frank quantize meta-models/Muse-Glimmer-1.5-30B --out ./muse-30b-frk1 \
  --preset near-lossless --calib-mode full --calib-max-samples 16 --calib-seq-len 256 \
  --streaming --max-ram-gib 16

# Verify SHA-256 checksums, 128B/4KiB alignments, all 6 Laws, R141 guards, and exact byte budget
frank inspect ./muse-30b-frk1
```

### Full-Stack Long-Context Agent Serving (`Frank` + `ManifoldKV v5` + `UniSpec v2`)

```bash
# Offline RoPE-free ManifoldKV R_v absorption deletes 2 online rotation GEMMs/layer
frank quantize meta-models/Muse-Glimmer-1.5-30B --out ./muse-30b-frk1-mkv \
  --preset near-lossless --calib-mode full --streaming --absorb-manifold-kv

MANIFOLD_KV_PROFILE=agent-parallel-longctx \
MANIFOLD_KV_ABSORBED_RV=1 \
vllm serve ./muse-30b-frk1-mkv \
  --quantization frank --load-format frank \
  --kv-cache-dtype manifold_4b_s4d2b \
  --language-model-only --enable-prefix-caching
```

### Shipped Quantization Presets (Downward From `near-lossless` Ceiling)

| `--preset` | Attention / Edge MLP / Spine | Interior Dense / Hot MoE | Cold / Interior MoE Experts | `lm_head` (`Zipf-MCKP`) | Typical `bpw` (`no_emb`) | Serving Path (`sm_80..sm_90` & B70) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`near-lossless`** | **`FP8-row` (Law-5 spine)** | **`NVFP4` + BF16 SVD comp** | **`NVFP4` / `MXFP4 + H_32`** | **`FP8` + `NVFP4` (native compressed)** | **`~4.6–5.2 bpw`** | **100% CUDA Marlin PTX + BF16 cuBLAS** *(ceiling, recommended)* |
| **`compact`** | **`FP8-row` (100% Law-5 spine)** | **`Mode-C 0x3600` (`n16=48`) + BF16 SVD / top-K `NVFP4` MoE** | **`Mode-C 0x3600` (`n16=44`, `2.75 bpw`)** | **`FP8` + `NVFP4` (native compressed)** | **`~3.3–3.9 bpw`** | **CUDA-graph-safe `Mode-C` Triton + 0-spill B70 OpenCL** *(opt-in 16 GB pure-VRAM)* |
| `balanced` | `MXFP6 + H_32` | `NVFP4` | `Mode-C 0x3600` (`3.0 bpw`) | `FP8` + `NVFP4` | `~4.4–4.8 bpw` | Marlin PTX (`NVFP4`) + Triton (`MXFP6`/`Mode-C`) |
| `max-compress` | `MXFP4 + H_32` | `MXFP4 + H_32` | `Mode-C 0x3600` (`2.75 bpw`) | Compact 3-tier | `~3.8–4.2 bpw` | Marlin PTX (`MXFP4`) + Triton (`Mode-C`) |

<details>
<summary><b>Advanced CLI Flags, Environment Controls & Python Loader API</b></summary>

- `VLLM_FRANK_MARLIN=1` (default): automatically repacks `MODE_N_NVFP4`, `MODE_N_INT4_G128`, `MODE_M_MXFP4_H32`, and `FP8_BLK128` (`fp8_row`) per-layer at load time into stock vLLM CUDA Marlin PTX layout, immediately freeing the raw FRK1 buffers (`0 B` extra VRAM). Set `VLLM_FRANK_MARLIN=0` to force portable Triton kernels.
- **Native `Zipf-MCKP` `lm_head` (default in `vllm_quant.py`):** keeps Tier-0 `FP8-row` + Tier-1 `NVFP4` compressed on GPU with fused permutation scatter (`frank::zipf_lm_head`), saving **`-1.75 GiB`** on Muse-30B (`0.75 vs 2.51 GiB` BF16) and **`-0.67 GiB`** on Qwen4-35B (`0.28 vs 0.95 GiB` BF16) with zero full-vocab BF16 dequant and `CUDAGraph` `0.0` diff.
- `FRANK_HOST_MMAP_PLE=1`: keeps 4-bit `GateRQ` PLE/Engram shards host-mmapped (`0 B` GPU VRAM) and gathers only active token rows per step.
- `FRANK_OFFLOAD_EMBED_TOKENS=1`: keeps `embed_tokens` on CPU RAM to free GPU VRAM on `8–24 GB` GPUs.
- `FRANK_MOE_CACHE_FRAC=0.40` (or `FRANK_MOE_GPU_EXPERTS=102`): activates `FrankMoECache` in `vllm_quant.py`, keeping the hottest experts (ranked by `expert_hotness`) in GPU VRAM and pinning cold experts in host RAM (`0 B` permanent GPU VRAM for cold experts, exact `0.0` diff vs all-GPU).
- `FRANK_CPU_OFFLOAD_LAYERS=20` (integer layer count or fraction): activates `FrankCPUOffloadState` in `vllm_quant.py` for dense models, pinning offloaded layers in host RAM and streaming through a single reusable GPU scratch buffer (`0 B` permanent GPU VRAM, exact `0.0` diff vs all-GPU).
- `frank ladder <model> --serve-matrix [--no-shippable-only] [--gpu-memory-utilization 0.90]`: prints the exact downward-only VRAM ladder and 5-Bracket Serve Matrix (`32 GB+ / 24 GB / 16 GB / 12 GB / 8 GB`).
- `--compensator-rank N`: override the X-weighted BF16 SVD compensator rank (`default: 64` on `down_proj` and `32` on `gate_proj`/`up_proj` for `min(N, K) >= 1024` under `near-lossless` / `compact`; `0` disables compensators).
- `--calib-data traces.jsonl`: supply real agentic/tool-calling transcripts for calibration (recommended for long-horizon reasoning models).
- `--absorb-manifold-kv`: pre-fold per-layer Haar-orthogonal $R_v$ into `(W_V, W_O)` (GQA) or latent rotation into `(W_DKV, W_UK, W_UV)` (MLA) with zero online runtime cost.
- `frank inspect ./muse-30b-frk1`: verify SHA-256 checksums, 128B/4KiB alignments, all 6 Laws, R141 guards, and exact byte budget.

```python
from frank.hf_loader import load_frk1_hf_model
from frank.vllm_quant import register

register()  # auto-invoked by vllm.general_plugins entry point
model, tokenizer, meta = load_frk1_hf_model("./muse-30b-frk1", device="cuda")
```

</details>

---

## Headline Results & Figures

### 1. Dense 30B: `meta-models/Muse-Glimmer-1.5-30B` Quality, Public Quants & Live Stock `vLLM 0.36.0` Marlin PTX

Receipts: [`results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json`](results/colab_l4_muse_glimmer_30b_v2_marlin_svd.json) & [`results/colab_l4_muse_glimmer_30b_e2e.json`](results/colab_l4_muse_glimmer_30b_e2e.json) · Unified HF Repo: [`darioooooo0o/Muse-Glimmer-1.5-30B-Frank`](https://huggingface.co/darioooooo0o/Muse-Glimmer-1.5-30B-Frank). Verified on a single Colab **NVIDIA L4** (`sm_89`, `23.66 GB / 22.03 GiB`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, `transformers 5.24.1`, stock `vllm 0.36.0`). Exact `O(1 layer)` BF16 teacher (`ppl_ref = 2.5334`) across 6 held-out domains (`1,536` tok: code, math proof, JSON tools, systems arch, debug RCA, reasoning prose) + 100-turn agentic trajectory (`1,600` tok).

<p align="center">
  <img src="figs/fig_muse_30b_showcase.png" alt="Muse-Glimmer-1.5-30B Frank vs Public Quants Showcase — Same-Teacher H2H vs stelterlab AWQ-W4A16 and Public Competitor Matrix" width="100%">
</p>

| Method (`meta-models/Muse-Glimmer-1.5-30B`) | `no_emb` GB (`bpw`) | Mean KL (↓) | Mean TV (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | Top-1 / Top-5 (↑) | Geomean LDD (↓) | Live L4 `vLLM` `B=1 / 4 / 8 / 16` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (noise floor) | `50.33` (`16.00`) | `0.17 mnat` | `0.0034` | `0.0336` | `0.000%` | `99.35% / 100.0%` | `5.85` | **OOM** on 24 GB L4 (`55.7 GB` text) |
| `FP8` (row E4M3) | `25.16` (`8.00`) | `1.35 mnat` | `0.0100` | `0.0923` | `0.000%` | `98.57% / 100.0%` | `16.20` | **OOM** on 24 GB L4 (`30.5 GB` text) |
| **`Frank near-lossless` (`FRK1` + Marlin + SVD)** | **`16.23` (`5.16`)** | **`8.21 mnat`** *(1.30 100t)* | **`0.0248`** | **`0.2289`** | **`0.000%`** | **`97.40% / 100.0%`** *(99.75% 100t)* | **`38.03`** | **`12.01 / 44.91 / 89.07 / 169.51`** *(260/260 Marlin PTX, `143s` boot)* |
| `Frank near-lossless` *(v1, no SVD comp)* | `15.73` (`5.00`) | `11.34 mnat` *(0.81 100t)* | `0.0291` | `0.2696` | `0.000%` | `97.07% / 100.0%` | `45.36` | *(Triton v1 baseline: `8.45 / 31.35 / 60.26 / 112.71`)* |
| `RTN NVFP4` ($U=I$ baseline) | `14.15` (`4.50`) | `15.56 mnat` | `0.0350` | `0.2799` | `0.158%` | `96.35% / 99.93%` | `52.05` | — |
| `Law-1 Violation` (`H32 → G=16 NVFP4`) | `14.15` (`4.50`) | `17.91 mnat` | `0.0364` | `0.3422` | `0.236%` | `96.35% / 99.81%` | `53.23` | *(blocked by `frank/laws.py`)* |
| `AWQ-W4A16` (`stelterlab`, KIndex `84.4`) | `15.77` (`4.21`) | `19.80 mnat` | `0.0393` | `0.3256` | `0.158%` | `96.75% / 99.87%` | `57.60` | `15.56 / 59.21 / 115.52 / 214.61` *(Marlin PTX, `304s` boot)* |

- **~97% HBM-bandwidth parity with AWQ Marlin at `2.41×` lower KL:** `Frank near-lossless` (`5.16 bpw` = `FP8-row` attn/edge + `NVFP4` interior MLP + `200` fused BF16 SVD compensators = `375.2 MB`) reads `1.225×` more weight bytes per token than uniform `4.21 bpw` `AWQ-W4A16` (`1 / 1.225 = 81.6%` theoretical bandwidth ceiling vs `79.0%` measured `169.51 / 214.61 tok/s`), boots **`2.13×` faster** (`142.84s` vs `304.4s`), captures `4/4 FULL_DECODE_ONLY CUDA graphs` in `2s` (`0.14 GiB`, `20.94 GiB` alloc, `7,723` KV tokens), scales **`14.1×`** from `B=1` to `B=16`, and eliminates confident token flips (`0.000%` vs `0.158%`).
- **Component ablation ladder on the exact same 30B teacher:** uniform zero-calib `MXFP4+H32` (`4.25 bpw`) = `46.53 mnat` → `Frank near-lossless` v1 (`5.00 bpw`, `MXFP6` attn/edge + `NVFP4` MLP) = `11.34 mnat` (**`4.10×` drop**) → `Frank near-lossless` (`5.16 bpw`, `FP8` attn/edge + `NVFP4` MLP + `200` X-weighted BF16 SVD compensators) = **`8.21 mnat`** (**`5.67×` total KL drop**, `2.9–3.7×` lower cosine error per compensated layer, `1.42–1.50×` faster live vLLM serving via Marlin PTX).

<details>
<summary><b>Per-Layer SVD Compensator Diagnostic & 100-Turn Trajectory Breakdown (`Muse-Glimmer-1.5-30B`)</b></summary>

- **Direct `with_comp` vs `no_comp` hidden-state cosine error (`1 - cos`) on `Muse-Glimmer-1.5-30B`:**
  - `L02`: `0.00525 → 0.00142` (**`3.70×` lower error**)
  - `L03`: `0.00487 → 0.00162` (**`3.01×` lower error**)
  - `L05`: `0.00415 → 0.00142` (**`2.92×` lower error**)
  - `L10`: `0.00212 → 0.00126` (**`1.68×` lower error**)
- **100-turn agentic trajectory (`1,600` tok, `ppl_ref = 1.0745`):** `mean KL = 1.30 mnat`, `median KL = 0.002 mnat`, `mean TV = 0.0014`, `CVaR 1% = 0.0960`, `Top-1 = 99.75%`, `Top-5 = 100.0%`, `0.000%` confident flips (`≥1 nat` and `≥2 nat`), `ΔPPL = +0.065%` (`1.0752`).
- **Live vLLM `B=1` coherent generation check:** `"Raft separates leader election and log replication to ensure safety and liveness. Leader election establishes a single leader to coordinate log replication, preventing split-brain scenarios..."`

</details>

#### Live Intel Arc Pro B70 Native `xe-serve` 3-Way H2H (`QuantSep-2m`: `Muse Frank NL` vs `SergiioB KroQ-v1 4.0bpw` vs Official `Meta INT4 QAT`)

Receipt: [`results/b70_quantsep_2m_muse_h2h.json`](results/b70_quantsep_2m_muse_h2h.json) · Harness: [`scripts/bench_muse_quantsep_2m.py`](scripts/bench_muse_quantsep_2m.py). Verified on a single **Intel Arc Pro B70** (`30.30 GiB` usable L0 VRAM) via native `xe-serve` (`feat/frk1-qwen4` @ `4d0f309d`, 20/20 0-spill FRK1 kernels, fused NVFP4 + 200 BF16 SVD compensators + native `Zipf-MCKP` `lm_head`, `--kv-quant bf16 --no-vision`). (Note: `SergiioB` uses `KroQ v1.0` rather than `XeBit` for Muse-Glimmer-1.5-30B: [`SergiioB/Muse-Glimmer-1.5-30B-KroQ-v1-4.0bpw`](https://huggingface.co/SergiioB/Muse-Glimmer-1.5-30B-KroQ-v1-4.0bpw), FKL-healed.)

<p align="center">
  <img src="figs/fig_muse_30b_microbenches_vs_parts.png" alt="Muse-Glimmer-1.5-30B Frank Quality Showcase — Exact BF16-Teacher KL, Live B70 3-Way H2H vs KroQ 4.0 & Meta INT4 QAT, and Public KIndex Sub-20G vLLM Cliff" width="100%">
</p>

| Metric (`Muse QuantSep-2m`, `--kv-quant bf16`) | **`Muse Frank NL` (`nl/model.frk1`, `5.16 bpw`)** | `SergiioB KroQ-v1` (`4.0bpw`, FKL-healed) | `Meta INT4 QAT` (`Muse-Glimmer-1.5-30B-INT4`) |
| :--- | :---: | :---: | :---: |
| **Part 1 Overall PPL (`V=202,048`, `9,212` tok, ↓)** | **`2.4726` (`-4.41%` vs QAT)** *(in-SWA `2.5583` / post-SWA `1.8802`)* | **`2.4707`** *(in-SWA `2.5567` / post-SWA `1.8773`)* | `2.5867` *(in-SWA `2.6784` / post-SWA `1.9557`)* |
| **Per-Domain PPL (`code` / `math` / `agent_30t` / `rare_ctx`, ↓)** | **`1.3314` (#1) / `1.4269` (#1) / `4.1761` (#1, `-9.9%`)** / `4.7110` | `1.3317` / `1.4333` / `4.1846` / **`4.6653` (#1)** | `1.3550` / `1.4461` / `4.6363` / `4.9282` |
| Worst-5% / Worst-1% Tail NLL (↓) | `7.7896` / `11.0096` | **`7.7829`** / `10.9943` | `7.8587` / **`10.6916`** |
| **Full-Vocab Pairwise vs `Frank NL` (`V=202,048`)** | *(reference)* | **`JSD 6.13 mnat` · `95.76%` Top-1 · `0.61%` CF@1n** | `JSD 15.36 mnat` · `92.92%` Top-1 · `1.43%` CF@1n |
| Part 2 Discriminative Suite (`51` items, vs KroQ `p=1.0`, vs QAT `p=0.25`) | `37 / 51` (`72.55%`) *(`20/20` agent, `34/73` code, `5/9` math, `8/12` long)* | `38 / 51` (`74.51%`) *(`20/20` agent, `34/73` code, `6/9` math, `8/12` long)* | `40 / 51` (`78.43%`) *(`20/20` agent, `34/73` code, `6/9` math, `10/12` long)* |
| **GPU Weights VRAM + 36K KV / Boot Load** | `18.37 GiB` + `0.84 GiB` / **`6.66s–7.07s`** | `16.75 GiB` + `0.84 GiB` / `8.22s–11.24s` | **`13.38 GiB`** + `0.84 GiB` / **`5.60s–6.05s`** |
| **Decode `tg256` / Prefill `16K` & `32K` (`tok/s`)** | **`27.58` (`+13.5%` > KroQ)** / `1,095` & `1,223` | `24.31` / `2,152` & `2,308` | **`40.48`** / **`2,580` & `2,727`** |

- **Matches FKL-healed `KroQ-v1 4.0bpw` distribution (`JSD 6.13 mnat`, `95.76%` Top-1) while decoding `+13.5%` faster on B70 and running in stock vLLM Marlin:** `Muse Frank NL` beats `KroQ-v1 4.0bpw` on **3/4 `QuantSep` domains** (`code_ast`, `comp_math`, `agent_30t`), **B70 decode speed (`27.58` vs `24.31 tok/s`, `+13.5%`)**, and **cold boot (`6.66–7.07s` vs `8.22–11.24s`)**, while tying overall PPL within `0.08%` (`2.4726` vs `2.4707`) and Part 2 (`37/51` vs `38/51`, `McNemar exact p = 1.0`). Against official `Meta INT4 QAT`, `Frank NL` wins all 4/4 domains (`-4.41%` overall, `-9.9%` agentic; `JSD = 15.36 mnat`, `2.51×` further away than `KroQ 4.0`). `KroQ 4.0` and `INT4 QAT` remain faster on long 16K/32K prefill (`2,152–2,727` vs `1,095–1,223 tok/s`) via `s8×s8` INT8 VNNI DPAS vs Frank's BF16 DPAS + 200 BF16 SVD compensators (`2.48 ms/tok` on decode).

---

### 2. Hybrid 35B MoE: `Qwen/Qwen4-35B-A3B` (30 GDN + 10 QSA + 256E/8A MoE + 4× HC + 41 GB PLE)

Receipt: [`results/colab_l4_qwen4_35b_a3b_e2e.json`](results/colab_l4_qwen4_35b_a3b_e2e.json) · Unified HF Repo: [`darioooooo0o/Qwen4-35B-A3B-Frank`](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank) (`nl/` tier: `33.79 GB` / `31.47 GiB` `model.frk1` vs `113.65 GB` BF16 = `3.36×` savings). Verified on a single Colab **NVIDIA L4** (`4.34 GB` peak streaming VRAM, `761s` end-to-end) against the exact `O(1 layer)` BF16 teacher (`68.03 GB no_emb`, `40.96 GB` PLE/Engram table, `ppl_ref = 2.7858`).

<p align="center">
  <img src="figs/fig_qwen4_35b_showcase.png" alt="Qwen4-35B-A3B Frank vs Public Quants Showcase — Same-Teacher H2H, Official Vendor 4-Bit KIndex Drop, and Public Competitor Matrix" width="100%">
</p>

<p align="center">
  <img src="figs/fig2_tail_risk_and_svd.png" alt="KL Tail Quantile Curves (Median to P99), Tail Risk vs 100-Turn Agentic Survival, and Per-Layer Closed-Form BF16 SVD Compensator Gain" width="100%">
</p>

| Method (`Qwen/Qwen4-35B-A3B`) | `no_emb` GB (`bpw`) | PLE / Engram | 6-Domain KL (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | ΔPPL | 100-Turn KL (↓) | 100-Turn Top-1 / cflip |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (exact teacher) | `68.03` (`16.00`) | `40.96 GB` (BF16) | `0.00 mnat` | `0.0000` | `0.000%` | `+0.00%` | `0.00 mnat` | `100.0%` / `0.000%` |
| `FP8-row` (`E4M3`) | `34.17` (`7.71`) | `20.48 GB` (FP8) | `23.06 mnat` | `0.4087` | `0.561%` | `+0.16%` | `2.61 mnat` | `99.50%` / `0.000%` |
| **`Frank near-lossless` (`FRK1`, `4.34 GB` peak)** | **`20.14` (`4.55`)** | **`10.24 GB` (`GateRQ 4b`)** | **`35.58 mnat`** | **`0.4751`** | **`0.561%`** | **`-0.23%`** | **`1.82 mnat`** | **`99.63%` / `0.000%`** |
| `RTN NVFP4 uniform` *(Law-5 violation)* | `19.14` (`4.32`) | `40.96 GB` (BF16) | `112.04 mnat` | `0.7342` | `2.965%` | `+5.38%` | `5.94 mnat` | `99.44%` / `0.190%` |

- **Empirical Law-5 proof on a modern hybrid MoE:** protecting `FP32` routers, `BF16` QSA indexers/PLE/beta-alpha, and `>=FP8` GDN/mHC/shared-expert spine while quantizing the 41 GB PLE/Engram table with non-Zipf **`GateRQ` 4-bit** (`4.0×` table savings) slashes 6-domain KL **`3.15×`** (`112.04 → 35.58 mnat`), confident flips **`5.29×`** (`2.965% → 0.561%`, matching `FP8-row`), eliminates perplexity collapse (`+5.38% → -0.23%`), and achieves **`1.82 mnat` (`0.000%` cflip)** on 100-turn trajectories — **beating `FP8-row` (`2.61 mnat`) at `1.70×` smaller backbone & `2.0×` smaller PLE**.

---

### 3. Intel Arc Pro B70 Native `xe-serve` Head-to-Head (`Qwen4-35B-A3B`)

Receipts: [`results/b70_xe_serve_qwen4_quantsep_2m.json`](results/b70_xe_serve_qwen4_quantsep_2m.json) (non-saturated `QuantSep-2m` on verified `xe-serve` `feat/frk1-qwen4` @ `a245ef51`), [`scripts/bench_quantsep_2m.py`](scripts/bench_quantsep_2m.py), and [`results/b70_xe_serve_qwen4_h2h_microbenches.json`](results/b70_xe_serve_qwen4_h2h_microbenches.json) / [`scripts/bench_xe_serve_qwen4_h2h.py`](scripts/bench_xe_serve_qwen4_h2h.py). Verified on a single **Intel Arc Pro B70** (`bmg_g31`, `30.30 GiB` usable Level Zero VRAM) with identical flags across all 3 arms.

<p align="center">
  <img src="figs/fig_qwen4_35b_microbenches_vs_parts.png" alt="Qwen4-35B-A3B Live B70 xe-serve QuantSep-2m & 53-Task H2H, Colab L4 100-Turn KL, and Public KIndex Comparison Across Every Frank's Parts Format Family" width="100%">
</p>

#### A. Non-Saturated `QuantSep-2m` Suite (`a245ef51`, `--kv-quant bf16` Weight Isolation)

Part 1 scores `4,096` decode/verify tokens across 4 orthogonal probes (`code_ast`, `comp_math`, `agent_30t`, `rare_ple_qsa`, spanning both `pos < 2051` dense attention and `pos >= 2051` QSA top-512 sparse attention) over the full `V=248,320` vocabulary; Part 2 runs 51 hard, zero-refusal discriminative items (10 multi-bug code tasks / 73 unit assertions, 9 math/CoT CSPs, 16K + 32K multi-hop aggregation, 4×5-turn schema-drift agentic trajectories).

| Metric (`QuantSep-2m`, `--kv-quant bf16`) | **`Frank NL` (`4.55 bpw`, `nl/`)** | `XeBit4.9` (`4.9 bpw`) | `XeBit4.2-Rung4` (`4.2 bpw`) |
| :--- | :---: | :---: | :---: |
| **Part 1 Overall PPL (`n=4,092`, ↓)** | **`1.8595`** *(dense `2.1340` / sparse `1.6172`)* | `1.8417` *(`2.1067` / `1.6070`)* | `1.8794` *(`2.1548` / `1.6362`)* |
| **Worst-5% / Worst-1% Tail NLL (↓)** | `6.3146` / **`9.9914` (#1)** | `6.3005` / `10.0439` | `6.4558` / `10.2158` |
| **Full-Vocab `JSD` vs `XeBit4.9` (`V=248K`, ↓)** | **`8.72 mnat`** *(`94.5–94.6%` Top-1, `0.57–0.72%` CF@1n)* | `0.00 mnat` *(anchor)* | `9.78 mnat` *(`94.3–94.4%` Top-1, `0.69–0.75%` CF@1n)* |
| **Part 2 Hard Code Assertions (`73` asserts, `10` tasks)** | **`51 / 73` (`69.9%`, #1)** *(`5/10` tasks)* | `45 / 73` (`61.6%`) *(`5/10`)* | `41 / 73` (`56.2%`) *(`3/10`)* |
| Part 2 Math & CoT CSP (`9` tasks) | `3 / 9` *(`cot 2/3`)* | `4 / 9` *(`cot 2/3`)* | `5 / 9` *(`cot 2/3`)* |
| Part 2 16K + 32K Long-Ctx Multi-Hop (`12` sub-tasks) | `8 / 12` (`66.7%`) | `8 / 12` (`66.7%`) | `8 / 12` (`66.7%`) |
| Part 2 4×5-Turn Schema-Drift Agentic (`20` turns / `66` fields) | **`20 / 20` (`66 / 66`)** | `20 / 20` (`66 / 66`) | `20 / 20` (`66 / 66`) |
| **Part 2 Overall Binary (`51` items, McNemar `p=1.0`)** | **`36 / 51` (`70.6%`)** | `37 / 51` (`72.5%`) | `36 / 51` (`70.6%`) |
| **GPU Weights VRAM / Host RAM PLE** | **`19.33 GiB`** / **`9.83 GiB`** *(4b `GateRQ`, embedded)* | `18.29 GiB` / `19.37 GiB` *(INT8 sidecar)* | `17.70 GiB` / `19.37 GiB` *(INT8 sidecar)* |
| **Decode `tg256` / Prefill `16K` & `32K` (`tok/s`)** | **`123.89`** / `6,854` & `7,186` | `129.42` / `8,202` & `9,361` | `149.27` / `8,680` & `9,572` |

#### B. 53-Task H2H Suite (`--kv-quant int8`) & First-Pass → `a245ef51` Kernel Optimization Jump

On the original 53-task suite (`--max-seq 32768 --kv-quant int8 --no-think`), upgrading `xe-serve`'s `FRK1` backend from first-pass (`dense=16b` BF16 spine + unfused `256-GRF` OpenCL MoE) to **`a245ef51`** (`dense=8b` W8A16 `int8_had128` spine + `128-GRF` 0-spill fused `q4_frk1_nvfp4_w2_reduce_sh` + `256-GRF` 0-spill XMX DPAS prefill + exact `int64` Qwen4 PLE hash multipliers):

- **53-task quality:** `51/53` (`96.2%`) → **`53/53` (`100.0%`)** (`16/16` executable Python, `16/16` math, `12/12` strict JSON, `4/4` needle 2K/4K/8K/12K, `5/5` 6-turn) — beating both `XeBit4.9` (`52/53`) and `XeBit4.2-Rung4` (`52/53`). On the identical 256-token `README.md[:2500]` `--kv-quant bf16` probe, `a245ef51` achieves **`PPL = 6.2117`** (`had128` default; `6.0886` BF16 spine with **`0.0000 mnat` / 0-ULP bit-exact** fused vs unfused W2), beating both `XeBit4.9` (`6.4782`) and `XeBit4.2-Rung4` (`6.2194`).
- **Live B70 speed, boot & VRAM:** decode jumped **`1.93–1.99×`** from `65.93 tok/s` to **`127.07 tok/s`** HTTP e2e (`128.16–131.04 tok/s` CLI pure decode, matching `XeBit4.9`'s `129.44 tok/s`), 15,001-token needle prefill jumped **`11.9×`** (`21.77s → 1.828s` = **`8,206 tok/s` e2e**), wall boot dropped **`2.00×`** (`30.13s → 15.07s`, `14.51s` load incl. `9.83 GiB` PLE prefault — faster than both `XeBit4.9` `27.61s` and `XeBit4.2` `17.57s`), and GPU weights dropped `-1.31 GiB` (`20.64 → 19.33 GiB`) while keeping **`9.83 GiB`** embedded `GateRQ` 4-bit PLE (`1.97×` less host RAM than XeBit's `19.37 GiB` sidecar). Note: `XeBit4.2-Rung4` (`dense=4b`) remains ~`17%` faster on `tg256` (`149.27` vs `123.89–127.07 tok/s`) and ~`25%` faster on 32K prefill (`9,572` vs `7,186 tok/s`) due to its 4-bit dense spine vs Frank's Law-5 `dense=8b` spine.

#### C. Live `12 GB` & `8 GB` GPU Residency (`--moe-cache-slots`) & Native 0-Spill `Mode-C 0x3600` (`e05db55a`)

Verified live on Intel Arc Pro B70 (`xe-serve` `feat/frk1-qwen4` @ `e05db55a`, `qwen4-nl/nl`, `--max-seq 8192 --no-vision --no-mtp --greedy --max-tokens 64`):

| B70 `xe-serve` Residency Mode (`qwen4/nl`) | GPU VRAM | Decode (`tok/s`) | Prefill (`tok/s`) | Cache Hit Rate | Greedy Parity vs All-GPU |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **All-GPU (default, `24–32 GB+`)** | `19.33 GiB` weights (`19.86 GiB` alloc) | **`128.9–129.5`** | `1,308.3` | `100%` | *(reference)* |
| **`--moe-cache-slots 128` (`12 GB` budget)** | **`11.27 GiB`** (`2.24G` spine + `8.71G` cache + `0.32G` scratch) | **`97.42`** | `299.8` | `93.0–95.1%` | **64/64 tokens 100% bit-exact** |
| **`--moe-cache-slots 64` (`8 GB` budget)** | **`7.16 GiB`** (`2.24G` spine + `4.59G` cache + `0.32G` scratch) | **`13.13`** | `28.3` | `83.8–84.1%` | **64/64 tokens 100% bit-exact** |

- **Native 0-Spill `Mode-C 0x3600` OpenCL Kernels & Zero-Copy Loader (`e05db55a`):** `qwen4_frk1_nvfp4` (`16/16` 256-GRF + `10/10` 128-GRF) and `muse_glimmer_frk1` (`13/13` 256-GRF + `11/11` 128-GRF) compile with **0 spills and 0 FP64** across `bmg_g21`, `bmg_g31`, and SPIR-V. Live B70 parity vs Python `frank/mode_c.py` `dequantize_mode_c()` across `n16 = 40, 44, 48, 56` hits **`rel_err = 0.000000`** (bit-exact) on CPU `decode_mode_c_to_bf16` & GPU `mg_frk1_mc_strip_dequant_bf16`, and **`rel_err = 0.00144–0.00184`** (`<< 0.005` gate) on fused GPU GEMV & MoE kernels (`mg_frk1_mc_gemv_2r_bf16`, `q4_frk1_mc_w13_swiglu`, `q4_frk1_mc_w2_reduce_sh`, `q4_frk1_mc_w13_xmx`, `q4_frk1_mc_w2_xmx`).

---

### 4. GPU Mass-Quantizer Speed (`2728528`), Serving Kernels (`Marlin PTX` vs `Triton`) & `ManifoldKV v5`

#### A. Vectorized GPU Quantizer Microbench (`17` Realistic 30B / 35B MoE / PLE Stages)

Receipts: [`results/bench_quant_speed_before_xpu.json`](results/bench_quant_speed_before_xpu.json), [`results/bench_quant_speed_after_xpu.json`](results/bench_quant_speed_after_xpu.json), [`results/bench_quant_speed_after_cuda.json`](results/bench_quant_speed_after_cuda.json) · Harness: [`scripts/bench_quant_speed.py`](scripts/bench_quant_speed.py). Vectorizing GPU `NVFP4`/`MXFP4`/`MXFP6`/`INT4` (`frank/mode_n.py`, `frank/mode_m.py`, `frank/quant_triton.py`), batching 256-expert MoE slabs, overlapping `StreamingFRK1Writer` I/O, and adding `--calib-cache` + single-pass multi-tier `quantize_hf_model_multi_tier`:

- **Intel Arc Pro B70 XPU (17 stages total):** **`15,266.6 → 4,644.9 ms` (`3.29×` faster end-to-end)** with bit-exact / `<=1e-4` quality parity and zero Law 1–6 violations (`89 passed, 0 failed` in `pytest`):
  - Dense 30B MLP `NVFP4` (`[19968×6656]` & `[6656×19968]`): **`31.0–47.7×` faster** (`1,456.4 → 30.5 ms` w/ `hdiag+snap`) and **`4.78–4.95×` lower peak VRAM** (`4,750 → 960 MB`).
  - Dense 30B MLP `MXFP4+H32` / `MXFP6+H32` / `INT4-G128`: **`15.9–19.7×` faster** (`170–205 ms → 8.6–12.0 ms`).
  - 256-Expert MoE `NVFP4` (`[256,1024,2048]` gate_up / `[256,2048,512]` down): **`6.36×` / `7.92×` faster** (`3,564.6 → 560.8 ms` and `1,787.6 → 225.6 ms`).
  - `GateRQ 4-bit` PLE shard (`[1,250,028 × 128]`): **`2.66×` faster** (`278.8 → 104.9 ms`).
- **NVIDIA RTX 3060 12 GB CUDA:** eliminated baseline OOMs across all 17 stages (**`OOM → 8,065.2 ms`** total).

#### B. Stage 2 vLLM CUDA Kernels (`Zipf-MCKP`, `Mode-C 0x3600`, Pinned-Host Residency), `Marlin PTX` vs `Triton` & `ManifoldKV v5`

<p align="center">
  <img src="figs/fig3_systems_and_memory.png" alt="Live Stock vLLM 0.36.0 Batch Scaling, Marlin PTX Kernel Latency Drop Dumbbell, and Single-GPU 24 GB Memory Wall with GateRQ PLE and ManifoldKV v5" width="100%">
</p>

- **Stage 2 vLLM CUDA Unlocks (`28050ef`, verified on NVIDIA RTX 3060 12 GiB CUDA + CPU):**
  - **Native `Zipf-MCKP` `lm_head` (`frank::zipf_lm_head`):** keeps Tier-0 `FP8-row` + Tier-1 `NVFP4` compressed on GPU with fused `HAS_DEST_IDX` scatter (zero full-vocab BF16 dequant, `torch.compile(fullgraph=True)` PASS, zero-sync `CUDAGraph` `0.0` diff):
    - `Muse-Glimmer-1.5-30B` (`V=202,048, H=6,656`): **`0.752 GiB` vs `2.505 GiB` BF16 (`-1.753 GiB` GPU VRAM)**, `rel_err = 0.00166` (`M=1..16`), `5.42 ms` (`M=1`).
    - `Qwen4-35B-A3B` (`V=248,320, H=2,048`): **`0.282 GiB` vs `0.947 GiB` BF16 (`-0.665 GiB` GPU VRAM)**, `rel_err = 0.00166` (`M=1..16`), `1.98 ms` (`M=1`).
  - **CUDA-Graph-Safe Fused `Mode-C 0x3600` (`frank::mode_c_moe` & `frank::mode_c_linear`, `M=0..32`):** zero CPU-GPU syncs, zero `.item()`, zero `torch.unique`, bounds-checked `expert_map`, zero-sync `CUDAGraph` `0.0` diff (`rel_err = 0.00165–0.00172` vs `dequantize_mode_c()`); on RTX 3060 (`E=16, H=2048, I=512, top_k=8`), `n16=44` MoE = `394.6 µs` (`M=1`), `n16=48` MoE = `300.5 µs` / dense `[4096×2048]` = `94.5 µs`.
  - **Pinned-Host `12 GB` / `8 GB` Residency (`FrankMoECache` & `FRANK_CPU_OFFLOAD_LAYERS`):** `_apply`-safe against `.to("cuda")` / `.to_empty(device="cuda")`, **`0 B` permanent GPU VRAM** for cold experts / offloaded layers, and exact **`0.0` diff** vs all-GPU across `NVFP4`, `FP8`, `MXFP4`, `Mode-C`, and BF16 SVD compensators.
- **Built-in vLLM CUDA Marlin PTX speedup over portable Triton (`[6656×6656]` Muse-30B MLP shape, Law-6 `M=1..16` max diff = `0.0`):**
  - `NVFP4 (G=16)`: **`212 → 82 µs` (`2.59×`)** at `M=1`, **`197 → 86 µs` (`2.30×`)** at `M=16`.
  - `MXFP4 + H_32 (G=32)`: **`183 → 94 µs` (`1.94×`)** at `M=1`, **`192 → 94 µs` (`2.04×`)** at `M=16`.
  - `INT4-G128/64/32 (uint4b8)`: **`104 → 76 µs` (`1.37×`)** at `M=1`, **`113 → 76 µs` (`1.49×`)** at `M=8`.
  - `FP8-row (E4M3)`: **`161 → 147 µs` (`1.10×`)** at `M=8`, **`147 → 143 µs` (`1.03×`)** at `M=16`.
- **Portable Triton `M=1..32+` fallback on Colab L4 (`sm_89`, zero host syncs):**
  - `MLP Up [19968×6656]`: `INT4` `357–372 µs` (`2.80–2.99×` vs cuBLAS BF16), `NVFP4` `398–538 µs` (`1.99–2.65×` across `M=1..16`; `398–408 µs` at `M=1/16`).
  - `MLP Down [6656×19968]`: `INT4` `377–380 µs` (`2.73–2.88×`), `NVFP4` `454–562 µs` (`1.91–2.26×` across `M=1..16`; `454–519 µs` at `M=1/16`).
  - `Attn Q/O`: `FP8-row`/`NVFP4`/`INT4` `51–84 µs` (`2.58–3.93×`), `MXFP6 H_32` `91–135 µs` (`1.59–2.21×`).
- **Co-designed `ManifoldKV v5` on real `Muse-Glimmer-1.5-30B` activations (`6` layers `[0, 3, 15, 27, 39, 51]`, `Hq=32, Hkv=2, D=128, seq=1600`):**
  - `ManifoldKV v5` (`manifold_4b_s4d2b`, `4.0×` compression) achieves **`0.0532` mean attention rel-L2 (`0.9974` cosine similarity)** — **`4.66×` lower attention error than `KIVI-2b`** (`0.2482`, `0.9672` cosine) vs `FP8 KV` (`0.0055`, `2.0×`).

---

### 5. Six Non-Composition Laws Firewall

| Law | Enforced Invariant ([`frank/laws.py`](frank/laws.py)) | Failure Mode Prevented |
| :---: | :--- | :--- |
| **L1** | No global / `H_32` rotation into `G=16` NVFP4 (`U=I` in `Mode-N`, `H_32` in `G=32` `Mode-M`) | Outlier smearing across `G=16 UE4M3` (**measured on Muse-30B: `+15.1%` KL, `+22.3%` CVaR 1%, `+49%` cflip, `3.03×` ΔPPL**) |
| **L2** | No stateful trellis / `Mode-C 0x3600` before native FP4/FP8 MMA or `M >= 32` | Register-unpack stalls starving Tensor Core MMA |
| **L3** | No uncoupled SmoothQuant into `E2M1` (joint CD folded into RMSNorm + monotonic SVD guards) | Weight outliers shoved onto the coarse `E2M1 [4, 6]` cliff |
| **L4** | Bit-exact shared `s_global` across fused `QKV`, `GateUp`, `GDN in_proj_qkvz` | Scale corruption when vLLM fuses projections along `dim=0` |
| **L5** | Floors: `FP32` routers/norms, strict `BF16` QSA/PLE/`ssm_beta_alpha`, `>=FP8` spine/drafters | 80K indexer saturation, router flips, GDN & mHC collapse (**measured on Qwen4-35B: `3.15×` KL, `5.29×` cflip**) |
| **L6** | Bit-exact `0.0` diff across `M=1` decode and `M=2..16` verify (unified FP32 acc, `use_atomic_add=False`) | Silent speculative-decoding rejection spikes |

---

## Method Details & `FRK1` Container Architecture

1. **Four Strictly Partitioned Precision Lanes:**
   - **Mode-N (`frank/mode_n.py`):** Blackwell-native `NVFP4` (`E2M1`, `G=16` `UE4M3`, $U=I$, `4/6` scale choice, `±2 ULP` `ScaleSearch`, `QUASAR` `ct_divisor_snap`) and `INT4` (`uint4b8`, `G ∈ {32, 64, 128}`). Paired on dense MLP layers with **closed-form X-weighted BF16 SVD residual compensators** (`frank/compensator.py`): computes randomized `svd_lowrank` of `(W - W_q) * diag(s_k)` with an adversarial `0.25 * median(x_rms)` floor (preventing unactivated calibration channels from exploding on held-out prompts) and strict Law-3 monotonic + Frobenius overfit guards.
   - **Mode-M (`frank/mode_m.py`):** OCP MX v1.1 `MXFP4` (`4.25 bpw`) and `MXFP6-E3M2` (`6.25 bpw`) with strictly block-local 5-stage `H_32` Walsh–Hadamard transforms aligned 1:1 to `G=32` `UE8M0` blocks (`0 B` sign storage via PRNG seed) + `Midmax` exponent refinement.
   - **Mode-C (`frank/mode_c.py`):** `KroQ`-style `0x3600` 4 KiB-aligned slabs (`2.75–3.00 bpw`), strictly gated by Law 2 to `M < 32` (`is_local_b1_tier`) cold/interior MoE experts (`n16=44`) and opt-in `--preset compact` interior dense MLPs (`n16=48` paired with BF16 SVD compensators) — never shared experts, never Layer-0 MoE, never attention/edge spine.
   - **Vocab, Engram/PLE & Protected Spine (`frank/zipf_mckp.py`, `frank/hf_quantize.py`):** `Zipf-MCKP` tiered `lm_head` (pinning UniSpec hot vocab IDs to `FP8`), non-Zipf $x^2$-weighted `GateRQ` 4-bit for Engram/PLE tables (host-mmap eligible), and strict `FP32`/`BF16`/`FP8` floors for routers, QSA indexers, GDN, and mHC mixers.
2. **Aligned SHA-256 `FRK1` Container & Zero-Double-Quant Streaming Loader (`frank/container.py`, `frank/vllm_quant.py`):**
   - Stores every packed tensor, scale, and optional low-rank compensator (`{mod}.frank_comp`) in one 128 B / 4 KiB-aligned binary container with a JSON header, SHA-256 digest, and embedded `frank_manifest.json` laws audit.
   - `FrankModelLoader` (`--load-format frank`) streams random-access records layer-by-layer directly onto GPU, fuses `qkv_proj` / `gate_up_proj` weights and block-diagonalizes fused compensators (`A_gu = cat(A_g, A_u)`, `B_gu = block_diag(B_g, B_u)`), and repacks each layer immediately into stock vLLM CUDA **Marlin PTX** before moving to the next layer (avoiding end-of-load VRAM spikes).
3. **Adversarial & Multi-Turn Evaluation Discipline (`frank/eval_agentic.py`):**
   - Evaluates against an exact `O(1 layer)` BF16 teacher on 6 held-out domains + 100-turn agentic trajectories, reporting mean/median/p99 KL, mean TV, worst-1% tail **CVaR 1%**, confident token flips (`≥1 nat` and `≥2 nat`), Voronoi **LDD**, Top-1/Top-5 agreement, and ΔPPL — because perplexity alone misses long-horizon tool-call and reasoning drift.

---

## Frank's Parts (Credits & Anatomy)

Every organ in Frank comes from real systems or math work from the late-2026 quantization wave:

| Organ / Primitive in Frank | Upstream Source & Creators | Where It Lives |
| :--- | :--- | :--- |
| **NVFP4 `E2M1` + `UE4M3`** | **NVIDIA** (Blackwell `NVFP4` / `ModelOpt`) | [`frank/mode_n.py`](frank/mode_n.py) |
| **Four Over Six (`4/6`) scaling** | **Four Over Six** (`arXiv:2512.02010`) | [`frank/mode_n.py`](frank/mode_n.py) |
| **`±2 ULP` block scale search** | **ScaleSearch** (`arXiv:2605.12464`, MLSys 2026) | [`frank/mode_n.py`](frank/mode_n.py) |
| **CT-optimal divisor snapping** | **QUASAR** — Vincent Counathe ([`quasar-qat`](https://github.com/vincentcounathe/quasar-qat), `arXiv:2608.13966`) | [`frank/mode_n.py`](frank/mode_n.py) |
| **OCP MXFP4/6 + `Midmax` + `H_32`** | **OCP MX v1.1** + **MR-GPTQ / QuTLASS** (`arXiv:2509.23202`) + `arXiv:2611.32873` | [`frank/mode_m.py`](frank/mode_m.py) |
| **CUDA Marlin PTX serving dispatch** | **Marlin** / **vLLM** (`marlin_utils_fp4`, `marlin_utils_fp8`, `gptq_marlin_repack`) | [`frank/vllm_quant.py`](frank/vllm_quant.py) |
| **`0x3600` slabs, `Zipf-MCKP`, `R141`** | **KroQ / `xe-serve`** — Sergio ([`SergiioB/kroq`](https://github.com/SergiioB/kroq), [`xe-serve`](https://github.com/SergiioB/xe-serve)) | [`mode_c.py`](frank/mode_c.py), [`zipf_mckp.py`](frank/zipf_mckp.py), [`laws.py`](frank/laws.py) |
| **Trellis baseline & Output-Fisher $D_G$** | **ExLlamaV3** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) + **EXL3-KFC / KronQ** — `spiritbuun` (`arXiv:2607.07964`, `2608.06291`) | [`mode_n.py`](frank/mode_n.py), [`calibrate.py`](frank/calibrate.py) |
| **Low-rank BF16 SVD & nonlinear compensator** | **kaiPTQ / kaiLLM** — Benjamin Marie ([`the-kaitchup/kaiLLM`](https://github.com/the-kaitchup/kaiLLM), [KIndex](https://kindex.kaitchup.com/)) + **SVDQuant** | [`frank/compensator.py`](frank/compensator.py) |
| **`+0 B` monotonic flip-refinement** | **MACaQ / oMLX** — Jundot ([`jundot/omlx`](https://github.com/jundot/omlx), `arXiv:2611.10649`) | [`frank/calibrate.py`](frank/calibrate.py) |
| **Schur Replay, GPTAQ & Ridge Qronos** | **Schur Replay** (`2609.36654`), **GPTAQ** (`2504.02692`), **Qronos** (`2505.11695`) | [`frank/calibrate.py`](frank/calibrate.py) |
| **Cold-MoE synthetic router calibration** | **FEED** (`arXiv:2612.29854`) | [`frank/calibrate.py`](frank/calibrate.py) |
| **Damped assistant-only `+0 B` KL polish** | **EXLR8** & **Unsloth Dynamic 3.5** (Unsloth) | [`calibrate.py`](frank/calibrate.py), [`hf_quantize.py`](frank/hf_quantize.py) |
| **Non-Zipf Engram / PLE 4-bit memory** | **GateRQ** (`arXiv:2610.35985`) | [`frank/hf_quantize.py`](frank/hf_quantize.py) |
| **Dense/MoE A8 guards & `f64` Hessian** | **dokidoki-humming** & **FITQ 2.0** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) | [`laws.py`](frank/laws.py), [`calibrate.py`](frank/calibrate.py) |
| **Tail-risk & Voronoi LDD evaluation** | **OptiQ** — Ivan K ([`srose69/optiq`](https://github.com/srose69/optiq)) + **SLQ** (`2605.02404`) + **Ivan Fioravanti** (`ICE5`) | [`frank/eval_agentic.py`](frank/eval_agentic.py) |
| **KV rotation absorb & spec-verify lock** | **ManifoldKV v5** ([`riceharvest/manifold-kv`](https://github.com/riceharvest/manifold-kv)) & **UniSpec v2** ([`riceharvest/unispec`](https://github.com/riceharvest/unispec)) | [`codesign.py`](frank/codesign.py), [`kernels.py`](frank/kernels.py) |

---

## Running Tests & Reproducing Figures

```bash
# 1. Automated firewall, container, kernel, streaming, SVD compensator, quant-speed, downward ladder, and Stage 2 vLLM tests
pytest -q tests/test_frank.py tests/test_frank_prod.py tests/test_quant_speed.py tests/test_vram_ladder.py

# 2. Regenerate publication & public competitor showcase figures from verified JSON receipts
python scripts/make_figures.py
python scripts/make_muse_showcase.py
python scripts/make_qwen4_showcase.py
python scripts/make_qwen4_microbench_graphic.py
```

---

## Repository Layout

```text
frank/
├── frank/
│   ├── laws.py          # 6 Non-Composition Laws firewall & R141 prefill/verify guards
│   ├── container.py     # FRK1 SHA-256 aligned binary container & async O(1 layer) streaming writer/reader
│   ├── mode_n.py        # Vectorized Mode-N NVFP4 (4/6 + ScaleSearch + QUASAR) & INT4 (uint4b8)
│   ├── mode_m.py        # Vectorized Mode-M OCP MXFP4 / MXFP6-E3M2 with block-local H_32 & Midmax
│   ├── mode_c.py        # Mode-C 0x3600 4 KiB slabs (Law-2 gated M < 32)
│   ├── quant_triton.py  # Fused Triton quantization kernels for fast GPU packing
│   ├── compensator.py   # Closed-form X-weighted BF16 SVD & nonlinear kaiPTQ residual compensators
│   ├── zipf_mckp.py     # Tiered Zipf-MCKP lm_head with UniSpec hot-vocab pinning
│   ├── calibrate.py     # f64 Woodbury Schur Replay, GPTAQ, guarded Qronos, FEED, MACaQ, EXLR8 polish
│   ├── codesign.py      # Offline RoPE-free ManifoldKV R_v / MLA latent rotation absorption
│   ├── kernels.py       # Zero-sync Triton M=1..32+ kernels, fused Zipf scatter, Mode-C MoE/dense & Law-6 spec_verify
│   ├── hf_quantize.py   # O(1 layer) safetensors streaming quantizer, --calib-cache, compact/multi-tier & GateRQ PLE
│   ├── vram_ladder.py   # Strictly downward-only quant ladder (nl/ ceiling) & 5-Bracket Serve Matrix (32GB+..8GB)
│   ├── hf_loader.py     # In-process FrankLinear / ZipfMCKPLMHead PyTorch loader
│   ├── vllm_quant.py    # Zero-fork stock vLLM V1 plugin: Marlin PTX, native Zipf lm_head, Mode-C, MoE cache & CPU offload
│   ├── eval_agentic.py  # 6-domain + 100-turn tail-risk (KL, TV, CVaR 1%, cflip, LDD, ΔPPL) harness
│   └── cli.py           # `frank quantize / ladder / ladder-build / inspect` and `frank-serve` CLIs
├── scripts/
│   ├── make_figures.py                  # Reproduces figs/fig0..3 directly from verified 30B/35B JSON receipts
│   ├── make_muse_showcase.py            # Reproduces figs/fig_muse_30b_showcase.png
│   ├── make_qwen4_showcase.py           # Reproduces figs/fig_qwen4_35b_showcase.png
│   ├── make_qwen4_microbench_graphic.py # Reproduces figs/fig_qwen4_35b_microbenches_vs_parts.png
│   ├── bench_quant_speed.py             # 17-stage GPU quantization speed & peak-VRAM profiler (XPU/CUDA)
│   ├── bench_quantsep_2m.py             # Non-saturated QuantSep-2m B70 xe-serve H2H harness for Qwen4 (--kv-quant bf16)
│   ├── bench_muse_quantsep_2m.py        # Non-saturated QuantSep-2m B70 xe-serve H2H harness for Muse-30B (--kv-quant bf16)
│   └── bench_xe_serve_qwen4_h2h.py      # 53-task native B70 xe-serve H2H microbench (Frank vs XeBit)
├── results/             # Verified L4, B70 Qwen4/Muse QuantSep-2m, B70 H2H, and XPU/CUDA quant-speed JSON receipts
├── figs/                # fig0..3 + fig_muse_30b_showcase.png, fig_qwen4_35b_showcase.png, fig_qwen4_35b_microbenches_vs_parts.png
└── tests/               # test_frank.py, test_frank_prod.py, test_quant_speed.py, test_vram_ladder.py (100+ passing tests)
```

---

## Citation

```bibtex
@misc{albers2026frank,
  title  = {Frank (FRK1): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall for Long-Horizon Agentic Serving},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/frank}
}
```
