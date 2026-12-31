# Frank (`FRK1`): Frankenstein's Monster of Late-2026 Weight Quantization

[![License](https://img.shields.io/badge/License-Apache%202.0-0B4F8A.svg)](LICENSE)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0E8A72.svg)](frank/container.py)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-C53030.svg)](frank/laws.py)
[![vLLM Plugin](https://img.shields.io/badge/vLLM-Stock%20V1%20FULL%20CG-5A4FCF.svg)](frank/vllm_quant.py)

**Frank** is Frankenstein's monster stitching together every real, non-slop quantization primitive from late 2026 — **a meme that actually tries**.

Hardware-native FP4 formats (`NVFP4`, `MXFP4`) keep falling off cliffs on real 30B–35B checkpoints when applied uniformly or composed illegally (global Hadamard into `G=16`, uncoupled SmoothQuant into `E2M1`, or quantizing sensitive attention/spine tensors). **Frank** puts each proven primitive strictly in its legal lane inside one aligned SHA-256 **`FRK1`** container, blocks illegal combinations at build time with a **6-Law Non-Composition Firewall**, and serves directly in **stock `vLLM` V1 with FULL CUDA graphs** (`1.08–1.15×` Stock BF16 throughput at `2.20×` smaller size; `0.97–1.06×` BF16 at `3.01×` smaller size, cutting 100-turn KL **`4.70×`** and eliminating confident flips vs naive `RTN NVFP4`).

<p align="center">
  <img src="figs/fig1_hero_overview.png" alt="Frank FRK1 Precision Routing, Post-RoPE-Fix 100-Turn Quality, and Live Stock vLLM FULL CUDA-Graph Throughput" width="100%">
</p>

- **Right precision per lane:** `Mode-N` (`NVFP4 4/6` + `ScaleSearch` + `QUASAR` `ct_divisor_snap` / `INT4-G128`, $U=I$), `Mode-M` (`MXFP4`/`MXFP6` + block-local `H_32` + `Midmax`), `Mode-C` (`0x3600` 4 KiB cold-MoE slabs at $M<32$ + optional `kaiPTQ` BF16 residual), `Zipf-MCKP` `lm_head`, non-Zipf `GateRQ` Engram/PLE, and a protected `FP32/BF16/FP8` spine.
- **Path-B calibration (`O(1 layer)` streaming):** `f64` Hadamard Hessian, `Schur Replay GPTAQ` + ridge-prior `Qronos` (`(rhs + λW)H⁻¹`), `FEED` cold-MoE tokens, `EXL3-KFC` output-Fisher $D_G$, `MACaQ` `+0 B` flip-refinement, and damped `EXLR8` assistant-only KL polish.
- **Zero-fork stock `vLLM` V1 + stack co-design:** `--quantization frank --load-format frank`, offline `ManifoldKV v5` $R_v$ absorption, and Law-6 bit-exact `0.0` `M=1..16` `UniSpec` verify.

---

## Real 30B Model Receipts (`meta-models/Muse-Glimmer-1.5-30B`, Colab L4 `sm_89`)

<p align="center">
  <img src="figs/fig4_muse30b_l4_prelim.png" alt="Muse-Glimmer-1.5-30B Colab L4 30B MLP Triton Kernels, BF16-Teacher KL Baselines, and Live vLLM AWQ-W4A16 Marlin Target" width="100%">
</p>

Receipt JSON: [`results/colab_l4_muse30b_prelim.json`](results/colab_l4_muse30b_prelim.json). Full 52-layer dense 30B (`H=6656, I=19968, Hq=32, Hkv=2, D=128, V=202,048`, `56.86 GB` BF16 `no_emb`) evaluated on NVIDIA L4 (`sm_89`, `23.66 GB` VRAM, stock `vLLM 0.36.0`).

### Exact `O(1 layer)` BF16-Teacher Quality (`1,536` tok, `ppl_ref=2.5334`) & Live `vLLM` Serving

| Method (`Muse-Glimmer-1.5-30B`) | Size (`no_emb`) | Mean KL (↓) | Mean TV (↓) | CVaR 1% (↓) | Top-1 (↑) | ΔPPL (↓) | Live `vLLM` L4 (`B=1 / 4 / 8 / 16` tok/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BF16` noise floor | `56.86 GB` | `0.17 mnat` | `0.0034` | `0.0336` | `99.35%` | `-0.040%` | OOM on 24 GB |
| `FP8-row` | `~28 GB` | `1.35 mnat` | `0.0100` | `0.0923` | `98.57%` | `-0.284%` | OOM on 24 GB |
| `RTN NVFP4` | `~15 GB` | `15.56 mnat` | `0.0350` | `0.2799` | `96.35%` | `+0.516%` | — |
| `AWQ-W4A16` (KIndex `84.4`, Marlin) | `15.77 GB` (`17.59 GiB` live) | `19.80 mnat` | `0.0393` | `0.3256` | — | `+1.374%` | `15.51 / 58.78 / 114.03 / 206.59` (`75 ms` TTFT) |
| `Frank max-compress` (`online`, 0-calib) | `13.37 GB` (`4.25 bpw`) | `46.53 mnat` | — | — | — | — | *(0-calib floor; shows Path-B need on dense 30B)* |
| **`Frank Path-B`** (Woodbury Schur) | `~15–17 GB` | *running on L4* *(single-layer `4.02×` lower MSE vs RTN NVFP4 in `2.82 s`)* | *running* | *running* | *running* | *running* | *running head-to-head vs Marlin* |

### 30B MLP Triton Kernels on NVIDIA L4 (`sm_89`, `BLOCK_K=128, BLOCK_N=64`)

| 30B Projection Shape | Batch `M` | `cuBLAS BF16` | **`Frank NVFP4`** | **`Frank INT4-G128`** |
| :--- | :---: | :---: | :---: | :---: |
| `mlp_up [19968×6656]` | `M=1` | `1,022.5 µs` | **`398.4 µs` (`2.57×`)** | **`365.6 µs` (`2.80×`)** |
| `mlp_up [19968×6656]` | `M=4` | `1,065.2 µs` | **`402.3 µs` (`2.65×`)** | **`357.0 µs` (`2.98×`)** |
| `mlp_up [19968×6656]` | `M=8` | `1,069.1 µs` | **`538.2 µs` (`1.99×`)** | **`371.9 µs` (`2.87×`)** |
| `mlp_up [19968×6656]` | `M=16` | `1,081.9 µs` | **`407.7 µs` (`2.65×`)** | **`361.9 µs` (`2.99×`)** |
| `mlp_down [6656×19968]` | `M=1` | `1,027.3 µs` | **`453.7 µs` (`2.26×`)** | **`376.9 µs` (`2.73×`)** |
| `mlp_down [6656×19968]` | `M=16` | `1,091.4 µs` | **`519.1 µs` (`2.10×`)** | — |

---

## Verified Local Serving (`Qwen3-0.6B`, RTX 3060 `sm_86`, FULL CUDA Graphs)

Receipt JSONs: [`results/rtx3060_post_fix_vllm_and_kernels.json`](results/rtx3060_post_fix_vllm_and_kernels.json) · [`results/colab_qwen3_4b_e2e.json`](results/colab_qwen3_4b_e2e.json). Verified on RTX 3060 (`sm_86`, PyTorch `2.14.0+cu130`, Triton `3.8.0`, stock `vllm 0.34.0rc1`, `11/11 FULL CUDA graphs`, 100% coherent, `79/79` CUDA pytest green).

| Method (`Qwen/Qwen3-0.6B`, 100 turns × 12 tok, BF16 ref) | Eff. bpw (`×` BF16) | Mean KL (↓) | Mean TV (↓) | CVaR 1% (↓) | Conf. Flips | Top-1 (↑) | `vLLM` `B=1` | `vLLM` `B=8` | `vLLM` `B=16` | `vLLM` `B=32` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (`FP16` floor `TV=0.0013`) | `16.00` (`1.00×`) | `0.0000` | `0.0000` | `0.0000` | `0.0%` | `100.0%` | `193.5` | `1,374.3` | `2,564.1` | `3,812.5` |
| `FP8` (row E4M3) | `8.00` (`2.00×`) | `0.0103` | `0.0364` | `0.1784` | `0.0%` | `98.0%` | — | — | — | — |
| **`Frank lossless-max`** (`online`) | **`7.26` (`2.20×`)** | **`0.0226`** | **`0.0398`** | **`0.1944`** | **`0.0%`** | **`97.0%`** *(99% w/ $R_v$)* | **`209.2`** (`1.08×`) | **`1,485.7`** (`1.08×`) | **`2,778.7`** (`1.08×`) | **`4,395.8`** (`1.15×`) |
| **`Frank near-lossless`** (Path-B `full`) | **`5.31` (`3.01×`)** | **`0.0277`** | **`0.0481`** | **`0.3482`** | **`0.0%`** | **`98.0%`** | **`188.4`** (`0.97×`) | **`1,382.2`** (`1.01×`) | **`2,542.2`** (`0.99×`) | **`4,026.2`** (`1.06×`) |
| `RTN NVFP4` (naive baseline) | `4.50` (`3.56×`) | `0.1303` | `0.1043` | `0.5646` | `3.5%` | `94.0%` | — | — | — | — |

---

## Verified `sm_86` Triton Kernels & Full-Stack Co-Design

<p align="center">
  <img src="figs/fig2_kernels_and_stack.png" alt="Verified sm_86 Triton M=1 CUDA-Graph Kernels, Live FULL-CG ManifoldKV v5 + UniSpec K=4 Stack, and Qwen3-4B 100-Turn KV Quality" width="100%">
</p>

- **Zero-sync Triton `M=1..64+` kernels (`sm_86` CG, Law-6 `M=1..16` max diff = `0.0`):** Every precision mode beats cuBLAS BF16 on `[3072×1024]` (`INT4-G128` `8.4 µs` = **`2.80×`**, `FP8-row` `15.7 µs` = **`1.50×`**, `MXFP4 H32` `16.1 µs` = **`1.46×`**, `NVFP4 G=16` `16.9 µs` = **`1.39×`**, overhauled zero-spill `MXFP6 u32` `15.8 µs` / `17.5 µs` incl. `H_32` = **`1.23–1.36×`** vs `21.5 µs` BF16) and full `[151936×1024]` `lm_head` (`ZipfMCKPLMHead` `702.5 µs` vs `986.7 µs` = **`1.40×`**).
- **Co-designed `ManifoldKV v5` + `UniSpec K=4` (`vllm 0.34.0rc1`, FULL CUDA graphs):**
  - `ManifoldKV v5 P=16` (`7 FULL CGs`, `70,768` KV tok / `34.55×` conc in `1.48 GiB`): **`130.8 / 451.4 / 1,257.8 / 1,825.0 tok/s`** at `B=1, 4, 16, 32` (**`10.0–13.8×`** over pre-fix eager).
  - `ManifoldKV v5 P=16 + UniSpec K=4` (`21 FULL CGs UNIFORM_BATCH`): **`329.7 tok/s`** at `B=4` (**`45.3×`** vs pre-fix `7.28 tok/s`), **`791.4 tok/s`** at `B=16`.
  - `Qwen/Qwen3-4B` 100-turn `B=4` KV (Colab T4): `ManifoldKV v5` hits **`4.11×`** compression (`248.3 MB`), **`99.75%`** top-1 (tying FP8 KV at `2.09×` smaller footprint), **`0.00%`** cflip, and **`LDD = 2.307`** (`2.31×` better than `KIVI-2b`'s `5.337`).

---

## 6 Non-Composition Laws & 30B/35B KIndex Target Bar

<p align="center">
  <img src="figs/fig3_non_composition_and_kindex.png" alt="Six Non-Composition Laws Firewall Matrix and Published KIndex 30B/35B Hardware-FP4 Cliffs" width="100%">
</p>

| Law | Enforced Invariant ([`frank/laws.py`](frank/laws.py)) | Failure Mode Prevented |
| :---: | :--- | :--- |
| **L1** | No global Hadamard into `G=16` NVFP4 (`H_32` in `Mode-M` or RoPE-free absorb only) | Outlier smearing across `G=16 UE4M3`; RoPE non-commutation |
| **L2** | No stateful trellis / `Mode-C 0x3600` before native FP4/FP8 MMA or `M >= 32` | Register-unpack stalls starving Tensor Core MMA |
| **L3** | No uncoupled SmoothQuant into `E2M1` (joint CD folded into RMSNorm only) | Weight outliers shoved onto the coarse `E2M1 [4, 6]` cliff |
| **L4** | Bit-exact shared `s_global` across fused `QKV`, `GateUp`, `GDN in_proj_qkvz` | Scale corruption when vLLM fuses projections along `dim=0` |
| **L5** | Floors: `FP32` routers/norms, strict `BF16` QSA/PLE/`ssm_beta_alpha`, `>=FP8` spine/drafters | 80K indexer saturation, router flips, GDN & HC collapse |
| **L6** | Bit-exact `0.0` diff across `M=1` decode and `M=2..16` verify (unified FP32 acc) | Silent speculative-decoding rejection spikes |

> See [Real 30B Model Receipts](#real-30b-model-receipts-meta-modelsmuse-glimmer-15-30b-colab-l4-sm_89) above for live Colab L4 `Muse-Glimmer-1.5-30B` baselines, 30B kernel speeds, and active Path-B + vLLM head-to-head status.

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
| **`0x3600` slabs, `Zipf-MCKP`, `R141`** | **KroQ / `xe-serve`** — Sergio ([`SergiioB/kroq`](https://github.com/SergiioB/kroq), [`xe-serve`](https://github.com/SergiioB/xe-serve)) | [`mode_c.py`](frank/mode_c.py), [`zipf_mckp.py`](frank/zipf_mckp.py), [`laws.py`](frank/laws.py) |
| **Trellis baseline & Output-Fisher $D_G$** | **ExLlamaV3** ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) + **EXL3-KFC / KronQ** — `spiritbuun` (`arXiv:2607.07964`, `2608.06291`) | [`mode_n.py`](frank/mode_n.py), [`calibrate.py`](frank/calibrate.py) |
| **Low-rank nonlinear BF16 compensator** | **kaiPTQ / kaiLLM** — Benjamin Marie ([`the-kaitchup/kaiLLM`](https://github.com/the-kaitchup/kaiLLM), [KIndex](https://kindex.kaitchup.com/)) | [`frank/compensator.py`](frank/compensator.py) |
| **`+0 B` monotonic flip-refinement** | **MACaQ / oMLX** — Jundot ([`jundot/omlx`](https://github.com/jundot/omlx), `arXiv:2611.10649`) | [`frank/calibrate.py`](frank/calibrate.py) |
| **Schur Replay, GPTAQ & Ridge Qronos** | **Schur Replay** (`2609.36654`), **GPTAQ** (`2504.02692`), **Qronos** (`2505.11695`) | [`frank/calibrate.py`](frank/calibrate.py) |
| **Cold-MoE synthetic router calibration** | **FEED** (`arXiv:2612.29854`) | [`frank/calibrate.py`](frank/calibrate.py) |
| **Damped assistant-only `+0 B` KL polish** | **EXLR8** & **Unsloth Dynamic 3.5** (Unsloth) | [`calibrate.py`](frank/calibrate.py), [`hf_quantize.py`](frank/hf_quantize.py) |
| **Non-Zipf Engram / PLE 4-bit memory** | **GateRQ** (`arXiv:2610.35985`) | [`frank/hf_quantize.py`](frank/hf_quantize.py) |
| **Dense/MoE A8 guards & `f64` Hessian** | **dokidoki-humming** & **FITQ 2.0** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) | [`laws.py`](frank/laws.py), [`calibrate.py`](frank/calibrate.py) |
| **Tail-risk & Voronoi LDD evaluation** | **OptiQ** — Ivan K ([`srose69/optiq`](https://github.com/srose69/optiq)) + **SLQ** (`2605.02404`) + **Ivan Fioravanti** (`ICE5`) | [`frank/eval_agentic.py`](frank/eval_agentic.py) |
| **KV rotation absorb & spec-verify lock** | **ManifoldKV v5** ([`riceharvest/manifold-kv`](https://github.com/riceharvest/manifold-kv)) & **UniSpec v2** ([`riceharvest/unispec`](https://github.com/riceharvest/unispec)) | [`codesign.py`](frank/codesign.py), [`kernels.py`](frank/kernels.py) |

---

## Install & Quickstart

```bash
pip install -e ".[hf,triton,vllm]"      # full quantizer + Triton kernels + stock vLLM V1 plugin
```

```bash
# 1. Quantize (use --streaming --max-ram-gib 16 for 30B–70B checkpoints in O(1 layer) RAM)
frank quantize Qwen/Qwen3-4B --out ./qwen3-4b-frk1 \
  --preset near-lossless --calib-mode full --calib-data ./agent_traces.jsonl \
  --streaming --max-ram-gib 16 --absorb-manifold-kv

# 2. Verify SHA-256, alignments, 6 Laws, R141 guards, and stack VRAM budget
frank inspect ./qwen3-4b-frk1

# 3. Serve on stock vLLM V1 (zero fork)
frank-serve ./qwen3-4b-frk1 --profile agent-parallel-longctx
# or directly:
vllm serve ./qwen3-4b-frk1 --quantization frank --load-format frank \
  --kv-cache-dtype manifold_4b_s4d2b --enable-prefix-caching
```

**Presets:** `lossless-max` (`FP8` attn, `MXFP6` dense, `NVFP4` cold MoE, 100% `FP8` `lm_head`) · `near-lossless` (`MXFP6` attn + critical `down_proj`, `NVFP4` dense, `MXFP4` cold MoE, Tier-0/1 `lm_head`, Path-B `full`) · `balanced` (`MXFP6` attn, `NVFP4` dense, `Mode-C` 3.00 bpw cold MoE) · `max-compress` (`MXFP4` dense, `Mode-C` 2.75 bpw cold MoE).

---

## Tests, Figures & Layout

```bash
pytest tests/test_frank.py tests/test_frank_prod.py -q   # 79/79 CUDA tests green
python scripts/make_figures.py                           # regenerates figs/fig1..3 from results/*.json
```

```text
frank/
├── frank/         # laws.py, container.py, mode_{n,m,c}.py, compensator.py, zipf_mckp.py,
│                  # calibrate.py, codesign.py, kernels.py, hf_{quantize,loader}.py, vllm_quant.py, eval_agentic.py, cli.py
├── scripts/       # make_figures.py (reproduces figs/fig1..4 from verified receipts)
├── results/       # colab_l4_muse30b_prelim.json, rtx3060_post_fix_vllm_and_kernels.json, colab_qwen3_4b_e2e.json
├── figs/          # fig1_hero_overview.png, fig2_kernels_and_stack.png, fig3_non_composition_and_kindex.png, fig4_muse30b_l4_prelim.png
└── tests/         # test_frank.py, test_frank_prod.py (79 unit, adversarial, streaming & CG tests)
```

## Citation

```bibtex
@misc{albers2026frank,
  title  = {Frank (FRK1): Multi-Regime Weight Quantization with a Six-Law Non-Composition Firewall for Long-Horizon Agentic Serving},
  author = {Dario Albers},
  year   = {2026},
  url    = {https://github.com/riceharvest/frank}
}
```
