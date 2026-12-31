# Frank (`FRK1`): Frankenstein's Monster of Late-2026 Weight Quantization

[![License](https://img.shields.io/badge/License-Apache%202.0-0B4F8A.svg)](LICENSE)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0E8A72.svg)](frank/container.py)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-C53030.svg)](frank/laws.py)
[![vLLM Plugin](https://img.shields.io/badge/vLLM-Stock%20V1%20FULL%20CG-5A4FCF.svg)](frank/vllm_quant.py)

**Frank** is Frankenstein's monster stitching together every real, non-slop quantization primitive from late 2026 — **a meme that actually tries**.

Hardware-native FP4 formats (`NVFP4`, `MXFP4`) keep falling off cliffs on real 30B–35B checkpoints when applied uniformly or composed illegally (rotating weights into `G=16`, uncoupled SmoothQuant into `E2M1`, or quantizing sensitive attention/spine tensors). **Frank** puts each proven primitive strictly in its legal lane inside one aligned SHA-256 **`FRK1`** container, blocks illegal combinations at build time with a **6-Law Non-Composition Firewall**, quantizes 30B+ checkpoints in **`O(1 layer)` streaming VRAM (`< 10 GB`)**, and serves directly in **stock `vLLM 0.36.0` V1 with FULL CUDA graphs** on a single 24 GB GPU where Stock BF16 OOMs.

On **`meta-models/Muse-Glimmer-1.5-30B`** (exact `O(1 layer)` BF16 teacher on Colab NVIDIA L4), **`Frank near-lossless`** (`15.73 GB no_emb`, `5.00 bpw`) cuts 6-domain KL **`1.75×` below KIndex `AWQ-W4A16`** (`11.34` vs `19.80 mnat`) and **`1.37×` below `RTN NVFP4`** (`15.56 mnat`), hits **`97.07%` Top-1 (`100.0%` Top-5)** with **`0.000%` confident flips**, and holds **`0.81 mnat` (`99.75%` Top-1, `0.000%` cflip)** across a 100-turn agentic trajectory.

<p align="center">
  <img src="figs/fig1_hero_overview.png" alt="Frank FRK1 Precision Routing, Muse-Glimmer-1.5-30B 6-Domain Quality, and Live Stock vLLM 0.36.0 Serving on Single 24 GB L4" width="100%">
</p>

- **Right precision per lane:** `Mode-N` (`NVFP4 4/6` + `ScaleSearch` + `QUASAR` `ct_divisor_snap` / `INT4-G128`, $U=I$), `Mode-M` (`MXFP6`/`MXFP4` + block-local `H_32` + `Midmax`), `Mode-C` (`0x3600` 4 KiB cold-MoE slabs at $M<32$ + optional `kaiPTQ` BF16 residual), `Zipf-MCKP` `lm_head`, non-Zipf `GateRQ` Engram/PLE, and a protected `FP32/BF16/FP8` spine.
- **O(1 layer) streaming Path-B calibration:** `f64` Woodbury Schur Replay GPTAQ + ridge-prior `Qronos` (`(rhs + λW)H⁻¹`), `FEED` cold-MoE tokens, `EXL3-KFC` output-Fisher $D_G$, `MACaQ` `+0 B` flip-refinement, and damped `EXLR8` KL polish.
- **Zero-fork stock `vLLM` V1 + stack co-design:** `--quantization frank --load-format frank` (`260/260 FrankLinearMethod`, `4/4 FULL CUDA graphs`), offline `ManifoldKV v5` $R_v$ absorption, and Law-6 bit-exact `0.0` `M=1..16` `UniSpec` verify.

---

## Verified `Muse-Glimmer-1.5-30B` Quality & Live Stock `vLLM 0.36.0` Head-to-Head

Receipt JSON: [`results/colab_l4_muse_glimmer_30b_e2e.json`](results/colab_l4_muse_glimmer_30b_e2e.json). Verified on a single Colab **NVIDIA L4** (`sm_89`, `23.66 GB / 22.03 GiB`, PyTorch `2.14.1+cu130`, Triton `3.8.0`, `transformers 5.24.1`, stock `vllm 0.36.0`, `79/79` CUDA pytest green). Exact BF16 teacher (`ppl_ref = 2.5334`) across 6 held-out domains (`1,536` tok: code, math proof, JSON tools, systems arch, debug RCA, reasoning prose) + 100-turn agentic trajectory (`1,600` tok).

| Method (`meta-models/Muse-Glimmer-1.5-30B`) | `no_emb` GB (`bpw`) | Mean KL (↓) | Mean TV (↓) | CVaR 1% (↓) | Conf. Flips (≥1 nat) | Top-1 (↑) | Geomean LDD (↓) | Live L4 `vLLM` `B=1 / 4 / 8 / 16` (`tok/s`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stock BF16` (noise floor) | `50.33` (`16.00`) | `0.17 mnat` | `0.0034` | `0.0336` | `0.000%` | `99.35%` | `5.85` | **OOM** on 24 GB L4 (`55.7 GB` text) |
| `FP8` (row E4M3) | `25.16` (`8.00`) | `1.35 mnat` | `0.0100` | `0.0923` | `0.000%` | `98.57%` | `16.20` | **OOM** on 24 GB L4 (`30.5 GB` text) |
| **`Frank near-lossless`** (`FRK1`, `peak 9.99 GB`) | **`15.73` (`5.00`)** | **`11.34 mnat`** | **`0.0291`** | **`0.2696`** | **`0.000%`** | **`97.07%`** *(99.75% 100t)* | **`45.36`** | *(see balanced FRK1 below)* |
| `RTN NVFP4` ($U=I$ baseline) | `14.15` (`4.50`) | `15.56 mnat` | `0.0350` | `0.2799` | `0.158%` | `96.35%` | `52.05` | — |
| `Law-1 Violation` (`H32 → G=16 NVFP4`) | `14.15` (`4.50`) | `17.91 mnat` | `0.0364` | `0.3422` | `0.236%` | `96.35%` | `53.23` | *(blocked by `frank/laws.py`)* |
| `AWQ-W4A16` (`stelterlab`, KIndex `84.4`) | `15.77` (`4.21`) | `19.80 mnat` | `0.0393` | `0.3256` | `0.158%` | `96.75%` | `57.60` | `15.56 / 59.21 / 115.52 / 214.61` *(Marlin PTX, `304s` boot)* |
| **`Frank balanced` (`FRK1`, Path-B)** | **`14.82` (`4.71`)** | `21.05 mnat` *(2.11 100t)* | **`0.0382`** | `0.3737` | `0.315%` *(0.00% 100t)* | `95.96%` *(99.63% 100t)* | **`55.81`** | **`8.45 / 31.35 / 60.26 / 112.71`** *(pure Triton, `156s` boot, `4/4 FULL CG`)* |

> **Honest engineering notes:** (1) On `sm_89` Ada (no native FP4 Tensor Cores), `Frank`'s live `vLLM` arm runs pure portable Triton (`E2M1+UE4M3` software dequant + `MXFP6` attention, `mode=0` with `4/4 FULL_DECODE_ONLY CUDA graphs` in `2s` / `0.11 GiB`, `19.27 GiB` weights + `1.40 GiB` KV cache, `1.95×` faster boot than AWQ Marlin, `13.3×` batch scaling, 100% coherent), whereas `AWQ-W4A16` runs hand-tuned CUDA PTX `MarlinLinearKernel` with uniform 4-bit weights and Inductor fusion. (2) Ablation: zero-calibration uniform `max-compress` (`MXFP4+H32`, `13.37 GB`, `4.25 bpw`) measured `46.53 mnat`, showing why `near-lossless` lane routing (`MXFP6` attn/edge/top-down + `NVFP4` MLP + `FP8/NVFP4` `lm_head`) cuts 6-domain KL **`4.10×`** (`46.53 → 11.34 mnat`).

---

## Verified 30B-Layer `sm_89` Triton Kernels & `ManifoldKV v5` Stack

<p align="center">
  <img src="figs/fig2_kernels_and_stack.png" alt="Verified Colab L4 30B-Layer Triton Kernels vs cuBLAS BF16, 30B Tail-Risk CVaR 1%, and Real 30B ManifoldKV v5 Attention Quality" width="100%">
</p>

- **Zero-sync Triton `M=1..32+` kernels on exact `Muse-Glimmer-1.5-30B` shapes (Colab L4 `sm_89`, Law-6 `M=1..16` max diff = `0.0`):**
  - `MLP Up [19968×6656]` (`BLOCK_K=128, BLOCK_N=64`): `Frank INT4` **`357–372 µs`** (**`2.80–2.99×`** vs `1,023–1,082 µs` BF16), `Frank NVFP4` **`398–408 µs`** (**`2.57–2.65×`** at `M=1, 4, 16`).
  - `MLP Down [6656×19968]`: `Frank INT4` **`377–380 µs`** (**`2.73–2.88×`** BF16), `Frank NVFP4` **`454–519 µs`** (**`2.10–2.26×`** BF16).
  - `Attn Q [4096×6656]` & `Attn O [6656×4096]`: `FP8-row` **`64–75 µs`** (`2.68–3.37×`), `NVFP4` **`63–84 µs`** (`2.58–3.21×`), `INT4` **`51–82 µs`** (`2.63–3.93×`), `MXFP6 H_32` **`91–135 µs`** (**`1.59–2.21×`** BF16).
- **Co-designed `ManifoldKV v5` on real `Muse-Glimmer-1.5-30B` activations (`6` layers `[0, 3, 15, 27, 39, 51]`, `Hq=32, Hkv=2, D=128, seq=1600`):**
  - `ManifoldKV v5` (`manifold_4b_s4d2b`, `4.0×` compression) achieves **`0.0532` mean attention rel-L2 (`0.9974` cosine similarity)** — **`4.66×` lower attention error than `KIVI-2b`** (`0.2482`, `0.9672` cosine) vs `FP8 KV` (`0.0055`, `2.0×`).

---

## 6 Non-Composition Laws & 30B/35B KIndex Target Bar

<p align="center">
  <img src="figs/fig3_non_composition_and_kindex.png" alt="Six Non-Composition Laws Firewall Matrix with 30B Empirical Law-1 Proof and Published KIndex 30B/35B Hardware-FP4 Cliffs" width="100%">
</p>

| Law | Enforced Invariant ([`frank/laws.py`](frank/laws.py)) | Failure Mode Prevented |
| :---: | :--- | :--- |
| **L1** | No global / `H_32` rotation into `G=16` NVFP4 (`U=I` in `Mode-N`, `H_32` in `G=32` `Mode-M`) | Outlier smearing across `G=16 UE4M3` (**measured on Muse-30B: `+15.1%` KL, `+22.3%` CVaR 1%, `+49%` cflip, `3.03×` ΔPPL**) |
| **L2** | No stateful trellis / `Mode-C 0x3600` before native FP4/FP8 MMA or `M >= 32` | Register-unpack stalls starving Tensor Core MMA |
| **L3** | No uncoupled SmoothQuant into `E2M1` (joint CD folded into RMSNorm only) | Weight outliers shoved onto the coarse `E2M1 [4, 6]` cliff |
| **L4** | Bit-exact shared `s_global` across fused `QKV`, `GateUp`, `GDN in_proj_qkvz` | Scale corruption when vLLM fuses projections along `dim=0` |
| **L5** | Floors: `FP32` routers/norms, strict `BF16` QSA/PLE/`ssm_beta_alpha`, `>=FP8` spine/drafters | 80K indexer saturation, router flips, GDN & mHC collapse |
| **L6** | Bit-exact `0.0` diff across `M=1` decode and `M=2..16` verify (unified FP32 acc) | Silent speculative-decoding rejection spikes |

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
# 1. Quantize a 30B checkpoint in O(1 layer) streaming VRAM (<10 GB)
frank quantize meta-models/Muse-Glimmer-1.5-30B --out ./muse-30b-frk1 \
  --preset near-lossless --calib-mode online --streaming --max-ram-gib 16

# 2. Verify SHA-256, alignments, 6 Laws, R141 guards, and stack VRAM budget
frank inspect ./muse-30b-frk1

# 3. Serve on stock vLLM V1 (zero fork, single 24 GB GPU)
vllm serve ./muse-30b-frk1 --quantization frank --load-format frank \
  --language-model-only --max-model-len 2048 --enable-prefix-caching
```

**Presets:** `lossless-max` (`FP8` attn, `MXFP6` dense, `NVFP4` cold MoE, 100% `FP8` `lm_head`) · `near-lossless` (`MXFP6` attn + edge MLP + Fisher-top `down_proj`, `NVFP4` dense MLP, `MXFP4` cold MoE, `FP8/NVFP4` `lm_head`) · `balanced` (`MXFP6` attn, `NVFP4` dense, `Mode-C` 3.00 bpw cold MoE, `FP8/NVFP4` `lm_head`) · `max-compress` (`MXFP4` dense, `Mode-C` 2.75 bpw cold MoE).

---

## Tests, Figures & Layout

```bash
pytest tests/test_frank.py tests/test_frank_prod.py -q   # 79/79 CUDA tests green
python scripts/make_figures.py                           # regenerates figs/fig1..3 from verified 30B receipts
```

```text
frank/
├── frank/         # laws.py, container.py, mode_{n,m,c}.py, compensator.py, zipf_mckp.py,
│                  # calibrate.py, codesign.py, kernels.py, hf_{quantize,loader}.py, vllm_quant.py, eval_agentic.py, cli.py
├── scripts/       # make_figures.py (reproduces figs/fig1..3 from verified Muse-Glimmer-1.5-30B receipts)
├── results/       # colab_l4_muse_glimmer_30b_e2e.json, rtx3060_post_fix_vllm_and_kernels.json
├── figs/          # fig1_hero_overview.png, fig2_kernels_and_stack.png, fig3_non_composition_and_kindex.png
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
