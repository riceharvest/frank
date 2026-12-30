# Frank (`FRK1`): Frankenstein's Monster of Late-2026 Weight Quantization

[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Container](https://img.shields.io/badge/Container-FRK1%20SHA--256-0072B2.svg)](frank/container.py)
[![Firewall](https://img.shields.io/badge/Firewall-6%20Non--Composition%20Laws-b31b1b.svg)](frank/laws.py)
[![vLLM Plugin](https://img.shields.io/badge/vLLM-Out--of--Tree%20V1%20Plugin-009E73.svg)](frank/vllm_quant.py)
[![Co-Design](https://img.shields.io/badge/Stack-ManifoldKV%20v5%20%2B%20UniSpec%20v2-6f42c1.svg)](frank/codesign.py)

**Frank** is literally what the name says: **Frankenstein's Monster of late-2026 weight quantization**.

Late 2026 produced dozens of weight-quantization formats, benchmarks, and rebranded GGUF/MLX recipes — half of them slop, and the other half each discovering one genuinely orthogonal primitive that nobody else composed cleanly (or worse, composed *illegally*, like slamming global Hadamard rotations into `G=16` NVFP4 microblocks or uncoupled SmoothQuant into the `E2M1 [4, 6]` cliff). **Frank** rips out every empirically proven, non-overlapping idea from that wave, rejects the rest, stitches the survivors into a single hardware-native **`FRK1`** binary container (`G=16 ⊂ G=32`, 128 B / 4 KiB aligned, streaming SHA-256), and bolts a **6-Law Non-Composition Firewall** (`frank/laws.py`) in front of the compiler so illegal combinations fail fast at build time instead of silently collapsing at turn 80.

What is stitched inside `FRK1` — and why each piece stays in its lane:
- **Hot/Dense Native FP4 & INT4 (`Mode-N`):** `NVFP4` `4/6` scaling + `ScaleSearch` + `QUASAR` `ct_divisor_snap` (exact FP32 `1/s_global` round-trip) + `INT4-G128` (`uint4b8`) with $U_g = I$ (zero online rotation ahead of Blackwell FP4 MMA / Ampere W4A16).
- **Rotated Mid-Precision (`Mode-M`):** `MXFP4` / `MXFP6` (`G=32 UE8M0`) paired strictly 1:1 with GPU-native block-local `H_32` + `Midmax` (attention & critical `down_proj` layers).
- **Cold-MoE Register-Unpack Slabs (`Mode-C`):** `KroQ` / `EXL3`-style `0x3600` 4 KiB slabs (`2.75–3.00 bpw`), strictly gated to cold MoE experts at $M < 32$, plus optional **`kaiPTQ`** low-rank nonlinear BF16 residual compensators ($y \leftarrow y + B\,\mathrm{SiLU}(A h)$, `<0.02 bpw`).
- **Path-B Calibration Pipeline:** `O(1 layer)` safetensors shard streaming (`quantize_hf_model_streaming` for 30B–70B checkpoints in `<4 GB` RAM), calibration-walk parity self-check (`max_abs=0.0`), `f64` Hadamard Hessian, **`Schur Replay` + `GPTAQ` + Ridge-Prior `Qronos`** (`(rhs + λW)H⁻¹` so `null(X_cal)` is never annihilated when $T < K$), **`FEED`** synthetic router-difference tokens for cold experts, **`EXL3-KFC`** output-Fisher $D_G$ ranking, **`MACaQ`** `+0 B` monotonic Hessian flip-refinement ($H + 3\,\mathrm{diag}(H)$), and **`EXLR8`** damped (`0.6×`) assistant-only `+0 B` Forward-KL scale/norm polish.
- **Vocab & Conditional Memory:** 3-tier **`Zipf-MCKP`** `lm_head` + zero-sync tied Triton `embed_tokens` lookup (with `UniSpec` hot IDs pinned to Tier-0 FP8), and **`GateRQ`** non-Zipf signed-scale 4-bit policy for Engram/PLE tables (never Zipf-tiered, since Engram gates amplify rare long-tail entities).
- **Anti-Slop Evaluation & Full-Stack Co-Design:** `optiq`-style bounded `TV` + `CVaR 10%/1%` + `Answer nats` + pruned pre-`lm_head` Voronoi `LDD` + `EAR@100` + premature `"NO SOLUTION"` surrender checks; offline **`ManifoldKV v5`** $R_v$ absorption into `W_V`/`W_O` (deleting 2 online rotation GEMMs/layer); and **`UniSpec v2`** Law-6 bit-exact `0.0`-diff `M=1..16` speculative verify inside stock `vLLM` V1 (`--quantization frank --load-format frank`, zero fork, zero double-quantization).

---

## Frank's Parts (Credits & Anatomy)

Every organ in Frank comes from someone who did real systems or math work during the late-2026 quantization wave. Credit where credit is due:

| Organ / Primitive in Frank | Upstream Source & Creators | What Frank Takes (and Where It Lives) |
| :--- | :--- | :--- |
| **NVFP4 `E2M1` + `UE4M3` microblocks** | **NVIDIA** (Blackwell `NVFP4` / `ModelOpt`) | Stock `G=16` microblock format + shared FP32 `s_global` ([`frank/mode_n.py`](frank/mode_n.py)) |
| **Four Over Six (`4/6`) scaling** | **Four Over Six** (`arXiv:2512.02010`) | Per-block `max=4` vs `max=6` E2M1 grid selection ([`frank/mode_n.py`](frank/mode_n.py)) |
| **`±2 ULP` block scale search** | **ScaleSearch** (`arXiv:2605.12464`, MLSys 2026) | Offline UE4M3 block-scale neighborhood search ([`frank/mode_n.py`](frank/mode_n.py)) |
| **CT-optimal divisor snapping** | **QUASAR** — Vincent Counathe ([`vincentcounathe/quasar-qat`](https://github.com/vincentcounathe/quasar-qat), `arXiv:2608.13966`) | `ct_divisor_snap` exact FP32 `1/s_global` grid snapping (`+0 B`, [`frank/mode_n.py`](frank/mode_n.py)) |
| **OCP MXFP4 / MXFP6 + `Midmax` + `H_32`** | **OCP Microscaling v1.1** + **MR-GPTQ / QuTLASS** (`arXiv:2509.23202`, ICLR 2026) + **Composability Study** (`arXiv:2611.32873`) | `G=32 UE8M0` `MXFP4`/`MXFP6` paired strictly 1:1 with GPU-native block-local `H_32` + `Midmax` scales ([`frank/mode_m.py`](frank/mode_m.py)) |
| **`0x3600` 4 KiB cold slabs, `Zipf-MCKP`, `R141`** | **KroQ / `xe-serve`** — Sergio ([`SergiioB/kroq`](https://github.com/SergiioB/kroq), [`SergiioB/xe-serve`](https://github.com/SergiioB/xe-serve)) | `Mode-C` zero-SLM `0x3600` 4 KiB cold-MoE slabs, 3-tier `Zipf-MCKP` `lm_head`, and `R141` `g128` + exact-FP16 `in_scales` guard ([`frank/mode_c.py`](frank/mode_c.py), [`frank/zipf_mckp.py`](frank/zipf_mckp.py), [`frank/laws.py`](frank/laws.py)) |
| **Trellis baseline & Output-Fisher $D_G$** | **ExLlamaV3** — turboderp ([`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3)) + **EXL3-KFC / KronQ** — `spiritbuun` / `Buun` (`arXiv:2607.07964`, `arXiv:2608.06291`) | Diagonal output-Fisher weighting $D_G = \mathrm{diag}(\mathbb{E}[g_i^2])$ across `Mode-N`/`Mode-M`/calibration (`+0 B`, [`frank/mode_n.py`](frank/mode_n.py), [`frank/calibrate.py`](frank/calibrate.py)) |
| **Low-rank nonlinear BF16 MoE compensator** | **kaiPTQ / kaiLLM** — Benjamin Marie / The Kaitchup ([`the-kaitchup/kaiLLM`](https://github.com/the-kaitchup/kaiLLM), [KIndex](https://kindex.kaitchup.com/)) | Optional `y += B_L silu(A_L h)` BF16 residual compensator (`<0.02 bpw`) orthogonal to stock MMA + KIndex empirical W4A16/W4A8 & attention-elevation rules ([`frank/compensator.py`](frank/compensator.py)) |
| **`+0 B` monotonic Hessian flip-refinement** | **MACaQ / oMLX (`oQ3e`/`oQ4h`)** — Jundot ([`jundot/omlx`](https://github.com/jundot/omlx), `arXiv:2611.10649`) | `H + 3 diag(H)` accept-only neighbor-code flips + mandatory calibration-walk forward-parity self-check ([`frank/calibrate.py`](frank/calibrate.py)) |
| **Schur Replay, GPTAQ & Ridge-Prior Qronos** | **Schur Replay** (`arXiv:2609.36654`), **GPTAQ** (`arXiv:2504.02692`), **Qronos** (`arXiv:2505.11695`) | Exact block Schur-complement Hessian replay + past-layer error cancellation with exact `(rhs + λW)H⁻¹` nullspace preservation ([`frank/calibrate.py`](frank/calibrate.py)) |
| **Cold-MoE synthetic router calibration** | **FEED** (`arXiv:2612.29854`) | FP32 router-difference synthetic token generation preventing cold-expert Hessian starvation ([`frank/calibrate.py`](frank/calibrate.py)) |
| **Damped assistant-only `+0 B` KL polish** | **EXLR8** & **Unsloth Dynamic 3.5** (Unsloth) | `0.6×` damped assistant-only Forward-KL polish (masking tool stdout) + elevated attention/spine protection ([`frank/calibrate.py`](frank/calibrate.py), [`frank/hf_quantize.py`](frank/hf_quantize.py)) |
| **Non-Zipf Engram / PLE 4-bit memory** | **GateRQ** (`arXiv:2610.35985`) | `x²`-weighted 4-bit host-`mmap` Engram/PLE policy (explicitly forbidding Zipf tiering on conditional memory, [`frank/hf_quantize.py`](frank/hf_quantize.py)) |
| **Dense vs MoE A8 activation policy** | **dokidoki-humming** & **FITQ 2.0** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) | `dynamic_group (gs=128)` dense A8 / `dynamic_token` MoE A8 guards + `f64` Hadamard Hessian accumulation ([`frank/laws.py`](frank/laws.py), [`frank/calibrate.py`](frank/calibrate.py)) |
| **Tail-risk & geometric drift evaluation** | **OptiQ (`optiq-quality`)** — Ivan K ([`srose69/optiq`](https://github.com/srose69/optiq)) + **SLQ** (`arXiv:2605.02404`) + **Ivan Fioravanti** (`ICE5`) | Clean-room bounded `TV`, `CVaR 10%/1%`, `Answer nats`, exact pruned Voronoi `LDD`, `EAR@100`, and premature-surrender gates ([`frank/eval_agentic.py`](frank/eval_agentic.py)) |
| **KV rotation absorption & spec-verify lock** | **ManifoldKV v5** ([`riceharvest/manifold-kv`](https://github.com/riceharvest/manifold-kv)) & **UniSpec v2** ([`riceharvest/unispec`](https://github.com/riceharvest/unispec)) | Offline RoPE-free `R_v`/`R_v^T` & MLA `Q` absorption, `k_proj.bias` `c_fast` handoff, `HotVocabHead` Tier-0 pinning, and Law-6 `0.0` `M=1..16` verify ([`frank/codesign.py`](frank/codesign.py), [`frank/kernels.py`](frank/kernels.py)) |

---

## Architecture & 6 Non-Composition Laws

<p align="center">
  <img src="figs/fig1_frank_architecture.png" alt="Frank FRK1 Architecture, 6 Non-Composition Laws, and Full-Stack Co-Design" width="100%">
</p>

Every `FRK1` checkpoint is validated at build time and inspect time (`frank inspect`) against six hard invariants in [frank/laws.py](frank/laws.py):

| Law | Invariant Enforced by `frank.laws` | Failure Mode Prevented |
| :---: | :--- | :--- |
| **Law 1** | **No global Hadamard into `G=16` NVFP4.** Only block-local `H_32` (`Mode-M`) or offline RoPE-free absorption is legal. | Outlier smearing across `G=16 UE4M3` microblocks; RoPE non-commutation on Q/K. |
| **Law 2** | **No stateful trellis / `Mode-C` ahead of native FP4/FP8 MMA or `M >= 32`.** Restricted strictly to cold MoE / `B=1` tiers. | Register-unpack stalls starving Tensor Core MMA at production batch sizes. |
| **Law 3** | **No uncoupled SmoothQuant into `E2M1`.** Diagonal $D$ is legal only via joint coordinate descent folded into RMSNorm. | Weight outliers pushed onto the coarse `E2M1 [4, 6]` cliff. |
| **Law 4** | **Bit-exact shared `s_global` across fused projections** (`QKV`, `GateUp`, `GDN in_proj_qkvz`). | Scale mismatch corruption when vLLM concatenates fused GEMMs along `dim=0`. |
| **Law 5** | **Strict cross-domain precision floors:** `FP32` routers/norms, strict `BF16` (never `FP16`) QSA `indexer.{q,k}` / `PLE` / `ssm_beta_alpha`, `>= FP8` hyper-connections & shared experts, `>= FP8+EF` GDN state, `>= FP8` drafters (`<=200M`). | 80K sparse-indexer saturation, MoE router flips, GDN state decay, and `4.1×`/byte hyper-connection collapse. |
| **Law 6** | **Bit-exact `0.0` diff between `M=1` decode and `M=2..16` speculative verify** (unified FP32 accumulation in `torch.ops.frank.linear`). | Silent speculative-decoding rejection spikes when target verify switches numeric paths. |

---

## Verified Colab Tesla T4 End-to-End Receipts (`Qwen/Qwen3-4B`, Live `vLLM 0.36.0`)

Reproducible receipt JSON: [results/colab_qwen3_4b_e2e.json](results/colab_qwen3_4b_e2e.json). Verified on NVIDIA Tesla T4 (`sm_75`, 14.56 GiB VRAM, PyTorch `2.14.0+cu130`, Triton `3.8.0`, stock `vllm 0.36.0`) using `Qwen/Qwen3-4B` (`4.02B` params, `36` layers, `float16`) and domain-matched Path-B calibration (`8 × 2048 = 16,384` tokens, `calibration_walk_parity max_abs = 0.0`).

<p align="center">
  <img src="figs/fig2_colab_qwen3_4b_e2e.png" alt="Colab Tesla T4 Qwen3-4B Path-B Qronos Fix, Live vLLM 0.36.0 Throughput, and ManifoldKV v5 100-Turn Sweep" width="100%">
</p>

### 1. Path-B Calibration & the Real-Scale Qronos Ridge-Prior Bug Caught + Fixed

Real 4B calibration caught a textbook rank-deficient bug invisible on toy $K \le 64$ unit tests: unmodified `schur_replay_gptaq_quantize(..., use_qronos=True)` solved `qronos_target = rhs @ h_inv` without the ridge prior $+\lambda W$. When $T < K$ (`T=512 << K=2560..9728`), $H_{\text{damped}} = \frac{2}{T} X^\top X + \lambda I$ acts as $\lambda I$ on $\mathrm{null}(X_{\text{cal}})$, annihilating 80–95% of nullspace weights (`TV = 0.9824`, `EAR@100 = 0.00`). Restoring the exact damped normal equation `(rhs + lam * W) @ h_inv` (now enforced by `test_qronos_ridge_prior_preserves_nullspace_when_t_lt_k`) cut Layer-1 MACaQ MSE **34.7×** (`8.65e-7 → 2.49e-8`), dropped `TV` **8.2×** (`0.9824 → 0.1195`), eliminated all confident flips (`100% → 0.00%`, beating `rtn_nvfp4`'s `2.50%`), and restored `EAR@100 = 0.890` and `1.03×` FP16 CUDA-graph decode speed (`25.08` vs `24.36 tok/s`) at `3.08×` compression (`5.06 GiB` saved).

| Method (`Qwen/Qwen3-4B`, 100 turns × 16 tok, T4 `fp16`) | Disk / VRAM (MiB) | Effective bpw (`×` BF16) | Mean TV (↓) | CVaR 1% (↓) | Conf. Flips (`≥1 nat`) | Geomean LDD (↓) | Turn-100 KL | `eos_min` | `EAR@100` (↑) | CG `tok/s` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `float16_ref` (noise floor `TV=0.0013`) | `7,672.3` | `16.00` (`1.00×`) | `0.0000` | `0.0000` | `0.00%` | `0.000` | `0.0000` | `1.0000` | `1.000` | `24.36` |
| `fp8` (row E4M3) | `4,583.0` | `9.56` (`1.67×`) | `0.0337` | `0.2110` | `0.00%` | `2.417` | `0.0022` | `1.0000` | `0.960` | `31.91` |
| `rtn_nvfp4` (naive, unquantized `lm_head`) | `2,900.0` | `6.05` (`2.65×`) | `0.0752` | `0.5029` | `2.50%` | `8.801` | `0.0191` | `1.0000` | `0.920` | `30.30` |
| `Frank near-lossless` (pre ridge-prior fix) | `2,493.4` | `5.20` (`3.08×`) | `0.9824` | `0.9993` | `100.0%` | `38.800` | `4.7242` | `1.0000` | `0.000` | `24.85` |
| **`Frank near-lossless` (ridge-prior fix)** | **`2,493.4`** | **`5.20` (`3.08×`)** | **`0.1195`** | **`0.6919`** | **`0.00%`** | **`13.979`** | **`0.0023`** | **`1.0000`** | **`0.890`** | **`25.08`** |
| `Frank lossless-max` (`online`, `rv=True`) | `3,278.3` | `6.84` (`2.34×`) | `0.1265` | `0.7013` | `0.00%` | `13.693` | `0.0052` | `1.0000` | `0.880` | `22.33` |

> **Honest engineering note:** Both `Frank near-lossless` (`TV=0.1195`, `LDD=13.98`) and `Frank lossless-max` (`TV=0.1265`, `LDD=13.69`, which uses 0 NVFP4 and 100% FP8 `lm_head`) currently sit on a shared `~0.12 TV` / `~13.8 LDD` floor above `rtn_nvfp4` (`0.0752 / 8.80`) despite achieving `0.00%` confident flips (vs `2.50%`) and `0.0023` Turn-100 KL (vs `0.0191`). Both checkpoints enabled `--absorb-manifold-kv` (GQA `R_v` absorption) and `MXFP6` (`H_32`); isolating that shared `~0.12 TV` floor is the top open engineering item before submitting 30B+ checkpoints to KIndex.

### 2. Live Simultaneous 3-Plugin `vLLM 0.36.0` Serving (`Qwen/Qwen3-4B`, `B = 1, 8, 16, 32`)

All four arms ran in stock `vllm 0.36.0` (`enforce_eager=False`, `VLLM_COMPILE` + PIECEWISE CUDA graphs, `enable_prefix_caching=True`, `0` crashes, `0` NaNs, 100% coherent Python/JSON completions across every batch size):

| Live `vLLM 0.36.0` Arm (`Qwen/Qwen3-4B`, T4) | Torch Peak (MiB) | `B=1` (`tok/s`) | `B=8` (`tok/s`) | `B=16` (`tok/s`) | `B=32` (`tok/s`) | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`Frank` (`near-lossless` fixed) + Stock KV** | **`4,405.4`** | **`11.36`** | **`34.06`** | **`38.17`** | **`30.95`** | `144` `FrankLinearMethod` layers, 0 double-quant |
| `FP16` + `ManifoldKV v5` (`agent-parallel-longctx`) | `10,108.4` | `3.45` | `15.57` | `19.37` | `25.76` | `4.27 GiB` KV pool |
| **`Frank` + `ManifoldKV v5` (`absorbed_rv=1`)** | **`7,389.6`** (`-2.66 GiB`) | `3.34` | `15.35` | `15.93` | `15.56` | Nearly `2×` larger KV pool (`7.41 GiB`) |
| **`Frank` + `ManifoldKV v5` + `UniSpec v2` (`K=4`)** | **`7,699.7`** (`-2.35 GiB`) | `2.08` | `3.02` | `3.72` | `4.35` | 42 PIECEWISE CGs; attention eager while `AUTO_DEMOTE=1` |

Co-designed **`ManifoldKV v5`** (`B=4 × 100` turns on `Qwen/Qwen3-4B`): **`248.32 MB` (`4.11×` vs FP16)**, **`99.75%` Top-1** (tying FP8 KV at `2.09×` smaller footprint), **`0.00%` confident flips**, **`LDD = 2.307`** (`2.31×` better than `KIVI-2b`'s `5.337`), `CVaR 1% = 0.247` (`1.79×` better than `KIVI-2b`), `100%` APC prefix hit, `36/36` DualBand layers, `13,248` `K4V2` demotions, `0` `K2V2` demotions.

---

## Verified RTX 3060 (`sm_86`) Kernel Speedups, `Qwen3-0.6B` & 4-Preset Monotonicity

Reproducible receipt JSON: [results/rtx3060_qwen3_06b_and_microbench.json](results/rtx3060_qwen3_06b_and_microbench.json).

<p align="center">
  <img src="figs/fig3_rtx3060_speed_and_presets.png" alt="RTX 3060 sm_86 Triton Kernel Speedups, Qwen3-0.6B CUDA-Graph Decode, Live vLLM, and 4-Preset Monotonicity" width="100%">
</p>

- **Coalesced Zero-Sync Triton `M=1` Micro-Benchmarks (`sm_86`, CUDA Graph, `0.0` Law-6 diff `M=1..16`):**
  - `[3072×1024]` linear (`BF16 cuBLAS = 23.5 µs`): **`INT4-G128` `8.4 µs` (`2.80×`)**, **`FP8-row` `15.7 µs` (`1.50×`)**, **`MXFP4 H_32` `16.1 µs` (`1.46×`)**, **`NVFP4 G=16` `16.9 µs` (`1.39×`)**, `MXFP6 H_32` `28.6 µs` (`0.82×`).
  - Full `[151936×1024]` `lm_head` (`BF16 cuBLAS = 986.7 µs`): **3-tier `ZipfMCKPLMHead` `702.5 µs` CG / `686.9 µs` eager (`1.40×` faster than cuBLAS BF16)**.
  - 4-layer `Qwen3` end-to-end decode: `BF16` CG `1,318.3 tok/s` vs **Frank CG `2,211.6 tok/s` (`1.68×` BF16 CG, `13.01×` over eager)**.
- **Real `Qwen3-0.6B` (RTX 3060, `calib=online`, 100 turns × 12 tok):**
  - `Frank INT4`: `328.0 MiB` (`4.62 bpw`, `3.47×` vs BF16), `top1=94.0%`, `tool_arg_flip=3.0%` (`4.3×` better than `rtn_int4`'s `13.0%`), `eos_min=1.0000` (vs `rtn_int4` `0.0957`), **CG `157.5 tok/s` (`1.09×` BF16 CG `143.9 tok/s`)**.
  - Live stock `vLLM 0.34.0rc1` (`B=4`, `Qwen3-0.6B`): **`Frank` + Stock KV = `300.6 tok/s`** coherent (`Frank + ManifoldKV v5` = `39.1 tok/s`; all 3 plugins live = `7.28 tok/s`).
  - *Honest note:* Zero-calibration `--calib-mode online` on tiny `Qwen3-0.6B` yields higher `arg_flip` on `near-lossless` (`29%`) than `int4` (`3%`); always use `--calib-mode full --calib-data <traces.jsonl>` for production/reasoning checkpoints.
- **4-Preset Strict Monotonicity (`Qwen3-4L` CPU seed 909, `test_preset_bpw_and_kl_mse_ordering_cpu`):** `lossless-max` (`7.52 bpw`, `KL 5.4e-5`) > `near-lossless` (`6.03 bpw`, `KL 2.07e-4`) > `balanced` (`5.56 bpw`, `KL 4.80e-4`) > `max-compress` (`4.37 bpw`, `KL 2.39e-3`).

---

## Install & Quickstart

```bash
pip install -e ".[hf,triton,vllm]"      # full quantization + Triton kernels + stock vLLM V1 plugin
# pip install -e ".[hf,dev]"            # CPU / pytest only
```

### 1. Quantize a HuggingFace Model to `FRK1`

Path B calibrated quantization (recommended for reasoning & multi-turn agents — runs `Schur Replay` GPTAQ / ridge-prior `Qronos`, `FEED` cold-MoE coverage, output-Fisher $D_G$, `MACaQ` flip-refinement, and `EXLR8` damped assistant-only `+0 B` KL polish):

```bash
frank quantize Qwen/Qwen3-4B \
  --out ./qwen3-4b-frk1 \
  --preset near-lossless \
  --calib-mode full \
  --calib-data ./agent_traces.jsonl \
  --absorb-manifold-kv
```

For 30B–70B checkpoints on constrained RAM/VRAM (streams one transformer layer / shard group at a time via `safetensors.safe_open` + `StreamingFRK1Writer` with bit-exact `0.0` parity against non-streaming):

```bash
frank quantize meta-models/Muse-Glimmer-1.5-30B \
  --out ./glimmer-30b-frk1 \
  --preset near-lossless \
  --calib-mode full \
  --calib-data ./agent_traces.jsonl \
  --streaming --max-ram-gib 16
```

### 2. Inspect Integrity, Laws, and Stack VRAM

```bash
frank inspect ./qwen3-4b-frk1
frank inspect ./qwen3-4b-frk1 --json
```

Verifies streaming SHA-256 manifest + payload hashes, 128 B / 4 KiB alignments, all 6 Non-Composition Laws, KroQ R141 prefill guards, and unified `(Frank + ManifoldKV + UniSpec)` VRAM budgets.

### 3. Serve with Stock `vLLM` (Zero Fork Required)

```bash
# Auto-wired launcher (exports MANIFOLD_KV_ABSORBED_RV, UNISPEC_PROFILE, --quantization frank, --load-format frank)
frank-serve ./qwen3-4b-frk1 --profile agent-parallel-longctx

# Or directly via stock vllm serve (registered via vllm.general_plugins)
vllm serve ./qwen3-4b-frk1 \
  --quantization frank \
  --load-format frank \
  --kv-cache-dtype manifold_4b_s4d2b \
  --enable-prefix-caching
```

### 4. Presets

| Preset | Attention (`q/k/v/o`) | Dense / Hot MLP | Cold MoE Experts | Protected Spine (`shexp`, `gdn`, `hc`/`mhc`/`attn_res`, L0 MoE `gate`/`up`) | `lm_head` (`Zipf-MCKP`) | Default Calib |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: |
| `lossless-max` | FP8 (or BF16 via `--attn-precision bf16`) | MXFP6 (`H_32`, 6.25 bpw) | NVFP4 (4.50 bpw) | `>= FP8` / strict `BF16` (`indexer`/`PLE`/`ssm_beta_alpha`) | 100% Tier-0 FP8 | `online` |
| `near-lossless` | MXFP6 (or FP8 via `--attn-precision fp8`) | NVFP4 + L0/last/Fisher-top `down_proj` MXFP6 | MXFP4 (`H_32`, 4.25 bpw) | `>= FP8` / strict `BF16`, L0 MoE `gate`/`up` MXFP6 | Tier-0 FP8 + Tier-1 NVFP4 (0 Mode-C) | `full` (Path B) |
| `balanced` | MXFP6 (`elevated`) | NVFP4 | Mode-C `0x3600` (3.00 bpw, `M < 32`) | `shared_expert` MXFP6, `gdn`/`hc` `>= FP8`/`BF16` | 3-tier Zipf-MCKP | `online` |
| `max-compress` | MXFP4 (`H_32`) | MXFP4 (`H_32`) | Mode-C `0x3600` (2.75 bpw, `M < 32`) | `shared_expert` MXFP6, `gdn`/`hc` `>= FP8`/`BF16` | Compact 3-tier Zipf-MCKP | `online` |

---

## Testing & Reproducing Figures

```bash
# Full unit, adversarial, streaming-parity & CUDA-graph suite (77 tests)
pytest tests/test_frank.py tests/test_frank_prod.py -q

# Regenerate all 3 publication figures from results/*.json
python scripts/make_figures.py
```

---

## Repository Layout

```text
frank/
├── pyproject.toml           # distribution `frank`, CLI scripts, vLLM general plugin
├── frank/
│   ├── laws.py              # 6-Law Non-Composition Firewall + R141 & A8/BF16-spine guards
│   ├── container.py         # FRK1 SHA-256 aligned binary container + StreamingFRK1Writer
│   ├── mode_n.py            # NVFP4 (4/6 + ScaleSearch + ct_divisor_snap) & INT4-G128
│   ├── mode_m.py            # MXFP4 / MXFP6 + block-local H_32 + Midmax
│   ├── mode_c.py            # 0x3600 4 KiB cold-MoE register-unpack slabs
│   ├── compensator.py       # Optional kaiPTQ low-rank nonlinear BF16 MoE compensator
│   ├── zipf_mckp.py         # 3-tier Zipf-MCKP lm_head + UniSpec hot-ID pinning
│   ├── calibrate.py         # f64 Hadamard Hessian, Schur Replay GPTAQ + ridge-prior Qronos, FEED, MACaQ, EXLR8 polish
│   ├── codesign.py          # ManifoldKV R_v / MLA absorption + UniSpec FLASHLight co-design
│   ├── kernels.py           # Zero-sync CUDA-graph-safe Triton GEMV & tied embedding kernels
│   ├── hf_quantize.py       # HF quantizer + O(1 layer) SafetensorsShardReader streaming
│   ├── hf_loader.py         # FrankLinear, ZipfMCKPLMHead, CUDAGraphDecodeRunner
│   ├── vllm_quant.py        # Stock vLLM V1 --quantization frank + --load-format frank
│   ├── eval_agentic.py      # TV, CVaR 10%/1%, Answer nats, Voronoi LDD, EAR@100, 900K RoPE
│   ├── bench_real_model.py  # 100-turn head-to-head real-checkpoint benchmark runner
│   └── cli.py               # `frank quantize|inspect` & `frank-serve`
├── scripts/make_figures.py  # Reproduces figs/fig1..3 from results/*.json
├── results/                 # Verified Colab T4 Qwen3-4B & RTX 3060 JSON receipts
├── figs/                    # Publication-grade architecture & benchmark charts
├── tests/                   # 77 unit, adversarial, streaming-parity & CUDA-graph tests
└── LICENSE                  # Apache-2.0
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
