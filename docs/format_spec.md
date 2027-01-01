# Frank (`FRK1`) Binary Format, Six-Law Firewall & Export Receipt Specification

## 1. `FRK1` Binary Container Wire Format (`frank/container.py`)

Every quantized Frank checkpoint ships as a single self-verifying binary file (`model.frk1`) alongside `frank_manifest.json` and model configuration/tokenizer files.

### 1.1 Fixed 88-Byte Preamble (`PREAMBLE_FMT = "<8sQ32s32sQ"`)

| Offset | Size | Field | Description |
| ---: | ---: | :--- | :--- |
| `0` | `8` B | `magic` | Exact ASCII+version magic `b"FRK1\x00\x01\x00\x00"` |
| `8` | `8` B | `header_json_len` | Little-endian `u64` byte length of canonical UTF-8 JSON header |
| `16` | `32` B | `manifest_sha256` | SHA-256 digest of the exact `header_json_len` bytes |
| `48` | `32` B | `payload_sha256` | SHA-256 digest of the entire aligned binary payload region |
| `80` | `8` B | `total_file_bytes` | Exact total file length (`preamble + header + pad + payload`) |

### 1.2 Canonical JSON Header & Alignment

- **Canonical header JSON:** UTF-8 encoded with `sort_keys=True` and `separators=(",", ":")`. Contains `format: "FRK1"`, `version: 1`, `payload_alignment` (power of 2: `128` standard or `4096` when Mode-C / mmap tensors are present), `metadata` (architecture, laws, preset, fusion groups, `k_proj_biases`, `absorbed_manifold_rv`, `unispec_hot_vocab_ids`, `engram_ple_tables`), and `tensors`.
- **Blob alignments:**
  - Standard blobs (`NVFP4`, `INT4`, `MXFP4`, `MXFP6`, `FP8`, scales, compensators, raw spine): **128-byte aligned** for TMA / Level-Zero block I/O.
  - `MODE_C_SLAB` payloads and host-mmap `GateRQ` PLE tables: **4096-byte (4 KiB) aligned** for zero-pad `mmap` / `O_DIRECT` streaming.
- **Zero uncounted bytes:** `ByteAccountingReport` enforces `preamble_bytes + header_json_bytes + header_padding_bytes + weight_payload_bytes + scale_bytes + meta_blob_bytes + blob_alignment_padding_bytes == total_file_bytes`.

### 1.3 Canonical Per-Tensor Modes (`FrankMode`)

| ID | Enum | Format & Geometry | Rotation / Scaling |
| :---: | :--- | :--- | :--- |
| `0` | `FP8_BLK128` | `fp8_row` (signed `float8_e4m3fn` + FP32 row scales), `fp8_block`, raw Law-5 spine (`storage="raw"`), or BF16 compensators (`storage="*_compensator"`) | Exact scales or raw FP32/BF16/FP16 |
| `1` | `MODE_N_NVFP4` | Blackwell `E2M1` nibbles, `G=16` `UE4M3` microblocks nested in `G=32`, shared FP32 `s_global` | `rot_seed == 0` (`U = I`), `4/6` + `ScaleSearch ±2 ULP` + `QUASAR` snap |
| `2` | `MODE_N_INT4_G128` | Portable `uint4b8` nibbles, `G ∈ {32, 64, 128}` FP16 scales | `rot_seed == 0` |
| `3` | `MODE_M_MXFP4_H32` | OCP MX v1.1 `E2M1` + `G=32` `UE8M0` scales (`4.25 bpw`) | Block-local 5-stage `H_32` (`rot_seed != 0`, 0 B sign storage) + `Midmax` |
| `4` | `MODE_M_MXFP6_H32` | OCP MX v1.1 `E3M2` + `G=32` `UE8M0` scales (`6.25 bpw`) | Block-local `H_32` (`rot_seed != 0`) |
| `5` | `MODE_C_SLAB` | `0x3600` 4 KiB-aligned packed trellis slabs (`n16 ∈ {24, 28, 30, 32, 34, 36, 38, 40..56}`, `1.500–3.500 bpw`) | Law-2 gated to `M < 32` cold MoE (`role != "dense_mlp_mode_c"`) or `dense_mlp_mode_c`; `compact` (`n16=44..48`), `q2` (`n16=32..36`), `q2-xs` (`n16=24..28`) |
| `6` | `ZIPF_MCKP_VOCAB` | Tiered `lm_head` (`Tier-0 FP8` + `Tier-1 NVFP4/INT4` + optional `Tier-2`) | Hot vocab IDs pinned at prefix `0..o1` |

- **Compensator records (`{mod}.frank_comp`):** `FrankLinearCompensator` (`A` `[r, K]` + `B` `[N, r]` in BF16), `FrankMoEOuterCompensator`, or `FrankNonlinearCompensator`.
- **Host-mmap PLE (`GateRQ 4-bit`):** Stored with `extra_meta.role == "engram_ple_4bit_mmap"` and `host_mmap_eligible == True` for `0 B` GPU VRAM lookup.
- **Canonical 3D MoE naming (`Mistral 5 Nano`):** Streaming quantizer consolidates per-expert Megatron 2D weights (`layers.{i}.experts.{e}.{w1,w2}.weight`) into stacked 3D FRK1 tensors `layers.{i}.feed_forward.experts.w1.weight` and `layers.{i}.feed_forward.experts.w2.weight` in 64-expert chunks (`< 4 GiB` RAM).

---

## 2. Six Non-Composition Laws Firewall & R141 (`frank/laws.py`)

`validate_frank_config` enforces all six laws + R141 + Law-5 spine predicates at both export time (`quantize`) and load/inspection time (`inspect` / `verify`):

| Law | Rule | Enforced Condition |
| :---: | :--- | :--- |
| **Law 1** | `NO_GLOBAL_HADAMARD_INTO_NVFP4` | `MODE_N_NVFP4` requires `rotation_kind in {"none", "weight_absorbed_rope_free"}` and `rot_seed == 0`; `MODE_M_*` restricts rotations to `block_local_h32` with `rotation_block_size == 32`; `pre_rope_qk_fold` and `online_h_out` (for Mode-N/M) are rejected. |
| **Law 2** | `NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA` | `MODE_C_SLAB` / stateful codecs cannot target native FP4/FP8 MMA (`fp4_mma`, `fp8_mma`, `tcgen05`, `wgmma_fp8`, `mma_sync_fp4`), must set `is_cold_moe_expert=True` or `is_local_b1_tier=True`, and require `max_batch_m < 32`. |
| **Law 3** | `NO_UNCOUPLED_SMOOTHQUANT_INTO_E2M1` | `E2M1` modes (`NVFP4`, `MXFP4`) forbid `smoothquant_mode="uncoupled"`; `joint_norm_folded` requires `folded_into_norm=True`. |
| **Law 4** | `SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS` | Every tensor sharing `fusion_group > 0` (`QKV`, `GateUp`, `GDN in_proj_qkvz`) must carry one identical positive finite FP32 `s_global`. |
| **Law 5** | `NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION` | Enforces domain floors via `DomainPrecisionSpec` and `Law5SpineSpec` (`classify_law5_spine_role`): `fp32_spine` (MoE routers `moe.gate` / `mlp.gate.{weight,bias}`, `router_biases`, `attn_res`) stays `fp32`; `fp16_or_fp32_k_bias` (`k_proj.bias`) stays `fp16`/`fp32`; `bf16_spine` (`controllers.*`, `sconv`, `q_l2_clip`/`rel_l2_clip`, `indexer.*`, `attention_connection`/`ffn_connection`/`wide_residual_readout`, `routed_expert_norm`, `decay.A_log`/`dt_bias`, `ple_{key,value}`) stays `bf16`/`fp32` (never `fp16` 5-bit exponent); `gdp_gdn_recurrent` (`q_conv1d`/`k_conv1d`/`v_conv1d`/`w_beta`/`w_decay`/`wo_gate`, `linear_attn`/`in_proj_*`/`ssm_out`) stays `>= fp8_ef` / `bf16` / `fp32`. |
| **Law 6** | `BIT_CONSISTENT_VERIFY_M1_TO_M16` + `NO_PTQ_W4A4_ACTIVATION_CLIFF` | `M=1` decode and `M=2..16` speculative verify must share identical activation quant and kernel family; `allow_digit_dpas_int16_in_verify=False`; sub-8b activations (`nvfp4`, `mxfp4`, `int4`, `w4a4`) are forbidden unless `is_native_qat_checkpoint=True`; dense A8 requires `dynamic_group_128`. |
| **R141** | `R141_EXACT_FP16_IN_SCALES_AND_G128_A8_PREFILL` | Folded non-unit diagonal `D` forbids binarized `{-1, +1}` or sub-FP16 `in_scales`; rotated A8 prefill with `K >= 1024` requires `act_quant_group_size <= 128` dividing `128`. |

---

## 3. Architecture Ingestion Contracts

- **General HF & Pre-Quantized Checkpoints:** Supports dense GQA, MoE (2D per-expert & 3D stacked), hybrid attention/SSM, tied/untied embeddings, and pre-quantized `ModelOpt NVFP4`, `compressed-tensors NVFP4`, `MXFP4` (`UE8M0`), and `MXFP8` (`1D UE8M0` / `2D qscale_weight`).
- **`thinkingmachines/Inkling-2-Mini` (`inkling2_loop`):** Mixed `NVFP4` (L0–L19) + `MXFP8` (L20–L23) source transcoded to `FRK1`, `3×` looped core (`core_start=6, core_end=18`) with 3× loop-amplification sensitivity weighting, Law-5 protection on `controllers.*`, `attn_res`, `sconv`, `q_l2_clip`/`rel_l2_clip`, and verbatim sidecar copy of unindexed `mtp.safetensors`.
- **`mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano` / `nemochonk`):** Native `params.json` + `tekken.json` + `consolidated.safetensors.index.json` Megatron ingestion without requiring upstream `config.json`; copies `params.json` + `tekken.json` and emits an HF-compatible `config.json` metadata stub (`model_type="nemochonk"`, `quantization_config.quant_method="frank"`). `xe-serve` launches must use `--expert-vram-slots <N> --moe-cpu-cold auto --moe-host-gb <GiB>` (capped `< 62 GiB` host RAM, never `--moe-cache-slots`).

---

## 4. Canonical `export_receipt.json` Schema & `frank verify`

Every published single-repo multi-tier catalog includes a canonical `export_receipt.json` at the repo (or tier) root:

```json
{
  "schema_version": 1,
  "model_id": "darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
  "base_model": "meta-models/Muse-Glimmer-1.5-30B",
  "tiers": [
    {
      "tier": "nl",
      "preset": "near-lossless",
      "laws_verified": true,
      "byte_accounting": {
        "total_counted_bytes": 23567700992,
        "effective_bpw": 6.3319,
        "compression_ratio_vs_bf16": 2.5269
      },
      "kindex_estimate": {
        "model_slug": "glimmer-1.5-30b",
        "score": 99.18,
        "est_lo": 95.72,
        "est_hi": 100.0
      }
    }
  ],
  "files": [
    {
      "path": "nl/model.frk1",
      "sha256": "08d8ab23dae51d8cf63a5f143ad47bf6f1ef2bd14aaeae1915a611a7b93b7a08",
      "bytes": 23567700992
    }
  ],
  "created_utc": "2026-12-31T23:59:59Z"
}
```

Valid `tiers[].tier` values are `"nl"`, `"compact"`, `"q2"`, and `"q2-xs"`.

### Verification Rules (`frank verify`)

1. **`frank verify <dir>`** runs:
   - Streaming SHA-256 verification of `model.frk1` header (`manifest_sha256`) and payload (`payload_sha256`) + exact `total_file_bytes` + alignment checks.
   - Full Six-Law + R141 + Law-5 raw spine verification (`inspect_frank_dir`).
   - Canonical `export_receipt.json` schema `v1` validation and per-file SHA-256 + byte-size verification (if present in `<dir>` or `<dir>/..`).
   - 1-layer dequantization & forward parity check (`M=1` vs `M=4` Law-6 consistency `<= 1e-4` and `rel_L2 <= 1e-2` vs dequantized reference) plus runtime compatibility diagnostics (`vLLM`, `xe-serve`, `transformers`).
2. **`frank verify --self-test`** executes a `< 5s` offline synthetic FRK1 round-trip across `Mode-N`, `Mode-M`, `Mode-C`, `Zipf-MCKP`, SVD compensators, and negative rejection tests for all 6 Laws.
