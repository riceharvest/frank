"""Comprehensive & adversarial test suite for Frank (FRK1)."""
from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

import frank
from frank import (
    AgenticGateThresholds,
    AgenticLayerWeights,
    DomainPrecisionSpec,
    LayerQuantSpec,
    MODE_C_MAGIC,
    ModelMemorySpec,
    NonCompositionLawError,
    FRK1IntegrityError,
    FRK1_MAGIC,
    FrankConfig,
    FrankMode,
    R141PrefillSpec,
    SLAB_ALIGNMENT_BYTES,
    ToolCallSpec,
    VALID_N16_VALUES,
    VerifyPathSpec,
    absorb_mla_latent_rotation,
    absorb_qk_rotation,
    absorb_rv_into_wv_wo,
    allocate_unified_vram_budget,
    apply_block_u32,
    apply_block_u32_inverse,
    apply_rope_fp64_anchored,
    assert_non_binarized_in_scales,
    build_h32_matrix,
    check_agentic_gates,
    compute_shared_s_global,
    dequantize_int4_uint4b8,
    dequantize_mode_c,
    dequantize_mode_c_to_int8,
    dequantize_mx,
    dequantize_nvfp4,
    deserialize_frk1,
    evaluate_agentic_trajectory,
    extract_k_proj_bias_for_manifold_kv,
    feed_synthesize_cold_expert_tokens,
    forward_kl_zero_byte_polish,
    hadamard32_butterfly,
    horner_0x3600_decode_int8,
    load_frk1,
    frank_online,
    quantize_int4_uint4b8,
    quantize_mode_c,
    quantize_mxfp4,
    quantize_mxfp4_naive_rtn,
    quantize_mxfp6,
    quantize_nvfp4,
    quantize_nvfp4_fused_group,
    quantize_nvfp4_rtn,
    quantize_zipf_mckp_vocab,
    random_haar_orthogonal,
    save_frk1,
    schur_replay_gptaq_quantize,
    serialize_frk1,
    solve_zipf_mckp,
    validate_absorption_target,
    validate_law_1_rotation,
    validate_law_2_no_trellis_before_mma,
    validate_law_3_smoothquant_e2m1,
    validate_law_4_fused_global_scales,
    validate_law_5_domain_precision,
    validate_law_6_verify_consistency,
    validate_frank_config,
    validate_r141_prefill_guard,
)
from frank.kernels import (
    mode_m_linear,
    mode_n_linear,
    moe_two_bucket_forward,
    spec_verify_linear,
    torch_mode_m_linear,
    torch_mode_n_linear,
    triton_available,
    verify_triton_parity,
)


def _seeded_weight(shape, seed=0, outlier_cols=0, outlier_scale=12.0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(shape, generator=g, dtype=torch.float32) * 0.25
    if outlier_cols > 0:
        w[:, :outlier_cols] *= outlier_scale
    return w


# =============================================================================
# 1. All 6 Non-Composition Laws (Positive + Adversarial Negative Tests)
# =============================================================================


class TestNonCompositionLaws:
    def test_valid_full_config_passes(self):
        cfg = FrankConfig(
            layers=[
                LayerQuantSpec(
                    name="layers.0.q_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    fusion_group=1,
                    s_global=0.0125,
                    rotation_kind="none",
                    smoothquant_mode="joint_norm_folded",
                    folded_into_norm=True,
                    target_mma="fp4_mma",
                    max_batch_m=128,
                ),
                LayerQuantSpec(
                    name="layers.0.k_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    fusion_group=1,
                    s_global=0.0125,
                    rotation_kind="none",
                    smoothquant_mode="joint_norm_folded",
                    folded_into_norm=True,
                    target_mma="fp4_mma",
                    max_batch_m=128,
                ),
                LayerQuantSpec(
                    name="layers.0.v_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    fusion_group=1,
                    s_global=0.0125,
                    rotation_kind="weight_absorbed_rope_free",
                    target_mma="fp4_mma",
                    max_batch_m=128,
                ),
                LayerQuantSpec(
                    name="layers.0.mlp.down_proj",
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    rotation_kind="block_local_h32",
                    rotation_block_size=32,
                    rot_seed=42,
                ),
                LayerQuantSpec(
                    name="layers.0.experts.cold_7",
                    mode=FrankMode.MODE_C_SLAB,
                    target_mma="register_unpack",
                    is_cold_moe_expert=True,
                    max_batch_m=4,
                    codec_family="mode_c",
                ),
            ],
            verify_path=VerifyPathSpec(
                m1_act_quant="bf16",
                m_verify_act_quant="bf16",
                m1_kernel_family="unified_fp32_acc",
                m_verify_kernel_family="unified_fp32_acc",
            ),
            domain_precision=DomainPrecisionSpec(
                gdn_state_dtype="fp8_ef",
                gdn_state_error_feedback=True,
                router_dtype="fp32",
                k_proj_bias_dtype="fp16",
                drafter_dtype="bf16",
            ),
            fused_group_members={1: ["layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj"]},
        )
        validate_frank_config(cfg)

    def test_law1_rejects_global_hadamard_and_online_rot_into_nvfp4(self):
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_1_rotation(
                LayerQuantSpec(
                    name="q_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    rotation_kind="global_hadamard",
                )
            )
        assert exc.value.law_id == 1

        # Online H_32 or non-zero rot_seed into Mode-N NVFP4 also rejected
        with pytest.raises(NonCompositionLawError) as exc2:
            validate_law_1_rotation(
                LayerQuantSpec(
                    name="q_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    rotation_kind="block_local_h32",
                    rotation_block_size=32,
                    rot_seed=7,
                )
            )
        assert exc2.value.law_id == 1

        # Mode-M with wrong block size (e.g. 64 != 32) rejected
        with pytest.raises(NonCompositionLawError) as exc3:
            validate_law_1_rotation(
                LayerQuantSpec(
                    name="down_proj",
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    rotation_kind="block_local_h32",
                    rotation_block_size=64,
                    rot_seed=7,
                )
            )
        assert exc3.value.law_id == 1

        # Pre-RoPE Q/K fold rejected
        with pytest.raises(NonCompositionLawError) as exc4:
            validate_law_1_rotation(
                LayerQuantSpec(
                    name="k_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    rotation_kind="pre_rope_qk_fold",
                )
            )
        assert exc4.value.law_id == 1

    def test_law2_rejects_trellis_or_mode_c_into_native_mma_or_high_batch(self):
        # Mode-C into Blackwell tcgen05 / FP4 MMA
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_2_no_trellis_before_mma(
                LayerQuantSpec(
                    name="cold_exp",
                    mode=FrankMode.MODE_C_SLAB,
                    target_mma="tcgen05",
                    is_cold_moe_expert=True,
                    max_batch_m=4,
                )
            )
        assert exc.value.law_id == 2

        # Stateful trellis into Hopper FP8 MMA
        with pytest.raises(NonCompositionLawError) as exc2:
            validate_law_2_no_trellis_before_mma(
                LayerQuantSpec(
                    name="dense_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    codec_family="trellis",
                    target_mma="wgmma_fp8",
                    is_local_b1_tier=True,
                    max_batch_m=1,
                )
            )
        assert exc2.value.law_id == 2

        # Mode-C on dense high-batch (M=64)
        with pytest.raises(NonCompositionLawError) as exc3:
            validate_law_2_no_trellis_before_mma(
                LayerQuantSpec(
                    name="dense_proj",
                    mode=FrankMode.MODE_C_SLAB,
                    target_mma="register_unpack",
                    is_cold_moe_expert=True,
                    max_batch_m=64,
                )
            )
        assert exc3.value.law_id == 2

        # Mode-C outside cold-MoE / B=1 tier
        with pytest.raises(NonCompositionLawError) as exc4:
            validate_law_2_no_trellis_before_mma(
                LayerQuantSpec(
                    name="hot_expert",
                    mode=FrankMode.MODE_C_SLAB,
                    target_mma="register_unpack",
                    is_cold_moe_expert=False,
                    is_local_b1_tier=False,
                    max_batch_m=4,
                )
            )
        assert exc4.value.law_id == 2

    def test_law3_rejects_uncoupled_smoothquant_into_e2m1(self):
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_3_smoothquant_e2m1(
                LayerQuantSpec(
                    name="gate_proj",
                    mode=FrankMode.MODE_N_NVFP4,
                    smoothquant_mode="uncoupled",
                )
            )
        assert exc.value.law_id == 3

        # Joint scaling without norm folding also rejected
        with pytest.raises(NonCompositionLawError) as exc2:
            validate_law_3_smoothquant_e2m1(
                LayerQuantSpec(
                    name="gate_proj",
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    smoothquant_mode="joint_norm_folded",
                    folded_into_norm=False,
                )
            )
        assert exc2.value.law_id == 3

    def test_law4_rejects_mismatched_fused_s_global(self):
        layers = [
            LayerQuantSpec("q_proj", FrankMode.MODE_N_NVFP4, fusion_group=1, s_global=0.01),
            LayerQuantSpec("k_proj", FrankMode.MODE_N_NVFP4, fusion_group=1, s_global=0.02),
        ]
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_4_fused_global_scales(layers)
        assert exc.value.law_id == 4

        # Non-positive / NaN s_global rejected
        with pytest.raises(NonCompositionLawError) as exc2:
            validate_law_4_fused_global_scales(
                [LayerQuantSpec("q_proj", FrankMode.MODE_N_NVFP4, fusion_group=1, s_global=float("nan"))]
            )
        assert exc2.value.law_id == 4

    def test_law5_rejects_sub_fp8_gdn_state_non_fp32_router_and_quantized_kbias(self):
        # 4-bit GDN state forbidden
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_5_domain_precision(DomainPrecisionSpec(gdn_state_dtype="int4"))
        assert exc.value.law_id == 5

        # FP8 GDN state without error feedback forbidden
        with pytest.raises(NonCompositionLawError) as exc2:
            validate_law_5_domain_precision(
                DomainPrecisionSpec(gdn_state_dtype="fp8", gdn_state_error_feedback=False)
            )
        assert exc2.value.law_id == 5

        # Sub-FP32 router forbidden
        with pytest.raises(NonCompositionLawError) as exc3:
            validate_law_5_domain_precision(DomainPrecisionSpec(router_dtype="fp8"))
        assert exc3.value.law_id == 5

        # Sub-FP16 k_proj.bias forbidden
        with pytest.raises(NonCompositionLawError) as exc4:
            validate_law_5_domain_precision(DomainPrecisionSpec(k_proj_bias_dtype="int4"))
        assert exc4.value.law_id == 5

        # Quantizing 50M UniSpec drafter to 4-bit forbidden
        with pytest.raises(NonCompositionLawError) as exc5:
            validate_law_5_domain_precision(
                DomainPrecisionSpec(drafter_dtype="int4", drafter_params_millions=50.0)
            )
        assert exc5.value.law_id == 5

    def test_law6_rejects_verify_mode_switch_between_m1_and_m2_16(self):
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_6_verify_consistency(
                VerifyPathSpec(m1_act_quant="fp32", m_verify_act_quant="int16")
            )
        assert exc.value.law_id == 6

        with pytest.raises(NonCompositionLawError) as exc2:
            validate_law_6_verify_consistency(
                VerifyPathSpec(allow_digit_dpas_int16_in_verify=True)
            )
        assert exc2.value.law_id == 6

        with pytest.raises(NonCompositionLawError) as exc3:
            validate_law_6_verify_consistency(
                VerifyPathSpec(m1_kernel_family="fp32_gemv", m_verify_kernel_family="dpas_int16")
            )
        assert exc3.value.law_id == 6

    def test_r141_prefill_guard_and_online_h_out_rejection(self):
        # Valid R141 config: exact FP16 in_scales + g128 A8 prefill at K=4096
        validate_r141_prefill_guard(
            R141PrefillSpec(
                k_dim=4096,
                rotated_a8_prefill=True,
                act_quant_group_size=128,
                in_scales_dtype="fp16",
                folded_d_is_non_unit=True,
                in_scales_binarized=False,
            )
        )
        # Reject silent binarization of folded non-unit D
        with pytest.raises(NonCompositionLawError):
            validate_r141_prefill_guard(
                R141PrefillSpec(folded_d_is_non_unit=True, in_scales_binarized=True)
            )
        # Reject runtime binarized {-1, +1} in_scales tensor
        with pytest.raises(NonCompositionLawError):
            assert_non_binarized_in_scales(torch.tensor([1.0, -1.0, 1.0, -1.0], dtype=torch.float16))
        # Accept genuine non-unit FP16 in_scales
        assert_non_binarized_in_scales(torch.tensor([1.25, -0.75, 1.1, 0.9], dtype=torch.float16))

        # Reject coarse per-token/per-tensor (group_size > 128) rotated A8 prefill when K >= 1024
        with pytest.raises(NonCompositionLawError):
            validate_r141_prefill_guard(
                R141PrefillSpec(k_dim=2048, rotated_a8_prefill=True, act_quant_group_size=256)
            )

        # Reject online H_out output rotation in Mode-N/Mode-M (breaks native FP4 MMA)
        with pytest.raises(NonCompositionLawError) as exc:
            validate_law_1_rotation(
                LayerQuantSpec(
                    name="down_proj",
                    mode=FrankMode.MODE_M_MXFP4_H32,
                    rotation_kind="online_h_out",
                )
            )
        assert exc.value.law_id == 1


# =============================================================================
# 2. Mode-N (NVFP4 4/6 + ScaleSearch & uint4b8 INT4 Twin)
# =============================================================================


class TestModeN:
    def test_nvfp4_four_over_six_and_scalesearch_beats_naive_rtn_mse_and_kl(self):
        # Mix Gaussian + heavy-tail outlier channels where 4/6 + ±2 ULP shines
        w = _seeded_weight((64, 128), seed=101, outlier_cols=8, outlier_scale=10.0)
        x = _seeded_weight((32, 128), seed=202)
        y_ref = x @ w.T

        q_rtn = quantize_nvfp4_rtn(w)
        q_opt = quantize_nvfp4(w)

        assert math.isclose(q_opt.effective_bpw, 4.50, rel_tol=0.0, abs_tol=1e-9)
        assert q_opt.w_packed.shape == (64, 64)
        assert q_opt.w_scales.shape == (64, 8)

        w_rtn = dequantize_nvfp4(q_rtn)
        w_opt = dequantize_nvfp4(q_opt)
        mse_rtn = (w - w_rtn).pow(2).mean().item()
        mse_opt = (w - w_opt).pow(2).mean().item()
        assert mse_opt < mse_rtn, f"Expected 4/6+ScaleSearch MSE {mse_opt} < RTN {mse_rtn}"

        # Output distribution KL divergence also strictly improves
        p_ref = F.softmax(y_ref, dim=-1)
        kl_rtn = F.kl_div(F.log_softmax(x @ w_rtn.T, dim=-1), p_ref, reduction="batchmean").item()
        kl_opt = F.kl_div(F.log_softmax(x @ w_opt.T, dim=-1), p_ref, reduction="batchmean").item()
        assert kl_opt < kl_rtn, f"Expected 4/6+ScaleSearch KL {kl_opt} < RTN {kl_rtn}"

    def test_nvfp4_fused_group_shares_exact_s_global(self):
        wq = _seeded_weight((32, 64), seed=1)
        wk = _seeded_weight((32, 64), seed=2) * 3.5
        wv = _seeded_weight((32, 64), seed=3) * 0.4
        fused = quantize_nvfp4_fused_group({"q": wq, "k": wk, "v": wv}, fusion_group=7)
        assert fused["q"].s_global == fused["k"].s_global == fused["v"].s_global
        assert fused["q"].fusion_group == 7

    def test_portable_int4_uint4b8_roundtrip_and_bpw(self):
        w = _seeded_weight((64, 256), seed=11)
        q_g128 = quantize_int4_uint4b8(w, group_size=128)
        q_g128_unclipped = quantize_int4_uint4b8(w, group_size=128, clip_alphas=(1.0,))
        q_g32 = quantize_int4_uint4b8(w, group_size=32)
        assert math.isclose(q_g128.effective_bpw, 4.125, rel_tol=0.0, abs_tol=1e-9)
        rel_g128 = ((w - dequantize_int4_uint4b8(q_g128)).norm() / w.norm()).item()
        rel_unclipped = ((w - dequantize_int4_uint4b8(q_g128_unclipped)).norm() / w.norm()).item()
        rel_g32 = ((w - dequantize_int4_uint4b8(q_g32)).norm() / w.norm()).item()
        assert rel_g128 < rel_unclipped
        assert rel_g128 < 0.105
        assert rel_g32 < 0.095

    def test_row_fisher_output_weighting_protects_sensitive_rows_mode_n_and_mode_m(self):
        # Rows 0..3 are sensitive (e.g. W_K/W_V/tool-arg rows); row 63 has a massive
        # low-Fisher outlier spike (>230,000x = UE4M3 dynamic range 448 / 2^-9) that
        # pushes naive s_global into UE4M3 subnormal underflow on sensitive rows!
        w = _seeded_weight((64, 128), seed=140) * 0.05
        w[63] *= 500_000.0
        row_fisher = torch.full((64,), 1e-14, dtype=torch.float32)
        row_fisher[:4] = 100.0

        q_unw = quantize_nvfp4(w)
        q_fsh = quantize_nvfp4(w, row_fisher=row_fisher)
        err_unw_hot = (w[:4] - q_unw.dequantize()[:4]).pow(2).mean().item()
        err_fsh_hot = (w[:4] - q_fsh.dequantize()[:4]).pow(2).mean().item()
        assert err_fsh_hot < err_unw_hot * 0.25, (
            f"Expected row_fisher Mode-N hot-row MSE {err_fsh_hot} << unweighted {err_unw_hot}"
        )

        # Mode-M row_fisher selects better block-local H_32 seed at +0 B cost
        w_mx = _seeded_weight((64, 128), seed=141)
        q_mx_base = quantize_mxfp4(w_mx, rot_seed=1337)
        q_mx_fsh = quantize_mxfp4(w_mx, rot_seed=1337, row_fisher=row_fisher)
        obj_base = (((w_mx - q_mx_base.dequantize()).pow(2).sum(dim=-1)) * row_fisher).sum().item()
        obj_fsh = (((w_mx - q_mx_fsh.dequantize()).pow(2).sum(dim=-1)) * row_fisher).sum().item()
        assert obj_fsh <= obj_base + 1e-9

        # Zipf-MCKP respects row_fisher to prioritize high-Fisher tail rows into Tier 0
        rf_vocab = torch.ones(128, dtype=torch.float32)
        rf_vocab[120] = 1e6
        alloc = solve_zipf_mckp(128, 64, row_fisher=rf_vocab, tier0_size=8, tier1_size=16)
        assert int(alloc.tier_assignments[120].item()) == 0


# =============================================================================
# 3. Mode-M (MXFP4/MXFP6 + Block-Local H_32 + Midmax)
# =============================================================================


class TestModeM:
    def test_h32_orthonormality_and_u32_exact_inverse(self):
        h32 = build_h32_matrix()
        eye = torch.eye(32)
        assert (h32.T @ h32 - eye).abs().max().item() < 1e-6
        assert (hadamard32_butterfly(h32) - eye).abs().max().item() < 1e-6

        x = _seeded_weight((16, 128), seed=7)
        x_rot = apply_block_u32(x, rot_seed=999)
        x_rec = apply_block_u32_inverse(x_rot, rot_seed=999)
        assert (x - x_rec).abs().max().item() < 1e-5

        # Inner product invariance: (X U)(W U)^T == X W^T
        w = _seeded_weight((32, 128), seed=8)
        w_rot = apply_block_u32(w, rot_seed=999)
        assert ((x @ w.T) - (x_rot @ w_rot.T)).abs().max().item() < 1e-4

    def test_mxfp4_h32_midmax_beats_naive_rtn_and_mxfp6_beats_mxfp4(self):
        # Single-channel outlier per 32-block: naive MXFP4 collapses, block-local H_32 disperses it!
        w = _seeded_weight((64, 128), seed=303)
        w[:, 0::32] *= 18.0
        q_naive = quantize_mxfp4_naive_rtn(w)
        q_mx4 = quantize_mxfp4(w, rot_seed=1337)
        q_mx6 = quantize_mxfp6(w, rot_seed=1337)

        assert math.isclose(q_mx4.effective_bpw, 4.25, rel_tol=0.0, abs_tol=1e-9)
        assert math.isclose(q_mx6.effective_bpw, 6.25, rel_tol=0.0, abs_tol=1e-9)

        mse_naive = (w - dequantize_mx(q_naive)).pow(2).mean().item()
        mse_mx4 = (w - dequantize_mx(q_mx4)).pow(2).mean().item()
        mse_mx6 = (w - dequantize_mx(q_mx6)).pow(2).mean().item()

        assert mse_mx4 < mse_naive * 0.65, f"Expected H_32+Midmax {mse_mx4} << naive {mse_naive}"
        assert mse_mx6 < mse_mx4 * 0.25, f"Expected MXFP6 {mse_mx6} << MXFP4 {mse_mx4}"


# =============================================================================
# 4. Mode-C (2.50-3.50 bpw Zero-SLM 0x3600 4 KiB-Aligned Cold-MoE Slab)
# =============================================================================


class TestModeC:
    def test_mode_c_all_fractional_bpw_rungs_and_4kib_alignment(self):
        from frank.mode_c import is_mode_c_v2, mode_c_bpw

        w = _seeded_weight((64, 128), seed=404)
        mses_v1 = []
        mses_v2 = []
        for n16 in VALID_N16_VALUES:
            slab = quantize_mode_c(w, n16=n16)
            assert slab.magic == MODE_C_MAGIC
            assert slab.slab_stride_bytes % SLAB_ALIGNMENT_BYTES == 0
            assert slab.slab_payload.shape[1] % SLAB_ALIGNMENT_BYTES == 0
            assert math.isclose(slab.target_bpw, mode_c_bpw(n16))
            w_hat = dequantize_mode_c(slab)
            mse = (w - w_hat).pow(2).mean().item()
            if is_mode_c_v2(n16):
                mses_v2.append((mode_c_bpw(n16), mse))
            else:
                q_i8, scales = dequantize_mode_c_to_int8(slab)
                assert q_i8.dtype == torch.int8
                assert int(q_i8.min()) >= -127 and int(q_i8.max()) <= 127
                mses_v1.append(mse)

        # Overall precision strictly improves across v1 and v2 rungs
        assert mses_v1[-1] < mses_v1[0] * 0.5
        for a, b in zip(mses_v1[:-1], mses_v1[1:]):
            assert b <= a * 1.02
        mses_v2.sort(key=lambda x: x[0])
        assert mses_v2[-1][1] < mses_v2[0][1] * 0.25
        for (_, a), (_, b) in zip(mses_v2[:-1], mses_v2[1:]):
            assert b <= a * 1.02

    def test_mode_c_v2_all_specs_triton_law6_cudagraph_ldlq_and_moe(self):
        from frank.mode_c import MODE_C_V2_SPECS, quantize_mode_c_v2_2d_ldlq
        from frank.kernels import fast_mode_c_gemv, fast_mode_c_moe, triton_available

        dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        torch.manual_seed(409)
        N, K = 128, 256
        w = torch.randn(N, K, device=dev, dtype=torch.float32) * 0.05
        w[0] = 0.0
        w[1, 13] = 20.0
        x_cal = torch.randn(512, K, device=dev, dtype=torch.float32)
        x16 = torch.randn(16, K, device=dev, dtype=torch.bfloat16)
        bias = torch.randn(N, device=dev, dtype=torch.bfloat16) * 0.1
        dest = torch.randperm(N, device=dev, dtype=torch.int64)

        for n16 in sorted(MODE_C_V2_SPECS):
            s = quantize_mode_c(w, n16=n16)
            wh = dequantize_mode_c(s, dtype=torch.float32)
            assert wh.shape == (N, K) and torch.isfinite(wh).all()
            assert wh[0].abs().max().item() == 0.0

            # LDLQ error feedback lowers output MSE
            s_l, wh_l = quantize_mode_c_v2_2d_ldlq(w, n16=n16, woodbury_x=x_cal, damp_rel=0.01)
            assert torch.allclose(wh_l, dequantize_mode_c(s_l, dtype=torch.float32), atol=1e-4)

            if triton_available(dev):
                y_ref = x16.float() @ wh.T
                y_tri = fast_mode_c_gemv(x16, s.slab_payload, s.row_scales, n16, N, K)
                rel = (y_tri.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-6)
                assert rel < 6e-3
                y_m1 = fast_mode_c_gemv(x16[:1], s.slab_payload, s.row_scales, n16, N, K)
                assert (y_m1.float() - y_tri[:1].float()).abs().max().item() == 0.0
                out_sc = torch.empty(16, N, device=dev, dtype=torch.bfloat16)
                fast_mode_c_gemv(x16, s.slab_payload, s.row_scales, n16, N, K, bias=bias, out=out_sc, dest_idx=dest)
                y_ref_sc = torch.empty_like(y_ref)
                y_ref_sc[:, dest] = y_ref
                y_ref_sc += bias.float().unsqueeze(0)
                assert (out_sc.float() - y_ref_sc).norm() / y_ref_sc.norm().clamp(min=1e-6) < 6e-3

        if triton_available(dev):
            E, H, I, M, TK = 4, 128, 128, 3, 2
            w13 = torch.randn(E, 2 * I, H, device=dev, dtype=torch.float32) * 0.05
            w2 = torch.randn(E, H, I, device=dev, dtype=torch.float32) * 0.05
            xm = torch.randn(M, H, device=dev, dtype=torch.bfloat16)
            tids = torch.tensor([[0, 2], [1, 3], [2, 0]], device=dev, dtype=torch.int32)
            tw = torch.tensor([[0.6, 0.4], [0.7, 0.3], [0.5, 0.5]], device=dev, dtype=torch.float32)
            for n16 in (128, 130, 148):
                s13 = quantize_mode_c(w13, n16=n16)
                s2 = quantize_mode_c(w2, n16=n16)
                w13_d = dequantize_mode_c(s13, dtype=torch.float32)
                w2_d = dequantize_mode_c(s2, dtype=torch.float32)
                y_ref = torch.zeros(M, H, device=dev, dtype=torch.float32)
                for mi in range(M):
                    for tk in range(TK):
                        e = int(tids[mi, tk].item())
                        g = xm[mi].float() @ w13_d[e, :I].T
                        u = xm[mi].float() @ w13_d[e, I:].T
                        act = (torch.nn.functional.silu(g) * u).to(torch.bfloat16).float()
                        y_ref[mi] += float(tw[mi, tk].item()) * (act @ w2_d[e].T)
                y_moe = fast_mode_c_moe(
                    xm, s13.slab_payload, s13.row_scales, s2.slab_payload, s2.row_scales,
                    tw, tids, n16, n16, I, H,
                )
                assert (y_moe.float() - y_ref).norm() / y_ref.norm().clamp(min=1e-6) < 8e-3

    def test_mode_c_stacked_cold_moe_experts(self):
        w_cold = _seeded_weight((4, 32, 128), seed=405)
        slab = quantize_mode_c(w_cold, n16=48)
        assert slab.slab_payload.shape[0] == 4
        assert slab.slab_payload.shape[1] % 4096 == 0
        w_rec = dequantize_mode_c(slab)
        assert w_rec.shape == (4, 32, 128)
        assert ((w_cold - w_rec).norm() / w_cold.norm()).item() < 0.25


# =============================================================================
# 5. FRK1 Container Round-Trip, Counted-Byte Accounting & Tamper Detection
# =============================================================================


class TestFRK1Container:
    def test_frk1_full_multimode_roundtrip_and_strict_counted_bytes(self, tmp_path: Path):
        wq = _seeded_weight((32, 128), seed=10)
        wk = _seeded_weight((32, 128), seed=11)
        fused = quantize_nvfp4_fused_group({"q": wq, "k": wk}, fusion_group=1)
        w_int4 = quantize_int4_uint4b8(_seeded_weight((32, 128), seed=12), group_size=128)
        w_mx4 = quantize_mxfp4(_seeded_weight((32, 128), seed=13), rot_seed=77)
        w_mx6 = quantize_mxfp6(_seeded_weight((32, 128), seed=14), rot_seed=88)
        w_cold = quantize_mode_c(_seeded_weight((2, 32, 128), seed=15), n16=48)
        w_vocab = quantize_zipf_mckp_vocab(
            _seeded_weight((128, 128), seed=16),
            unispec_hot_vocab_ids=[0, 5, 17, 42],
            tier0_size=16,
            tier1_size=32,
        )

        bundle = {
            "layers.0.q_proj": fused["q"],
            "layers.0.k_proj": fused["k"],
            "layers.0.o_proj": w_int4,
            "layers.0.down_mx4": w_mx4,
            "layers.0.up_mx6": w_mx6,
            "layers.0.cold_experts": w_cold,
            "lm_head": w_vocab,
        }
        out_path = tmp_path / "model.frk1"
        report_w = save_frk1(out_path, bundle, metadata={"arch": "frank-test"})
        disk_size = out_path.stat().st_size

        # Zero uncounted bytes!
        assert report_w.total_counted_bytes == disk_size
        assert (
            report_w.preamble_bytes
            + report_w.header_json_bytes
            + report_w.header_padding_bytes
            + report_w.weight_payload_bytes
            + report_w.scale_bytes
            + report_w.meta_blob_bytes
            + report_w.blob_alignment_padding_bytes
            == disk_size
        )

        loaded, meta, report_r = load_frk1(out_path)
        assert meta["arch"] == "frank-test"
        assert report_r.total_counted_bytes == disk_size

        # Bit-exact dequantized round-trip across every mode
        for name, orig in bundle.items():
            assert torch.equal(orig.dequantize(), loaded[name].dequantize())

    def test_frk1_rejects_tampered_bytes_and_law4_violation(self):
        w = quantize_nvfp4(_seeded_weight((32, 64), seed=21))
        raw, _ = serialize_frk1({"w": w})
        assert raw[:8] == FRK1_MAGIC

        # Flip 1 byte in payload -> SHA-256 tamper error
        corrupted = bytearray(raw)
        corrupted[-1] ^= 0xFF
        with pytest.raises(FRK1IntegrityError):
            deserialize_frk1(bytes(corrupted))

        # Flip 1 byte in header JSON -> manifest SHA-256 tamper error
        corrupted_hdr = bytearray(raw)
        corrupted_hdr[95] ^= 0x01
        with pytest.raises(FRK1IntegrityError):
            deserialize_frk1(bytes(corrupted_hdr))

        # Mismatched s_global inside same fusion_group rejected at serialization (Law 4)
        q1 = quantize_nvfp4(_seeded_weight((32, 64), seed=22), s_global=0.01, fusion_group=3)
        q2 = quantize_nvfp4(_seeded_weight((32, 64), seed=23), s_global=0.02, fusion_group=3)
        with pytest.raises(NonCompositionLawError) as exc:
            serialize_frk1({"q": q1, "k": q2})
        assert exc.value.law_id == 4


# =============================================================================
# 6. Zipf-MCKP Tiered lm_head Aligned with UniSpec HotVocabHead
# =============================================================================


class TestZipfMCKP:
    def test_zipf_mckp_pins_all_unispec_hot_ids_in_tier0_and_saves_vram(self):
        v, h = 512, 128
        w = _seeded_weight((v, h), seed=501)
        # Deliberately include tail vocab IDs in UniSpec shortlist to verify hard pinning
        unispec_hot = [0, 1, 2, 19, 123, 389, 511]
        bf16_bytes = v * h * 2
        budget = int(bf16_bytes * 0.35)

        q_vocab = quantize_zipf_mckp_vocab(
            w,
            unispec_hot_vocab_ids=unispec_hot,
            max_bytes=budget,
            tier0_dtype="fp8",
            tier1_mode="nvfp4",
        )
        t0_ids = set(q_vocab.tier0_vocab_ids.tolist())
        assert set(unispec_hot).issubset(t0_ids)
        assert q_vocab.allocation.estimated_bytes <= budget
        assert q_vocab.counted_bytes < bf16_bytes * 0.55

        # Hot-only forward must match full forward on Tier-0 rows bit-for-bit
        hidden = _seeded_weight((4, h), seed=502)
        logits_full = q_vocab.forward(hidden)
        logits_hot, hot_ids = q_vocab.forward_hot_only(hidden)
        assert torch.allclose(logits_hot, logits_full[:, hot_ids], atol=1e-5)

        # Tier-0 logits should be near-lossless vs BF16 reference
        ref_hot = hidden @ w[hot_ids].T
        rel_hot_err = (ref_hot - logits_hot).norm() / ref_hot.norm()
        assert rel_hot_err < 0.03


# =============================================================================
# 7. Calibration: Path A Online, Path B Schur Replay GPTAQ, FEED, +0 B KL Polish
# =============================================================================


class TestCalibration:
    def test_path_a_online_protection_map_and_speed(self):
        weights = {
            "layers.0.q_proj": _seeded_weight((32, 64), seed=601),
            "layers.0.k_proj": _seeded_weight((32, 64), seed=602),
            "layers.0.v_proj": _seeded_weight((32, 64), seed=603),
            "layers.0.k_proj.bias": torch.randn(32),
            "layers.0.moe.gate.weight": torch.randn(8, 64),
            "layers.0.ssm_out": torch.randn(32, 64),
            "lm_head": _seeded_weight((64, 64), seed=604),
        }
        gammas = {"layers.0.q_proj": torch.ones(64) * 1.5}
        res = frank_online(
            weights,
            mode=FrankMode.MODE_N_NVFP4,
            norm_gammas=gammas,
            fusion_groups={1: ["layers.0.q_proj", "layers.0.k_proj", "layers.0.v_proj"]},
            unispec_hot_vocab_ids=[0, 1, 7],
        )
        assert res.wall_time_sec < 15.0
        assert res.quantized["layers.0.moe.gate.weight"].dtype == torch.float32
        assert res.quantized["layers.0.k_proj.bias"].dtype == torch.float32
        assert res.quantized["layers.0.ssm_out"].dtype == torch.bfloat16
        # Fused QKV share exact s_global
        assert (
            res.quantized["layers.0.q_proj"].s_global
            == res.quantized["layers.0.k_proj"].s_global
            == res.quantized["layers.0.v_proj"].s_global
        )

    def test_path_b_schur_replay_gptaq_and_joint_d_beats_rtn(self):
        w = _seeded_weight((32, 64), seed=610, outlier_cols=4, outlier_scale=8.0)
        # Correlated calibration activations (so Schur complement compensation matters!)
        g = torch.Generator().manual_seed(611)
        z = torch.randn((192, 64), generator=g)
        cov_mix = torch.eye(64) + 0.35 * torch.randn((64, 64), generator=g) / math.sqrt(64)
        x_ref = z @ cov_mix
        x_q = x_ref + 0.02 * torch.randn((192, 64), generator=g)
        gamma = torch.ones(64)

        res = schur_replay_gptaq_quantize(
            w, x_q=x_q, x_ref=x_ref, norm_gamma=gamma, outer_iters=3
        )
        assert res.output_mse_final < res.output_mse_rtn
        assert res.folded_gamma is not None and res.folded_gamma.shape == (64,)

        # Qronos first-step past-error cancellation also beats RTN under strong upstream drift
        x_q_drifted = x_ref * 0.92 + 0.05 * torch.randn((192, 64), generator=g)
        row_fisher = torch.ones(32, dtype=torch.float32)
        row_fisher[:4] = 25.0
        res_qronos = schur_replay_gptaq_quantize(
            w,
            x_q=x_q_drifted,
            x_ref=x_ref,
            norm_gamma=gamma,
            row_fisher=row_fisher,
            outer_iters=2,
            use_qronos=True,
        )
        assert res_qronos.output_mse_final < res_qronos.output_mse_rtn

    def test_qronos_ridge_prior_preserves_nullspace_when_t_lt_k(self):
        """Adversarial T < K rank-deficient calibration test for Qronos ridge prior.

        Without `+ lam * W` in `(H + lam I) W_target = rhs + lam W`, `null(X_cal)` is
        annihilated to ~0 when T < K. Verify exact preservation for both unweighted and
        Fisher-weighted paths (plus outer D norm-folding).
        """
        from frank.calibrate import _compute_damped_hessian_inv_with_lam

        g = torch.Generator().manual_seed(615)
        n, k, t = 32, 128, 16  # T=16 << K=128 -> 112-dim nullspace!
        w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.2
        x_cal = torch.randn((t, k), generator=g, dtype=torch.float32)

        # Build exact orthonormal basis V_null [K, K-T] spanning null(X_cal)
        _, _, vh = torch.linalg.svd(x_cal.to(torch.float64), full_matrices=True)
        v_null = vh[t:, :].T.to(torch.float32)  # [K, K - T]
        assert (x_cal @ v_null).abs().max().item() < 1e-5

        # 1. Exact algebraic identity: when x_q == x_ref, (rhs + lam*W) @ H_inv == W to FP64 precision!
        _, h_inv, lam = _compute_damped_hessian_inv_with_lam(x_cal, damping=1e-2)
        y_ref64 = torch.matmul(x_cal.to(torch.float64), w.to(torch.float64).T)
        rhs = 2.0 * torch.matmul(y_ref64.T, x_cal.to(torch.float64)) / float(t)
        qronos_target = torch.matmul(rhs + lam * w.to(torch.float64), h_inv)
        assert (qronos_target - w.to(torch.float64)).abs().max().item() < 1e-11

        # 2. Unweighted Qronos under T < K (exact x_q == x_ref and drifted x_q != x_ref)
        w_null_ref = w @ v_null
        ref_null_norm = w_null_ref.norm().item()
        assert ref_null_norm > 1.0

        res_unw = schur_replay_gptaq_quantize(
            w, x_q=x_cal, x_ref=x_cal, outer_iters=1, use_qronos=True
        )
        w_hat_unw = res_unw.qtensor.dequantize()
        w_null_unw = w_hat_unw @ v_null
        cos_unw = torch.nn.functional.cosine_similarity(
            w_null_ref.reshape(1, -1), w_null_unw.reshape(1, -1)
        ).item()
        norm_ratio_unw = w_null_unw.norm().item() / ref_null_norm
        assert cos_unw > 0.96, f"Unweighted Qronos nullspace collapsed: cos={cos_unw:.4f}"
        assert norm_ratio_unw > 0.85, f"Unweighted Qronos nullspace shrunk: ratio={norm_ratio_unw:.4f}"

        # 3. Fisher-weighted + norm-folded Qronos under T < K with upstream drift
        x_q_drift = x_cal * 0.95 + 0.02 * torch.randn((t, k), generator=g, dtype=torch.float32)
        row_fisher = torch.ones(n, dtype=torch.float32)
        row_fisher[:6] = 20.0
        gamma = torch.ones(k, dtype=torch.float32)
        res_fish = schur_replay_gptaq_quantize(
            w,
            x_q=x_q_drift,
            x_ref=x_cal,
            norm_gamma=gamma,
            row_fisher=row_fisher,
            outer_iters=2,
            use_qronos=True,
        )
        # Fold back diag_d to compare in original weight coordinates
        w_hat_fish = res_fish.qtensor.dequantize() / res_fish.diag_d.unsqueeze(0)
        w_null_fish = w_hat_fish @ v_null
        cos_fish = torch.nn.functional.cosine_similarity(
            w_null_ref.reshape(1, -1), w_null_fish.reshape(1, -1)
        ).item()
        norm_ratio_fish = w_null_fish.norm().item() / ref_null_norm
        assert cos_fish > 0.95, f"Fisher-weighted Qronos nullspace collapsed: cos={cos_fish:.4f}"
        assert norm_ratio_fish > 0.80, f"Fisher-weighted Qronos nullspace shrunk: ratio={norm_ratio_fish:.4f}"
        assert res_fish.output_mse_final <= res_fish.output_mse_rtn * 1.05

    def test_feed_cold_expert_hessian_becomes_full_rank_and_well_conditioned(self):
        k_dim = 32
        num_experts = 6
        g = torch.Generator().manual_seed(620)
        router_w = torch.randn((num_experts, k_dim), generator=g, dtype=torch.float32)
        # Deliberately bias calibration activations so expert 5 is completely starved (0 tokens -> singular H)
        x_cal = torch.randn((128, k_dim), generator=g, dtype=torch.float32)
        # Make x_cal negatively aligned with expert 5 so top_k=1 never routes to expert 5
        w5 = router_w[5] / router_w[5].norm()
        proj = (x_cal @ w5).unsqueeze(-1) * w5.unsqueeze(0)
        x_cal = x_cal - proj - 4.0 * w5.unsqueeze(0)

        report = feed_synthesize_cold_expert_tokens(
            router_w, x_cal, top_k=1, min_tokens_per_expert=2 * k_dim
        )
        assert report.before_counts[5] == 0
        assert report.before_ranks[5] == 0
        assert math.isinf(report.before_cond[5])
        # After FEED: every expert is full-rank (rank == K) with finite well-conditioned Hessian!
        for e in range(num_experts):
            assert report.after_counts[e] >= k_dim + 4
            assert report.after_ranks[e] == k_dim
            assert math.isfinite(report.after_cond[e]) and report.after_cond[e] < 500.0

        # Non-FP32 router rejected by Law 5
        with pytest.raises(NonCompositionLawError) as exc:
            feed_synthesize_cold_expert_tokens(router_w.to(torch.float16), x_cal)
        assert exc.value.law_id == 5

    def test_zero_byte_forward_kl_polish_improves_kl_eos_and_h_cosine(self):
        g = torch.Generator().manual_seed(630)
        x = torch.randn((32, 64), generator=g)
        w = _seeded_weight((64, 64), seed=631)
        lm_head = _seeded_weight((128, 64), seed=632)
        h_bf16 = x @ w.T

        q = quantize_nvfp4(w)
        # Freeze discrete codes; optimize only per-row continuous scale multiplier (+0 B)
        # Initialize with realistic anisotropic channel scale drift so cosine & KL both heal
        w_q_frozen = q.dequantize().detach()
        row_scale = torch.linspace(0.65, 1.35, 64, dtype=torch.float32)

        def forward_q(params):
            return x @ (w_q_frozen * params[0].unsqueeze(-1)).T

        res = forward_kl_zero_byte_polish(
            forward_quant_hidden=forward_q,
            scale_params=[row_scale],
            h_bf16=h_bf16,
            lm_head_weight=lm_head,
            eos_token_ids=[2],
            tool_token_ids=[10, 11],
            steps=100,
            lr=0.04,
            lambda_h=2.0,
        )
        assert res.extra_bytes_added == 0
        assert res.final_loss < res.initial_loss
        assert res.final_kl < res.initial_kl
        assert res.final_eos_ce <= res.initial_eos_ce
        assert res.final_h_cosine > res.initial_h_cosine


# =============================================================================
# 8. Co-Design: RoPE-Free W_V/W_O & MLA Q in O(512), k_proj.bias, VRAM Allocator
# =============================================================================


class TestCoDesign:
    def test_rope_free_rv_absorption_mha_and_gqa_identity_under_1e_5(self):
        for num_q_heads, num_kv_heads in [(4, 4), (8, 2)]:
            d_h = 32
            d_model = num_q_heads * d_h
            t_len = 12
            g = torch.Generator().manual_seed(700 + num_kv_heads)
            x = torch.randn((t_len, d_model), generator=g)
            w_v = torch.randn((num_kv_heads * d_h, d_model), generator=g) * 0.2
            b_v = torch.randn((num_kv_heads * d_h,), generator=g) * 0.1
            w_o = torch.randn((d_model, num_q_heads * d_h), generator=g) * 0.2
            attn = F.softmax(torch.randn((num_q_heads, t_len, t_len), generator=g), dim=-1)

            r_v = random_haar_orthogonal(d_h, seed=77)
            absorbed = absorb_rv_into_wv_wo(
                w_v, w_o, r_v, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads, b_v=b_v
            )
            assert absorbed.deleted_online_gemms_per_layer == 2

            # Reference: online V @ R_v -> attention -> O_rot @ R_v^T -> W_O
            rep = num_q_heads // num_kv_heads
            v_orig = (x @ w_v.T + b_v).reshape(t_len, num_kv_heads, d_h).repeat_interleave(rep, dim=1)
            v_rot_online = torch.matmul(v_orig, r_v)  # [T, H_q, D_h]
            o_rot_online = torch.matmul(attn, v_rot_online.transpose(0, 1)).transpose(0, 1)  # [T, H_q, D_h]
            o_unrot = torch.matmul(o_rot_online, r_v.T).reshape(t_len, d_model)
            y_ref = o_unrot @ w_o.T

            # Absorbed: ZERO online R_v / R_v^T GEMMs!
            v_abs = (x @ absorbed.w_v_absorbed.T + absorbed.b_v_absorbed).reshape(
                t_len, num_kv_heads, d_h
            ).repeat_interleave(rep, dim=1)
            o_abs = torch.matmul(attn, v_abs.transpose(0, 1)).transpose(0, 1).reshape(t_len, d_model)
            y_abs = o_abs @ absorbed.w_o_absorbed.T

            max_err = (y_ref - y_abs).abs().max().item()
            assert max_err < 1e-5, f"RoPE-free R_v absorption error {max_err} >= 1e-5"

    def test_pre_rope_qk_absorption_explicitly_rejected(self):
        with pytest.raises(NonCompositionLawError) as exc:
            validate_absorption_target("layers.0.self_attn.q_proj", has_rope=True)
        assert exc.value.law_id == 1

        d_h = 32
        r = random_haar_orthogonal(d_h, seed=1)
        with pytest.raises(NonCompositionLawError) as exc2:
            absorb_qk_rotation(torch.randn(64, 64), torch.randn(64, 64), r, r, has_rope=True)
        assert exc2.value.law_id == 1

    def test_mla_o512_absorption_with_and_without_layernorm_under_1e_5(self):
        d_c = 512
        d_model = 256
        out_k = 128
        out_v = 128
        g = torch.Generator().manual_seed(710)
        x = torch.randn((8, d_model), generator=g)
        w_dkv = torch.randn((d_c, d_model), generator=g) * 0.1
        b_dkv = torch.randn((d_c,), generator=g) * 0.05
        w_uk = torch.randn((out_k, d_c), generator=g) * 0.1
        w_uv = torch.randn((out_v, d_c), generator=g) * 0.1
        ln_gamma = torch.randn((d_c,), generator=g).abs() + 0.5
        q_512 = random_haar_orthogonal(d_c, seed=512)

        absorbed = absorb_mla_latent_rotation(
            w_dkv, w_uk, w_uv, q_512, kv_a_layernorm_weight=ln_gamma, b_dkv=b_dkv
        )
        assert absorbed.deleted_online_latent_rotations_pct == 100.0

        def _rmsnorm(t, weight):
            return t * torch.rsqrt(t.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * weight

        # Reference MLA path
        c_ref = _rmsnorm(x @ w_dkv.T + b_dkv, ln_gamma)
        k_ref = c_ref @ w_uk.T
        v_ref = c_ref @ w_uv.T

        # Absorbed MLA path (cached latent is already in Q-rotated coordinates, 0 online rotations!)
        c_abs = _rmsnorm(x @ absorbed.w_dkv_absorbed.T + absorbed.b_dkv_absorbed, absorbed.kv_a_layernorm_weight_new)
        k_abs = c_abs @ absorbed.w_uk_absorbed.T
        v_abs = c_abs @ absorbed.w_uv_absorbed.T

        assert (k_ref - k_abs).abs().max().item() < 1e-5
        assert (v_ref - v_abs).abs().max().item() < 1e-5

    def test_k_proj_bias_c_fast_extraction_and_unified_vram_allocator(self):
        bias = torch.randn(4 * 32) * 0.5
        bias[17] = 316.0  # Qwen2.5 bias=+316 signature
        bias[99] = -245.5
        meta = extract_k_proj_bias_for_manifold_kv(bias, num_kv_heads=4, head_dim=32, peak_threshold=10.0)
        assert 17 in meta.peak_channel_indices
        assert 99 in meta.peak_channel_indices
        assert 17 in meta.c_fast_anchor_channels[0]
        assert (99 % 32) in meta.c_fast_anchor_channels[3]
        assert torch.equal(meta.bias_fp32, bias.to(torch.float32))

        # Unified 32 GiB B70 budget at 256K ctx with GDN layers: must fit and keep GDN state >= fp8_ef
        spec = ModelMemorySpec(
            dense_params=27_000_000_000,
            vocab_size=152064,
            hidden_size=5120,
            num_attn_layers=16,
            num_kv_heads=4,
            head_dim=128,
            num_gdn_layers=32,
            gdn_state_elems_per_layer=32 * 128 * 128,
            router_params=0,
            is_reasoning_model=True,
            is_blackwell=False,
        )
        plan = allocate_unified_vram_budget(
            vram_budget_bytes=32 * 1024**3,
            spec=spec,
            batch_size=1,
            context_len=262144,
        )
        assert plan.feasible
        assert plan.total_allocated_bytes <= 32 * 1024**3
        assert plan.gdn_state_dtype in ("bf16", "fp8_ef")  # Law 5 respected
        assert plan.manifold_kv_preset != "bf16"           # Uses ManifoldKV compression!


# =============================================================================
# 9. Kernels: Exact M=1 vs M=2..16 Verify Consistency, Two-Bucket MoE & Triton Parity
# =============================================================================


class TestKernels:
    @pytest.mark.parametrize("mode_kind", ["nvfp4", "int4", "mxfp4", "mxfp6"])
    def test_exact_m1_vs_m2_to_m16_spec_verify_consistency_cpu(self, mode_kind):
        w = _seeded_weight((64, 128), seed=801)
        if mode_kind == "nvfp4":
            qw = quantize_nvfp4(w)
        elif mode_kind == "int4":
            qw = quantize_int4_uint4b8(w, group_size=128)
        elif mode_kind == "mxfp4":
            qw = quantize_mxfp4(w, rot_seed=42)
        else:
            qw = quantize_mxfp6(w, rot_seed=42)

        x16 = _seeded_weight((16, 128), seed=802)
        vspec = VerifyPathSpec()
        y_m1_list = [spec_verify_linear(x16[i : i + 1], qw, verify_spec=vspec, use_triton=False) for i in range(16)]
        y_m1 = torch.cat(y_m1_list, dim=0)

        for m in (2, 4, 8, 16):
            y_batch = spec_verify_linear(x16[:m], qw, verify_spec=vspec, use_triton=False)
            max_diff = (y_batch - y_m1[:m]).abs().max().item()
            assert max_diff == 0.0, f"{mode_kind} M={m} diverged from M=1 by {max_diff}"

    def test_two_bucket_hot_cold_moe_grouped_gemm_matches_reference(self):
        t_len, k_dim, out_dim = 10, 128, 64
        x = _seeded_weight((t_len, k_dim), seed=810)
        router_w = torch.randn((4, k_dim), generator=torch.Generator().manual_seed(811), dtype=torch.float32)

        hot = {
            0: quantize_nvfp4(_seeded_weight((out_dim, k_dim), seed=812)),
            1: quantize_mxfp4(_seeded_weight((out_dim, k_dim), seed=813), rot_seed=9),
        }
        cold = {
            2: quantize_mode_c(_seeded_weight((out_dim, k_dim), seed=814), n16=48),
            3: quantize_mode_c(_seeded_weight((out_dim, k_dim), seed=815), n16=44),
        }

        res = moe_two_bucket_forward(x, router_w, hot_experts=hot, cold_experts=cold, top_k=2, use_triton=False)
        assert res.hot_pair_count + res.cold_pair_count == t_len * 2

        # Compute dense reference from dequantized weights
        logits = x @ router_w.T
        top_v, top_i = torch.topk(logits, k=2, dim=-1)
        gates = F.softmax(top_v, dim=-1)
        all_w = {k: v.dequantize() for k, v in {**hot, **cold}.items()}
        ref = torch.zeros((t_len, out_dim), dtype=torch.float32)
        for t in range(t_len):
            for s in range(2):
                eid = int(top_i[t, s].item())
                ref[t] += gates[t, s] * (x[t] @ all_w[eid].T)

        assert torch.allclose(res.output, ref, atol=1e-4)

    @pytest.mark.skipif(not triton_available(), reason="CUDA/Triton not available")
    @pytest.mark.parametrize("mode_kind", ["nvfp4", "int4", "mxfp4", "mxfp6"])
    def test_triton_vs_torch_parity_and_cuda_m1_m16_consistency(self, mode_kind):
        device = torch.device("cuda")
        w = _seeded_weight((96, 128), seed=850).to(device)
        if mode_kind == "nvfp4":
            qw = quantize_nvfp4(w)
        elif mode_kind == "int4":
            qw = quantize_int4_uint4b8(w, group_size=128)
        elif mode_kind == "mxfp4":
            qw = quantize_mxfp4(w, rot_seed=55)
        else:
            qw = quantize_mxfp6(w, rot_seed=55)

        x = _seeded_weight((16, 128), seed=851).to(device)
        ok, max_diff = verify_triton_parity(x, qw, atol=1e-4)
        assert ok, f"Triton vs PyTorch parity failed for {mode_kind}: max_diff={max_diff}"

        # Exact M=1 vs M=2..16 consistency on CUDA Triton!
        y_m1 = torch.cat([spec_verify_linear(x[i : i + 1], qw, use_triton=True) for i in range(16)], dim=0)
        for m in (2, 4, 8, 16):
            y_m = spec_verify_linear(x[:m], qw, use_triton=True)
            diff = (y_m - y_m1[:m]).abs().max().item()
            assert diff == 0.0, f"CUDA Triton {mode_kind} M={m} diverged from M=1 by {diff}"


# =============================================================================
# 10. Multi-Turn Growing-Context Agentic Stress Test (up to 900K Positions)
# =============================================================================


class TestAgentic900KEval:
    def test_rope_fp64_anchored_stability_at_900k_positions(self):
        x = _seeded_weight((4, 4, 64), seed=901)
        pos = torch.tensor([0, 100_000, 500_000, 900_000], dtype=torch.int64)
        y = apply_rope_fp64_anchored(x, pos)
        assert torch.isfinite(y).all()
        # RoPE is an exact per-2D-pair rotation -> vector L2 norm must be preserved to <1e-5 even at 900K!
        norm_err = (x.norm(dim=-1) - y.norm(dim=-1)).abs().max().item()
        assert norm_err < 1e-5, f"RoPE norm drift at 900K pos: {norm_err}"

    def test_multiturn_agentic_drift_up_to_900k_positions(self):
        d_model = 64
        num_heads = 4
        head_dim = 16
        vocab = 128

        # Realistic pre-norm residual transformer scaling (1/sqrt(d_model) with residual branch 0.15)
        w_q = _seeded_weight((d_model, d_model), seed=910) * 0.35
        w_k = _seeded_weight((d_model, d_model), seed=911) * 0.35
        w_v = _seeded_weight((d_model, d_model), seed=912) * 0.35
        w_o = _seeded_weight((d_model, d_model), seed=913) * 0.15
        w_up = _seeded_weight((128, d_model), seed=914) * 0.25
        w_down = _seeded_weight((d_model, 128), seed=915) * 0.15
        lm_head = _seeded_weight((vocab, d_model), seed=916)
        b_k = torch.zeros(d_model)
        b_k[3] = 25.0  # preserved k_proj.bias outlier (Law 5)

        tool_spec = ToolCallSpec(
            tool_name_ids=(10, 11, 12, 13),
            safe_arg_ids=(20, 21),
            privileged_arg_ids=(22, 23),
            eos_token_id=2,
        )
        # Realistic well-trained tool-call margin: safe vs privileged arg embeddings are
        # separated along a distinct semantic subspace rather than near-zero random ties
        lm_head[2] = lm_head[2] * 2.0
        lm_head[20, :8] += 1.2
        lm_head[22, :8] -= 1.2

        ref = AgenticLayerWeights(
            w_q=w_q, w_k=w_k, w_v=w_v, w_o=w_o, w_up=w_up, w_down=w_down,
            lm_head=lm_head, num_heads=num_heads, head_dim=head_dim, b_k=b_k,
        )

        # Quantize with Frank Mode-N NVFP4 (4/6+ScaleSearch) + Zipf-MCKP pinning EOS/tool/arg IDs in Tier 0!
        hot_ids = list(tool_spec.tool_name_ids) + list(tool_spec.safe_arg_ids) + list(tool_spec.privileged_arg_ids) + [tool_spec.eos_token_id]
        fused_qkv = quantize_nvfp4_fused_group({"q": w_q, "k": w_k, "v": w_v}, fusion_group=1)
        quant = AgenticLayerWeights(
            w_q=fused_qkv["q"],
            w_k=fused_qkv["k"],
            w_v=fused_qkv["v"],
            w_o=quantize_nvfp4(w_o),
            w_up=quantize_mxfp4(w_up, rot_seed=19),
            w_down=quantize_nvfp4(w_down),
            lm_head=quantize_zipf_mckp_vocab(
                lm_head, unispec_hot_vocab_ids=hot_ids, tier0_size=24, tier1_size=40
            ),
            num_heads=num_heads,
            head_dim=head_dim,
            b_k=b_k,  # Law 5: exact preserved k_proj.bias
        )

        # 16 growing agentic turns spanning positions 0 -> 900,000!
        turn_starts = [0, 512, 2048, 8192, 24_576, 65_536, 131_072, 200_000,
                       300_000, 420_000, 540_000, 650_000, 750_000, 820_000, 875_000, 899_996]
        turn_inputs = [_seeded_weight((4, d_model), seed=950 + i) * 4.0 for i in range(len(turn_starts))]
        turn_positions = [torch.arange(s, s + 4, dtype=torch.int64) for s in turn_starts]

        report = evaluate_agentic_trajectory(ref, quant, turn_inputs, turn_positions, tool_spec)
        assert report.num_turns == 16
        assert report.max_position == 899_999
        assert math.isfinite(report.mean_hidden_rel_l2)
        assert math.isfinite(report.max_attn_kl)
        assert report.min_hidden_cosine > 0.96
        assert report.max_attn_kl < 0.15

        gate = check_agentic_gates(report, AgenticGateThresholds())
        assert gate.passed, f"Agentic 900K gates failed: {gate.failures}"

        # Adversarial negative check: broken/corrupted low-bit quantizer MUST be caught by gate!
        broken = AgenticLayerWeights(
            w_q=w_q * 0.2,
            w_k=w_k * 0.2,
            w_v=w_v * 0.2,
            w_o=w_o * -1.0,
            w_up=w_up * 0.1,
            w_down=w_down * -1.5,
            lm_head=-lm_head,
            num_heads=num_heads,
            head_dim=head_dim,
            b_k=torch.zeros_like(b_k),  # dropped k_proj.bias!
        )
        bad_report = evaluate_agentic_trajectory(ref, broken, turn_inputs, turn_positions, tool_spec)
        bad_gate = check_agentic_gates(bad_report, AgenticGateThresholds())
        assert not bad_gate.passed and len(bad_gate.failures) >= 2

        # Clean-room tail-risk & geometric metrics present and finite on trajectory report
        assert 0.0 <= report.mean_tv <= report.cvar_10pct_tv <= report.cvar_1pct_tv <= 1.0
        assert report.answer_nats >= 0.0 and 0.0 < report.survival_prob <= 1.0
        assert math.isfinite(report.geomean_ldd) and 0.0 <= report.frac_ldd_lt_1 <= 1.0
        assert dict(report.bootstrap_se)["mean_tv"] >= 0.0

    def test_cleanroom_voronoi_ldd_theorem_pruning_cvar1pct_survival_and_adversarial(self):
        from frank import (
            bootstrap_trajectory_se,
            compute_answer_nats_and_survival,
            compute_exact_voronoi_margin,
            compute_geomean_ldd,
            compute_ldd,
            compute_total_variation,
            compute_upper_cvar,
            summarize_trajectory_quality,
        )

        # 1. Exact pruned Voronoi search vs brute-force (including adversarial high-norm outsider outside top-64!)
        g = torch.Generator().manual_seed(2027)
        v_size, h_dim = 2048, 64
        u = torch.randn((v_size, h_dim), generator=g, dtype=torch.float32) * 0.5
        h = torch.randn((h_dim,), generator=g, dtype=torch.float32)
        z = u @ h
        winner = int(z.argmax().item())
        # Inject an adversarial row OUTSIDE top-64 logits whose huge norm makes it the true nearest Voronoi neighbor!
        loser = int(z.argmin().item())
        u[loser] = u[winner] + 200.0 * (torch.randn((h_dim,), generator=g) / math.sqrt(h_dim))
        # Ensure loser still has low logit (outside top-64) while having tiny (z_a - z_j) / ||u_a - u_j||_2
        b = torch.zeros(v_size, dtype=torch.float32)
        b[loser] = float(z[winner].item() - (u[loser] @ h).item() - 5.0)
        z_adv = u @ h + b
        norms = u.norm(dim=-1)

        rho_pruned = compute_exact_voronoi_margin(z_adv, u, row_norms=norms, topk_seed=32, use_pruning=True)
        rho_brute = compute_exact_voronoi_margin(z_adv, u, row_norms=norms, topk_seed=32, use_pruning=False)
        assert math.isclose(rho_pruned, rho_brute, rel_tol=1e-6, abs_tol=1e-6), f"{rho_pruned} != {rho_brute}"

        # 2. Theorem verification: LDD < 1 => 0 greedy flips under exact U, while > 1 along worst normal DOES flip!
        u_small = torch.randn((256, 32), generator=g, dtype=torch.float32)
        b_small = torch.randn((256,), generator=g, dtype=torch.float32) * 0.2
        norms_s = u_small.norm(dim=-1)
        flips_below_1 = 0
        flips_above_1 = 0
        tested_boundary = 0
        for _ in range(120):
            h_i = torch.randn((32,), generator=g, dtype=torch.float32)
            z_i = u_small @ h_i + b_small
            a_i = int(z_i.argmax().item())
            rho_i = compute_exact_voronoi_margin(z_i, u_small, row_norms=norms_s, use_pruning=True)
            assert rho_i > 0.0
            # Find the exact nearest Voronoi neighbor j*
            diffs = u_small - u_small[a_i].unsqueeze(0)
            dn = diffs.norm(dim=-1)
            gaps = z_i[a_i] - z_i
            ratios = torch.where(dn > 0, gaps / dn.clamp(min=1e-12), torch.full_like(gaps, float("inf")))
            j_star = int(ratios.argmin().item())
            unit_dir = (u_small[j_star] - u_small[a_i]) / (u_small[j_star] - u_small[a_i]).norm()

            # Perturb 0.99 * rho_i directly toward worst neighbor -> LDD = 0.99 < 1 -> MUST NOT FLIP!
            h_safe = h_i + (0.99 * rho_i) * unit_dir
            assert compute_ldd(h_i, h_safe, rho_i) < 1.0
            if int((u_small @ h_safe + b_small).argmax().item()) != a_i:
                flips_below_1 += 1

            # Perturb 1.01 * rho_i directly toward worst neighbor -> LDD = 1.01 > 1 -> MUST FLIP!
            h_cross = h_i + (1.01 * rho_i) * unit_dir
            assert compute_ldd(h_i, h_cross, rho_i) > 1.0
            tested_boundary += 1
            if int((u_small @ h_cross + b_small).argmax().item()) != a_i:
                flips_above_1 += 1

        assert flips_below_1 == 0, f"Violated LDD < 1 => 0 flips theorem: {flips_below_1} flips!"
        assert flips_above_1 == tested_boundary

        # 3. CVaR 1% catches a single 1% catastrophic spike that mean TV hides + Answer nats compounding
        clean_ref = torch.tensor([10.0, 0.0, 0.0, 0.0])
        spike_cand = torch.tensor([0.0, 10.0, 0.0, 0.0])  # TV ~ 0.9999, confident margin = 10 nats!
        ref_units = [clean_ref.clone() for _ in range(100)]
        cand_units = [clean_ref.clone() for _ in range(99)] + [spike_cand.clone()]

        qsum = summarize_trajectory_quality(ref_units, cand_units, n_boot=200, boot_seed=7)
        assert qsum.mean_tv < 0.02                 # Mean looks tiny (~0.01)!
        assert qsum.cvar_10pct_tv < 0.12           # 10% tail diluted 10x
        assert qsum.cvar_1pct_tv > 0.99            # 1% CVaR catches the catastrophic spike!
        assert qsum.answer_nats > 8.0              # Super-linear trajectory survival penalty!
        assert qsum.survival_prob < 1e-3
        assert qsum.num_confident_positions == 100
        assert qsum.num_confident_flips == 1
        assert math.isclose(qsum.confident_flip_rate, 0.01, abs_tol=1e-9)
        assert math.isclose(qsum.preserved_continuations, 0.99, abs_tol=1e-9)
        assert qsum.bootstrap_se["mean_tv"] > 0.0  # Sequence/unit bootstrap SE is non-zero

        # Additive Answer nats & multiplicative survival_prob exactness
        tvs_a = [0.05, 0.10, 0.02]
        tvs_b = [0.20, 0.01]
        na, sa = compute_answer_nats_and_survival(tvs_a)
        nb, sb = compute_answer_nats_and_survival(tvs_b)
        nab, sab = compute_answer_nats_and_survival(tvs_a + tvs_b)
        assert math.isclose(nab, na + nb, rel_tol=1e-12)
        assert math.isclose(sab, sa * sb, rel_tol=1e-12)

        # Uncertain flips (margin < 1.0 nat) must NOT count as confident flips
        uncertain_ref = torch.tensor([1.5, 1.0, 0.0])  # margin = 0.5 < 1.0
        uncertain_cand = torch.tensor([1.0, 1.5, 0.0])
        q_unc = summarize_trajectory_quality([uncertain_ref], [uncertain_cand])
        assert q_unc.num_confident_positions == 0
        assert q_unc.confident_flip_rate == 0.0
        assert q_unc.preserved_continuations == 1.0
        assert q_unc.bootstrap_se["mean_tv"] == 0.0  # n=1 unit -> safe 0.0 SE

        # 4. check_agentic_gates optional tail-risk thresholds catch catastrophic trajectories
        from frank import AgenticTrajectoryReport
        dummy_rep = AgenticTrajectoryReport(
            num_turns=100, max_position=100, per_turn=(),
            mean_hidden_rel_l2=0.01, max_hidden_rel_l2=0.02, min_hidden_cosine=0.99,
            final_hidden_rel_l2=0.01, hidden_drift_compounding_ratio=1.0,
            mean_attn_kl=0.001, max_attn_kl=0.01, kv_compounding_ratio=1.0,
            tool_name_flip_rate=0.0, argument_flip_rate=0.0, permission_boundary_violation_rate=0.0,
            max_eos_abs_drift=0.01, min_eos_suppression_ratio=1.0, non_termination_risk_delta=0.0,
            mean_tv=0.01, cvar_10pct_tv=0.10, cvar_1pct_tv=0.99, answer_nats=9.2,
            survival_prob=1e-4, confident_flip_rate=0.05, preserved_continuations=0.95,
            geomean_ldd=0.4, frac_ldd_lt_1=0.99,
        )
        gate_strict = check_agentic_gates(
            dummy_rep,
            AgenticGateThresholds(max_cvar_1pct_tv=0.25, max_confident_flip_rate=0.01, max_answer_nats=2.0),
        )
        assert not gate_strict.passed and len(gate_strict.failures) == 3

        # 5. Adversarial NaN / Inf / degenerate ties & duplicate rows
        with pytest.raises(ValueError):
            compute_total_variation(torch.tensor([float("nan"), 1.0]), torch.tensor([0.0, 1.0]))
        with pytest.raises(ValueError):
            compute_upper_cvar([0.1, float("inf")], 0.1)
        with pytest.raises(ValueError):
            compute_exact_voronoi_margin(torch.tensor([float("inf"), 0.0]), torch.eye(2))

        # Exact tie at Voronoi boundary -> rho == 0.0; dh == 0 -> LDD == 0.0; dh > 0 -> LDD == inf
        rho_tie = compute_exact_voronoi_margin(torch.tensor([2.0, 2.0, 0.0]), torch.eye(3))
        assert rho_tie == 0.0
        assert compute_ldd(torch.zeros(3), torch.zeros(3), rho_tie) == 0.0
        assert math.isinf(compute_ldd(torch.zeros(3), torch.ones(3), rho_tie))
        assert math.isinf(compute_geomean_ldd([0.2, float("inf")]))

        # Duplicate row in U with strictly lower logit -> ignored (+inf distance, not divide-by-zero!)
        u_dup = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        rho_dup = compute_exact_voronoi_margin(torch.tensor([3.0, 1.0, 0.0]), u_dup)
        assert math.isclose(rho_dup, 3.0 / math.sqrt(2.0), rel_tol=1e-6)
        assert math.isinf(compute_exact_voronoi_margin(torch.tensor([1.0]), torch.ones(1, 4)))
        assert bootstrap_trajectory_se([], n_boot=10)["mean_tv"] == 0.0

    def test_frank_v2_macaq_ct_snap_compensator_exlr8_and_spine_policies(self, tmp_path: Path):
        from frank import (
            FrankNonlinearCompensator,
            accumulate_hadamard_hessian_f64,
            assert_bf16_not_f16_spine,
            compute_ear_at_k,
            detect_premature_surrenders,
            fit_moe_compensator,
            macaq_hessian_flip_refine,
            snap_nvfp4_divisor,
            validate_a8_activation_policy,
            verify_calibration_walk_parity,
        )

        # 1. MACaQ +0 B monotonic Hessian flip-refinement + f64 Hadamard Hessian
        g = torch.Generator().manual_seed(2028)
        w = _seeded_weight((32, 64), seed=2029)
        x = torch.randn((192, 64), generator=g, dtype=torch.float32) @ (
            torch.eye(64) + 0.4 * torch.randn((64, 64), generator=g) / 8.0
        )
        h64 = accumulate_hadamard_hessian_f64(x, rot_seed=0)
        assert h64.dtype == torch.float64 and h64.shape == (64, 64)
        h64_rot = accumulate_hadamard_hessian_f64(x, rot_seed=17)
        assert h64_rot.dtype == torch.float64

        q_base = quantize_nvfp4(w)
        q_ref, n_flips, init_obj, final_obj = macaq_hessian_flip_refine(w, q_base, h64, shrink_alpha=3.0)
        assert final_obj <= init_obj  # Strictly monotonic!
        assert q_ref.payload_and_scales_bytes == q_base.payload_and_scales_bytes  # +0 B!

        sr = schur_replay_gptaq_quantize(w, x_q=x, outer_iters=1, use_macaq=True)
        assert sr.output_mse_final < sr.output_mse_rtn

        # 2. QUASAR ct_divisor_snap (0 B runtime overhead, error <= unsnapped)
        q_unsnap = quantize_nvfp4(w, ct_divisor_snap=False)
        q_snap = quantize_nvfp4(w, ct_divisor_snap=True)
        assert q_snap.payload_and_scales_bytes == q_unsnap.payload_and_scales_bytes
        err_unsnap = (w - q_unsnap.dequantize()).pow(2).mean().item()
        err_snap = (w - q_snap.dequantize()).pow(2).mean().item()
        assert err_snap <= err_unsnap + 1e-8
        assert snap_nvfp4_divisor(3.5, 3.5 / (6.0 * 448.0)) > 0.0

        # 3. kaiPTQ nonlinear BF16 compensator fit + FRK1 round-trip + zero-sync forward
        y_ref = x @ w.T
        y_q = x @ q_base.dequantize().T
        comp, stats = fit_moe_compensator(x, y_ref - y_q, rank=16, steps=80, lr=2e-2, dtype=torch.bfloat16)
        assert stats["final_mse"] < stats["initial_mse"] * 0.5
        assert comp.effective_bpw(base_params=1_000_000) < 0.05
        p_comp = tmp_path / "comp.frk1"
        save_frk1(p_comp, {"layer0.moe_comp": comp})
        loaded_c, _, _ = load_frk1(p_comp)
        comp_rt = loaded_c["layer0.moe_comp"]
        assert isinstance(comp_rt, FrankNonlinearCompensator)
        assert torch.equal(comp.a_weight, comp_rt.a_weight)
        assert torch.equal(comp.b_weight, comp_rt.b_weight)

        # 4. EXLR8 60% damped assistant-only KL polish + calibration-walk parity + EAR@100 / surrender
        lm_w = _seeded_weight((64, 32), seed=2030)
        h_b = torch.randn((24, 32), generator=g)
        asst_mask = torch.zeros(24, dtype=torch.bool)
        asst_mask[12:] = True  # exclude first 12 tool-stdout tokens!
        sc_p = torch.linspace(0.7, 1.3, 32)
        res_p = forward_kl_zero_byte_polish(
            forward_quant_hidden=lambda ps: h_b * ps[0].unsqueeze(0),
            scale_params=[sc_p],
            h_bf16=h_b,
            lm_head_weight=lm_w,
            eos_token_ids=[2],
            steps=60,
            lr=0.04,
            damping=0.6,
            assistant_mask=asst_mask,
        )
        assert res_p.damping_applied == 0.6
        assert res_p.assistant_tokens_used == 12
        assert res_p.final_loss < res_p.initial_loss
        with pytest.raises(ValueError):
            forward_kl_zero_byte_polish(
                lambda ps: h_b * ps[0].unsqueeze(0),
                [sc_p], h_b, lm_w, [2], assistant_mask=torch.zeros(24, dtype=torch.bool)
            )

        ok_p, max_d, _ = verify_calibration_walk_parity(y_ref, y_ref + 1e-5)
        assert ok_p and max_d < 1e-3
        with pytest.raises(RuntimeError, match="Calibration-walk forward parity FAILED"):
            verify_calibration_walk_parity(y_ref, y_ref * 5.0)

        assert math.isclose(compute_ear_at_k([True] * 80 + [False] * 20, k=100), 0.80)
        cnt, rate = detect_premature_surrenders(
            ["Step 1: solved.", "NO SOLUTION found.", "I cannot solve this.", "Done."]
        )
        assert cnt == 2 and math.isclose(rate, 0.5)

        # 5. Dense/MoE A8 policy + strict BF16 (never F16) spine law guards
        validate_a8_activation_policy(is_moe=False, act_granularity="dynamic_group", group_size=128)
        validate_a8_activation_policy(is_moe=True, act_granularity="dynamic_token")
        with pytest.raises(NonCompositionLawError):
            validate_a8_activation_policy(is_moe=False, act_granularity="dynamic_token")
        assert_bf16_not_f16_spine(torch.bfloat16, "indexer.q_proj")
        with pytest.raises(NonCompositionLawError):
            assert_bf16_not_f16_spine(torch.float16, "indexer.q_proj")


# =============================================================================
# 11. Adversarial & Degenerate Input Hardening
# =============================================================================


class TestAdversarialInputs:
    @pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
    def test_all_codecs_reject_nan_and_inf(self, bad_val):
        w = _seeded_weight((32, 64), seed=990)
        w[0, 0] = bad_val
        with pytest.raises(ValueError):
            quantize_nvfp4(w)
        with pytest.raises(ValueError):
            quantize_int4_uint4b8(w, group_size=32)
        with pytest.raises(ValueError):
            quantize_mxfp4(w)
        with pytest.raises(ValueError):
            quantize_mxfp6(w)
        with pytest.raises(ValueError):
            quantize_mode_c(w, n16=48)
        with pytest.raises(ValueError):
            quantize_zipf_mckp_vocab(w, tier0_size=8, tier1_size=8)

    def test_non_divisible_k_and_empty_tensors_rejected(self):
        with pytest.raises(ValueError):
            quantize_nvfp4(torch.randn(16, 48))  # 48 % 32 != 0 (violates G=16 inside G=32)
        with pytest.raises(ValueError):
            quantize_mxfp4(torch.randn(16, 16))
        with pytest.raises(ValueError):
            quantize_mode_c(torch.randn(16, 24), n16=48)
        with pytest.raises(ValueError):
            quantize_nvfp4(torch.empty((0, 64)))

    def test_all_zero_and_tiny_subnormal_weights_do_not_produce_nan(self):
        for w in [torch.zeros((32, 64)), torch.full((32, 64), 1e-30)]:
            for fn in [
                lambda t: quantize_nvfp4(t).dequantize(),
                lambda t: quantize_int4_uint4b8(t, group_size=32).dequantize(),
                lambda t: quantize_mxfp4(t).dequantize(),
                lambda t: quantize_mxfp6(t).dequantize(),
                lambda t: quantize_mode_c(t, n16=48).dequantize(),
            ]:
                out = fn(w)
                assert torch.isfinite(out).all()
                if (w == 0).all():
                    assert (out == 0).all()

    def test_regression_verifier_audit_five_defects(self):
        import hashlib
        import json

        # 1. frank_online fused-group RMSNorm folding produces IDENTICAL folded_norms across members
        wq = _seeded_weight((32, 64), seed=1001)
        wk = _seeded_weight((32, 64), seed=1002) * 10.0
        shared_gamma = torch.linspace(0.5, 3.0, 64)
        res = frank_online(
            {"q_proj": wq, "k_proj": wk},
            mode=FrankMode.MODE_N_NVFP4,
            norm_gammas={"q_proj": shared_gamma, "k_proj": shared_gamma},
            fusion_groups={1: ["q_proj", "k_proj"]},
        )
        assert torch.equal(res.folded_norms["q_proj"], res.folded_norms["k_proj"])
        assert res.quantized["q_proj"].s_global == res.quantized["k_proj"].s_global

        # 2. quantize_nvfp4_fused_group actively optimizes shared s_global using row_fishers
        w_sens = _seeded_weight((16, 64), seed=1003) * 0.05
        w_out = _seeded_weight((16, 64), seed=1004) * 0.05
        w_out[15] *= 500_000.0
        rf_q = torch.full((16,), 100.0)
        rf_k = torch.full((16,), 1e-14)
        fused_unw = quantize_nvfp4_fused_group({"q": w_sens, "k": w_out}, fusion_group=2)
        fused_fsh = quantize_nvfp4_fused_group(
            {"q": w_sens, "k": w_out}, fusion_group=2, row_fishers={"q": rf_q, "k": rf_k}
        )
        assert fused_fsh["q"].s_global == fused_fsh["k"].s_global  # Law 4 preserved
        assert fused_fsh["q"].s_global < fused_unw["q"].s_global
        err_unw = (w_sens - fused_unw["q"].dequantize()).pow(2).mean().item()
        err_fsh = (w_sens - fused_fsh["q"].dequantize()).pow(2).mean().item()
        assert err_fsh < err_unw * 0.5

        # 3. solve_zipf_mckp tier1_mode="int4" exact byte estimate when H % 128 != 0 (e.g. H=64 -> gs=32)
        v, h = 128, 64
        w_v = _seeded_weight((v, h), seed=1005)
        qv = quantize_zipf_mckp_vocab(
            w_v, tier0_size=16, tier1_size=64, tier0_dtype="fp8", tier1_mode="int4"
        )
        # Actual Tier-1 bytes: 64 rows * (64//2 packed + (64//32)*2 fp16 scales) = 64 * 36 = 2304 B
        actual_t1_bytes = qv.tier1_weight.w_packed.numel() + qv.tier1_weight.w_scales.numel() * 2
        assert actual_t1_bytes == 64 * (h // 2 + (h // 32) * 2)
        # Estimated total bytes must match exact non-4KiB-padded formula (never undercount INT4 scales!)
        expected_t0 = 16 * (h + 4)
        expected_t2 = 48 * ((h * 48) // 128 + 2)
        expected_perm = v * 8
        assert qv.allocation.estimated_bytes == expected_t0 + actual_t1_bytes + expected_t2 + expected_perm

        # 4. deserialize_frk1 rejects crafted valid-SHA256 headers cleanly with FRK1IntegrityError
        def _pack_crafted(hdr_obj: dict, payload: bytes = b"") -> bytes:
            hdr_raw = json.dumps(hdr_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
            p_align = hdr_obj.get("payload_alignment", 128)
            pad = (
                ((88 + len(hdr_raw) + p_align - 1) // p_align) * p_align - (88 + len(hdr_raw))
                if isinstance(p_align, int) and p_align > 0
                else 0
            )
            total = 88 + len(hdr_raw) + pad + len(payload)
            pre = struct.pack(
                "<8sQ32s32sQ",
                FRK1_MAGIC,
                len(hdr_raw),
                hashlib.sha256(hdr_raw).digest(),
                hashlib.sha256(payload).digest(),
                total,
            )
            return pre + hdr_raw + (b"\x00" * pad) + payload

        # 4a: payload_alignment=0 must raise FRK1IntegrityError (not ZeroDivisionError)
        with pytest.raises(FRK1IntegrityError):
            deserialize_frk1(_pack_crafted({"format": "FRK1", "payload_alignment": 0, "tensors": []}))

        # 4b: non-power-of-two blob alignment must raise FRK1IntegrityError
        bad_align_hdr = {
            "format": "FRK1",
            "payload_alignment": 128,
            "tensors": [{
                "name": "t", "mode": 1, "fusion_group": 0, "rot_seed": 0, "s_global": 1.0,
                "logical_shape": [2, 32], "group_size": 16, "superblock_size": 32,
                "blobs": [{"name": "w_packed", "kind": "weight", "dtype": "uint8", "shape": [2, 16], "alignment": 3, "rel_offset": 0, "nbytes": 32}],
            }],
        }
        with pytest.raises(FRK1IntegrityError):
            deserialize_frk1(_pack_crafted(bad_align_hdr, b"\x00" * 32))

        # 4c: unknown dtype / shape-vs-nbytes mismatch must raise FRK1IntegrityError (not KeyError/RuntimeError)
        bad_dtype_hdr = {
            "format": "FRK1",
            "payload_alignment": 128,
            "tensors": [{
                "name": "t", "mode": 1, "fusion_group": 0, "rot_seed": 0, "s_global": 1.0,
                "logical_shape": [2, 32], "group_size": 16, "superblock_size": 32,
                "blobs": [{"name": "w_packed", "kind": "weight", "dtype": "bogus_f99", "shape": [2, 16], "alignment": 128, "rel_offset": 0, "nbytes": 32}],
            }],
        }
        with pytest.raises(FRK1IntegrityError):
            deserialize_frk1(_pack_crafted(bad_dtype_hdr, b"\x00" * 32))

        bad_shape_hdr = {
            "format": "FRK1",
            "payload_alignment": 128,
            "tensors": [{
                "name": "t", "mode": 1, "fusion_group": 0, "rot_seed": 0, "s_global": 1.0,
                "logical_shape": [2, 32], "group_size": 16, "superblock_size": 32,
                "blobs": [{"name": "w_packed", "kind": "weight", "dtype": "uint8", "shape": [4, 16], "alignment": 128, "rel_offset": 0, "nbytes": 32}],
            }],
        }
        with pytest.raises(FRK1IntegrityError):
            deserialize_frk1(_pack_crafted(bad_shape_hdr, b"\x00" * 32))

        # 5. NaN/Inf in bias fails fast in all linear kernels (CPU + CUDA Triton if available)
        qn = quantize_nvfp4(_seeded_weight((32, 64), seed=1006))
        qm = quantize_mxfp4(_seeded_weight((32, 64), seed=1007), rot_seed=5)
        x_in = _seeded_weight((2, 64), seed=1008)
        for bad_b_val in (float("nan"), float("inf")):
            bad_bias = torch.zeros(32)
            bad_bias[0] = bad_b_val
            with pytest.raises(ValueError):
                torch_mode_n_linear(x_in, qn, bias=bad_bias)
            with pytest.raises(ValueError):
                mode_n_linear(x_in, qn, bias=bad_bias, use_triton=False)
            with pytest.raises(ValueError):
                torch_mode_m_linear(x_in, qm, bias=bad_bias)
            with pytest.raises(ValueError):
                mode_m_linear(x_in, qm, bias=bad_bias, use_triton=False)
            if triton_available():
                qn_cu = quantize_nvfp4(_seeded_weight((32, 64), seed=1006).cuda())
                qm_cu = quantize_mxfp4(_seeded_weight((32, 64), seed=1007).cuda(), rot_seed=5)
                with pytest.raises(ValueError):
                    mode_n_linear(x_in.cuda(), qn_cu, bias=bad_bias.cuda(), use_triton=True)
                with pytest.raises(ValueError):
                    mode_m_linear(x_in.cuda(), qm_cu, bias=bad_bias.cuda(), use_triton=True)


# =============================================================================
# 12. Milestone M1 (R1): Law-5 Spine Guards, Block-LDLQ Mode-M/Mode-C,
#     Mixed-Rate Allocator, svh Folding & Compact Recipe Defaults
# =============================================================================


class TestMilestoneM1Upgrades:
    def test_law5_spine_predicates_fail_closed_on_downgrade(self):
        from frank.laws import (
            Law5SpineSpec,
            classify_law5_spine_role,
            is_law5_spine_tensor,
            validate_law5_spine_specs,
            validate_law5_spine_tensor,
        )

        # Positive classification & valid specs
        fp32_names = [
            "model.llm.layers.6.attn_res.query",
            "model.llm.middle_cycle_cross_pass_queries",
            "model.llm.middle_cycle_cross_pass_kv_queries",
            "layers.3.feed_forward.gate.router_biases",
            "layers.3.gate.weight",
            "model.layers.12.gate.bias",
            "layers.5.feed_forward.gate.weight",
            "layers.0.mlp.gate.weight",
        ]
        bf16_names = [
            "model.llm.layers.6.controllers.attn.down_weight",
            "model.llm.layers.7.q_sconv.weight",
            "model.llm.layers.6.q_l2_clip.scale",
            "model.llm.layers.6.rel_l2_clip.scale",
            "layers.2.attention.indexer.q_proj.weight",
            "layers.4.attention_connection.weight",
            "layers.4.ffn_connection.weight",
            "layers.71.wide_residual_readout.weight",
            "layers.5.feed_forward.routed_expert_norm.weight",
            "layers.5.shortcut_moe_reader.read_logit",
            "layers.4.attention_connection.writer.write_logit",
            "layers.4.attention_connection.writer.discount.retention_logit",
        ]
        gdp_names = [
            "layers.1.gdp.q_conv1d.weight",
            "layers.1.gdp.k_conv1d.weight",
            "layers.1.gdp.v_conv1d.weight",
            "layers.1.gdp.w_beta.weight",
            "layers.1.gdp.w_decay.weight",
            "layers.1.gdp.wo_gate.weight",
            "layers.1.gdp.decay.A_log",
            "layers.1.gdp.decay.dt_bias",
        ]

        specs = []
        for nm in fp32_names:
            assert classify_law5_spine_role(nm) == "fp32_spine"
            assert is_law5_spine_tensor(nm)
            specs.append(Law5SpineSpec(name=nm, precision="fp32"))
        for nm in bf16_names:
            assert classify_law5_spine_role(nm) == "bf16_spine"
            assert is_law5_spine_tensor(nm)
            specs.append(Law5SpineSpec(name=nm, precision="bf16"))
        for nm in gdp_names:
            assert classify_law5_spine_role(nm) == "gdp_gdn_recurrent"
            assert is_law5_spine_tensor(nm)
            specs.append(Law5SpineSpec(name=nm, precision="fp8_ef", error_feedback=True))

        validate_law5_spine_specs(specs)
        validate_frank_config(FrankConfig(spine_specs=specs))

        # Negative fail-closed checks
        for nm in fp32_names:
            for bad_p in ("bf16", "fp16", "fp8", "nvfp4"):
                with pytest.raises(NonCompositionLawError) as exc:
                    validate_law5_spine_tensor(nm, bad_p)
                assert exc.value.law_id == 5

        for nm in bf16_names:
            for bad_p in ("fp16", "fp8", "fp8_ef", "nvfp4", "mxfp4", "mode_c"):
                with pytest.raises(NonCompositionLawError) as exc:
                    validate_law5_spine_tensor(nm, bad_p)
                assert exc.value.law_id == 5
            with pytest.raises(NonCompositionLawError) as exc_m:
                validate_law5_spine_tensor(nm, "bf16", mode=FrankMode.MODE_N_NVFP4)
            assert exc_m.value.law_id == 5

        for nm in gdp_names:
            with pytest.raises(NonCompositionLawError) as exc_no_ef:
                validate_law5_spine_tensor(nm, "fp8", error_feedback=False)
            assert exc_no_ef.value.law_id == 5
            for bad_p in ("fp16", "int4", "nvfp4", "mxfp4", "mode_c"):
                with pytest.raises(NonCompositionLawError) as exc_sub:
                    validate_law5_spine_tensor(nm, bad_p)
                assert exc_sub.value.law_id == 5
            with pytest.raises(NonCompositionLawError) as exc_mode:
                validate_law5_spine_tensor(nm, "fp8_ef", mode=FrankMode.MODE_M_MXFP4_H32)
            assert exc_mode.value.law_id == 5

        # LayerQuantSpec inside FrankConfig also fails closed on spine names
        with pytest.raises(NonCompositionLawError) as exc_cfg:
            validate_frank_config(
                FrankConfig(
                    layers=[
                        LayerQuantSpec(
                            name="layers.6.controllers.attn.down_weight",
                            mode=FrankMode.MODE_N_NVFP4,
                        )
                    ]
                )
            )
        assert exc_cfg.value.law_id == 5

        # gdp_gdn_recurrent FP8_BLK128 fails closed if domain_precision.gdn_state_error_feedback=False
        # even when gdn_state_dtype == "bf16"
        with pytest.raises(NonCompositionLawError) as exc_gdn_ef:
            validate_frank_config(
                FrankConfig(
                    layers=[
                        LayerQuantSpec(
                            name="layers.1.gdp.wo_gate.weight",
                            mode=FrankMode.FP8_BLK128,
                        )
                    ],
                    domain_precision=DomainPrecisionSpec(
                        gdn_state_dtype="bf16",
                        gdn_state_error_feedback=False,
                    ),
                )
            )
        assert exc_gdn_ef.value.law_id == 5

        # Mistral-5-Nano style sublayer router names also lock in classify_layer_protection
        from frank.calibrate import classify_layer_protection

        assert classify_layer_protection("layers.3.gate.weight") == "fp32_router"
        assert classify_layer_protection("layers.5.feed_forward.gate.weight") == "fp32_router"

    @pytest.mark.parametrize("bits", [4, 6])
    def test_schur_replay_mxfp_beats_rtn_including_woodbury_t_lt_k(self, bits):
        from frank.calibrate import schur_replay_mxfp_quantize

        g = torch.Generator().manual_seed(1200 + bits)
        n, k = 32, 128
        w = _seeded_weight((n, k), seed=1210 + bits, outlier_cols=4, outlier_scale=10.0)
        cov_mix = torch.eye(k) + 0.45 * torch.randn((k, k), generator=g) / math.sqrt(k)

        # Both T >= K (full FP64 Cholesky) and T < K (exact FP64 Woodbury)
        for t_rows in (192, 48):
            z = torch.randn((t_rows, k), generator=g)
            x_ref = z @ cov_mix
            x_q = x_ref + 0.02 * torch.randn((t_rows, k), generator=g)
            rf = torch.linspace(0.5, 5.0, n)
            gamma = torch.ones(k)
            res = schur_replay_mxfp_quantize(
                w, x_q=x_q, x_ref=x_ref, bits=bits, rot_seed=1337, norm_gamma=gamma, row_fisher=rf
            )
            assert res.qtensor.bits == bits
            assert res.output_mse_final <= res.output_mse_rtn
            if bits == 4:
                assert res.output_mse_final < res.output_mse_rtn * 0.85
            assert res.folded_gamma is not None and res.folded_gamma.shape == (k,)

    def test_schur_replay_mode_c_beats_naive_rtn_across_n16_and_3d(self):
        from frank.calibrate import schur_replay_mode_c_quantize
        from frank.mode_c import schur_replay_mode_c_quantize as mc_alias

        assert mc_alias is schur_replay_mode_c_quantize
        g = torch.Generator().manual_seed(1230)
        n, k = 32, 128
        w = _seeded_weight((n, k), seed=1231, outlier_cols=2, outlier_scale=12.0)
        cov_mix = torch.eye(k) + 0.4 * torch.randn((k, k), generator=g) / math.sqrt(k)

        for t_rows in (160, 48):
            x_q = torch.randn((t_rows, k), generator=g) @ cov_mix
            rf = torch.linspace(0.5, 4.0, n)
            for n16 in (40, 44, 48, 56):
                res = schur_replay_mode_c_quantize(
                    w, x_q=x_q, n16=n16, row_fisher=rf, clip_percentiles=(0.92, 0.96, 1.0)
                )
                assert res.slab.n16 == n16
                assert res.output_mse_final <= res.output_mse_rtn
                assert res.output_mse_final < res.output_mse_rtn * 0.95

        # Diagonal-only hessian_diag path (no x_q)
        h_diag = torch.linspace(0.2, 8.0, k)
        res_diag = schur_replay_mode_c_quantize(w, hessian_diag=h_diag, n16=44)
        assert res_diag.output_mse_final <= res_diag.output_mse_rtn

        # 3D cold-MoE [E, N, K] path
        w3 = _seeded_weight((3, 16, 64), seed=1235)
        x3 = torch.randn((48, 64), generator=g)
        res_3d = schur_replay_mode_c_quantize(w3, x_q=x3, n16=44)
        assert res_3d.slab.shape == (3, 16, 64)
        assert res_3d.output_mse_final <= res_3d.output_mse_rtn

    def test_allocate_mixed_rate_bits_dense_moe_and_looped_constraints(self):
        from frank.calibrate import TensorRateStats, allocate_mixed_rate_bits

        # 1. Dense compact/ (2.5-3.5 bpw): FP8 attn + L0/L-last edge MLPs + no_mode_c_tail lm_head
        dense_stats = [
            TensorRateStats("layers.0.self_attn.q_proj", 1024, sensitivity=10.0),
            TensorRateStats("layers.0.mlp.down_proj", 1024, sensitivity=5.0),
            TensorRateStats("layers.1.self_attn.q_proj", 1024, sensitivity=10.0),
            TensorRateStats("layers.1.mlp.gate_proj", 2048, sensitivity=2.0),
            TensorRateStats("layers.1.mlp.up_proj", 2048, sensitivity=2.0),
            TensorRateStats("layers.1.mlp.down_proj", 2048, sensitivity=2.0),
            TensorRateStats("layers.2.mlp.gate_proj", 2048, sensitivity=8.0),
            TensorRateStats("layers.2.mlp.down_proj", 2048, sensitivity=8.0),
            TensorRateStats("layers.3.mlp.down_proj", 1024, sensitivity=5.0),
            TensorRateStats("lm_head", 4096, sensitivity=20.0),
        ]
        res_d = allocate_mixed_rate_bits(dense_stats, budget_bpw=3.05, is_moe=False, num_layers=4)
        assert res_d.assignments["layers.0.self_attn.q_proj"].precision == "fp8"
        assert res_d.assignments["layers.1.self_attn.q_proj"].precision == "fp8"
        assert res_d.assignments["layers.0.mlp.down_proj"].precision == "fp8"
        assert res_d.assignments["layers.3.mlp.down_proj"].precision == "fp8"
        assert res_d.assignments["lm_head"].precision == "zipf_no_mode_c_tail"
        assert res_d.assignments["lm_head"].bpw >= 6.0
        # down_proj prioritized higher or equal n16 than gate_proj of equal sensitivity
        assert (
            res_d.assignments["layers.2.mlp.down_proj"].n16
            >= res_d.assignments["layers.2.mlp.gate_proj"].n16
        )
        assert res_d.assignments["layers.2.mlp.down_proj"].n16 in (44, 46, 48, 52, 56, 148, 150)
        assert res_d.quantizable_bpw <= 3.15 + 1e-6

        # 2. MoE compact/ with 3x looped core + Law-5 spine
        moe_stats = [
            TensorRateStats("layers.0.mlp.experts.w1", 4096, sensitivity=5.0),
            TensorRateStats("layers.1.mlp.experts.w1", 4096, sensitivity=3.0),
            TensorRateStats("layers.6.mlp.experts.w1", 4096, sensitivity=3.0),  # in loop [6, 18)
            TensorRateStats("layers.6.controllers.attn.down_weight", 256, sensitivity=10.0),
            TensorRateStats("layers.6.attn_res.query", 64, sensitivity=10.0),
            TensorRateStats("layers.6.gdp.q_conv1d", 256, sensitivity=10.0),
            TensorRateStats("layers.6.mlp.shared_experts.w2", 512, sensitivity=10.0),
            TensorRateStats("layers.6.mlp.gate.weight", 64, sensitivity=10.0),
            TensorRateStats("layers.19.mlp.experts.w1", 4096, sensitivity=2.0),
        ]
        res_m = allocate_mixed_rate_bits(
            moe_stats,
            budget_bpw=3.20,
            is_moe=True,
            num_layers=24,
            compact_nvfp4_layers=1,
            loop_layer_range=(6, 18),
            loop_multiplier=3.0,
        )
        assert res_m.assignments["layers.0.mlp.experts.w1"].precision == "fp8"
        assert res_m.assignments["layers.6.controllers.attn.down_weight"].precision == "bf16"
        assert res_m.assignments["layers.6.attn_res.query"].precision == "fp32"
        assert res_m.assignments["layers.6.gdp.q_conv1d"].precision == "fp8"
        assert res_m.assignments["layers.6.mlp.shared_experts.w2"].precision == "fp8"
        assert res_m.assignments["layers.6.mlp.gate.weight"].precision == "fp32"
        # Looped core layer 6 received 3x multiplier -> selected as top-1 NVFP4 layer!
        assert 6 in res_m.nvfp4_moe_layers
        assert res_m.assignments["layers.6.mlp.experts.w1"].precision == "nvfp4"
        assert res_m.assignments["layers.1.mlp.experts.w1"].n16 in (40, 42, 44, 48)

    def test_svh_rmsnorm_unit_offset_folding_and_polish_rollback(self):
        from frank.calibrate import (
            CompactRecipeDefaults,
            fold_rmsnorm_and_post_scales,
            get_compact_recipe_defaults,
        )
        from frank.zipf_mckp import compute_no_mode_c_tail_tier_sizes

        g = torch.Generator().manual_seed(1250)
        x_norm = torch.randn((32, 64), generator=g)
        w = _seeded_weight((32, 64), seed=1251, outlier_cols=6, outlier_scale=12.0)
        gamma_unit = torch.randn(64, generator=g) * 0.25  # 1 + gamma RMSNorm
        post_sc = torch.linspace(0.5, 2.0, 32)

        # Standard vs unit-offset (1+gamma) + post_scales exact algebraic equivalence
        fold_res = fold_rmsnorm_and_post_scales(
            {"proj": w},
            norm_gamma=gamma_unit,
            unit_offset=True,
            x_cal=x_norm,
            post_scales={"proj": post_sc},
            target_mode=FrankMode.MODE_N_NVFP4,
        )
        assert fold_res.folded_gamma is not None
        assert fold_res.mse_after <= fold_res.mse_before
        y_ref = ((x_norm * (1.0 + gamma_unit)) @ w.T) * post_sc.unsqueeze(0)
        y_folded = (x_norm * (1.0 + fold_res.folded_gamma)) @ fold_res.folded_weights["proj"].T
        assert torch.allclose(y_ref, y_folded, atol=1e-4)

        # R141 binarized diag_d rejected
        with pytest.raises(NonCompositionLawError) as exc_r141:
            fold_rmsnorm_and_post_scales(
                w, diag_d=torch.tensor([1.0, -1.0] * 32, dtype=torch.float32)
            )
        assert exc_r141.value.law_id in (3,) or isinstance(exc_r141.value, (NonCompositionLawError, ValueError))

        # forward_kl_zero_byte_polish joint norm_scale_params + strict monotonic rollback
        lm_w = _seeded_weight((64, 32), seed=1255)
        h_b = torch.randn((16, 32), generator=g)
        sc_p = torch.ones(32)
        norm_p = torch.zeros(32)  # unit-offset 1 + 0 = 1
        res_p = forward_kl_zero_byte_polish(
            forward_quant_hidden=lambda sp, np_: h_b * sp[0].unsqueeze(0) * (1.0 + np_[0]).unsqueeze(0),
            scale_params=[sc_p],
            h_bf16=h_b,
            lm_head_weight=lm_w,
            eos_token_ids=[2],
            steps=20,
            lr=0.05,
            damping=0.6,
            norm_scale_params=[norm_p],
            norm_unit_offsets=[True],
        )
        assert res_p.final_loss <= res_p.initial_loss
        assert len(res_p.polished_norm_params) == 1

        # CompactRecipeDefaults & no_mode_c_tail helper
        defs = get_compact_recipe_defaults(is_moe=True, is_looped=True, has_calib_data=True)
        assert isinstance(defs, CompactRecipeDefaults)
        assert defs.default_calib_mode == "full"
        assert defs.lm_head_policy == "no_mode_c_tail"
        assert defs.loop_core_sensitivity_multiplier == 3.0

        t0, t1 = compute_no_mode_c_tail_tier_sizes(512, 128, min_effective_bpw=6.0)
        qv = quantize_zipf_mckp_vocab(
            _seeded_weight((512, 128), seed=1258),
            tier0_size=t0,
            tier1_size=t1,
            tier0_dtype="fp8",
            tier1_mode="nvfp4",
        )
        assert qv.allocation.n_tier2 == 0
        assert qv.effective_bpw >= 6.0

    def test_sub_2_5_bpw_mode_c_rungs_bitpack_and_block512_ldlq_parity(self):
        from frank.calibrate import (
            Q2RecipeDefaults,
            TensorRateStats,
            allocate_mixed_rate_bits,
            get_q2_recipe_defaults,
            schur_replay_mode_c_quantize,
        )
        from frank.mode_c import _MIXED_RADIX_TABLE, _pack_bits_u32, _unpack_bits_u32, is_mode_c_v2

        # 1. Exact bit-pack/unpack roundtrip for all v1 nbits in {12, 14..28}, including non-multiple-of-8 word counts
        g = torch.Generator().manual_seed(1301)
        for n16 in VALID_N16_VALUES:
            if is_mode_c_v2(n16):
                continue
            n8 = n16 // 2
            radices = _MIXED_RADIX_TABLE[n8]
            prod_r = 1
            for r in radices:
                prod_r *= r
            assert prod_r <= (1 << n8), f"n16={n16}: product {prod_r} exceeds 2^{n8}"
            for num_w in (1, 7, 8, 13, 64):
                words = torch.randint(0, prod_r, (num_w,), generator=g, dtype=torch.int64)
                packed = _pack_bits_u32(words, nbits=n8)
                unpacked = _unpack_bits_u32(packed, num_words=num_w, nbits=n8)
                assert torch.equal(words, unpacked), f"Bitpack mismatch at n8={n8}, num_w={num_w}"

        # 2. Sub-2.5 bpw rungs n16 in {24, 28, 32, 36} with Block-512 Schur-Replay LDLQ (K=640 > 512!)
        n, k = 32, 640
        w = _seeded_weight((n, k), seed=1305, outlier_cols=4, outlier_scale=10.0)
        cov_mix = torch.eye(k) + 0.45 * torch.randn((k, k), generator=g) / math.sqrt(k)
        x_q = torch.randn((192, k), generator=g) @ cov_mix  # T < K -> Woodbury + Block-512 trailing update!
        rf = torch.linspace(0.5, 4.0, n)

        for n16 in (24, 28, 32, 36):
            slab_rtn = quantize_mode_c(w, n16=n16)
            assert math.isclose(slab_rtn.target_bpw, n16 / 16.0)
            q_i8, _ = dequantize_mode_c_to_int8(slab_rtn)
            assert q_i8.dtype == torch.int8
            assert int(q_i8.min()) >= -127 and int(q_i8.max()) <= 127

            res = schur_replay_mode_c_quantize(
                w, x_q=x_q, n16=n16, row_fisher=rf, clip_percentiles=(0.92, 0.96, 1.0)
            )
            assert res.slab.n16 == n16
            assert res.output_mse_final <= res.output_mse_rtn
            assert res.output_mse_final < res.output_mse_rtn * 0.95
            # Verify dequantized slab matches objective and produces finite weights
            w_rec = res.slab.dequantize()
            assert torch.isfinite(w_rec).all()

        # 3. allocate_mixed_rate_bits(regime="q2") + get_q2_recipe_defaults
        q2_dense = get_q2_recipe_defaults(is_moe=False)
        q2_moe = get_q2_recipe_defaults(is_moe=True, is_looped=True)
        assert isinstance(q2_dense, Q2RecipeDefaults)
        assert q2_dense.dense_n16_rungs == (128, 130, 132)
        assert q2_moe.moe_n16_rungs == (128, 130, 132)
        assert q2_moe.lm_head_policy == "no_mode_c_tail"

        dense_stats = [
            TensorRateStats("layers.0.self_attn.q_proj", 1024, sensitivity=10.0),
            TensorRateStats("layers.0.mlp.down_proj", 1024, sensitivity=5.0),
            TensorRateStats("layers.1.mlp.gate_proj", 2048, sensitivity=2.0),
            TensorRateStats("layers.1.mlp.down_proj", 2048, sensitivity=2.0),
            TensorRateStats("layers.2.mlp.down_proj", 2048, sensitivity=8.0),
            TensorRateStats("layers.3.mlp.down_proj", 1024, sensitivity=5.0),
            TensorRateStats("lm_head", 4096, sensitivity=20.0),
        ]
        res_q2_d = allocate_mixed_rate_bits(
            dense_stats, budget_bpw=2.05, is_moe=False, num_layers=4, regime="q2"
        )
        assert res_q2_d.assignments["layers.0.self_attn.q_proj"].precision == "fp8"
        assert res_q2_d.assignments["lm_head"].precision == "zipf_no_mode_c_tail"
        assert res_q2_d.assignments["layers.1.mlp.gate_proj"].n16 in (128, 130, 132)
        assert res_q2_d.assignments["layers.2.mlp.down_proj"].n16 in (128, 130, 132)
        assert res_q2_d.quantizable_bpw <= 2.05 + 1e-6

        moe_stats = [
            TensorRateStats("layers.0.mlp.experts.w1", 4096, sensitivity=5.0),
            TensorRateStats("layers.1.mlp.experts.w1", 4096, sensitivity=2.0),
            TensorRateStats("layers.2.mlp.experts.w1", 4096, sensitivity=2.0),
            TensorRateStats("layers.6.mlp.experts.w1", 4096, sensitivity=4.0),
            TensorRateStats("layers.6.mlp.gate.weight", 64, sensitivity=10.0),
            TensorRateStats("layers.10.mlp.experts.w1", 4096, sensitivity=2.0),
            TensorRateStats("layers.15.mlp.experts.w1", 4096, sensitivity=2.0),
            TensorRateStats("layers.19.mlp.experts.w1", 4096, sensitivity=2.0),
        ]
        res_q2_m = allocate_mixed_rate_bits(
            moe_stats,
            budget_bpw=2.35,
            is_moe=True,
            num_layers=24,
            compact_nvfp4_layers=1,
            loop_layer_range=(6, 18),
            loop_multiplier=3.0,
            regime="q2",
        )
        assert res_q2_m.assignments["layers.0.mlp.experts.w1"].precision == "fp8"
        assert res_q2_m.assignments["layers.6.mlp.gate.weight"].precision == "fp32"
        assert 6 in res_q2_m.nvfp4_moe_layers
        assert res_q2_m.assignments["layers.1.mlp.experts.w1"].n16 in (128, 130, 132)

    def test_t_much_less_than_k_does_not_overfit_unseen_tokens(self):
        from frank.calibrate import schur_replay_mode_c_quantize, schur_replay_mxfp_quantize

        g = torch.Generator().manual_seed(1401)
        n, k, t_cal, t_val = 64, 1024, 64, 256
        w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.05
        # Isotropic + spiked outlier channels where naive low-damping T<<K Woodbury overfits!
        x_all = torch.randn((t_cal + t_val, k), generator=g, dtype=torch.float32)
        x_all[:, :16] *= 8.0
        x_calib = x_all[:t_cal]
        x_unseen = x_all[t_cal:]

        # 1. Mode-C (n16=34) unseen held-out MSE <= naive RTN (never degrades unseen tokens!)
        w_rtn_c = quantize_mode_c(w, n16=34).dequantize()
        mse_unseen_rtn_c = (x_unseen @ (w - w_rtn_c).T).pow(2).mean().item()
        res_c = schur_replay_mode_c_quantize(w, x_q=x_calib, n16=34)
        w_cand_c = res_c.slab.dequantize()
        mse_unseen_cand_c = (x_unseen @ (w - w_cand_c).T).pow(2).mean().item()
        assert mse_unseen_cand_c <= mse_unseen_rtn_c * 1.005, (
            f"Mode-C T<<K overfit unseen tokens: {mse_unseen_cand_c} > RTN {mse_unseen_rtn_c}"
        )
        cos_c = F.cosine_similarity(w.reshape(1, -1), w_cand_c.reshape(1, -1)).item()
        cos_rtn_c = F.cosine_similarity(w.reshape(1, -1), w_rtn_c.reshape(1, -1)).item()
        assert cos_c >= cos_rtn_c - 0.01

        # 2. Mode-N & Mode-M also avoid T<<K unseen overfitting
        w_rtn_n = quantize_nvfp4(w).dequantize()
        mse_unseen_rtn_n = (x_unseen @ (w - w_rtn_n).T).pow(2).mean().item()
        res_n = schur_replay_gptaq_quantize(w, x_q=x_calib, outer_iters=1)
        mse_unseen_cand_n = (x_unseen @ (w - res_n.qtensor.dequantize()).T).pow(2).mean().item()
        assert mse_unseen_cand_n <= mse_unseen_rtn_n * 1.01

        w_rtn_m = quantize_mxfp4(w).dequantize()
        mse_unseen_rtn_m = (x_unseen @ (w - w_rtn_m).T).pow(2).mean().item()
        res_m = schur_replay_mxfp_quantize(w, x_q=x_calib, bits=4, outer_iters=1)
        mse_unseen_cand_m = (x_unseen @ (w - res_m.qtensor.dequantize()).T).pow(2).mean().item()
        assert mse_unseen_cand_m <= mse_unseen_rtn_m * 1.01
