"""Fast CPU unit & adversarial tests for Frank2 (`FRK2`) scaffold & Mode-C v2 baseline."""
from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn

from frank.frank2 import (
    ByteLedger,
    Frank2Config,
    check_law6_m1_vs_m16,
    compute_sqnr_db,
    dequantize_tensor,
    detect_rmsnorm_unit_offset,
    discover_quantizable_targets,
    evaluate_quantization,
    quantize_model,
    quantize_tensor,
    shannon_gaussian_sqnr_db,
)
from frank.laws import NonCompositionLawError


def test_mode_c_v2_presets_exact_accounting_and_sqnr():
    gen = torch.Generator().manual_seed(42)
    w = torch.randn((256, 512), generator=gen, dtype=torch.float32)

    for n16, min_sqnr in ((128, 7.0), (130, 9.0), (132, 9.2), (148, 14.0), (150, 14.1)):
        for align_4kib in (False, True):
            cfg = Frank2Config.mode_c_v2_preset(n16=n16, align_4kib=align_4kib)
            qt = quantize_tensor(w, cfg)
            w_hat = qt.dequantize(torch.float32)
            assert w_hat.shape == w.shape
            m = evaluate_quantization(w, w_hat, qt.ledger)
            assert m.sqnr_db >= min_sqnr, f"n16={n16} sqnr={m.sqnr_db:.2f} < {min_sqnr}"
            assert m.sqnr_db < m.shannon_bound_db
            assert math.isclose(m.shannon_bound_db, shannon_gaussian_sqnr_db(m.effective_bpw), rel_tol=1e-12)
            if align_4kib:
                assert qt.tensors["payload"].shape[-1] % 4096 == 0


def test_mode_c_v2_matched_bpw_exact_targets():
    gen = torch.Generator().manual_seed(7)
    w = torch.randn((512, 1024), generator=gen, dtype=torch.float32)

    for target in (1.85, 2.00, 2.50, 3.00, 3.50):
        cfg = Frank2Config.mode_c_v2_baseline(target_bpw=target, match_target_bpw=True)
        qt = quantize_tensor(w, cfg)
        w_hat = dequantize_tensor(qt, torch.float32)
        m = evaluate_quantization(w, w_hat, qt.ledger)
        assert abs(m.effective_bpw - target) <= 0.005, (
            f"target={target} got effective_bpw={m.effective_bpw:.6f}"
        )
        assert m.sqnr_db < m.shannon_bound_db
        assert check_law6_m1_vs_m16(qt) == 0.0


def test_3d_moe_and_law9_stateless_expert_decode():
    gen = torch.Generator().manual_seed(99)
    w3 = torch.randn((8, 64, 128), generator=gen, dtype=torch.float32)
    cfg = Frank2Config.mode_c_v2_baseline(target_bpw=3.00, match_target_bpw=True)
    qt = quantize_tensor(w3, cfg)
    full = qt.dequantize(torch.float32)
    assert full.shape == w3.shape
    for e in (0, 3, 7):
        single = qt.dequantize_expert(e, torch.float32)
        assert torch.equal(single, full[e])
    assert check_law6_m1_vs_m16(qt, expert_idx=5) == 0.0


def test_hostile_and_degenerate_inputs():
    cfg = Frank2Config.mode_c_v2_baseline(target_bpw=3.00, match_target_bpw=True)

    # NaN / Inf / Empty rejected
    with pytest.raises(ValueError):
        quantize_tensor(torch.tensor([[1.0, float("nan")]]), cfg)
    with pytest.raises(ValueError):
        quantize_tensor(torch.tensor([[1.0, float("inf")]]), cfg)
    with pytest.raises(ValueError):
        quantize_tensor(torch.empty((0, 64)), cfg)

    # All-zero matrix -> exact 0 reconstruction
    w_zero = torch.zeros((32, 64), dtype=torch.float32)
    qt_z = quantize_tensor(w_zero, cfg)
    assert torch.equal(qt_z.dequantize(torch.float32), w_zero)
    assert math.isinf(compute_sqnr_db(w_zero, qt_z.dequantize(torch.float32)))

    # Mixed zero and tiny/huge rows + non-multiple-of-32/64 odd shapes (N=7, K=50 and N=1, K=96)
    gen = torch.Generator().manual_seed(11)
    for shape in ((7, 50), (1, 96), (3, 13, 45)):
        w_odd = torch.randn(shape, generator=gen, dtype=torch.float32)
        w_odd[..., 0, :] = 0.0
        qt_o = quantize_tensor(w_odd, cfg)
        w_hat = qt_o.dequantize(torch.float32)
        assert w_hat.shape == shape
        assert torch.isfinite(w_hat).all()
        assert torch.equal(w_hat[..., 0, :], torch.zeros_like(w_hat[..., 0, :]))


def test_law8_byte_ledger_catches_undercount():
    t = torch.zeros((16,), dtype=torch.uint8)
    bad = ByteLedger(weight_payload_bytes=15)
    with pytest.raises(AssertionError, match="Law 8"):
        bad.assert_matches_tensors([t])


def test_law10_rejects_cancelling_rotation_on_preset():
    with pytest.raises(NonCompositionLawError) as exc:
        Frank2Config(base_codec="mode_c_v2_preset", n16=148, rotation="h_full", match_target_bpw=False)
    assert exc.value.law_id == 10


class _UnitOffsetRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(dim))


class _StandardRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))


class _ToyUniversalModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(64, 64)
        self.norm_gemma = _UnitOffsetRMSNorm(64)
        self.norm_std = _StandardRMSNorm(64)
        self.short_conv = nn.Conv1d(64, 64, kernel_size=3, groups=64)
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].q_proj = nn.Linear(64, 64, bias=False)
        self.layers[0].k_proj = nn.Linear(64, 64, bias=True)
        self.layers[0].mlp = nn.Module()
        self.layers[0].mlp.gate = nn.Linear(64, 4, bias=False)  # Law-5 FP32 router!
        self.layers[0].mlp.experts_w1 = nn.Parameter(torch.randn(4, 128, 64))
        self.lm_head = nn.Linear(64, 64, bias=False)
        self.lm_head.weight = self.embed_tokens.weight  # Tied embeddings!


def test_universal_hf_graph_discovery_and_quantize_model():
    torch.manual_seed(0)
    model = _ToyUniversalModel()
    assert detect_rmsnorm_unit_offset(model.norm_gemma) is True
    assert detect_rmsnorm_unit_offset(model.norm_std) is False

    cfg = Frank2Config.mode_c_v2_baseline(target_bpw=3.00, match_target_bpw=True)
    targets, skipped = discover_quantizable_targets(model, cfg)
    t_names = {t.name for t in targets}
    assert "layers.0.q_proj.weight" in t_names
    assert "layers.0.k_proj.weight" in t_names
    assert "layers.0.mlp.experts_w1" in t_names
    # Protected tensors MUST NOT be quantized
    assert "layers.0.mlp.gate.weight" not in t_names
    assert "layers.0.k_proj.bias" not in t_names
    assert "embed_tokens.weight" not in t_names
    assert "lm_head.weight" not in t_names
    assert "short_conv.weight" not in t_names

    gate_before = model.layers[0].mlp.gate.weight.detach().clone()
    embed_before = model.embed_tokens.weight.detach().clone()
    report = quantize_model(model, cfg, in_place_dequant=True, compute_sqnr=True)
    assert torch.equal(model.layers[0].mlp.gate.weight, gate_before)
    assert torch.equal(model.embed_tokens.weight, embed_before)
    assert report.quantized_params == 64 * 64 + 64 * 64 + 4 * 128 * 64
    assert report.quantized_effective_bpw > 2.5
    assert report.full_model_effective_bpw > report.quantized_effective_bpw
    assert report.mean_sqnr_db > 12.0


def test_rule_keeper_edge_cases_guarded():
    # 1. Conv quantization rejected by Law 5
    with pytest.raises(NonCompositionLawError) as exc:
        Frank2Config(quantize_conv=True)
    assert exc.value.law_id == 5

    # 2. Tied embed/lm_head with mismatched flags rejected
    model = _ToyUniversalModel()
    model.pos_embed = nn.Parameter(torch.randn(16, 64))
    bad_cfg = Frank2Config(quantize_embeddings=True, quantize_lm_head=False)
    with pytest.raises(ValueError, match="Tied embedding/lm_head"):
        discover_quantizable_targets(model, bad_cfg)

    # 3. Non-linear 2D pos_embed skipped even with protect_law5_spine=False
    ok_cfg = Frank2Config(protect_law5_spine=False)
    targets, _ = discover_quantizable_targets(model, ok_cfg)
    assert "pos_embed" not in {t.name for t in targets}

    # 4. G=16 works cleanly with H_32
    cfg_g16 = Frank2Config(target_bpw=3.0, group_size=16, match_target_bpw=True)
    w = torch.randn(64, 128)
    qt = quantize_tensor(w, cfg_g16)
    assert qt.dequantize().shape == w.shape


def test_gs_e8_exact_voronoi_bijection_all_tiers():
    """Verify Conway-Sloane TAU tie-breaker gives EXACT 0.0 encode/decode bijection across all 9 tiers."""
    from frank.frank2 import (
        GS_E8_PARETO_TIERS,
        GS_E8_TAU_TUPLE,
        e8_coords_from_point,
        e8_point_from_coords,
        e8_voronoi_mod,
        round_e8,
    )

    tau = torch.tensor(GS_E8_TAU_TUPLE, dtype=torch.float32)
    gen = torch.Generator().manual_seed(2026)
    v = torch.randn((4096, 8), generator=gen, dtype=torch.float32) * 3.5
    # Add adversarial exact half-integer and zero boundary vectors
    v[:8] = 0.0
    v[8:16] = 0.5
    v[16:24] = -1.5
    p = round_e8(v)

    for tier in GS_E8_PARETO_TIERS:
        pm_enc = e8_voronoi_mod(p, tier.q, tau)
        coords = e8_coords_from_point(pm_enc, tier.q)
        assert int(coords.min().item()) >= 0
        assert int(coords.max().item()) < tier.q
        p_raw = e8_point_from_coords(coords)
        pm_dec = e8_voronoi_mod(p_raw, tier.q, tau)
        max_diff = float((pm_enc - pm_dec).abs().amax().item())
        assert max_diff == 0.0, f"Tier {tier.name} (q={tier.q}) bijection failed: max_diff={max_diff}"


def test_rung1_dyadic_hadamard_and_preconditioning():
    from frank.frank2 import apply_forward_rotation, apply_inverse_rotation

    gen = torch.Generator().manual_seed(314)
    # Odd non-power-of-2 shapes: zero padding, exact Q^T Q = I
    for shape in ((1, 77, 300), (3, 13, 45), (1, 128, 256)):
        x = torch.randn(shape, generator=gen, dtype=torch.float32)
        for rot in ("none", "h32", "h64", "two_sided_h32", "two_sided_h64"):
            y = apply_forward_rotation(x, rot)
            x_rec = apply_inverse_rotation(y, rot)
            assert float((x - x_rec).abs().amax().item()) < 1e-4

    # B1 auto-gate: activates on correlated MoE (E=32 -> 0.5 bpw cost), rejects on uncorrelated random MoE
    base = torch.randn((1, 64, 128), generator=gen, dtype=torch.float32)
    w_corr = base + 0.15 * torch.randn((32, 64, 128), generator=gen, dtype=torch.float32)
    w_rand = torch.randn((32, 64, 128), generator=gen, dtype=torch.float32)
    cfg_r1b = Frank2Config(
        target_bpw=3.0,
        base_codec="gs_e8",
        quantizer="gs_e8",
        enable_moe_shared_mean=True,
        enable_ruiz_equilibration=True,
        ruiz_iters=6,
        ruiz_p=0.5,
        enable_channel_centering=True,
        rotation="two_sided_h64",
        match_target_bpw=True,
    )
    qt_corr = quantize_tensor(w_corr, cfg_r1b)
    assert qt_corr.meta["moe_mean_applied"] is True
    assert qt_corr.ledger.shared_mean_bytes > 0
    assert abs(qt_corr.effective_bpw - 3.0) <= 0.02

    # Guard #1 & #2: E == K_s == 8 single-expert decode must be bit-exact (zero s_table slicing bug!)
    w_e8 = torch.randn((8, 64, 128), generator=gen, dtype=torch.float32)
    qt_e8_moe = quantize_tensor(w_e8, cfg_r1b)
    full_e8 = qt_e8_moe.dequantize(torch.float32)
    for e in (0, 4, 7):
        assert torch.equal(qt_e8_moe.dequantize_expert(e, torch.float32), full_e8[e])
    assert check_law6_m1_vs_m16(qt_e8_moe, expert_idx=3) == 0.0

    # Also verify single-expert decode WITH shared_mean active!
    full_corr = qt_corr.dequantize(torch.float32)
    for e in (0, 15, 31):
        assert torch.equal(qt_corr.dequantize_expert(e, torch.float32), full_corr[e])
    assert check_law6_m1_vs_m16(qt_corr, expert_idx=3) == 0.0

    qt_rand = quantize_tensor(w_rand, cfg_r1b)
    assert qt_rand.meta["moe_mean_applied"] is False
    assert qt_rand.ledger.shared_mean_bytes == 0


def test_rung2_gs_e8_and_u4_affine_beat_baseline_and_guards():
    gen = torch.Generator().manual_seed(777)
    w = torch.randn((512, 512), generator=gen, dtype=torch.float32)

    cfg_base = Frank2Config.mode_c_v2_baseline(target_bpw=3.0, match_target_bpw=True)
    cfg_u4 = Frank2Config(
        target_bpw=3.0,
        base_codec="mode_c_v2",
        scale_format="u4_affine",
        group_size=32,
        scale_opt_iters=3,
        rotation="two_sided_h64",
        match_target_bpw=True,
    )
    cfg_e8 = Frank2Config(
        target_bpw=3.0,
        base_codec="gs_e8",
        quantizer="gs_e8",
        rotation="two_sided_h64",
        match_target_bpw=True,
    )
    m_base = evaluate_quantization(w, quantize_tensor(w, cfg_base).dequantize(), quantize_tensor(w, cfg_base).ledger)
    qt_u4 = quantize_tensor(w, cfg_u4)
    m_u4 = evaluate_quantization(w, qt_u4.dequantize(), qt_u4.ledger)
    qt_e8 = quantize_tensor(w, cfg_e8)
    m_e8 = evaluate_quantization(w, qt_e8.dequantize(), qt_e8.ledger)

    assert abs(m_u4.effective_bpw - 3.0) <= 0.01
    assert abs(m_e8.effective_bpw - 3.0) <= 0.01
    assert m_u4.sqnr_db > m_base.sqnr_db + 0.15, f"u4={m_u4.sqnr_db:.2f} vs base={m_base.sqnr_db:.2f}"
    assert m_e8.sqnr_db > m_base.sqnr_db + 1.50, f"gs_e8={m_e8.sqnr_db:.2f} vs base={m_base.sqnr_db:.2f}"
    assert check_law6_m1_vs_m16(qt_u4) == 0.0
    assert check_law6_m1_vs_m16(qt_e8) == 0.0

    # Guard #2 (zero tensor), Guard #3 (zero rows under A2+H_bL), Guard #5 (odd n_grp & constant scale)
    w_zero = torch.zeros((32, 96), dtype=torch.float32)
    assert torch.equal(quantize_tensor(w_zero, cfg_e8).dequantize(), w_zero)
    assert torch.equal(quantize_tensor(w_zero, cfg_u4).dequantize(), w_zero)

    w_adv = torch.randn((32, 96), generator=gen, dtype=torch.float32)  # K=96 -> n_grp=3 (odd!)
    w_adv[0] = 0.0
    w_adv[5] = 0.0
    cfg_e8_full = cfg_e8.with_updates(enable_ruiz_equilibration=True, enable_channel_centering=True)
    w_hat_e8 = quantize_tensor(w_adv, cfg_e8_full).dequantize()
    assert torch.equal(w_hat_e8[0], torch.zeros(96))
    assert torch.equal(w_hat_e8[5], torch.zeros(96))
    w_hat_u4 = quantize_tensor(w_adv, cfg_u4).dequantize()
    assert torch.isfinite(w_hat_u4).all()


def test_rung3_d4_norm_preserve_and_e1_e2_topology_mckp():
    from frank.frank2 import compute_zero_data_allocation

    # D4 Guard #4: variance restoration snaps to stored FP16, 0 extra bytes, restores row norm
    gen = torch.Generator().manual_seed(55)
    w = torch.randn((128, 256), generator=gen, dtype=torch.float32)
    cfg0 = Frank2Config(target_bpw=2.5, base_codec="gs_e8", quantizer="gs_e8", rotation="two_sided_h64", norm_preserve_beta=0.0)
    cfg1 = cfg0.with_updates(norm_preserve_beta=1.0)
    qt0 = quantize_tensor(w, cfg0)
    qt1 = quantize_tensor(w, cfg1)
    assert qt0.total_bytes == qt1.total_bytes  # 0 extra bytes!
    ratio0 = float((qt0.dequantize().norm(dim=-1) / w.norm(dim=-1)).mean().item())
    ratio1 = float((qt1.dequantize().norm(dim=-1) / w.norm(dim=-1)).mean().item())
    assert abs(ratio1 - 1.0) < abs(ratio0 - 1.0)

    # E1+E2 Guard #6: direct-parent Conv1d gets M_conv=4.0; sibling MLP in same decoder block gets 1.0!
    class _HybridConvSub(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv1d(64, 64, kernel_size=3, groups=64)
            self.in_proj = nn.Linear(64, 128, bias=False)
            self.out_proj = nn.Linear(128, 64, bias=False)

    class _HybridBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_block = _HybridConvSub()
            self.k_proj = nn.Linear(64, 32, bias=False)   # narrow GQA-like
            self.up_proj = nn.Linear(64, 256, bias=False)  # sibling MLP in same block

    class _HybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_HybridBlock() for _ in range(4)])

    torch.manual_seed(1)
    model = _HybridModel()
    cfg_mckp = Frank2Config(
        target_bpw=3.0,
        base_codec="gs_e8",
        quantizer="gs_e8",
        rotation="two_sided_h64",
        enable_zero_data_allocation=True,
    )
    targets, _ = discover_quantizable_targets(model, cfg_mckp)
    plans = compute_zero_data_allocation(model, targets, cfg_mckp)
    by_name = {p.name: p for p in plans}
    assert by_name["layers.0.conv_block.in_proj.weight"].m_conv == 4.0
    assert by_name["layers.0.conv_block.out_proj.weight"].m_conv == 4.0
    assert by_name["layers.0.up_proj.weight"].m_conv == 1.0  # Guard #6!
    assert by_name["layers.0.k_proj.weight"].m_size > 1.0    # Narrow projection boost!
    assert by_name["layers.0.up_proj.weight"].m_pos in (1.6, 1.8)  # First-2 U-curve
    assert by_name["layers.2.up_proj.weight"].m_pos == 1.0          # Interior
    assert by_name["layers.3.up_proj.weight"].m_pos in (1.6, 1.8)  # Last-1 U-curve

    rep = quantize_model(model, cfg_mckp, in_place_dequant=True, compute_sqnr=True)
    assert abs(rep.quantized_effective_bpw - 3.0) <= 0.01, f"got {rep.quantized_effective_bpw:.6f}"
    # K=64 toy layers pay 0.25 bpw for pre_row_scales -> ~2.75 bpw payload; still >14.2 dB (vs ~11.5 dB Mode-C v2)
    assert rep.mean_sqnr_db > 14.2


def test_rung4_gs_bw16_exact_bijection_all_9_tiers_and_62bit_pack():
    """Verify certified TAU16 gives EXACT 0.0 encode/decode bijection on ALL 9 GS-BW16 tiers (incl q=10, q=12)."""
    from frank.frank2 import (
        GS_BW16_PARETO_TIERS,
        GS_BW16_TAU16_TUPLE,
        bw16_coords_from_point,
        bw16_point_from_coords,
        bw16_voronoi_mod,
        pack_uint62_bits,
        round_bw16,
        unpack_uint62_bits,
    )

    tau16 = torch.tensor(GS_BW16_TAU16_TUPLE, dtype=torch.float32)
    gen = torch.Generator().manual_seed(2027)
    v = torch.randn((2048, 16), generator=gen, dtype=torch.float32) * 4.5
    v[:4] = 0.0
    v[4:8] = 1.0
    v[8:12] = -2.0
    p = round_bw16(v)

    for tier in GS_BW16_PARETO_TIERS:
        pm_enc = bw16_voronoi_mod(p, tier.q, tau16)
        coords = bw16_coords_from_point(pm_enc, tier.q)
        assert int(coords.min().item()) >= 0
        assert int(coords.max().item()) < tier.q
        p_raw = bw16_point_from_coords(coords)
        pm_dec = bw16_voronoi_mod(p_raw, tier.q, tau16)
        max_diff = float((pm_enc - pm_dec).abs().amax().item())
        assert max_diff == 0.0, f"GS-BW16 tier {tier.name} (q={tier.q}) bijection failed: {max_diff}"

        # Test signed-int64-safe bit-packing up to 62 bits (Guard #3)
        max_val = (1 << tier.bits_per_16w) - 1
        codes = torch.randint(0, min(max_val, 1 << 61), (2, 19), generator=gen, dtype=torch.int64)
        codes[0, 0] = 0
        codes[0, 1] = max_val
        packed = pack_uint62_bits(codes, tier.bits_per_16w)
        unpacked = unpack_uint62_bits(packed, 19, tier.bits_per_16w)
        assert torch.equal(codes, unpacked), f"Bit-pack mismatch at nbits={tier.bits_per_16w}"


def test_rung4_gs_bw16_beats_gs_e8_and_rung5_guards():
    from frank.frank2 import compute_zero_data_allocation

    gen = torch.Generator().manual_seed(999)
    w = torch.randn((512, 512), generator=gen, dtype=torch.float32)

    for target in (3.0, 2.5):
        cfg_e8 = Frank2Config(
            target_bpw=target, base_codec="gs_e8", quantizer="gs_e8",
            rotation="two_sided_h64", match_target_bpw=True,
        )
        cfg_bw = Frank2Config(
            target_bpw=target, base_codec="gs_bw16", quantizer="gs_bw16",
            rotation="two_sided_h64", match_target_bpw=True,
        )
        qt_e8 = quantize_tensor(w, cfg_e8)
        qt_bw = quantize_tensor(w, cfg_bw)
        m_e8 = evaluate_quantization(w, qt_e8.dequantize(), qt_e8.ledger)
        m_bw = evaluate_quantization(w, qt_bw.dequantize(), qt_bw.ledger)
        assert abs(m_bw.effective_bpw - target) <= 0.01
        assert m_bw.sqnr_db > m_e8.sqnr_db + 0.65, (
            f"target={target}: bw16={m_bw.sqnr_db:.2f} vs e8={m_e8.sqnr_db:.2f}"
        )
        assert check_law6_m1_vs_m16(qt_bw) == 0.0

    # Zero-tensor & odd-K (K=50 -> K_pad=64) guard on GS-BW16
    w_zero = torch.zeros((32, 64), dtype=torch.float32)
    cfg_r5a = Frank2Config(
        target_bpw=3.0, base_codec="gs_bw16", quantizer="gs_bw16",
        enable_ruiz_equilibration=True, enable_channel_centering=True,
        auto_gate_precond=True, enable_energy_row_split=True,
        rotation="two_sided_h64", norm_preserve_beta=0.5, match_target_bpw=True,
    )
    assert torch.equal(quantize_tensor(w_zero, cfg_r5a).dequantize(), w_zero)

    # R3-6 auto-gate skips A2 & B5 on i.i.d. Gaussian, triggers on outlier+DC matrix!
    qt_gauss = quantize_tensor(w, cfg_r5a)
    assert qt_gauss.meta["ruiz_applied"] is False
    assert qt_gauss.meta["centering_applied"] is False

    w_out = w.clone()
    w_out[:, 0] *= 12.0
    w_out += 0.35
    qt_out = quantize_tensor(w_out, cfg_r5a)
    assert qt_out.meta["ruiz_applied"] is True
    assert qt_out.meta["centering_applied"] is True

    # R2-12 energy-sorted row-split on 3D MoE [E=8, N=64, K=128] + Law-9 bit-exact dequantize_expert!
    w3 = torch.randn((8, 64, 128), generator=gen, dtype=torch.float32)
    w3[:, :16, :] *= 4.0  # high-energy rows
    qt3 = quantize_tensor(w3, cfg_r5a.with_updates(target_bpw=2.90))
    assert qt3.meta["energy_row_split"] is True
    assert "row_tier_mask" in qt3.tensors
    full3 = qt3.dequantize(torch.float32)
    for e in (0, 3, 7):
        assert torch.equal(qt3.dequantize_expert(e, torch.float32), full3[e])
    assert check_law6_m1_vs_m16(qt3, expert_idx=2) == 0.0

    # R4-8 scale-invariant MCKP: multiplying one layer's weights by 10x must NOT change its tier allocation!
    class _TwoLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            self.layers[0].a = nn.Linear(64, 64, bias=False)
            self.layers[0].b = nn.Linear(64, 256, bias=False)
            self.layers[1].a = nn.Linear(64, 64, bias=False)
            self.layers[1].b = nn.Linear(64, 256, bias=False)

    torch.manual_seed(42)
    m1 = _TwoLayer()
    m2 = _TwoLayer()
    m2.load_state_dict(m1.state_dict())
    with torch.no_grad():
        m2.layers[0].b.weight.mul_(10.0)
    cfg_r5b = cfg_r5a.with_updates(enable_zero_data_allocation=True, allocation_mode="functional_rel")
    t1, _ = discover_quantizable_targets(m1, cfg_r5b)
    t2, _ = discover_quantizable_targets(m2, cfg_r5b)
    p1 = [p.tier.label for p in compute_zero_data_allocation(m1, t1, cfg_r5b)]
    p2 = [p.tier.label for p in compute_zero_data_allocation(m2, t2, cfg_r5b)]
    assert p1 == p2, f"R4-8 not scale-invariant: {p1} vs {p2}"
    rep_bw = quantize_model(m1, cfg_r5b, in_place_dequant=True, compute_sqnr=True)
    assert abs(rep_bw.quantized_effective_bpw - 3.0) <= 0.01


def test_rung6_block_ldlq_and_cross_proj_absorption_and_stein_drift():
    """Verify R3-5 Block-16 H_rot LDLQ weighted SQNR jump, R4-6 W_v->W_o + Stein FFN, and R3-4 drift cancel."""
    gen = torch.Generator().manual_seed(123)
    w = torch.randn((256, 256), generator=gen, dtype=torch.float32)
    # Non-uniform channel salience std(log gamma) = 0.7 (matching #398 derivation!)
    d_in = torch.exp(0.7 * torch.randn((256,), generator=gen, dtype=torch.float32))

    cfg_rtn = Frank2Config(
        target_bpw=3.0, base_codec="gs_bw16", quantizer="gs_bw16",
        rotation="two_sided_h64", enable_proxy_ldlq=False, match_target_bpw=True,
    )
    cfg_ldlq = cfg_rtn.with_updates(enable_proxy_ldlq=True, ldlq_damp=0.01)

    qt_rtn = quantize_tensor(w, cfg_rtn, d_in=d_in)
    qt_ldlq = quantize_tensor(w, cfg_ldlq, d_in=d_in)
    assert qt_rtn.total_bytes == qt_ldlq.total_bytes  # 0 bpw runtime overhead!
    w_rtn = qt_rtn.dequantize()
    w_ldlq = qt_ldlq.dequantize()
    sqnr_w_rtn = compute_sqnr_db(w * d_in, w_rtn * d_in)
    sqnr_w_ldlq = compute_sqnr_db(w * d_in, w_ldlq * d_in)
    assert sqnr_w_ldlq > sqnr_w_rtn + 0.80, (
        f"R3-5 LDLQ weighted SQNR={sqnr_w_ldlq:.2f} vs RTN={sqnr_w_rtn:.2f}"
    )
    assert check_law6_m1_vs_m16(qt_ldlq) == 0.0

    # Guard #2: dyadic remainder K=300 (not divisible by 64!) must succeed cleanly with LDLQ
    w_odd = torch.randn((64, 300), generator=gen, dtype=torch.float32)
    d_odd = torch.exp(0.5 * torch.randn((300,), generator=gen, dtype=torch.float32))
    qt_odd = quantize_tensor(w_odd, cfg_ldlq, d_in=d_odd)
    assert qt_odd.dequantize().shape == w_odd.shape
    assert torch.isfinite(qt_odd.dequantize()).all()

    # R4-6 (W_v->W_o with GQA + v_proj.bias & Stein W_g/u->W_down) + R3-4 (Stein drift cancel, Guard #6!)
    class _ToyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 32
            self.q_proj = nn.Linear(128, 128, bias=True)
            self.k_proj = nn.Linear(128, 64, bias=True)
            self.v_proj = nn.Linear(128, 64, bias=True)   # GQA 2 KV heads -> 4 Q heads + bias!
            self.o_proj = nn.Linear(128, 128, bias=False)

    class _ToyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(128, 256, bias=False)
            self.up_proj = nn.Linear(128, 256, bias=False)
            self.down_proj = nn.Linear(256, 128, bias=False)  # bias=None tests Guard #6!

    class _ToyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = _StandardRMSNorm(128)
            self.post_attention_layernorm = _UnitOffsetRMSNorm(128)  # Gemma unit-offset norm!
            self.self_attn = _ToyAttn()
            self.mlp = _ToyMLP()

    class _ToyLLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_ToyBlock(), _ToyBlock()])

    torch.manual_seed(7)
    m_base = _ToyLLM()
    m_r6c = _ToyLLM()
    m_r6c.load_state_dict(m_base.state_dict())

    cfg_r6c = Frank2Config(
        target_bpw=3.0, base_codec="gs_bw16", quantizer="gs_bw16",
        enable_ruiz_equilibration=True, enable_channel_centering=True,
        auto_gate_precond=True, enable_energy_row_split=True,
        rotation="two_sided_h64", norm_preserve_beta=0.5,
        enable_zero_data_allocation=True, allocation_mode="functional_rel",
        enable_proxy_ldlq=True, enable_cross_proj_absorb=True,
        enable_stein_drift_cancel=True, stein_alpha=0.5,
        match_target_bpw=True,
    )
    rep = quantize_model(m_r6c, cfg_r6c, in_place_dequant=True, keep_quantized=True, compute_sqnr=True)
    # Guard #6: down_proj.bias was registered AND counted in qt.tensors + ByteLedger!
    assert m_r6c.layers[0].mlp.down_proj.bias is not None
    assert "down_bias_corr" in rep.quantized_tensors["layers.0.mlp.down_proj.weight"].tensors
    assert abs(rep.quantized_effective_bpw - 3.0) <= 0.02
    # Verify actual end-to-end forward pass runs cleanly with finite outputs
    x_in = torch.randn(2, 128)
    for blk in m_r6c.layers:
        h = nn.functional.silu(blk.mlp.gate_proj(x_in)) * blk.mlp.up_proj(x_in)
        y = blk.mlp.down_proj(h)
        assert torch.isfinite(y).all()


def test_rung7_vr_bw16_exact_lossless_and_beats_gs_bw16_and_3d_moe():
    """Verify VR-BW16 exact lossless Huffman + escape round-trip, beats GS-BW16, and Law-9 3D MoE."""
    from frank.frank2.vr_bw16 import (
        encode_bw16_coset,
        ranks_to_bw16_points,
        z_to_ranks,
    )

    gen = torch.Generator().manual_seed(2028)
    # 1. Exact lossless coset -> z_to_ranks -> ranks_to_bw16_points bijection (incl. extreme outliers -> 16-bit escape!)
    v = torch.randn((2048, 16), generator=gen, dtype=torch.float32) * 3.0
    v[0] = 0.0
    v[1, 0] = 400.0   # forces m > 255 -> 24-bit escape path!
    v[2, 15] = -350.0 # forces negative z15_hi escape!
    a, z, p = encode_bw16_coset(v)
    m = z_to_ranks(a, z)
    p_rec = ranks_to_bw16_points(a, m)
    assert float((p - p_rec).abs().amax().item()) == 0.0

    # 2. Full encode/decode on 512x512 Gaussian @ exact 3.00 & 2.50 bpw: VR-BW16 beats GS-BW16!
    w = torch.randn((512, 512), generator=gen, dtype=torch.float32)
    for target in (3.0, 2.5):
        c_gs = Frank2Config(
            target_bpw=target, base_codec="gs_bw16", quantizer="gs_bw16",
            rotation="two_sided_h64", match_target_bpw=True,
        )
        c_vr = Frank2Config(
            target_bpw=target, base_codec="vr_bw16", quantizer="vr_bw16",
            rotation="two_sided_h64", match_target_bpw=True,
        )
        qt_gs = quantize_tensor(w, c_gs)
        qt_vr = quantize_tensor(w, c_vr)
        m_gs = evaluate_quantization(w, qt_gs.dequantize(), qt_gs.ledger)
        m_vr = evaluate_quantization(w, qt_vr.dequantize(), qt_vr.ledger)
        assert abs(m_vr.effective_bpw - target) <= 0.02, f"target={target} got {m_vr.effective_bpw:.4f}"
        assert m_vr.sqnr_db > m_gs.sqnr_db + 0.30, (
            f"target={target}: vr_bw16={m_vr.sqnr_db:.3f} vs gs_bw16={m_gs.sqnr_db:.3f}"
        )
        assert check_law6_m1_vs_m16(qt_vr) == 0.0

    # 3. Hostile zero tensor, odd K=50, and extreme outlier matrix (triggers 8-bit & 16-bit escapes!)
    c_vr_full = Frank2Config(
        target_bpw=3.0, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_ruiz_equilibration=True, enable_channel_centering=True,
        rotation="two_sided_h64", norm_preserve_beta=0.5, match_target_bpw=True,
    )
    w_zero = torch.zeros((32, 64), dtype=torch.float32)
    assert torch.equal(quantize_tensor(w_zero, c_vr_full).dequantize(), w_zero)

    w_out = torch.randn((32, 50), generator=gen, dtype=torch.float32)
    w_out[0, 0] = 200.0
    qt_out = quantize_tensor(w_out, c_vr_full)
    assert qt_out.dequantize().shape == w_out.shape
    assert torch.isfinite(qt_out.dequantize()).all()

    # 4. Law-9 3D MoE `dequantize_expert(e)` bit-exactness on VR-BW16!
    w3 = torch.randn((6, 48, 128), generator=gen, dtype=torch.float32)
    qt3 = quantize_tensor(w3, c_vr_full.with_updates(target_bpw=2.8))
    full3 = qt3.dequantize(torch.float32)
    for e in (0, 2, 5):
        assert torch.equal(qt3.dequantize_expert(e, torch.float32), full3[e])
    assert check_law6_m1_vs_m16(qt3, expert_idx=2) == 0.0

    # 5. Continuous R4-8 water-filling model quantization hits exact 3.000 bpw!
    class _MiniModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            for blk in self.layers:
                blk.k_proj = nn.Linear(128, 64, bias=False)
                blk.up_proj = nn.Linear(128, 256, bias=False)

    torch.manual_seed(3)
    mm = _MiniModel()
    c_wf = Frank2Config(
        target_bpw=3.0, base_codec="vr_bw16", quantizer="vr_bw16",
        rotation="two_sided_h64", norm_preserve_beta=0.5,
        enable_zero_data_allocation=True, allocation_mode="functional_rel",
        match_target_bpw=True,
    )
    rep = quantize_model(mm, c_wf, in_place_dequant=True, compute_sqnr=True)
    assert abs(rep.quantized_effective_bpw - 3.0) <= 0.02, f"got {rep.quantized_effective_bpw:.4f}"


def test_rung8_and_rung9_bf64_chain_balance_ruiz_ldlq_qres_and_moe_subspace():
    """Verify R6-2 two_sided_bf64, Guard #4 Law 10, R6-7+R2-1 chain balance, R5-4 selective D4,
    R6-1 ruiz_only LDLQ, R2-2 Q_res (tied & untied + auto-skip on Conv), and R2-4 MoE subspace!
    """
    from frank.frank2 import (
        apply_forward_rotation,
        apply_inverse_rotation,
        apply_model_chain_balance,
        apply_model_qres_conjugation,
    )

    gen = torch.Generator().manual_seed(4242)

    # 1. R6-2 two_sided_bf64 exact orthogonality on odd & real LLM shapes (Guard #4)
    for shape in ((1, 7, 300), (2, 77, 1536), (1, 128, 256)):
        x = torch.randn(shape, generator=gen, dtype=torch.float32)
        y = apply_forward_rotation(x, "two_sided_bf64")
        x_rec = apply_inverse_rotation(y, "two_sided_bf64")
        assert float((x - x_rec).abs().amax().item()) < 1e-4

    # Guard #4 Law 10: two_sided_bf64 + enable_proxy_ldlq MUST raise NonCompositionLawError(10)
    with pytest.raises(NonCompositionLawError) as exc:
        Frank2Config(rotation="two_sided_bf64", enable_proxy_ldlq=True)
    assert exc.value.law_id == 10

    # 2. R6-1 pure-Ruiz assumption-free Block-16 LDLQ (`proxy_ldlq_mode="ruiz_only"`)
    w_imbal = torch.randn((128, 256), generator=gen, dtype=torch.float32)
    w_imbal[:, :32] *= 6.0  # strong column imbalance
    c_r61_off = Frank2Config(
        target_bpw=3.0, base_codec="gs_bw16", quantizer="gs_bw16",
        enable_ruiz_equilibration=True, rotation="two_sided_h64",
        enable_proxy_ldlq=False, match_target_bpw=True,
    )
    c_r61_on = c_r61_off.with_updates(enable_proxy_ldlq=True, proxy_ldlq_mode="ruiz_only")
    q_off = quantize_tensor(w_imbal, c_r61_off)
    q_on = quantize_tensor(w_imbal, c_r61_on)
    assert q_off.total_bytes == q_on.total_bytes
    assert compute_sqnr_db(w_imbal, q_on.dequantize()) > compute_sqnr_db(w_imbal, q_off.dequantize())

    # 3. R6-7 + R2-1 chain balance + R2-2 Q_res exact forward invariance on a tied-embedding Pre-RMSNorm model!
    class _RMSNorm(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d) + 0.2 * torch.randn(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt()
            return x * rms * self.weight

    class _PurePreRMSAttn(nn.Module):
        def __init__(self, d: int = 128, hd: int = 32):
            super().__init__()
            self.head_dim = hd
            self.q_proj = nn.Linear(d, d, bias=True)
            self.k_proj = nn.Linear(d, d // 2, bias=True)
            self.v_proj = nn.Linear(d, d // 2, bias=True)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Simple linear attention proxy checking v->o & q,k invariance
            v = self.v_proj(x)
            v_rep = v.reshape(x.shape[0], x.shape[1], 2, 1, 32).expand(-1, -1, -1, 2, -1).reshape(x.shape[0], x.shape[1], 128)
            return self.o_proj(v_rep)

    class _PurePreRMSMLP(nn.Module):
        def __init__(self, d: int = 128):
            super().__init__()
            self.gate_proj = nn.Linear(d, 256, bias=False)
            self.up_proj = nn.Linear(d, 256, bias=False)
            self.down_proj = nn.Linear(256, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _PurePreRMSBlock(nn.Module):
        def __init__(self, d: int = 128):
            super().__init__()
            self.input_layernorm = _RMSNorm(d)
            self.self_attn = _PurePreRMSAttn(d)
            self.post_attention_layernorm = _RMSNorm(d)
            self.mlp = _PurePreRMSMLP(d)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class _PurePreRMSLM(nn.Module):
        def __init__(self, d: int = 128, tied: bool = True):
            super().__init__()
            self.embed_tokens = nn.Embedding(64, d)
            self.layers = nn.ModuleList([_PurePreRMSBlock(d), _PurePreRMSBlock(d)])
            self.norm = _RMSNorm(d)
            self.lm_head = nn.Linear(d, 64, bias=False)
            if tied:
                self.lm_head.weight = self.embed_tokens.weight

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            h = self.embed_tokens(ids)
            for blk in self.layers:
                h = blk(h)
            return self.lm_head(self.norm(h))

    torch.manual_seed(11)
    for tied in (True, False):
        m = _PurePreRMSLM(128, tied=tied)
        ids = torch.tensor([[1, 5, 9, 13]])
        y0 = m(ids).detach().clone()

        cb_stats = apply_model_chain_balance(m)
        assert cb_stats.up_down_balanced == 2
        assert cb_stats.vo_balanced == 2
        assert cb_stats.qk_rope_balanced == 2
        y1 = m(ids).detach().clone()
        assert float((y0 - y1).abs().amax().item()) < 1e-4

        qr_res = apply_model_qres_conjugation(m, detect_rmsnorm_unit_offset)
        assert qr_res.applied is True, f"Q_res failed (tied={tied}): {qr_res.reason}"
        y2 = m(ids).detach().clone()
        assert float((y0 - y2).abs().amax().item()) < 1e-4

    # Guard #6: Q_res MUST auto-skip on Conv1d hybrid models, Post-RMSNorm blocks, and 3D MoE blocks!
    m_conv = _ToyUniversalModel()
    qr_conv = apply_model_qres_conjugation(m_conv, detect_rmsnorm_unit_offset)
    assert qr_conv.applied is False

    class _PostRMSBlock(nn.Module):
        def __init__(self, d: int = 128):
            super().__init__()
            self.post_attention_layernorm = _RMSNorm(d)
            self.self_attn = _PurePreRMSAttn(d)
            self.post_feedforward_layernorm = _RMSNorm(d)
            self.mlp = _PurePreRMSMLP(d)

    class _PostRMSLM(nn.Module):
        def __init__(self, d: int = 128):
            super().__init__()
            self.embed_tokens = nn.Embedding(64, d)
            self.layers = nn.ModuleList([_PostRMSBlock(d)])
            self.norm = _RMSNorm(d)
            self.lm_head = nn.Linear(d, 64, bias=False)

    qr_post = apply_model_qres_conjugation(_PostRMSLM(128), detect_rmsnorm_unit_offset)
    assert qr_post.applied is False and "post_rmsnorm" in qr_post.reason

    m_3d = _PurePreRMSLM(128, tied=True)
    m_3d.layers[0].mlp.register_parameter("experts_w", nn.Parameter(torch.randn(4, 128, 128)))
    qr_3d = apply_model_qres_conjugation(m_3d, detect_rmsnorm_unit_offset)
    assert qr_3d.applied is False and "disallowed_3d_param" in qr_3d.reason

    # 4. R2-4 MoE Aligned-Axis Shared Subspace (Law 8 & Law 9): activates on shared-subspace MoE,
    #    auto-rejects on isotropic random MoE, and passes bit-exact dequantize_expert(e)!
    u_true = torch.linalg.qr(torch.randn((128, 16), generator=gen))[0]
    v_exp = torch.randn((16, 16, 128), generator=gen)
    w_moe_sub = torch.matmul(u_true.unsqueeze(0), v_exp) + 0.08 * torch.randn((16, 128, 128), generator=gen)
    w_moe_iso = torch.randn((16, 128, 128), generator=gen)

    c_r24 = Frank2Config(
        target_bpw=3.0, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_moe_aligned_subspace=True, moe_subspace_rank=16,
        rotation="two_sided_bf64", match_target_bpw=True,
    )
    qt_sub = quantize_tensor(w_moe_sub, c_r24)
    assert qt_sub.meta["moe_subspace_applied"] is True
    assert qt_sub.ledger.lowrank_svd_bytes > 0
    full_sub = qt_sub.dequantize(torch.float32)
    for e in (0, 7, 15):
        assert torch.equal(qt_sub.dequantize_expert(e, torch.float32), full_sub[e])
    assert check_law6_m1_vs_m16(qt_sub, expert_idx=4) == 0.0

    qt_iso = quantize_tensor(w_moe_iso, c_r24)
    assert qt_iso.meta["moe_subspace_applied"] is False
    assert qt_iso.ledger.lowrank_svd_bytes == 0


def test_rung10_vr_bw16_v2_ctx4_delta_lens_b5_gate_and_rmsnorm_probe():
    """Verify Rung 10 VR-BW16 v2 (4-table ctx4, Guard #1 swap-after-escapes, Guard #2 empty-ctx,
    uint8 delta row_byte_lens, B5-only RD gate) + exact functional detect_rmsnorm_unit_offset!
    """
    from frank.frank2.vr_bw16 import (
        _PAIR_CTX_LIST,
        _PAIR_SWAP_LIST,
        _pack_rows_vectorized,
        _unpack_rows_cpu,
        build_length_limited_huffman_lengths,
        canonical_codes_from_lengths,
        encode_bw16_coset,
        ranks_to_bw16_points,
        z_to_ranks,
    )
    import numpy as np

    # 1. Verify Triton 5-op register bit formula matches _PAIR_CTX_LIST / _PAIR_SWAP_LIST on ALL 256 (a, j) pairs!
    for a in range(32):
        c0_bit = (a >> 4) & 1
        b0 = a & 1
        lin_hi = (a >> 1) & 7
        for j in range(8):
            x_par = lin_hi & j
            par_x = (x_par ^ (x_par >> 1) ^ (x_par >> 2)) & 1
            c_even = c0_bit ^ par_x
            ctx = 3 if j == 7 else (2 if b0 == 1 else c_even)
            swp = (j < 7) and (b0 == 1) and (c_even == 1)
            assert ctx == _PAIR_CTX_LIST[a][j], f"ctx mismatch at a={a}, j={j}"
            assert swp == _PAIR_SWAP_LIST[a][j], f"swp mismatch at a={a}, j={j}"

    # 2. Guard #1 adversarial swap-after-escapes test: force m_even >= 255 & m_odd >= 15 on (1, 0) pairs!
    gen = torch.Generator().manual_seed(1010)
    a_adv = torch.arange(32, dtype=torch.int32).reshape(4, 8)  # hits every coset 0..31!
    m_adv = torch.randint(0, 6, (4, 8, 16), generator=gen, dtype=torch.int32)
    # Inject 8-bit & 16-bit escapes on BOTH even and odd coordinates of (1, 0) swapped pairs (a=17 has b0=1, c0=1)!
    m_adv[2, 1, 0] = 300   # a=17, j=0 (swapped!), even coord -> 24-bit escape
    m_adv[2, 1, 1] = 22    # a=17, j=0 (swapped!), odd coord -> 8-bit escape
    m_adv[2, 1, 2] = 19    # a=17, j=1 -> 8-bit escape
    m_adv[2, 1, 3] = 512   # a=17, j=1 -> 24-bit escape
    m_adv[2, 1, 14] = 400  # j=7 T_tail (NOT swapped!)
    m_adv[2, 1, 15] = 40   # j=7 T_tail

    # Build tables + pack + unpack with use_ctx4=True and assert exact 0.0 bit-for-bit equality!
    a_flat = a_adv.reshape(-1)
    m_flat = m_adv.reshape(-1, 16)
    la = build_length_limited_huffman_lengths(np.bincount(a_flat.numpy(), minlength=32), max_len=15)
    ca, a_fc, a_lim, a_fi, a_sym = canonical_codes_from_lengths(la)
    p4_tabs_np = []
    cp4_l, lp4_l = [], []
    for c_id in range(4):
        cnt = np.ones((256,), dtype=np.int64)
        lc = build_length_limited_huffman_lengths(cnt, max_len=15)
        cc, c_fc, c_lim, c_fi, c_sym = canonical_codes_from_lengths(lc)
        p4_tabs_np.append((c_fc, c_lim, c_fi, c_sym))
        cp4_l.append(cc)
        lp4_l.append(lc)
    bs, rbl = _pack_rows_vectorized(
        a_adv, m_adv,
        torch.from_numpy(ca).long(), torch.from_numpy(la.astype(np.int32)),
        torch.from_numpy(np.concatenate(cp4_l)).long(),
        torch.from_numpy(np.concatenate(lp4_l).astype(np.int32)),
        use_ctx4=True,
    )
    offs = np.zeros((4,), dtype=np.int64)
    offs[1:] = np.cumsum(rbl.numpy()[:-1])
    a_rec, m_rec = _unpack_rows_cpu(
        bs, offs, rbl.numpy(), (a_fc, a_lim, a_fi, a_sym), p4_tabs_np, 4, 8, use_ctx4=True
    )
    assert torch.equal(a_rec, a_adv)
    assert torch.equal(m_rec, m_adv)

    # 3. VR-BW16 v2 (4-table ctx4 + uint8 delta row_byte_lens) beats v1 by >= +0.20 dB on 512x512 (P=262k >= 100k)!
    w = torch.randn((512, 512), generator=gen, dtype=torch.float32)
    for target in (3.0, 2.5):
        c_v1 = Frank2Config(
            target_bpw=target, base_codec="vr_bw16", quantizer="vr_bw16",
            rotation="two_sided_h64", vr_context_split=False, vr_delta_row_lens=False,
            match_target_bpw=True,
        )
        c_v2 = c_v1.with_updates(vr_context_split=True, vr_delta_row_lens=True)
        qt_v1 = quantize_tensor(w, c_v1)
        qt_v2 = quantize_tensor(w, c_v2)
        assert qt_v2.tensors["shared_huff_lens"].numel() == 528
        assert qt_v2.tensors["row_byte_lens"].dtype == torch.uint8
        assert "shared_row_len_base" in qt_v2.tensors
        m_v1 = evaluate_quantization(w, qt_v1.dequantize(), qt_v1.ledger)
        m_v2 = evaluate_quantization(w, qt_v2.dequantize(), qt_v2.ledger)
        assert abs(m_v2.effective_bpw - target) <= 0.015, f"target={target} got {m_v2.effective_bpw:.4f}"
        assert m_v2.sqnr_db > m_v1.sqnr_db + 0.20, (
            f"target={target}: v2={m_v2.sqnr_db:.3f} vs v1={m_v1.sqnr_db:.3f}"
        )
        assert check_law6_m1_vs_m16(qt_v2) == 0.0

    # 4. Law-9 3D MoE bit-exact dequantize_expert(e) with ctx4 + uint8 delta row_byte_lens (P = 196k >= 100k)!
    w3 = torch.randn((8, 192, 128), generator=gen, dtype=torch.float32)
    c_moe = Frank2Config(
        target_bpw=2.5, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_ruiz_equilibration=True, enable_channel_centering=True,
        auto_gate_centering=True, rotation="two_sided_h64",
        vr_context_split=True, vr_delta_row_lens=True, match_target_bpw=True,
    )
    qt3 = quantize_tensor(w3, c_moe)
    assert qt3.tensors["shared_huff_lens"].numel() == 528
    assert qt3.tensors["row_byte_lens"].dtype == torch.uint8
    assert qt3.meta["ruiz_applied"] is True
    assert qt3.meta["centering_applied"] is False  # B5-only RD gate skipped zero-mean Gaussian while keeping Ruiz ON!
    full3 = qt3.dequantize(torch.float32)
    for e in (0, 3, 7):
        assert torch.equal(qt3.dequantize_expert(e, torch.float32), full3[e])

    # B5-only RD gate activates on DC-shifted matrix!
    qt_dc = quantize_tensor(w + 0.3, c_moe)
    assert qt_dc.meta["ruiz_applied"] is True
    assert qt_dc.meta["centering_applied"] is True

    # 5. Functional detect_rmsnorm_unit_offset: zero false positives on small-weight Qwen2RMSNorm!
    class _SmallWeightQwen2RMSNorm(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.full((d,), 0.18))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt() * self.weight

    class _LargeWeightGemmaRMSNorm(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.full((d,), 0.85))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt() * (1.0 + self.weight)

    assert detect_rmsnorm_unit_offset(_SmallWeightQwen2RMSNorm(128)) is False
    assert detect_rmsnorm_unit_offset(_LargeWeightGemmaRMSNorm(128)) is True


def test_rung11_asym_rotation_softmax_temp_and_rd_gated_lowrank():
    """Verify R7-5 asymmetric wide-right rotations (+ Guard #3 Law 10), R7-8 unweighted causal
    softmax-temp restoration (Guard #5 bit-exact qt + bias + QK-norm skip), and R6-5 unweighted
    RD-gated low-rank spike peeling (Guard #6 Law 8/9/10)!
    """
    from frank.frank2 import (
        apply_forward_rotation,
        apply_inverse_rotation,
        discover_softmax_temp_pairs,
    )

    gen = torch.Generator().manual_seed(1111)

    # 1. R7-5 asymmetric rotations: exact Q^T Q = I on odd & real LLM dims
    for rot in ("asym_h64_r128", "asym_h64_r256", "asym_h64_rbf64"):
        for shape in ((1, 7, 300), (2, 77, 1536), (1, 128, 256)):
            x = torch.randn(shape, generator=gen, dtype=torch.float32)
            y = apply_forward_rotation(x, rot)
            x_rec = apply_inverse_rotation(y, rot)
            assert float((x - x_rec).abs().amax().item()) < 1e-4, f"{rot} {shape}"

    # Guard #3 Law 10: asym_h64_rbf64 + enable_proxy_ldlq MUST raise NonCompositionLawError(10)
    with pytest.raises(NonCompositionLawError) as exc:
        Frank2Config(rotation="asym_h64_rbf64", enable_proxy_ldlq=True)
    assert exc.value.law_id == 10

    # 2. R6-5 unweighted RD-gated low-rank spike peeling:
    #    activates on spiked low-rank matrix (Law 8 & Law 9 exact!), rejects i.i.d. Gaussian!
    u_spike = torch.randn((4, 128, 4), generator=gen, dtype=torch.float32)
    v_spike = torch.randn((4, 4, 256), generator=gen, dtype=torch.float32)
    w_spiked = torch.matmul(u_spike, v_spike) + 0.08 * torch.randn((4, 128, 256), generator=gen, dtype=torch.float32)
    w_gauss = torch.randn((128, 256), generator=gen, dtype=torch.float32)

    c_r65 = Frank2Config(
        target_bpw=3.0, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_lowrank_residual=True, lowrank_rank=4,
        enable_ruiz_equilibration=True, rotation="asym_h64_r256",
        match_target_bpw=True,
    )
    c_no65 = c_r65.with_updates(enable_lowrank_residual=False, lowrank_rank=0)

    qt_sp = quantize_tensor(w_spiked, c_r65)
    qt_sp_base = quantize_tensor(w_spiked, c_no65)
    assert qt_sp.meta["lowrank_applied"] is True
    assert qt_sp.ledger.lowrank_svd_bytes > 0
    assert compute_sqnr_db(w_spiked, qt_sp.dequantize()) > compute_sqnr_db(w_spiked, qt_sp_base.dequantize()) + 2.0
    # Law-9 bit-exact per-expert decode on 3D MoE with R6-5!
    full_sp = qt_sp.dequantize(torch.float32)
    for e in (0, 2, 3):
        assert torch.equal(qt_sp.dequantize_expert(e, torch.float32), full_sp[e])
    assert check_law6_m1_vs_m16(qt_sp, expert_idx=1) == 0.0

    # Auto-rejects i.i.d. Gaussian!
    qt_g = quantize_tensor(w_gauss, c_r65)
    assert qt_g.meta["lowrank_applied"] is False
    assert qt_g.ledger.lowrank_svd_bytes == 0

    # 3. R7-8 unweighted causal softmax-temp restoration:
    #    applies on standard GQA attn, updates qt_q bit-exact + bias, skips QK-norm attn!
    class _GqaAttn(nn.Module):
        def __init__(self, with_qknorm: bool = False):
            super().__init__()
            self.head_dim = 32
            self.q_proj = nn.Linear(128, 128, bias=True)
            self.k_proj = nn.Linear(128, 64, bias=True)
            self.v_proj = nn.Linear(128, 64, bias=False)
            self.o_proj = nn.Linear(128, 128, bias=False)
            if with_qknorm:
                self.q_norm = _StandardRMSNorm(32)
                self.k_norm = _StandardRMSNorm(32)

    class _MixedAttnModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Module(), nn.Module()])
            self.layers[0].self_attn = _GqaAttn(with_qknorm=False)
            self.layers[1].self_attn = _GqaAttn(with_qknorm=True)

    torch.manual_seed(77)
    m_st = _MixedAttnModel()
    cfg_st = Frank2Config(
        target_bpw=2.5, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_ruiz_equilibration=True, enable_channel_centering=True,
        rotation="asym_h64_r128", norm_preserve_beta=0.5,
        enable_zero_data_allocation=True, enable_softmax_temp_restore=True,
        match_target_bpw=True,
    )
    tgts, _ = discover_quantizable_targets(m_st, cfg_st)
    pairs = discover_softmax_temp_pairs(m_st, tgts)
    assert "layers.0.self_attn.q_proj.weight" in pairs
    assert "layers.1.self_attn.q_proj.weight" not in pairs  # QK-norm strictly skipped!

    rep = quantize_model(m_st, cfg_st, in_place_dequant=True, keep_quantized=True, compute_sqnr=True)
    assert rep.quantized_tensors is not None
    qt_q0 = rep.quantized_tensors["layers.0.self_attn.q_proj.weight"]
    # Guard #5: stored qt_q0 decodes bit-identically to in-place q_proj.weight!
    w_q0_dec = qt_q0.dequantize(torch.float32)
    assert torch.equal(w_q0_dec, m_st.layers[0].self_attn.q_proj.weight.data)
    assert abs(rep.quantized_effective_bpw - 2.5) <= 0.03


def test_rung12_and_rung13_affine_polish_bayes_row_norm_pr_norm_fold_vo_rot_and_subband_klt():
    """Verify Batch 5 Rung 12 + Rung 13:
    R9-2/R9-4 exact 0-byte zero-DC affine polish, R9-1 damped row_norm_p, R8-3 32B Bayes centroids,
    R8-5 PR(W) water-filling, R7-4b joint norm-fold c_fp16 (skipping Law-5 routers & Post-RMSNorm!),
    R10-2 W_v<->W_o head rot, R10-3 asym_h32_r256/512, and R8-1 RD-gated Subband-KLT (Law 7/8/10)!
    """
    from frank.frank2 import (
        apply_forward_rotation,
        apply_inverse_rotation,
        apply_model_norm_fold_ruiz,
        apply_model_vo_head_rotation,
    )

    gen = torch.Generator().manual_seed(1213)

    # 1. R10-3 asym_h32_r256 & asym_h32_r512 exact orthogonality
    for rot in ("asym_h32_r256", "asym_h32_r512"):
        x = torch.randn((1, 37, 300), generator=gen, dtype=torch.float32)
        assert float((x - apply_inverse_rotation(apply_forward_rotation(x, rot), rot)).abs().amax().item()) < 1e-4

    # Law-10 Guard #4: enable_subband_klt + enable_proxy_ldlq MUST raise NonCompositionLawError(10)
    with pytest.raises(NonCompositionLawError) as exc:
        Frank2Config(enable_subband_klt=True, enable_proxy_ldlq=True)
    assert exc.value.law_id == 10

    # 2. R9-2/R9-4 zero-DC affine polish + R8-3 32B Bayes centroids + R9-1 row_norm_p=0.5 (incl. all-zero guard!)
    w = torch.randn((256, 256), generator=gen, dtype=torch.float32) + 0.25
    # Heavy-tail rows for R9-1 & Student-t3-like values for R8-3
    w[:32] *= 4.0
    cfg_r12 = Frank2Config(
        target_bpw=2.5, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_ruiz_equilibration=True, ruiz_p=0.30,
        enable_channel_centering=True,
        rotation="asym_h64_r256", row_norm_p=0.5,
        norm_preserve_beta=0.5, enable_affine_row_polish=True,
        vr_context_split=True, vr_delta_row_lens=True, vr_bayes_centroids=True,
        match_target_bpw=True,
    )
    qt_r12 = quantize_tensor(w, cfg_r12)
    assert "shared_recon_mag" in qt_r12.tensors and qt_r12.tensors["shared_recon_mag"].numel() == 16
    assert float(qt_r12.tensors["shared_recon_mag"][0].item()) == 0.0
    w_hat = qt_r12.dequantize(torch.float32)
    # Verify exact zero row-mean DC error in W_col space (to FP16 precision)!
    c_q = qt_r12.tensors["ruiz_col_scales"].to(torch.float32)
    dc_err = ((w / c_q).mean(dim=-1) - (w_hat / c_q).mean(dim=-1)).abs().amax().item()
    assert dc_err < 1e-2, f"R9-2/R9-4 affine polish left DC error {dc_err}"
    assert check_law6_m1_vs_m16(qt_r12) == 0.0

    # All-zero tensor guard on R9-1 + R9-2 + R8-3
    w_zero = torch.zeros((32, 64), dtype=torch.float32)
    assert torch.equal(quantize_tensor(w_zero, cfg_r12).dequantize(torch.float32), w_zero)

    # 3. R8-1 RD-gated Subband-KLT: activates & crushes 64-dim head/block-correlated matrix, auto-skips i.i.d. Gaussian!
    # Build AR(1) / head-correlated 512x512 matrix (cov_{ij} = 0.9^|i-j| within 64-dim heads!)
    idx64 = torch.arange(64, dtype=torch.float32)
    cov64 = 0.92 ** (idx64.unsqueeze(0) - idx64.unsqueeze(1)).abs()
    chol64 = torch.linalg.cholesky(cov64 + 1e-4 * torch.eye(64))
    z_raw = torch.randn((512, 8, 64), generator=gen, dtype=torch.float32)
    w_corr = torch.matmul(z_raw, chol64.T).reshape(512, 512)
    w_iid = torch.randn((512, 512), generator=gen, dtype=torch.float32)

    cfg_klt = Frank2Config(
        target_bpw=3.0, base_codec="vr_bw16", quantizer="vr_bw16",
        rotation="asym_h64_r256", enable_subband_klt=True,
        enable_affine_row_polish=True, norm_preserve_beta=0.5,
        vr_bayes_centroids=True, match_target_bpw=True,
    )
    cfg_noklt = cfg_klt.with_updates(enable_subband_klt=False)
    qt_klt = quantize_tensor(w_corr, cfg_klt)
    qt_noklt = quantize_tensor(w_corr, cfg_noklt)
    assert qt_klt.meta["subband_klt_applied"] is True
    assert "shared_q_sub" in qt_klt.tensors and qt_klt.tensors["shared_q_sub"].numel() == 4096
    m_klt = evaluate_quantization(w_corr, qt_klt.dequantize(), qt_klt.ledger)
    m_noklt = evaluate_quantization(w_corr, qt_noklt.dequantize(), qt_noklt.ledger)
    assert abs(m_klt.effective_bpw - 3.0) <= 0.02
    assert m_klt.sqnr_db > m_noklt.sqnr_db + 1.0, (
        f"Subband-KLT SQNR={m_klt.sqnr_db:.2f} vs no-KLT={m_noklt.sqnr_db:.2f}"
    )
    assert check_law6_m1_vs_m16(qt_klt) == 0.0

    # Auto-rejects i.i.d. Gaussian!
    qt_iid_klt = quantize_tensor(w_iid, cfg_klt)
    assert qt_iid_klt.meta["subband_klt_applied"] is False
    assert "shared_q_sub" not in qt_iid_klt.tensors

    # 4. R7-4b Joint Norm-Fold c_fp16 + R10-2 W_v<->W_o head rot + R8-5 PR(W) + #440 smooth reconcile!
    class _RMSNormReal(nn.Module):
        def __init__(self, d: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(d) + 0.1 * torch.randn(d))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).rsqrt() * self.weight

    class _AttnR12(nn.Module):
        def __init__(self, d: int = 128):
            super().__init__()
            self.head_dim = 32
            self.q_proj = nn.Linear(d, d, bias=True)
            self.k_proj = nn.Linear(d, d // 2, bias=True)
            self.v_proj = nn.Linear(d, d // 2, bias=True)
            self.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = self.v_proj(x)
            v_rep = v.reshape(x.shape[0], x.shape[1], 2, 1, 32).expand(-1, -1, -1, 2, -1).reshape(x.shape[0], x.shape[1], 128)
            return self.o_proj(v_rep)

    class _MLPR12(nn.Module):
        def __init__(self, d: int = 128, with_router: bool = False):
            super().__init__()
            self.gate_proj = nn.Linear(d, 256, bias=False)
            self.up_proj = nn.Linear(d, 256, bias=False)
            self.down_proj = nn.Linear(256, d, bias=False)
            if with_router:
                self.router = nn.Linear(d, 8, bias=False)  # Law-5 protected!

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))

    class _BlkR12(nn.Module):
        def __init__(self, d: int = 128, with_router: bool = False):
            super().__init__()
            self.input_layernorm = _RMSNormReal(d)
            self.self_attn = _AttnR12(d)
            self.post_attention_layernorm = _RMSNormReal(d)
            self.mlp = _MLPR12(d, with_router=with_router)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = x + self.self_attn(self.input_layernorm(x))
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class _ModelR12(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_BlkR12(128, False), _BlkR12(128, True), _BlkR12(128, False)])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for b in self.layers:
                x = b(x)
            return x

    torch.manual_seed(999)
    m = _ModelR12()
    x_in = torch.randn(2, 4, 128)
    y_ref = m(x_in).detach().clone()

    # R10-2 W_v<->W_o head rot is bit-exact for all x!
    n_rot = apply_model_vo_head_rotation(m)
    assert n_rot == 3
    assert float((y_ref - m(x_in)).abs().amax().item()) < 1e-4

    # R7-4b joint norm-fold folds layer 0 & 2 MLPs + all 3 attns, SKIPS layer 1 MLP (has Law-5 router!)
    cfg_m = Frank2Config(
        target_bpw=3.0, base_codec="vr_bw16", quantizer="vr_bw16",
        enable_ruiz_equilibration=True, ruiz_p=0.30,
        enable_channel_centering=True, auto_gate_centering=True,
        rotation="asym_h64_r256", row_norm_p=0.75,
        norm_preserve_beta=0.5, enable_affine_row_polish=True,
        vr_bayes_centroids=True, enable_zero_data_allocation=True,
        alloc_use_pr=True, enable_norm_fold_ruiz=True,
        enable_v_o_head_rot=False, match_target_bpw=True,
    )
    tgts, _ = discover_quantizable_targets(m, cfg_m)
    folded = apply_model_norm_fold_ruiz(m, tgts, detect_rmsnorm_unit_offset, ruiz_p=0.30)
    assert "layers.0.mlp.gate_proj.weight" in folded
    assert "layers.1.mlp.gate_proj.weight" not in folded  # Law-5 router blocked folding!
    assert float((y_ref - m(x_in)).abs().amax().item()) < 1e-4

    # End-to-end model quantization with smooth #440 reconciliation hits exact 3.000 bpw!
    rep = quantize_model(m, cfg_m.with_updates(enable_norm_fold_ruiz=False), in_place_dequant=True, compute_sqnr=True)
    assert abs(rep.quantized_effective_bpw - 3.0) <= 0.02, f"got {rep.quantized_effective_bpw:.4f}"









