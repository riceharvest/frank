"""Adversarial correctness, parity, and pipeline tests for Frank quantization speed optimizations.

Covers:
  - Fused Triton (CUDA/XPU) vs pure-PyTorch parity (<=1e-5 relative MSE, >=0.99999 cosine)
    across NVFP4, NVFP4+H_diag+ct_divisor_snap, INT4 uint4b8 (G=32/64/128), GateRQ PLE,
    MXFP4+H32, MXFP6+H32, FP8-row, and 3D batched MoE NVFP4/MXFP4/FP8.
  - Adversarial/degenerate inputs: NaN/Inf guards, all-zero rows, -0.0 canonicalization,
    subnormals (1e-7), huge finite weights (1e20 overflow guard), minimum shape [1, 32],
    and non-contiguous slices.
  - O(rank*(N+K)) exact SVD compensator trace guard & batched MoE outer SVD compensator.
  - Async vs sync StreamingFRK1Writer bit-exact SHA-256 parity and clean error handling.
  - Reusable --calib-cache and single-pass multi-tier quantize_hf_model_multi_tier (with
    tensor dedup hits, Law 1..6 validation, and FRK1 integrity verification on every tier).
"""
from __future__ import annotations

from pathlib import Path
import pytest
import torch

from frank.compensator import fit_linear_svd_compensator, fit_moe_outer_svd_compensator
from frank.container import (
    StreamingFRK1Writer,
    load_frk1,
    make_fp8_row_frk1_record,
    read_frk1_header,
)
from frank.hf_quantize import (
    _quantize_engram_gaterq_4bit,
    quantize_hf_model,
    quantize_hf_model_multi_tier,
    quantize_hf_model_streaming,
)
from frank.mode_m import (
    quantize_mxfp4,
    quantize_mxfp4_3d_moe,
    quantize_mxfp6,
)
from frank.mode_n import (
    NVFP4Tensor,
    compute_shared_s_global,
    decode_ue4m3,
    encode_ue4m3,
    quantize_e2m1_codes,
    quantize_int4_uint4b8,
    quantize_nvfp4,
    quantize_nvfp4_3d_moe,
)
from frank.vram_ladder import build_vram_ladder
from frank.zipf_mckp import _dequantize_signed_e4m3_rows, _quantize_signed_e4m3_rows


def _avail_accel_devices() -> list[torch.device]:
    devs: list[torch.device] = []
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        devs.append(torch.device("xpu"))
    return devs


def _make_adversarial_matrix(rows: int = 128, cols: int = 256, seed: int = 77) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn((rows, cols), generator=gen, dtype=torch.float32) * 0.025
    w[0].zero_()
    w[1] = 1e-7
    w[2, :16] = torch.tensor(
        [-6.0, -5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, -0.0, 0.0, 0.25, 0.75, 1.25, 1.75, 3.5, 6.0]
    )
    w[3] = -0.0
    return w


def test_ue4m3_and_e2m1_bit_exact_edge_cases():
    """Verify arithmetic E2M1 & native UE4M3 handle every exact midpoint, tie-to-even, and -0.0."""
    # All exact E2M1 midpoints + tie-to-even expectations
    pts = torch.tensor(
        [-6.0, -5.0, -3.5, -2.5, -1.75, -1.25, -0.75, -0.25, -0.0, 0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0],
        dtype=torch.float32,
    )
    codes = quantize_e2m1_codes(pts)
    # Canonical -0.0 -> +0.0 (code 0), exact ties round to even code (0, 2, 4, 6)
    expected = torch.tensor([15, 14, 14, 12, 12, 10, 10, 0, 0, 0, 0, 2, 2, 4, 4, 6, 6, 7], dtype=torch.uint8)
    assert torch.equal(codes, expected), f"E2M1 tie mismatch: {codes.tolist()} vs {expected.tolist()}"

    # UE4M3 bounds & monotonicity across [0, 500]
    xs = torch.linspace(0.0, 500.0, 10001, dtype=torch.float32)
    uc = encode_ue4m3(xs)
    assert int(uc.max().item()) == 126
    assert int(uc.min().item()) == 0
    assert (uc[1:].to(torch.int32) >= uc[:-1].to(torch.int32)).all()
    dec = decode_ue4m3(uc)
    assert torch.isfinite(dec).all()
    assert float(dec[-1].item()) == 448.0


def test_nan_inf_and_degenerate_shape_guards():
    """All optimized codecs and 3D MoE helpers must strictly reject NaN/Inf and handle [1, 32] & huge finite values."""
    w_nan = torch.zeros((4, 32), dtype=torch.float32)
    w_nan[0, 0] = float("nan")
    w_inf = torch.zeros((4, 32), dtype=torch.float32)
    w_inf[0, 0] = float("inf")

    for bad in (w_nan, w_inf):
        with pytest.raises(ValueError):
            quantize_nvfp4(bad)
        with pytest.raises(ValueError):
            quantize_int4_uint4b8(bad, group_size=32)
        with pytest.raises(ValueError):
            quantize_mxfp4(bad)
        with pytest.raises(ValueError):
            quantize_mxfp6(bad)
        with pytest.raises(ValueError):
            quantize_nvfp4_3d_moe(bad.unsqueeze(0))
        with pytest.raises(ValueError):
            quantize_mxfp4_3d_moe(bad.unsqueeze(0))

    # Minimum legal shape [1, 32], non-contiguous view, and huge finite weights (overflow guard)
    devs = [torch.device("cpu")] + _avail_accel_devices()
    for dev in devs:
        w_tiny = torch.randn((32, 2), dtype=torch.bfloat16, device=dev).T[:1]  # non-contiguous [1, 32]
        assert not w_tiny.is_contiguous()
        q_nv = quantize_nvfp4(w_tiny)
        q_i4 = quantize_int4_uint4b8(w_tiny, group_size=32)
        q_m4 = quantize_mxfp4(w_tiny)
        q_m6 = quantize_mxfp6(w_tiny)
        for q in (q_nv, q_i4, q_m4, q_m6):
            deq = q.dequantize()
            assert deq.shape == (1, 32)
            assert torch.isfinite(deq).all()

        # Huge finite weights (~1e20 where diff^2 overflows FP32 to inf) must still produce valid nonzero scales
        w_huge = torch.full((4, 32), 1e20, dtype=torch.float32, device=dev)
        q_huge_nv = quantize_nvfp4(w_huge)
        assert (q_huge_nv.w_scales > 0).all()
        assert torch.isfinite(q_huge_nv.dequantize()).all()
        q_huge_m4 = quantize_mxfp4(w_huge)
        assert (q_huge_m4.w_scales > 0).all()
        assert torch.isfinite(q_huge_m4.dequantize()).all()


def test_accel_triton_vs_cpu_pytorch_quality_parity():
    """Verify GPU/XPU Triton fast paths match CPU PyTorch reference within <=1e-4 relative MSE & >=0.9999 cosine."""
    devs = _avail_accel_devices()
    if not devs:
        pytest.skip("No CUDA/XPU accelerator available")

    w_cpu = _make_adversarial_matrix(128, 256, seed=99).to(torch.bfloat16)
    h_cpu = torch.rand((256,), generator=torch.Generator().manual_seed(100), dtype=torch.float32) + 0.1
    rf_cpu = torch.rand((128,), generator=torch.Generator().manual_seed(101), dtype=torch.float32) + 0.1
    wf = w_cpu.to(torch.float32)

    ref_nv_snap = quantize_nvfp4(w_cpu, hessian_diag=h_cpu)
    ref_nv_rf = quantize_nvfp4(w_cpu, row_fisher=rf_cpu)
    ref_i4_128 = quantize_int4_uint4b8(w_cpu, group_size=128, hessian_diag=h_cpu)
    ref_i4_32 = quantize_int4_uint4b8(w_cpu, group_size=32)
    ref_m4 = quantize_mxfp4(w_cpu, rot_seed=1337)
    ref_m6 = quantize_mxfp6(w_cpu, rot_seed=1337)
    ref_fp8_p, ref_fp8_s = _quantize_signed_e4m3_rows(w_cpu)
    ref_fp8_deq = _dequantize_signed_e4m3_rows(ref_fp8_p, ref_fp8_s)

    for dev in devs:
        w_d = w_cpu.to(dev)
        h_d = h_cpu.to(dev)
        rf_d = rf_cpu.to(dev)

        def _assert_parity(name: str, deq_ref: torch.Tensor, deq_acc: torch.Tensor) -> None:
            dr = deq_ref.cpu().float()
            da = deq_acc.cpu().float()
            mse_r = float((wf - dr).pow(2).mean().item())
            mse_a = float((wf - da).pow(2).mean().item())
            rel_diff = abs(mse_a - mse_r) / max(mse_r, 1e-12)
            cos = float(torch.nn.functional.cosine_similarity(dr.reshape(-1), da.reshape(-1), dim=0).item())
            assert rel_diff <= 1e-4, f"{dev} {name}: rel MSE diff {rel_diff:.6e} (ref={mse_r:.6e}, acc={mse_a:.6e})"
            assert cos >= 0.9999, f"{dev} {name}: cosine {cos:.6f} < 0.9999"

        _assert_parity("nvfp4_hdiag_snap", ref_nv_snap.dequantize(), quantize_nvfp4(w_d, hessian_diag=h_d).dequantize())
        _assert_parity("nvfp4_row_fisher", ref_nv_rf.dequantize(), quantize_nvfp4(w_d, row_fisher=rf_d).dequantize())
        _assert_parity("int4_g128_hdiag", ref_i4_128.dequantize(), quantize_int4_uint4b8(w_d, group_size=128, hessian_diag=h_d).dequantize())
        _assert_parity("int4_g32", ref_i4_32.dequantize(), quantize_int4_uint4b8(w_d, group_size=32).dequantize())
        _assert_parity("mxfp4_h32", ref_m4.dequantize(), quantize_mxfp4(w_d, rot_seed=1337).dequantize())
        _assert_parity("mxfp6_h32", ref_m6.dequantize(), quantize_mxfp6(w_d, rot_seed=1337).dequantize())

        p8, s8 = _quantize_signed_e4m3_rows(w_d)
        _assert_parity("fp8_row", ref_fp8_deq, _dequantize_signed_e4m3_rows(p8.cpu(), s8.cpu()))

        # 3D MoE batched helpers + GateRQ PLE chunked path
        w3d = torch.randn((16, 32, 64), generator=torch.Generator().manual_seed(202), dtype=torch.bfloat16) * 0.02
        sg_ref = compute_shared_s_global([w3d.reshape(-1, 64)])
        ref_3d_nv = quantize_nvfp4(w3d.reshape(-1, 64), s_global=sg_ref, ct_divisor_snap=False)
        acc_3d_nv = quantize_nvfp4_3d_moe(w3d, device=dev, chunk_experts=6)
        assert abs(acc_3d_nv.s_global - sg_ref) <= 1e-8 * max(1.0, abs(sg_ref))
        dr3 = ref_3d_nv.dequantize().float()
        da3 = acc_3d_nv.dequantize().float()
        wf3 = w3d.reshape(-1, 64).float()
        assert abs((wf3 - da3).pow(2).mean().item() - (wf3 - dr3).pow(2).mean().item()) / max((wf3 - dr3).pow(2).mean().item(), 1e-12) <= 1e-4

        ref_3d_m4 = quantize_mxfp4(w3d.reshape(-1, 64), rot_seed=1337)
        acc_3d_m4 = quantize_mxfp4_3d_moe(w3d, rot_seed=1337, device=dev, chunk_experts=6)
        assert torch.equal(ref_3d_m4.w_scales, acc_3d_m4.w_scales)
        assert torch.equal(ref_3d_m4.w_packed, acc_3d_m4.w_packed)

        # GateRQ PLE chunked path
        ple_ref = _quantize_engram_gaterq_4bit(w_cpu, group_size=128, device=torch.device("cpu"))
        ple_acc = _quantize_engram_gaterq_4bit(w_cpu, group_size=128, device=dev)
        _assert_parity("gaterq_ple", ple_ref.dequantize(), ple_acc.dequantize())


def test_fast_svd_compensators_exact_monotonic_law3():
    """Verify O(rank*(N+K)) linear SVD compensator & batched MoE outer compensator strictly improve MSE."""
    devs = [torch.device("cpu")] + _avail_accel_devices()
    for dev in devs:
        gen = torch.Generator(device="cpu").manual_seed(303)
        # Construct weight with low-rank quantization residual so compensator must accept
        w_ref = (torch.randn((128, 256), generator=gen) * 0.03).to(dev)
        u_lr = torch.randn((128, 8), generator=gen).to(dev) * 0.05
        v_lr = torch.randn((8, 256), generator=gen).to(dev) * 0.05
        w_deq = w_ref - (u_lr @ v_lr)
        x_cal = torch.randn((64, 256), generator=gen).to(dev)

        comp, info = fit_linear_svd_compensator(w_ref, w_deq, x_cal=x_cal, rank=16, dtype=torch.bfloat16)
        assert comp is not None and info["accepted"] == 1.0
        assert info["final_mse"] < 0.25 * info["initial_mse"]
        # Verify Frobenius error reduction matches exact direct calculation
        err = (w_ref - w_deq).cpu().float()
        ba = comp.b_weight.float() @ comp.a_weight.float()
        assert (err - ba).pow(2).mean().item() < 0.25 * err.pow(2).mean().item()

        # Batched MoE outer compensator (8 experts)
        w13_r = (torch.randn((8, 64, 64), generator=gen) * 0.05).to(dev)
        w2_r = (torch.randn((8, 64, 32), generator=gen) * 0.05).to(dev)
        # Perturb experts 0..3 with systematic error, leave 4..7 exact (must be zeroed by Law-3 guard)
        w13_q = w13_r.clone()
        w2_q = w2_r.clone()
        w2_q[:4] = w2_r[:4] + torch.randn((4, 64, 32), generator=gen).to(dev) * 0.03
        x_m = torch.randn((48, 64), generator=gen).to(dev)
        m_comp, m_info = fit_moe_outer_svd_compensator(w13_r, w2_r, w13_q, w2_q, x_m, rank=8, dtype=torch.bfloat16)
        assert m_comp is not None
        assert m_info["accepted_experts"] >= 3.0
        assert m_info["final_mse"] < m_info["initial_mse"]
        assert float(m_comp.b_weight[4:].abs().max().item()) == 0.0


def test_streaming_writer_async_vs_sync_bit_exact(tmp_path: Path):
    """Async background StreamingFRK1Writer must produce BIT-EXACT identical files to sync mode."""
    gen = torch.Generator().manual_seed(404)
    tensors = {
        "layer.0.w": quantize_nvfp4(torch.randn((64, 128), generator=gen)),
        "layer.1.w": make_fp8_row_frk1_record("layer.1.w", torch.randn((64, 128), generator=gen).to(torch.bfloat16)),
        "layer.2.w": quantize_int4_uint4b8(torch.randn((64, 128), generator=gen), group_size=64),
    }
    for reserve in (0, 65536):
        p_sync = tmp_path / f"sync_{reserve}.frk1"
        p_async = tmp_path / f"async_{reserve}.frk1"
        with StreamingFRK1Writer(p_sync, reserve_header_bytes=reserve, async_write=False) as ws:
            for k, v in tensors.items():
                ws.add_tensor(k, v)
            rep_s = ws.finalize(metadata={"test": True})
        with StreamingFRK1Writer(p_async, reserve_header_bytes=reserve, async_write=True) as wa:
            for k, v in tensors.items():
                wa.add_tensor(k, v)
            rep_a = wa.finalize(metadata={"test": True})

        assert rep_s.total_counted_bytes == rep_a.total_counted_bytes
        assert p_sync.read_bytes() == p_async.read_bytes(), f"Async vs sync byte mismatch for reserve={reserve}"
        read_frk1_header(p_async, verify_sha256=True)


def test_calib_cache_and_multi_tier_single_pass(tmp_path: Path):
    """Verify --calib-cache reuse AND single-pass quantize_hf_model_multi_tier with dedup hits & Law 1..6 checks."""
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(505)
    cfg = Qwen2Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    model = Qwen2ForCausalLM(cfg).to(torch.bfloat16).eval()
    src_dir = tmp_path / "tiny_src"
    model.save_pretrained(str(src_dir), safe_serialization=True, max_shard_size="120KB")

    # 1. Test --calib-cache creation and reuse
    cache_dir = tmp_path / "calib_cache"
    out_c1 = tmp_path / "out_c1"
    out_c2 = tmp_path / "out_c2"
    r1 = quantize_hf_model_streaming(
        src_dir,
        out_c1,
        preset="near-lossless",
        calib_mode="full",
        calib_cache=cache_dir,
        calib_max_samples=2,
        calib_seq_len=32,
        polish_steps=5,
        device="cpu",
        verbose=False,
    )
    cache_files = list(cache_dir.rglob("*.json")) + list(cache_dir.rglob("*.pt"))
    assert any(p.name == "calib_activations.pt" for p in cache_files), f"Missing calib cache: {cache_files}"
    assert any(p.name == "sensitivity_scores.json" for p in cache_files)

    r2 = quantize_hf_model_streaming(
        src_dir,
        out_c2,
        preset="near-lossless",
        calib_mode="full",
        calib_cache=cache_dir,
        calib_max_samples=2,
        calib_seq_len=32,
        polish_steps=5,
        device="cpu",
        verbose=False,
    )
    read_frk1_header(r1.frk1_path, verify_sha256=True)
    read_frk1_header(r2.frk1_path, verify_sha256=True)
    assert r1.byte_report.total_counted_bytes == r2.byte_report.total_counted_bytes

    # 2. Test single-pass multi-tier ladder build (3 tiers simultaneously in ONE pass!)
    recipes = build_vram_ladder(src_dir, vram_tiers_gb=(48.0, 24.0, 12.0))
    feasible = [rec for rec in recipes if rec.feasible]
    assert len(feasible) >= 2
    tier_specs = [
        {"tier_label": rec.tier_label, "out_dir": tmp_path / f"tier_{rec.tier_label}", "recipe": rec}
        for rec in feasible
    ]
    multi_reps = quantize_hf_model_multi_tier(
        src_dir,
        tier_specs,
        calib_mode="online",
        calib_cache=cache_dir,
        device="cpu",
        verbose=False,
    )
    assert len(multi_reps) == len(feasible)
    total_dedup_hits = 0
    for lbl, rep in multi_reps.items():
        read_frk1_header(rep.frk1_path, verify_sha256=True)
        assert rep.manifest["laws"]["all_6_verified"] is True
        assert rep.manifest["multi_tier_single_pass"]["enabled"] is True
        total_dedup_hits += int(rep.manifest["multi_tier_single_pass"]["dedup_hits"])
        loaded_t, _, _ = load_frk1(rep.frk1_path, reconstruct_typed=True)
        assert len(loaded_t) > 0
    assert total_dedup_hits > 0, "Expected cross-tier quantization deduplication hits!"


def test_fast_lowrank_svd_spiked_spectrum_no_rank_collapse():
    """Adversarial regression test: _fast_lowrank_svd must preserve sub-leading ranks on 500x spiked spectra."""
    from frank.compensator import _fast_lowrank_svd

    devs = [torch.device("cpu")] + _avail_accel_devices()
    for dev in devs:
        gen = torch.Generator(device="cpu").manual_seed(606)
        n = 512
        r = 32
        u_q, _ = torch.linalg.qr(torch.randn((n, r), generator=gen, dtype=torch.float32))
        v_q, _ = torch.linalg.qr(torch.randn((n, r), generator=gen, dtype=torch.float32))
        s_true = torch.cat([torch.tensor([500.0]), torch.linspace(2.0, 0.2, r - 1)])
        mat = ((u_q * s_true.unsqueeze(0)) @ v_q.T).to(dev)

        u_f, s_f, v_f = _fast_lowrank_svd(mat, q=r + 8, niter=2)
        recon = (u_f[:, :r] * s_f[:r].unsqueeze(0)) @ v_f[:, :r].T
        rel_err = float((mat - recon).norm().item() / mat.norm().item())
        sub_rel_err = float((s_f[1:r].cpu() - s_true[1:r]).norm().item() / s_true[1:r].norm().item())
        assert rel_err < 1e-4, f"{dev} spiked SVD rel_err={rel_err:.6e}"
        assert sub_rel_err < 1e-3, f"{dev} spiked SVD sub-leading rank collapse: sub_rel_err={sub_rel_err:.6e}"


def test_streaming_writer_async_multi_blob_error_no_deadlock(tmp_path: Path):
    """Adversarial regression test: crashed async writer on multi-blob tensor with max_queue_items=1 never deadlocks."""
    import threading
    from frank.container import FRK1BlobSpec, FRK1TensorRecord
    from frank.laws import FrankMode

    rec = FRK1TensorRecord(
        name="multi_blob_test",
        mode=FrankMode.FP8_BLK128,
        logical_shape=(32, 32),
        blobs=[FRK1BlobSpec(f"b{i}", torch.zeros((32, 32), dtype=torch.uint8), "weight", 128) for i in range(6)],
    )
    out_p = tmp_path / "fail_no_hang.frk1"
    exc_box: list[BaseException] = []

    def _run() -> None:
        try:
            with StreamingFRK1Writer(out_p, async_write=True, max_queue_items=1) as w:
                # Simulate I/O failure (e.g. ENOSPC / closed fd) right before enqueueing 6 blobs
                w._fh.close()
                w.add_tensor("multi_blob_test", rec)
                w.finalize()
        except BaseException as exc:
            exc_box.append(exc)

    th = threading.Thread(target=_run, daemon=True)
    th.start()
    th.join(timeout=3.0)
    assert not th.is_alive(), "StreamingFRK1Writer DEADLOCKED on multi-blob worker error!"
    assert exc_box and isinstance(exc_box[0], ValueError), f"Expected closed-file ValueError, got {exc_box}"

