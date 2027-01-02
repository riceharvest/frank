"""Frank Portable Triton Kernels & Bit-Consistent Pure-PyTorch Fallbacks.

Provides:
  1. Mode-N fused dequant-GEMV (`mode_n_linear`, `fast_nvfp4_gemv`, `fast_int4_gemv`)
     for NVFP4 (E2M1, G=16, UE4M3) and portable Mode-N-INT4 (uint4b8, G=32/64/128, FP16 scales).
  2. Mode-M fused dequant-GEMV (`mode_m_linear`, `fast_mxfp4_gemv`, `fast_mxfp6_gemv`)
     for MXFP4 (4.25 bpw) and MXFP6-E3M2 (6.25 bpw) with GPU-native block-local H_32
     activation transform (`fast_block_u32_triton` — zero H2D copies, CUDA-graph safe).
  3. Fused FP8 (per-row and block-wise) and Mode-C 0x3600 (3.0 bpw n8=24 fast path +
     general n8=20..28) Triton GEMV kernels with fused bias + optional output permutation
     scatter (`HAS_DEST_IDX`) and direct output-dtype store.
  4. Zero-host-sync Triton vocabulary embedding lookup (`fast_zipf_embed_lookup`,
     `fast_fp8_row_embed_lookup`) for CUDA-graph-safe tied `embed_tokens`.
  5. Two-bucket Hot/Cold MoE grouped GEMM (`moe_two_bucket_forward`) routing
     hot experts to Mode-N/Mode-M and cold experts to Mode-C 0x3600 slabs with
     strictly FP32 router gating (Law 5) and zero intra-tile warp divergence.
  6. Bit-consistent M=1..16 speculative verify linear (`spec_verify_linear`)
     enforcing Law 6: identical row-independent K-reduction order across
     M=1 and M=2..16, yielding exact 0.0 max_abs_diff between M=1 and M=2..16.
  7. Triton-vs-PyTorch parity verifier (`verify_triton_parity`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union
import torch

from .laws import (
    NonCompositionLawError,
    VerifyPathSpec,
    assert_finite_weight,
    validate_law_6_verify_consistency,
)
from .mode_c import (
    _MIXED_RADIX_TABLE,
    MODE_C_V2_SPECS,
    ModeCSlabTensor,
    dequantize_mode_c,
    is_mode_c_v2,
)
from .mode_m import MXTensor, apply_block_u32, dequantize_mx
from .mode_n import INT4Uint4b8Tensor, NVFP4Tensor, dequantize_int4_uint4b8, dequantize_nvfp4

try:
    import triton
    import triton.language as tl

    HAVE_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAVE_TRITON = False

_CUDA_AVAILABLE: Optional[bool] = None
_DUMMY_TENSORS: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}


def _get_dummy_tensor(device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    key = (device, dtype)
    t = _DUMMY_TENSORS.get(key)
    if t is None:
        t = torch.empty((1,), device=device, dtype=dtype)
        _DUMMY_TENSORS[key] = t
    return t


def triton_available(device: Optional[torch.device] = None) -> bool:
    """Return True if Triton is installed and a CUDA device is available/selected."""
    global _CUDA_AVAILABLE
    if not HAVE_TRITON:
        return False
    if device is not None and device.type != "cuda":
        return False
    if _CUDA_AVAILABLE is None:
        _CUDA_AVAILABLE = bool(torch.cuda.is_available())
    return _CUDA_AVAILABLE


def _select_block_n(n: int) -> Tuple[int, int]:
    """Select (BLOCK_N, num_warps) for high SM occupancy across both small and vocab N."""
    if n >= 8192:
        return 32, 4
    return 16, 4


if HAVE_TRITON:

    # =========================================================================
    # Bitwise Zero-exp2 Inline Decoders (Exact IEEE-754 FP32 Bit Construction)
    # =========================================================================

    @triton.jit
    def _decode_e2m1_triton(nibble):
        sign_bits = (nibble & 8) << 28
        mag = nibble & 7
        norm_bits = (mag << 22) + 0x3F000000
        mag_bits = tl.where(mag == 0, 0, tl.where(mag == 1, 0x3F000000, norm_bits))
        return (mag_bits | sign_bits).to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_ue4m3_triton(code):
        norm = ((code << 20) + 0x3C000000).to(tl.float32, bitcast=True)
        sub = code.to(tl.float32) * 0.001953125  # 2^-9 (valid when code < 8)
        return tl.where(code < 8, sub, norm)

    @triton.jit
    def _decode_signed_e4m3_triton(code):
        sign_bits = (code & 128) << 24
        mag = code & 127
        norm = (((mag << 20) + 0x3C000000) | sign_bits).to(tl.float32, bitcast=True)
        sub_abs = mag.to(tl.float32) * 0.001953125
        sub = (sub_abs.to(tl.int32, bitcast=True) | sign_bits).to(tl.float32, bitcast=True)
        return tl.where(mag < 8, sub, norm)

    @triton.jit
    def _decode_e3m2_triton(code):
        sign_bits = (code & 32) << 26
        mag = code & 31
        norm_f = ((mag << 21) + 0x3E000000).to(tl.float32, bitcast=True)
        mag_f = tl.where(mag < 4, mag.to(tl.float32) * 0.0625, norm_f)
        return (mag_f.to(tl.int32, bitcast=True) | sign_bits).to(tl.float32, bitcast=True)

    @triton.jit
    def _decode_ue8m0_triton(code):
        norm = (code << 23).to(tl.float32, bitcast=True)
        return tl.where(code == 0, 5.877471754111438e-39, norm)

    @triton.jit
    def _horner_r6_triton(code):
        """Exact zero-SLM 0x3600 Horner int8 decode for radix=6: [-127, -48, -11, 11, 48, 127]."""
        sym = tl.where(code < 3, 2 - code, code - 3)
        sgn = tl.where(code < 3, -1.0, 1.0)
        mag = tl.where(sym == 0, 11.0, tl.where(sym == 1, 48.0, 127.0))
        return sgn * mag

    @triton.jit
    def _horner_r7_triton(code):
        """Exact zero-SLM 0x3600 Horner int8 decode for radix=7: [-127, -58, -21, 0, 21, 58, 127]."""
        d = code - 3
        ad = tl.abs(d)
        sgn = tl.where(d < 0, -1.0, 1.0)
        mag = tl.where(
            ad == 0,
            0.0,
            tl.where(ad == 1, 21.0, tl.where(ad == 2, 58.0, 127.0)),
        )
        return sgn * mag

    @triton.jit
    def _horner_r8_triton(code):
        """Exact zero-SLM 0x3600 Horner int8 decode for radix=8 (n16=48, 3.0 bpw)."""
        sym = tl.where(code < 4, 3 - code, code - 4)
        sgn = tl.where(code < 4, -1.0, 1.0)
        mag = tl.where(
            sym == 0,
            8.0,
            tl.where(sym == 1, 29.0, tl.where(sym == 2, 65.0, 127.0)),
        )
        return sgn * mag

    @triton.jit
    def _horner_general_triton(code, RADIX: tl.constexpr):
        """Exact zero-SLM 0x3600 Horner int8 decode for arbitrary radix in 5..12."""
        if RADIX == 8:
            return _horner_r8_triton(code)
        if RADIX == 7:
            return _horner_r7_triton(code)
        if RADIX == 6:
            return _horner_r6_triton(code)
        u = (2.0 * code.to(tl.float32) / float(RADIX - 1)) - 1.0
        val = u * (54.0 + 73.0 * (u * u))
        return tl.extra.cuda.libdevice.rint(val)

    # =========================================================================
    # GPU-Native Block-Local U_g = diag(s_g) H_32 Transform (Zero H2D, 1 Launch)
    # =========================================================================

    @triton.jit
    def _block_u32_triton_kernel(
        x_ptr,
        out_ptr,
        rot_seed: tl.int64,
        stride_xm,
        stride_xk,
        stride_om,
        stride_ok,
        BLOCK_B: tl.constexpr,
    ):
        """Row-independent 5-stage butterfly block-local U_g = diag(s_g) H_32 transform on [M, K].

        Grid: (M, (K // 32) // BLOCK_B). Computes exact SplitMix64 signs + 5-stage Walsh-Hadamard
        butterfly in registers (160 adds/block vs 1024 FMAs), zero H2D copies, CUDA-graph safe.
        """
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        b_offs = pid_g * BLOCK_B + tl.arange(0, BLOCK_B)
        k_idx = b_offs[:, None] * 32 + tl.arange(0, 32)[None, :]

        x_val = tl.load(x_ptr + pid_m * stride_xm + k_idx * stride_xk).to(tl.float32)
        # SplitMix64 deterministic sign bit matching mode_m.generate_block_signs bit-for-bit
        idx64 = k_idx.to(tl.int64)
        mask63 = tl.full((BLOCK_B, 32), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
        z = (idx64 + rot_seed * 0x9E3779B9) & mask63
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & mask63
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & mask63
        z = z ^ (z >> 16)
        sign = tl.where((z & 1) != 0, 1.0, -1.0)
        y = x_val * sign

        # Exact 5-stage Walsh-Hadamard butterfly matching hadamard32_butterfly
        a0, b0 = tl.split(tl.reshape(y, (BLOCK_B, 16, 2)))
        y = tl.reshape(tl.join(a0 + b0, a0 - b0), (BLOCK_B, 32))

        a1, b1 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 8, 2, 2)), (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a1 + b1, a1 - b1), (0, 1, 3, 2)), (BLOCK_B, 32))

        a2, b2 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 4, 2, 4)), (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a2 + b2, a2 - b2), (0, 1, 3, 2)), (BLOCK_B, 32))

        a3, b3 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 2, 2, 8)), (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a3 + b3, a3 - b3), (0, 1, 3, 2)), (BLOCK_B, 32))

        a4, b4 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 2, 16)), (0, 2, 1)))
        y = tl.reshape(tl.permute(tl.join(a4 + b4, a4 - b4), (0, 2, 1)), (BLOCK_B, 32))

        y = y * 0.1767766952966369
        tl.store(out_ptr + pid_m * stride_om + k_idx * stride_ok, y)

    # =========================================================================
    # Coalesced Row-Independent Fused GEMV Kernels (Law 6 + Bias + Dest Scatter)
    # =========================================================================

    @triton.jit
    def _nvfp4_gemv_kernel(
        x_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        s_global,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCKS_PER_ITER: tl.constexpr,
        M_TILE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Row-independent fused NVFP4 (G=16, E2M1, UE4M3) dequant-GEMV with M_TILE weight reuse.

        Every token row executes the exact same 2D K-block accumulation order regardless of M
        (Law 6 bit-exact: max_abs_diff == 0.0 between M=1 and M=2..16), while loading packed
        weights & scales ONCE per M_TILE rows (up to 4x lower HBM bandwidth at B=4..16).
        """
        pid_mb = tl.program_id(0)
        pid_n = tl.program_id(1)
        m0 = pid_mb * M_TILE
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        STEP_ELEMS: tl.constexpr = BLOCKS_PER_ITER * 16
        STEP_BYTES: tl.constexpr = BLOCKS_PER_ITER * 8

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if M_TILE >= 2:
            acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m1 = tl.minimum(m0 + 1, M - 1)
        if M_TILE >= 4:
            acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m2 = tl.minimum(m0 + 2, M - 1)
            m3 = tl.minimum(m0 + 3, M - 1)

        offs_x = tl.arange(0, STEP_ELEMS)
        offs_b = tl.arange(0, STEP_BYTES)
        offs_s = tl.arange(0, BLOCKS_PER_ITER)
        num_iters = K // STEP_ELEMS

        x_row0 = x_ptr + m0 * stride_xm
        if M_TILE >= 2:
            x_row1 = x_ptr + m1 * stride_xm
        if M_TILE >= 4:
            x_row2 = x_ptr + m2 * stride_xm
            x_row3 = x_ptr + m3 * stride_xm
        w_row_ptrs = w_packed_ptr + offs_n[:, None] * stride_wn
        s_row_ptrs = w_scales_ptr + offs_n[:, None] * stride_sn

        for it in range(0, num_iters):
            k_base = it * STEP_ELEMS
            b_base = it * STEP_BYTES
            s_base = it * BLOCKS_PER_ITER

            packed = tl.load(
                w_row_ptrs + (b_base + offs_b[None, :]) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            w_lo = _decode_e2m1_triton(packed & 0xF)
            w_hi = _decode_e2m1_triton((packed >> 4) & 0xF)

            sc_code = tl.load(
                s_row_ptrs + (s_base + offs_s[None, :]) * stride_sk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            scale = _decode_ue4m3_triton(sc_code)

            x0_vec = tl.load(x_row0 + (k_base + offs_x) * stride_xk).to(tl.float32)
            x0_e, x0_o = tl.split(tl.reshape(x0_vec, (STEP_BYTES, 2)))
            p0 = w_lo * x0_e[None, :] + w_hi * x0_o[None, :]
            acc0 += tl.sum(tl.sum(tl.reshape(p0, (BLOCK_N, BLOCKS_PER_ITER, 8)), axis=2) * scale, axis=1)

            if M_TILE >= 2:
                x1_vec = tl.load(x_row1 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x1_e, x1_o = tl.split(tl.reshape(x1_vec, (STEP_BYTES, 2)))
                p1 = w_lo * x1_e[None, :] + w_hi * x1_o[None, :]
                acc1 += tl.sum(tl.sum(tl.reshape(p1, (BLOCK_N, BLOCKS_PER_ITER, 8)), axis=2) * scale, axis=1)
            if M_TILE >= 4:
                x2_vec = tl.load(x_row2 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x2_e, x2_o = tl.split(tl.reshape(x2_vec, (STEP_BYTES, 2)))
                p2 = w_lo * x2_e[None, :] + w_hi * x2_o[None, :]
                acc2 += tl.sum(tl.sum(tl.reshape(p2, (BLOCK_N, BLOCKS_PER_ITER, 8)), axis=2) * scale, axis=1)

                x3_vec = tl.load(x_row3 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x3_e, x3_o = tl.split(tl.reshape(x3_vec, (STEP_BYTES, 2)))
                p3 = w_lo * x3_e[None, :] + w_hi * x3_o[None, :]
                acc3 += tl.sum(tl.sum(tl.reshape(p3, (BLOCK_N, BLOCKS_PER_ITER, 8)), axis=2) * scale, axis=1)

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)

        acc0 = acc0 * s_global
        if HAS_BIAS:
            acc0 = acc0 + b_val
        tl.store(out_ptr + m0.to(tl.int64) * stride_om + out_cols * stride_on, acc0, mask=mask_n)

        if M_TILE >= 2:
            acc1 = acc1 * s_global
            if HAS_BIAS:
                acc1 = acc1 + b_val
            tl.store(out_ptr + (m0 + 1).to(tl.int64) * stride_om + out_cols * stride_on, acc1, mask=mask_n & ((m0 + 1) < M))
        if M_TILE >= 4:
            acc2 = acc2 * s_global
            acc3 = acc3 * s_global
            if HAS_BIAS:
                acc2 = acc2 + b_val
                acc3 = acc3 + b_val
            tl.store(out_ptr + (m0 + 2).to(tl.int64) * stride_om + out_cols * stride_on, acc2, mask=mask_n & ((m0 + 2) < M))
            tl.store(out_ptr + (m0 + 3).to(tl.int64) * stride_om + out_cols * stride_on, acc3, mask=mask_n & ((m0 + 3) < M))

    @triton.jit
    def _int4_uint4b8_gemv_kernel(
        x_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        GROUP_SIZE: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        M_TILE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Row-independent coalesced Mode-N-INT4 uint4b8 dequant-GEMV with M_TILE weight reuse."""
        pid_mb = tl.program_id(0)
        pid_n = tl.program_id(1)
        m0 = pid_mb * M_TILE
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        STEP_BYTES: tl.constexpr = GROUP_SIZE // 2
        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if M_TILE >= 2:
            acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m1 = tl.minimum(m0 + 1, M - 1)
        if M_TILE >= 4:
            acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m2 = tl.minimum(m0 + 2, M - 1)
            m3 = tl.minimum(m0 + 3, M - 1)

        offs_x = tl.arange(0, GROUP_SIZE)
        offs_b = tl.arange(0, STEP_BYTES)
        num_groups = K // GROUP_SIZE

        x_row0 = x_ptr + m0 * stride_xm
        if M_TILE >= 2:
            x_row1 = x_ptr + m1 * stride_xm
        if M_TILE >= 4:
            x_row2 = x_ptr + m2 * stride_xm
            x_row3 = x_ptr + m3 * stride_xm
        w_row_ptrs = w_packed_ptr + offs_n[:, None] * stride_wn
        s_row_ptrs = w_scales_ptr + offs_n * stride_sn

        for g_idx in range(0, num_groups):
            k_base = g_idx * GROUP_SIZE
            b_base = g_idx * STEP_BYTES

            packed = tl.load(
                w_row_ptrs + (b_base + offs_b[None, :]) * stride_wk,
                mask=mask_n[:, None],
                other=0x88,
            ).to(tl.int32)
            w_lo = (packed & 0xF).to(tl.float32) - 8.0
            w_hi = ((packed >> 4) & 0xF).to(tl.float32) - 8.0
            scale = tl.load(s_row_ptrs + g_idx * stride_sk, mask=mask_n, other=0.0).to(tl.float32)

            x0_vec = tl.load(x_row0 + (k_base + offs_x) * stride_xk).to(tl.float32)
            x0_e, x0_o = tl.split(tl.reshape(x0_vec, (STEP_BYTES, 2)))
            acc0 += tl.sum(w_lo * x0_e[None, :] + w_hi * x0_o[None, :], axis=1) * scale

            if M_TILE >= 2:
                x1_vec = tl.load(x_row1 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x1_e, x1_o = tl.split(tl.reshape(x1_vec, (STEP_BYTES, 2)))
                acc1 += tl.sum(w_lo * x1_e[None, :] + w_hi * x1_o[None, :], axis=1) * scale
            if M_TILE >= 4:
                x2_vec = tl.load(x_row2 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x2_e, x2_o = tl.split(tl.reshape(x2_vec, (STEP_BYTES, 2)))
                acc2 += tl.sum(w_lo * x2_e[None, :] + w_hi * x2_o[None, :], axis=1) * scale

                x3_vec = tl.load(x_row3 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x3_e, x3_o = tl.split(tl.reshape(x3_vec, (STEP_BYTES, 2)))
                acc3 += tl.sum(w_lo * x3_e[None, :] + w_hi * x3_o[None, :], axis=1) * scale

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc0 = acc0 + b_val
        tl.store(out_ptr + m0.to(tl.int64) * stride_om + out_cols * stride_on, acc0, mask=mask_n)

        if M_TILE >= 2:
            if HAS_BIAS:
                acc1 = acc1 + b_val
            tl.store(out_ptr + (m0 + 1).to(tl.int64) * stride_om + out_cols * stride_on, acc1, mask=mask_n & ((m0 + 1) < M))
        if M_TILE >= 4:
            if HAS_BIAS:
                acc2 = acc2 + b_val
                acc3 = acc3 + b_val
            tl.store(out_ptr + (m0 + 2).to(tl.int64) * stride_om + out_cols * stride_on, acc2, mask=mask_n & ((m0 + 2) < M))
            tl.store(out_ptr + (m0 + 3).to(tl.int64) * stride_om + out_cols * stride_on, acc3, mask=mask_n & ((m0 + 3) < M))

    @triton.jit
    def _mxfp4_gemv_kernel(
        x_rot_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCKS_PER_ITER: tl.constexpr,
        M_TILE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Row-independent coalesced Mode-M MXFP4 (G=32, E2M1, UE8M0) dequant-GEMV."""
        pid_mb = tl.program_id(0)
        pid_n = tl.program_id(1)
        m0 = pid_mb * M_TILE
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        STEP_ELEMS: tl.constexpr = BLOCKS_PER_ITER * 32
        STEP_BYTES: tl.constexpr = BLOCKS_PER_ITER * 16

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if M_TILE >= 2:
            acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m1 = tl.minimum(m0 + 1, M - 1)
        if M_TILE >= 4:
            acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m2 = tl.minimum(m0 + 2, M - 1)
            m3 = tl.minimum(m0 + 3, M - 1)

        offs_x = tl.arange(0, STEP_ELEMS)
        offs_b = tl.arange(0, STEP_BYTES)
        offs_s = tl.arange(0, BLOCKS_PER_ITER)
        num_iters = K // STEP_ELEMS

        x_row0 = x_rot_ptr + m0 * stride_xm
        if M_TILE >= 2:
            x_row1 = x_rot_ptr + m1 * stride_xm
        if M_TILE >= 4:
            x_row2 = x_rot_ptr + m2 * stride_xm
            x_row3 = x_rot_ptr + m3 * stride_xm
        w_row_ptrs = w_packed_ptr + offs_n[:, None] * stride_wn
        s_row_ptrs = w_scales_ptr + offs_n[:, None] * stride_sn

        for it in range(0, num_iters):
            k_base = it * STEP_ELEMS
            b_base = it * STEP_BYTES
            s_base = it * BLOCKS_PER_ITER

            packed = tl.load(
                w_row_ptrs + (b_base + offs_b[None, :]) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            w_lo = _decode_e2m1_triton(packed & 0xF)
            w_hi = _decode_e2m1_triton((packed >> 4) & 0xF)

            sc_code = tl.load(
                s_row_ptrs + (s_base + offs_s[None, :]) * stride_sk,
                mask=mask_n[:, None],
                other=127,
            ).to(tl.int32)
            scale = _decode_ue8m0_triton(sc_code)

            x0_vec = tl.load(x_row0 + (k_base + offs_x) * stride_xk).to(tl.float32)
            x0_e, x0_o = tl.split(tl.reshape(x0_vec, (STEP_BYTES, 2)))
            p0 = w_lo * x0_e[None, :] + w_hi * x0_o[None, :]
            acc0 += tl.sum(tl.sum(tl.reshape(p0, (BLOCK_N, BLOCKS_PER_ITER, 16)), axis=2) * scale, axis=1)

            if M_TILE >= 2:
                x1_vec = tl.load(x_row1 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x1_e, x1_o = tl.split(tl.reshape(x1_vec, (STEP_BYTES, 2)))
                p1 = w_lo * x1_e[None, :] + w_hi * x1_o[None, :]
                acc1 += tl.sum(tl.sum(tl.reshape(p1, (BLOCK_N, BLOCKS_PER_ITER, 16)), axis=2) * scale, axis=1)
            if M_TILE >= 4:
                x2_vec = tl.load(x_row2 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x2_e, x2_o = tl.split(tl.reshape(x2_vec, (STEP_BYTES, 2)))
                p2 = w_lo * x2_e[None, :] + w_hi * x2_o[None, :]
                acc2 += tl.sum(tl.sum(tl.reshape(p2, (BLOCK_N, BLOCKS_PER_ITER, 16)), axis=2) * scale, axis=1)

                x3_vec = tl.load(x_row3 + (k_base + offs_x) * stride_xk).to(tl.float32)
                x3_e, x3_o = tl.split(tl.reshape(x3_vec, (STEP_BYTES, 2)))
                p3 = w_lo * x3_e[None, :] + w_hi * x3_o[None, :]
                acc3 += tl.sum(tl.sum(tl.reshape(p3, (BLOCK_N, BLOCKS_PER_ITER, 16)), axis=2) * scale, axis=1)

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc0 = acc0 + b_val
        tl.store(out_ptr + m0.to(tl.int64) * stride_om + out_cols * stride_on, acc0, mask=mask_n)

        if M_TILE >= 2:
            if HAS_BIAS:
                acc1 = acc1 + b_val
            tl.store(out_ptr + (m0 + 1).to(tl.int64) * stride_om + out_cols * stride_on, acc1, mask=mask_n & ((m0 + 1) < M))
        if M_TILE >= 4:
            if HAS_BIAS:
                acc2 = acc2 + b_val
                acc3 = acc3 + b_val
            tl.store(out_ptr + (m0 + 2).to(tl.int64) * stride_om + out_cols * stride_on, acc2, mask=mask_n & ((m0 + 2) < M))
            tl.store(out_ptr + (m0 + 3).to(tl.int64) * stride_om + out_cols * stride_on, acc3, mask=mask_n & ((m0 + 3) < M))

    @triton.jit
    def _mxfp6_gemv_u32_kernel(
        x_rot_ptr,
        w_i32_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCKS_PER_ITER: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Zero-spill coalesced 32-bit (`int32`) 4-pack bit-field Mode-M MXFP6-E3M2 GEMV (Law 6 exact).

        Streams u0 -> u1 -> u2 sequentially into `cdot` (only 1 decoded word live at a time ->
        zero register spill, ~15.8 us on [3072, 1024] M=1, faster than BF16!).
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        STEP_ELEMS: tl.constexpr = BLOCKS_PER_ITER * 32
        NUM_CHUNKS: tl.constexpr = BLOCKS_PER_ITER * 2
        STEP_WORDS: tl.constexpr = BLOCKS_PER_ITER * 6

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_x = tl.arange(0, STEP_ELEMS)
        offs_g = tl.arange(0, NUM_CHUNKS)
        offs_s = tl.arange(0, BLOCKS_PER_ITER)
        num_iters = K // STEP_ELEMS

        x_row = x_rot_ptr + pid_m * stride_xm
        w_row_ptrs = w_i32_ptr + offs_n[:, None] * stride_wn
        s_row_ptrs = w_scales_ptr + offs_n[:, None] * stride_sn

        for it in range(0, num_iters):
            k_base = it * STEP_ELEMS
            w_base = it * STEP_WORDS
            s_base = it * BLOCKS_PER_ITER

            x_v = tl.load(x_row + (k_base + offs_x) * stride_xk).to(tl.float32)
            xe, xo = tl.split(tl.reshape(x_v, (NUM_CHUNKS * 8, 2)))
            x048c, x26ae = tl.split(tl.reshape(xe, (NUM_CHUNKS * 4, 2)))
            x159d, x37bf = tl.split(tl.reshape(xo, (NUM_CHUNKS * 4, 2)))
            x08, x4c = tl.split(tl.reshape(x048c, (NUM_CHUNKS * 2, 2)))
            x2a, x6e = tl.split(tl.reshape(x26ae, (NUM_CHUNKS * 2, 2)))
            x19, x5d = tl.split(tl.reshape(x159d, (NUM_CHUNKS * 2, 2)))
            x3b, x7f = tl.split(tl.reshape(x37bf, (NUM_CHUNKS * 2, 2)))
            x0, x8 = tl.split(tl.reshape(x08, (NUM_CHUNKS, 2)))
            x4, x12 = tl.split(tl.reshape(x4c, (NUM_CHUNKS, 2)))
            x2, x10 = tl.split(tl.reshape(x2a, (NUM_CHUNKS, 2)))
            x6, x14 = tl.split(tl.reshape(x6e, (NUM_CHUNKS, 2)))
            x1, x9 = tl.split(tl.reshape(x19, (NUM_CHUNKS, 2)))
            x5, x13 = tl.split(tl.reshape(x5d, (NUM_CHUNKS, 2)))
            x3, x11 = tl.split(tl.reshape(x3b, (NUM_CHUNKS, 2)))
            x7, x15 = tl.split(tl.reshape(x7f, (NUM_CHUNKS, 2)))

            g_off = w_base + offs_g[None, :] * 3
            u0 = tl.load(w_row_ptrs + (g_off + 0) * stride_wk, mask=mask_n[:, None], other=0)
            cdot = _decode_e3m2_triton(u0 & 0x3F) * x0[None, :]
            cdot += _decode_e3m2_triton((u0 >> 6) & 0x3F) * x1[None, :]
            cdot += _decode_e3m2_triton((u0 >> 12) & 0x3F) * x2[None, :]
            cdot += _decode_e3m2_triton((u0 >> 18) & 0x3F) * x3[None, :]
            cdot += _decode_e3m2_triton((u0 >> 24) & 0x3F) * x4[None, :]
            c5_lo = (u0 >> 30) & 0x03

            u1 = tl.load(w_row_ptrs + (g_off + 1) * stride_wk, mask=mask_n[:, None], other=0)
            cdot += _decode_e3m2_triton(c5_lo | ((u1 & 0x0F) << 2)) * x5[None, :]
            cdot += _decode_e3m2_triton((u1 >> 4) & 0x3F) * x6[None, :]
            cdot += _decode_e3m2_triton((u1 >> 10) & 0x3F) * x7[None, :]
            cdot += _decode_e3m2_triton((u1 >> 16) & 0x3F) * x8[None, :]
            cdot += _decode_e3m2_triton((u1 >> 22) & 0x3F) * x9[None, :]
            c10_lo = (u1 >> 28) & 0x0F

            u2 = tl.load(w_row_ptrs + (g_off + 2) * stride_wk, mask=mask_n[:, None], other=0)
            cdot += _decode_e3m2_triton(c10_lo | ((u2 & 0x03) << 4)) * x10[None, :]
            cdot += _decode_e3m2_triton((u2 >> 2) & 0x3F) * x11[None, :]
            cdot += _decode_e3m2_triton((u2 >> 8) & 0x3F) * x12[None, :]
            cdot += _decode_e3m2_triton((u2 >> 14) & 0x3F) * x13[None, :]
            cdot += _decode_e3m2_triton((u2 >> 20) & 0x3F) * x14[None, :]
            cdot += _decode_e3m2_triton((u2 >> 26) & 0x3F) * x15[None, :]

            sc_code = tl.load(
                s_row_ptrs + (s_base + offs_s[None, :]) * stride_sk,
                mask=mask_n[:, None],
                other=127,
            ).to(tl.int32)
            scale = _decode_ue8m0_triton(sc_code)
            acc += tl.sum(tl.sum(tl.reshape(cdot, (BLOCK_N, BLOCKS_PER_ITER, 2)), axis=2) * scale, axis=1)

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0)
        else:
            out_cols = offs_n
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val
        tl.store(out_ptr + pid_m * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _mxfp6_gemv_kernel(
        x_rot_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Fallback byte-addressed Mode-M MXFP6-E3M2 GEMV for non-4B-aligned views."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_x = tl.arange(0, 32)
        offs_q = tl.arange(0, 8)
        num_blocks = K // 32

        x_row_ptr = x_rot_ptr + pid_m * stride_xm
        w_row_ptrs = w_packed_ptr + offs_n[:, None] * stride_wn
        s_row_ptrs = w_scales_ptr + offs_n * stride_sn

        for blk in range(0, num_blocks):
            k_base = blk * 32
            b_base = blk * 24

            x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_xk).to(tl.float32)
            x_02, x_13 = tl.split(tl.reshape(x32, (16, 2)))
            x0, x2 = tl.split(tl.reshape(x_02, (8, 2)))
            x1, x3 = tl.split(tl.reshape(x_13, (8, 2)))

            q_off = b_base + offs_q[None, :] * 3
            b0 = tl.load(w_row_ptrs + (q_off + 0) * stride_wk, mask=mask_n[:, None], other=0).to(tl.int32)
            b1 = tl.load(w_row_ptrs + (q_off + 1) * stride_wk, mask=mask_n[:, None], other=0).to(tl.int32)
            b2 = tl.load(w_row_ptrs + (q_off + 2) * stride_wk, mask=mask_n[:, None], other=0).to(tl.int32)

            c0 = b0 & 0x3F
            c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
            c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
            c3 = (b2 >> 2) & 0x3F

            w0 = _decode_e3m2_triton(c0)
            w1 = _decode_e3m2_triton(c1)
            w2 = _decode_e3m2_triton(c2)
            w3 = _decode_e3m2_triton(c3)

            sc_code = tl.load(s_row_ptrs + blk * stride_sk, mask=mask_n, other=127).to(tl.int32)
            scale = _decode_ue8m0_triton(sc_code)
            dot_blk = tl.sum(
                w0 * x0[None, :] + w1 * x1[None, :] + w2 * x2[None, :] + w3 * x3[None, :],
                axis=1,
            )
            acc += dot_blk * scale

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0)
        else:
            out_cols = offs_n
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val
        tl.store(out_ptr + pid_m * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _fp8_row_gemv_kernel(
        x_ptr,
        w_fp8_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        M_TILE: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Row-independent fused FP8 signed E4M3FN per-row scaled GEMV with M_TILE weight reuse."""
        pid_mb = tl.program_id(0)
        pid_n = tl.program_id(1)
        m0 = pid_mb * M_TILE
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        acc0 = tl.zeros((BLOCK_N,), dtype=tl.float32)
        if M_TILE >= 2:
            acc1 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m1 = tl.minimum(m0 + 1, M - 1)
        if M_TILE >= 4:
            acc2 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            acc3 = tl.zeros((BLOCK_N,), dtype=tl.float32)
            m2 = tl.minimum(m0 + 2, M - 1)
            m3 = tl.minimum(m0 + 3, M - 1)

        offs_k = tl.arange(0, BLOCK_K)
        x_row0 = x_ptr + m0 * stride_xm
        if M_TILE >= 2:
            x_row1 = x_ptr + m1 * stride_xm
        if M_TILE >= 4:
            x_row2 = x_ptr + m2 * stride_xm
            x_row3 = x_ptr + m3 * stride_xm
        w_row_ptrs = w_fp8_ptr + offs_n[:, None] * stride_wn

        for k_base in range(0, K, BLOCK_K):
            k_idx = k_base + offs_k
            mask_k = k_idx < K
            w_code = tl.load(
                w_row_ptrs + k_idx[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            ).to(tl.int32)
            w_val = _decode_signed_e4m3_triton(w_code)

            x0_vec = tl.load(x_row0 + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            acc0 += tl.sum(w_val * x0_vec[None, :], axis=1)
            if M_TILE >= 2:
                x1_vec = tl.load(x_row1 + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
                acc1 += tl.sum(w_val * x1_vec[None, :], axis=1)
            if M_TILE >= 4:
                x2_vec = tl.load(x_row2 + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
                acc2 += tl.sum(w_val * x2_vec[None, :], axis=1)
                x3_vec = tl.load(x_row3 + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
                acc3 += tl.sum(w_val * x3_vec[None, :], axis=1)

        row_scale = tl.load(w_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)

        acc0 = acc0 * row_scale
        if HAS_BIAS:
            acc0 = acc0 + b_val
        tl.store(out_ptr + m0.to(tl.int64) * stride_om + out_cols * stride_on, acc0, mask=mask_n)
        if M_TILE >= 2:
            acc1 = acc1 * row_scale
            if HAS_BIAS:
                acc1 = acc1 + b_val
            tl.store(out_ptr + (m0 + 1).to(tl.int64) * stride_om + out_cols * stride_on, acc1, mask=mask_n & ((m0 + 1) < M))
        if M_TILE >= 4:
            acc2 = acc2 * row_scale
            acc3 = acc3 * row_scale
            if HAS_BIAS:
                acc2 = acc2 + b_val
                acc3 = acc3 + b_val
            tl.store(out_ptr + (m0 + 2).to(tl.int64) * stride_om + out_cols * stride_on, acc2, mask=mask_n & ((m0 + 2) < M))
            tl.store(out_ptr + (m0 + 3).to(tl.int64) * stride_om + out_cols * stride_on, acc3, mask=mask_n & ((m0 + 3) < M))

    @triton.jit
    def _fp8_block_gemv_kernel(
        x_ptr,
        w_fp8_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        N,
        K,
        BLK_N: tl.constexpr,
        BLK_K: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Row-independent fused native Block-FP8 (E4M3FN + weight_scale_inv) GEMV."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        sn_idx = offs_n // BLK_N

        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_k = tl.arange(0, BLOCK_K)
        x_row_ptr = x_ptr + pid_m * stride_xm
        w_row_ptrs = w_fp8_ptr + offs_n[:, None] * stride_wn
        s_row_ptrs = w_scales_ptr + sn_idx * stride_sn

        for k_base in range(0, K, BLOCK_K):
            k_idx = k_base + offs_k
            mask_k = k_idx < K
            sk_idx = k_base // BLK_K
            x_vec = tl.load(x_row_ptr + k_idx * stride_xk, mask=mask_k, other=0.0).to(tl.float32)
            w_code = tl.load(
                w_row_ptrs + k_idx[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            ).to(tl.int32)
            w_val = _decode_signed_e4m3_triton(w_code)
            scale = tl.load(s_row_ptrs + sk_idx * stride_sk, mask=mask_n, other=0.0).to(tl.float32)
            acc += tl.sum(w_val * x_vec[None, :], axis=1) * scale

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0)
        else:
            out_cols = offs_n
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val
        tl.store(out_ptr + pid_m * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _mode_c_v2_h32_transform_kernel(
        x_ptr,
        out_ptr,
        stride_xm,
        stride_xk,
        stride_om,
        stride_ok,
        BLOCK_B: tl.constexpr,
    ):
        """Row-independent SplitMix32 sign + 5-stage H_32 Walsh-Hadamard transform (bit-exact with mode_c_v2_h32_signs)."""
        pid_m = tl.program_id(0)
        pid_g = tl.program_id(1)
        b_offs = pid_g * BLOCK_B + tl.arange(0, BLOCK_B)
        k_idx = b_offs[:, None] * 32 + tl.arange(0, 32)[None, :]

        x_val = tl.load(x_ptr + pid_m * stride_xm + k_idx * stride_xk).to(tl.float32)
        ku = k_idx.to(tl.uint32)
        c0 = tl.full((BLOCK_B, 32), 0x9E3779B9, dtype=tl.uint32)
        c1 = tl.full((BLOCK_B, 32), 0x85EBCA6B, dtype=tl.uint32)
        c2 = tl.full((BLOCK_B, 32), 0xC2B2AE35, dtype=tl.uint32)
        z = (ku ^ c0) * c1
        z = (z ^ (z >> 13)) * c2
        z = z ^ (z >> 16)
        sign = tl.where((z & 1) != 0, -1.0, 1.0)
        y = x_val * sign

        a0, b0 = tl.split(tl.reshape(y, (BLOCK_B, 16, 2)))
        y = tl.reshape(tl.join(a0 + b0, a0 - b0), (BLOCK_B, 32))

        a1, b1 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 8, 2, 2)), (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a1 + b1, a1 - b1), (0, 1, 3, 2)), (BLOCK_B, 32))

        a2, b2 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 4, 2, 4)), (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a2 + b2, a2 - b2), (0, 1, 3, 2)), (BLOCK_B, 32))

        a3, b3 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 2, 2, 8)), (0, 1, 3, 2)))
        y = tl.reshape(tl.permute(tl.join(a3 + b3, a3 - b3), (0, 1, 3, 2)), (BLOCK_B, 32))

        a4, b4 = tl.split(tl.permute(tl.reshape(y, (BLOCK_B, 2, 16)), (0, 2, 1)))
        y = tl.reshape(tl.permute(tl.join(a4 + b4, a4 - b4), (0, 2, 1)), (BLOCK_B, 32))

        y = y * 0.1767766952966369
        tl.store(out_ptr + pid_m * stride_om + k_idx * stride_ok, y)

    @triton.jit
    def _decode_mc_v2_2b(c):
        sgn = tl.where(c < 2, -1.0, 1.0)
        mag = tl.where((c == 0) | (c == 3), 1.5104, 0.4528)
        return sgn * mag

    @triton.jit
    def _decode_mc_v2_3b(c):
        sym = tl.where(c < 4, 3 - c, c - 4)
        sgn = tl.where(c < 4, -1.0, 1.0)
        mag = tl.where(
            sym == 0,
            0.2451,
            tl.where(sym == 1, 0.7560, tl.where(sym == 2, 1.3440, 2.1520)),
        )
        return sgn * mag

    @triton.jit
    def _mc_v2_row_dot(
        x_row_ptr,
        slab_base_ptr,
        offs_n,
        mask_n,
        K,
        stride_xk,
        BITS_CODE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """Compute FP32 dot product for [BLOCK_N] rows of a Mode-C v2 slab against rotated x_row."""
        n_grp = K // GROUP_SIZE
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for g in range(0, n_grp):
            blk_base = (offs_n.to(tl.int64) * n_grp + g) * BLOCK_BYTES
            u8_sc = tl.load(slab_base_ptr + blk_base, mask=mask_n, other=0).to(tl.int32)
            grp_sc = _decode_ue4m3_triton(u8_sc)
            k_base = g * GROUP_SIZE

            if BITS_CODE == 2:
                STEP_B: tl.constexpr = GROUP_SIZE // 4
                offs_b = tl.arange(0, STEP_B)
                raw = tl.load(
                    slab_base_ptr + blk_base[:, None] + 1 + offs_b[None, :],
                    mask=mask_n[:, None],
                    other=0,
                ).to(tl.int32)
                x_g = tl.load(x_row_ptr + (k_base + tl.arange(0, GROUP_SIZE)) * stride_xk).to(tl.float32)
                x02, x13 = tl.split(tl.reshape(x_g, (GROUP_SIZE // 2, 2)))
                x0, x2 = tl.split(tl.reshape(x02, (STEP_B, 2)))
                x1, x3 = tl.split(tl.reshape(x13, (STEP_B, 2)))
                g_dot = tl.sum(
                    _decode_mc_v2_2b(raw & 3) * x0[None, :]
                    + _decode_mc_v2_2b((raw >> 2) & 3) * x1[None, :]
                    + _decode_mc_v2_2b((raw >> 4) & 3) * x2[None, :]
                    + _decode_mc_v2_2b((raw >> 6) & 3) * x3[None, :],
                    axis=1,
                )
                acc += g_dot * grp_sc
            elif BITS_CODE == 3:
                NUM_T: tl.constexpr = GROUP_SIZE // 8
                offs_t = tl.arange(0, NUM_T)
                t_off = blk_base[:, None] + 1 + offs_t[None, :] * 3
                b0 = tl.load(slab_base_ptr + t_off + 0, mask=mask_n[:, None], other=0).to(tl.int32)
                b1 = tl.load(slab_base_ptr + t_off + 1, mask=mask_n[:, None], other=0).to(tl.int32)
                b2 = tl.load(slab_base_ptr + t_off + 2, mask=mask_n[:, None], other=0).to(tl.int32)
                w24 = b0 | (b1 << 8) | (b2 << 16)
                x_g = tl.load(x_row_ptr + (k_base + tl.arange(0, GROUP_SIZE)) * stride_xk).to(tl.float32)
                xe, xo = tl.split(tl.reshape(x_g, (GROUP_SIZE // 2, 2)))
                x04, x26 = tl.split(tl.reshape(xe, (GROUP_SIZE // 4, 2)))
                x15, x37 = tl.split(tl.reshape(xo, (GROUP_SIZE // 4, 2)))
                x0, x4 = tl.split(tl.reshape(x04, (NUM_T, 2)))
                x2, x6 = tl.split(tl.reshape(x26, (NUM_T, 2)))
                x1, x5 = tl.split(tl.reshape(x15, (NUM_T, 2)))
                x3, x7 = tl.split(tl.reshape(x37, (NUM_T, 2)))
                g_dot = tl.sum(
                    _decode_mc_v2_3b(w24 & 7) * x0[None, :]
                    + _decode_mc_v2_3b((w24 >> 3) & 7) * x1[None, :]
                    + _decode_mc_v2_3b((w24 >> 6) & 7) * x2[None, :]
                    + _decode_mc_v2_3b((w24 >> 9) & 7) * x3[None, :]
                    + _decode_mc_v2_3b((w24 >> 12) & 7) * x4[None, :]
                    + _decode_mc_v2_3b((w24 >> 15) & 7) * x5[None, :]
                    + _decode_mc_v2_3b((w24 >> 18) & 7) * x6[None, :]
                    + _decode_mc_v2_3b((w24 >> 21) & 7) * x7[None, :],
                    axis=1,
                )
                acc += g_dot * grp_sc
            else:
                # 1.58-bit ternary (G=64): 12 bytes x 5 trits + 1 byte x 4 trits, zero integer division
                g_dot = tl.zeros((BLOCK_N,), dtype=tl.float32)
                for bi in tl.static_range(12):
                    bv = tl.load(slab_base_ptr + blk_base + (1 + bi), mask=mask_n, other=0).to(tl.int32)
                    k0 = k_base + bi * 5
                    q0 = (bv * 171) >> 9
                    t0 = bv - q0 * 3
                    g_dot += (t0.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k0 + 0) * stride_xk).to(tl.float32)
                    q1 = (q0 * 171) >> 9
                    t1 = q0 - q1 * 3
                    g_dot += (t1.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k0 + 1) * stride_xk).to(tl.float32)
                    q2 = (q1 * 171) >> 9
                    t2 = q1 - q2 * 3
                    g_dot += (t2.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k0 + 2) * stride_xk).to(tl.float32)
                    q3 = (q2 * 171) >> 9
                    t3 = q2 - q3 * 3
                    g_dot += (t3.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k0 + 3) * stride_xk).to(tl.float32)
                    t4 = q3 - ((q3 * 171) >> 9) * 3
                    g_dot += (t4.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k0 + 4) * stride_xk).to(tl.float32)
                bt = tl.load(slab_base_ptr + blk_base + 13, mask=mask_n, other=0).to(tl.int32)
                q0 = (bt * 171) >> 9
                t0 = bt - q0 * 3
                g_dot += (t0.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k_base + 60) * stride_xk).to(tl.float32)
                q1 = (q0 * 171) >> 9
                t1 = q0 - q1 * 3
                g_dot += (t1.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k_base + 61) * stride_xk).to(tl.float32)
                q2 = (q1 * 171) >> 9
                t2 = q1 - q2 * 3
                g_dot += (t2.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k_base + 62) * stride_xk).to(tl.float32)
                t3 = q2 - ((q2 * 171) >> 9) * 3
                g_dot += (t3.to(tl.float32) - 1.0) * tl.load(x_row_ptr + (k_base + 63) * stride_xk).to(tl.float32)
                acc += g_dot * (grp_sc * 1.2240)
        return acc

    @triton.jit
    def _mode_c_v2_gemv_kernel(
        x_rot_ptr,
        slab_ptr,
        row_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        BITS_CODE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Row-independent Law-6 exact Mode-C v2 (H_32 + Inline UE4M3 + Lloyd-Max) GEMV."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        x_row_ptr = x_rot_ptr + pid_m * stride_xm
        acc = _mc_v2_row_dot(
            x_row_ptr,
            slab_ptr,
            offs_n,
            mask_n,
            K,
            stride_xk,
            BITS_CODE=BITS_CODE,
            GROUP_SIZE=GROUP_SIZE,
            BLOCK_BYTES=BLOCK_BYTES,
            BLOCK_N=BLOCK_N,
        )
        r_scale = tl.load(row_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * (r_scale * (1.0 / 448.0))

        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val
        tl.store(out_ptr + pid_m.to(tl.int64) * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _mode_c_v2_moe_w13_swiglu_kernel(
        x_rot_ptr,
        w13_slab_ptr,
        w13_scales_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_map_ptr,
        inter_ptr,
        num_experts,
        inter_size,
        K,
        slab_stride_bytes,
        emap_len,
        stride_xm,
        stride_xk,
        stride_se,
        stride_sn,
        stride_im,
        stride_in,
        TOP_K: tl.constexpr,
        BITS_CODE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        APPLY_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_EXPERT_MAP: tl.constexpr,
    ):
        """Fused Mode-C v2 3D MoE W13 (gate+up) + SwiGLU kernel (100% CUDA-graph safe)."""
        route_idx = tl.program_id(0)
        pid_n = tl.program_id(1)
        m_idx = route_idx // TOP_K
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < inter_size

        raw_eid = tl.load(topk_ids_ptr + route_idx).to(tl.int32)
        if HAS_EXPERT_MAP:
            valid_raw = (raw_eid >= 0) & (raw_eid < emap_len)
            eid = tl.load(expert_map_ptr + tl.where(valid_raw, raw_eid, 0)).to(tl.int32)
            eid = tl.where(valid_raw, eid, -1)
        else:
            eid = raw_eid
        valid_e = (eid >= 0) & (eid < num_experts)
        if not valid_e:
            tl.store(inter_ptr + route_idx * stride_im + offs_n * stride_in, 0.0, mask=mask_n)
            return

        slab_e = w13_slab_ptr + eid.to(tl.int64) * slab_stride_bytes
        x_row_ptr = x_rot_ptr + m_idx * stride_xm
        acc_g = _mc_v2_row_dot(
            x_row_ptr, slab_e, offs_n, mask_n, K, stride_xk,
            BITS_CODE=BITS_CODE, GROUP_SIZE=GROUP_SIZE, BLOCK_BYTES=BLOCK_BYTES, BLOCK_N=BLOCK_N,
        )
        acc_u = _mc_v2_row_dot(
            x_row_ptr, slab_e, offs_n + inter_size, mask_n, K, stride_xk,
            BITS_CODE=BITS_CODE, GROUP_SIZE=GROUP_SIZE, BLOCK_BYTES=BLOCK_BYTES, BLOCK_N=BLOCK_N,
        )
        sc_g = tl.load(w13_scales_ptr + eid * stride_se + offs_n * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
        sc_u = tl.load(w13_scales_ptr + eid * stride_se + (offs_n + inter_size) * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
        g_val = acc_g * (sc_g * (1.0 / 448.0))
        u_val = acc_u * (sc_u * (1.0 / 448.0))
        if APPLY_WEIGHT_ON_INPUT:
            rw = tl.load(topk_weights_ptr + route_idx).to(tl.float32)
            g_val = g_val * rw
            u_val = u_val * rw
        y = (g_val * tl.sigmoid(g_val)) * u_val
        tl.store(inter_ptr + route_idx * stride_im + offs_n * stride_in, y, mask=mask_n)

    @triton.jit
    def _mode_c_v2_moe_w2_reduce_kernel(
        inter_rot_ptr,
        w2_slab_ptr,
        w2_scales_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_map_ptr,
        out_ptr,
        num_experts,
        hidden_size,
        K,
        slab_stride_bytes,
        emap_len,
        stride_im,
        stride_ik,
        stride_se,
        stride_sn,
        stride_om,
        stride_on,
        TOP_K: tl.constexpr,
        BITS_CODE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        BLOCK_BYTES: tl.constexpr,
        BLOCK_N: tl.constexpr,
        APPLY_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_EXPERT_MAP: tl.constexpr,
    ):
        """Fused Mode-C v2 3D MoE W2 + deterministic FP32 top-k weighted reduction."""
        m_idx = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < hidden_size

        acc_out = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for tk in range(0, TOP_K):
            route_idx = m_idx * TOP_K + tk
            raw_eid = tl.load(topk_ids_ptr + route_idx).to(tl.int32)
            if HAS_EXPERT_MAP:
                valid_raw = (raw_eid >= 0) & (raw_eid < emap_len)
                eid = tl.load(expert_map_ptr + tl.where(valid_raw, raw_eid, 0)).to(tl.int32)
                eid = tl.where(valid_raw, eid, -1)
            else:
                eid = raw_eid
            valid_e = (eid >= 0) & (eid < num_experts)
            if valid_e:
                slab_e = w2_slab_ptr + eid.to(tl.int64) * slab_stride_bytes
                x_row_ptr = inter_rot_ptr + route_idx * stride_im
                dot_e = _mc_v2_row_dot(
                    x_row_ptr, slab_e, offs_n, mask_n, K, stride_ik,
                    BITS_CODE=BITS_CODE, GROUP_SIZE=GROUP_SIZE, BLOCK_BYTES=BLOCK_BYTES, BLOCK_N=BLOCK_N,
                )
                sc_e = tl.load(w2_scales_ptr + eid * stride_se + offs_n * stride_sn, mask=mask_n, other=0.0).to(tl.float32)
                val_e = dot_e * (sc_e * (1.0 / 448.0))
                if not APPLY_WEIGHT_ON_INPUT:
                    rw = tl.load(topk_weights_ptr + route_idx).to(tl.float32)
                    val_e = val_e * rw
                acc_out += val_e
        tl.store(out_ptr + m_idx * stride_om + offs_n * stride_on, acc_out, mask=mask_n)

    @triton.jit
    def _mode_c_n24_gemv_kernel(
        x_ptr,
        slab_ptr,
        row_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Fused zero-SLM Mode-C 0x3600 (n16=48, n8=24, 3.000 bpw) GEMV.

        Eliminates dense FP32 slab dequantization completely: unpacks 3-byte
        8-lane subtiles directly in registers with exact 0x3600 Horner levels.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        row_bytes = (K // 8) * 3
        row_byte_base = offs_n[:, None].to(tl.int64) * row_bytes
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        offs_s = tl.arange(0, 4)  # 4 subtiles = 32 elements = 12 bytes per row per iter
        offs_x = tl.arange(0, 32)
        num_iters = K // 32
        x_row_ptr = x_ptr + pid_m.to(tl.int64) * stride_xm

        for it in range(0, num_iters):
            k_base = it * 32
            b_base = it * 12

            x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_xk).to(tl.float32)
            # Split 32 elements into 8 lanes across 4 subtiles: x_lane_j[s] = x[k_base + s*8 + j]
            x_e, x_o = tl.split(tl.reshape(x32, (16, 2)))
            x_04, x_26 = tl.split(tl.reshape(x_e, (8, 2)))
            x_15, x_37 = tl.split(tl.reshape(x_o, (8, 2)))
            x0, x4 = tl.split(tl.reshape(x_04, (4, 2)))
            x2, x6 = tl.split(tl.reshape(x_26, (4, 2)))
            x1, x5 = tl.split(tl.reshape(x_15, (4, 2)))
            x3, x7 = tl.split(tl.reshape(x_37, (4, 2)))

            s_off = row_byte_base + b_base + offs_s[None, :] * 3
            b0 = tl.load(slab_ptr + s_off + 0, mask=mask_n[:, None], other=0).to(tl.int32)
            b1 = tl.load(slab_ptr + s_off + 1, mask=mask_n[:, None], other=0).to(tl.int32)
            b2 = tl.load(slab_ptr + s_off + 2, mask=mask_n[:, None], other=0).to(tl.int32)

            c0 = b0 & 7
            c1 = (b0 >> 3) & 7
            c2 = ((b0 >> 6) & 3) | ((b1 & 1) << 2)
            c3 = (b1 >> 1) & 7
            c4 = (b1 >> 4) & 7
            c5 = ((b1 >> 7) & 1) | ((b2 & 3) << 1)
            c6 = (b2 >> 2) & 7
            c7 = (b2 >> 5) & 7

            dot = (
                _horner_r8_triton(c0) * x0[None, :]
                + _horner_r8_triton(c1) * x1[None, :]
                + _horner_r8_triton(c2) * x2[None, :]
                + _horner_r8_triton(c3) * x3[None, :]
                + _horner_r8_triton(c4) * x4[None, :]
                + _horner_r8_triton(c5) * x5[None, :]
                + _horner_r8_triton(c6) * x6[None, :]
                + _horner_r8_triton(c7) * x7[None, :]
            )
            acc += tl.sum(dot, axis=1)

        scale = tl.load(row_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * (scale * (1.0 / 127.0))
        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val
        tl.store(out_ptr + pid_m.to(tl.int64) * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _mode_c_general_gemv_kernel(
        x_ptr,
        slab_ptr,
        row_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        N,
        K,
        slab_len,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        N8: tl.constexpr,
        R0: tl.constexpr,
        R1: tl.constexpr,
        R2: tl.constexpr,
        R3: tl.constexpr,
        R4: tl.constexpr,
        R5: tl.constexpr,
        R6: tl.constexpr,
        R7: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Fused zero-SLM Mode-C 0x3600 GEMV for any n8 in [20..28] (2.50..3.50 bpw)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        words_per_row = K // 8
        row_word_base = offs_n[:, None].to(tl.int64) * words_per_row
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

        offs_s = tl.arange(0, 4)
        offs_x = tl.arange(0, 32)
        num_iters = K // 32
        x_row_ptr = x_ptr + pid_m.to(tl.int64) * stride_xm
        word_mask: tl.constexpr = (1 << N8) - 1

        for it in range(0, num_iters):
            k_base = it * 32
            s_base = it * 4

            x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_xk).to(tl.float32)
            x_e, x_o = tl.split(tl.reshape(x32, (16, 2)))
            x_04, x_26 = tl.split(tl.reshape(x_e, (8, 2)))
            x_15, x_37 = tl.split(tl.reshape(x_o, (8, 2)))
            x0, x4 = tl.split(tl.reshape(x_04, (4, 2)))
            x2, x6 = tl.split(tl.reshape(x_26, (4, 2)))
            x1, x5 = tl.split(tl.reshape(x_15, (4, 2)))
            x3, x7 = tl.split(tl.reshape(x_37, (4, 2)))

            w_idx = row_word_base + s_base + offs_s[None, :]
            grp = w_idx >> 3
            in_grp = w_idx & 7
            bit_off = in_grp * N8
            byte_start = grp * N8 + (bit_off >> 3)

            m_b = mask_n[:, None]
            if N8 <= 25:
                bit_shift = (bit_off & 7).to(tl.int32)
                b0 = tl.load(slab_ptr + byte_start + 0, mask=m_b & (byte_start + 0 < slab_len), other=0).to(tl.int32)
                b1 = tl.load(slab_ptr + byte_start + 1, mask=m_b & (byte_start + 1 < slab_len), other=0).to(tl.int32)
                b2 = tl.load(slab_ptr + byte_start + 2, mask=m_b & (byte_start + 2 < slab_len), other=0).to(tl.int32)
                b3 = tl.load(slab_ptr + byte_start + 3, mask=m_b & (byte_start + 3 < slab_len), other=0).to(tl.int32)
                raw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
                rem = (raw >> bit_shift) & word_mask
            else:
                bit_shift = (bit_off & 7).to(tl.int64)
                b0 = tl.load(slab_ptr + byte_start + 0, mask=m_b & (byte_start + 0 < slab_len), other=0).to(tl.int64)
                b1 = tl.load(slab_ptr + byte_start + 1, mask=m_b & (byte_start + 1 < slab_len), other=0).to(tl.int64)
                b2 = tl.load(slab_ptr + byte_start + 2, mask=m_b & (byte_start + 2 < slab_len), other=0).to(tl.int64)
                b3 = tl.load(slab_ptr + byte_start + 3, mask=m_b & (byte_start + 3 < slab_len), other=0).to(tl.int64)
                b4 = tl.load(slab_ptr + byte_start + 4, mask=m_b & (byte_start + 4 < slab_len), other=0).to(tl.int64)
                raw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)
                rem = ((raw >> bit_shift) & word_mask).to(tl.int32)

            c0 = rem % R0; rem = rem // R0
            c1 = rem % R1; rem = rem // R1
            c2 = rem % R2; rem = rem // R2
            c3 = rem % R3; rem = rem // R3
            c4 = rem % R4; rem = rem // R4
            c5 = rem % R5; rem = rem // R5
            c6 = rem % R6; rem = rem // R6
            c7 = rem % R7

            dot = (
                _horner_general_triton(c0, R0) * x0[None, :]
                + _horner_general_triton(c1, R1) * x1[None, :]
                + _horner_general_triton(c2, R2) * x2[None, :]
                + _horner_general_triton(c3, R3) * x3[None, :]
                + _horner_general_triton(c4, R4) * x4[None, :]
                + _horner_general_triton(c5, R5) * x5[None, :]
                + _horner_general_triton(c6, R6) * x6[None, :]
                + _horner_general_triton(c7, R7) * x7[None, :]
            )
            acc += tl.sum(dot, axis=1)

        scale = tl.load(row_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        acc = acc * (scale * (1.0 / 127.0))
        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val
        tl.store(out_ptr + pid_m.to(tl.int64) * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _mode_c_coalesced_lut_gemv_kernel(
        x_ptr,
        slab_u32_ptr,
        row_scales_ptr,
        lut_hi_ptr,
        lut_lo_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        N,
        K,
        slab_u32_len,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        N8: tl.constexpr,
        R_HI: tl.constexpr,
        R_LO: tl.constexpr,
        K_HI: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """High-bandwidth 2D coalesced-K, LUT-decoded Mode-C 0x3600 GEMV (4x faster at M=1..4)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N

        words_per_row = K // 8
        w_mask_val: tl.constexpr = (1 << N8) - 1
        is_pow2_4: tl.constexpr = (N8 == 16)
        is_pow2_8: tl.constexpr = (N8 == 24)

        offs_w = tl.arange(0, BLOCK_W)
        row_word_base = offs_n[:, None].to(tl.int64) * words_per_row
        x_row_ptr = x_ptr + pid_m * stride_xm
        acc = tl.zeros((BLOCK_N, BLOCK_W), dtype=tl.float32)

        for w0 in range(0, words_per_row, BLOCK_W):
            wi = w0 + offs_w
            valid_w = wi < words_per_row
            valid_nw = mask_n[:, None] & valid_w[None, :]
            g_idx = row_word_base + wi[None, :]

            if is_pow2_4:
                u32_idx = g_idx >> 1
                bit_sh = ((g_idx & 1) << 4).to(tl.uint32)
                lo = tl.load(
                    slab_u32_ptr + u32_idx,
                    mask=valid_nw & (u32_idx < slab_u32_len),
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.uint32)
                rem = ((lo >> bit_sh) & 0xFFFF).to(tl.int32)
            else:
                bit_pos = g_idx * N8
                u32_idx = bit_pos >> 5
                bit_sh = (bit_pos & 31).to(tl.uint32)
                lo = tl.load(
                    slab_u32_ptr + u32_idx,
                    mask=valid_nw & (u32_idx < slab_u32_len),
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.uint32)
                if N8 <= 24:
                    need_hi = bit_sh > (32 - N8)
                    hi = tl.load(
                        slab_u32_ptr + u32_idx + 1,
                        mask=valid_nw & need_hi & ((u32_idx + 1) < slab_u32_len),
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.uint32)
                    word_u32 = (lo >> bit_sh) | tl.where(need_hi, hi << (32 - bit_sh), tl.cast(0, tl.uint32))
                    rem = (word_u32 & w_mask_val).to(tl.int32)
                else:
                    hi = tl.load(
                        slab_u32_ptr + u32_idx + 1,
                        mask=valid_nw & ((u32_idx + 1) < slab_u32_len),
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.uint32)
                    raw64 = lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)
                    rem = ((raw64 >> bit_sh.to(tl.uint64)) & w_mask_val).to(tl.int32)

            k_base = wi * 8
            for lane in tl.static_range(0, 8):
                if is_pow2_8:
                    c = (rem >> (lane * 3)) & 7
                    wv = tl.load(lut_hi_ptr + c)
                elif is_pow2_4:
                    c = (rem >> (lane * 2)) & 3
                    wv = tl.load(lut_hi_ptr + c)
                elif lane < K_HI:
                    q = rem // R_HI
                    c = rem - q * R_HI
                    rem = q
                    wv = tl.load(lut_hi_ptr + c)
                else:
                    q = rem // R_LO
                    c = rem - q * R_LO
                    rem = q
                    wv = tl.load(lut_lo_ptr + c)
                xv = tl.load(
                    x_row_ptr + (k_base + lane) * stride_xk,
                    mask=valid_w,
                    other=0.0,
                    eviction_policy="evict_last",
                ).to(tl.float32)
                acc += xv[None, :] * wv

        sc = tl.load(row_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32) * (1.0 / 127.0)
        out_val = tl.sum(acc, axis=1) * sc
        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            out_val = out_val + tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_m * stride_om + out_cols * stride_on, out_val, mask=mask_n)

    @triton.jit
    def _mode_c_tensorcore_gemm_kernel(
        x_ptr,
        slab_u32_ptr,
        row_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        slab_u32_len,
        stride_xm,
        stride_xk,
        stride_om,
        stride_on,
        N8: tl.constexpr,
        R0: tl.constexpr,
        R1: tl.constexpr,
        R2: tl.constexpr,
        R3: tl.constexpr,
        R4: tl.constexpr,
        R5: tl.constexpr,
        R6: tl.constexpr,
        R7: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_W: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Tensor-Core `tl.dot` Mode-C 0x3600 GEMM for batched decode M in [5..31] (up to 24x faster!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_m = tl.program_id(1).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        m_mask = offs_m < M
        n_mask = offs_n < N

        words_per_row = K // 8
        w_mask_val: tl.constexpr = (1 << N8) - 1
        is_pow2_4: tl.constexpr = (N8 == 16)
        is_pow2_8: tl.constexpr = (N8 == 24)

        offs_w = tl.arange(0, BLOCK_W)
        BLOCK_K: tl.constexpr = BLOCK_W * 8
        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for w0 in range(0, words_per_row, BLOCK_W):
            wi = w0 + offs_w
            k_idx = w0 * 8 + offs_k
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + k_idx[None, :] * stride_xk,
                mask=m_mask[:, None] & (k_idx[None, :] < K),
                other=0.0,
            ).to(tl.bfloat16)

            g_idx = offs_n[:, None] * words_per_row + wi[None, :]
            valid_wn = n_mask[:, None] & (wi[None, :] < words_per_row)
            if is_pow2_4:
                u32_idx = g_idx >> 1
                bit_sh = ((g_idx & 1) << 4).to(tl.uint32)
                lo = tl.load(
                    slab_u32_ptr + u32_idx,
                    mask=valid_wn & (u32_idx < slab_u32_len),
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.uint32)
                rem = ((lo >> bit_sh) & 0xFFFF).to(tl.int32)
            else:
                bit_pos = g_idx * N8
                u32_idx = bit_pos >> 5
                bit_sh = (bit_pos & 31).to(tl.uint32)
                lo = tl.load(
                    slab_u32_ptr + u32_idx,
                    mask=valid_wn & (u32_idx < slab_u32_len),
                    other=0,
                    eviction_policy="evict_first",
                ).to(tl.uint32)
                if N8 <= 24:
                    need_hi = bit_sh > (32 - N8)
                    hi = tl.load(
                        slab_u32_ptr + u32_idx + 1,
                        mask=valid_wn & need_hi & ((u32_idx + 1) < slab_u32_len),
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.uint32)
                    word_u32 = (lo >> bit_sh) | tl.where(need_hi, hi << (32 - bit_sh), tl.cast(0, tl.uint32))
                    rem = (word_u32 & w_mask_val).to(tl.int32)
                else:
                    hi = tl.load(
                        slab_u32_ptr + u32_idx + 1,
                        mask=valid_wn & ((u32_idx + 1) < slab_u32_len),
                        other=0,
                        eviction_policy="evict_first",
                    ).to(tl.uint32)
                    raw64 = lo.to(tl.uint64) | (hi.to(tl.uint64) << 32)
                    rem = ((raw64 >> bit_sh.to(tl.uint64)) & w_mask_val).to(tl.int32)

            if is_pow2_8:
                c0 = rem & 7; c1 = (rem >> 3) & 7; c2 = (rem >> 6) & 7; c3 = (rem >> 9) & 7
                c4 = (rem >> 12) & 7; c5 = (rem >> 15) & 7; c6 = (rem >> 18) & 7; c7 = (rem >> 21) & 7
            elif is_pow2_4:
                c0 = rem & 3; c1 = (rem >> 2) & 3; c2 = (rem >> 4) & 3; c3 = (rem >> 6) & 3
                c4 = (rem >> 8) & 3; c5 = (rem >> 10) & 3; c6 = (rem >> 12) & 3; c7 = (rem >> 14) & 3
            else:
                q0 = rem // R0; c0 = rem - q0 * R0; rem = q0
                q1 = rem // R1; c1 = rem - q1 * R1; rem = q1
                q2 = rem // R2; c2 = rem - q2 * R2; rem = q2
                q3 = rem // R3; c3 = rem - q3 * R3; rem = q3
                q4 = rem // R4; c4 = rem - q4 * R4; rem = q4
                q5 = rem // R5; c5 = rem - q5 * R5; rem = q5
                q6 = rem // R6; c6 = rem - q6 * R6; c7 = q6

            w0v = _horner_general_triton(c0, R0).to(tl.bfloat16)
            w1v = _horner_general_triton(c1, R1).to(tl.bfloat16)
            w2v = _horner_general_triton(c2, R2).to(tl.bfloat16)
            w3v = _horner_general_triton(c3, R3).to(tl.bfloat16)
            w4v = _horner_general_triton(c4, R4).to(tl.bfloat16)
            w5v = _horner_general_triton(c5, R5).to(tl.bfloat16)
            w6v = _horner_general_triton(c6, R6).to(tl.bfloat16)
            w7v = _horner_general_triton(c7, R7).to(tl.bfloat16)

            evens = tl.join(tl.join(w0v, w4v), tl.join(w2v, w6v)).reshape(BLOCK_N, BLOCK_W, 4)
            odds = tl.join(tl.join(w1v, w5v), tl.join(w3v, w7v)).reshape(BLOCK_N, BLOCK_W, 4)
            w_tile = tl.join(evens, odds).reshape(BLOCK_N, BLOCK_K)
            acc += tl.dot(x_tile, tl.trans(w_tile))

        sc = tl.load(row_scales_ptr + offs_n, mask=n_mask, other=0.0).to(tl.float32) * (1.0 / 127.0)
        out_val = acc * sc[None, :]
        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=n_mask, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            out_val = out_val + tl.load(bias_ptr + out_cols, mask=n_mask, other=0.0).to(tl.float32)[None, :]
        tl.store(out_ptr + offs_m[:, None] * stride_om + out_cols[None, :] * stride_on, out_val, mask=m_mask[:, None] & n_mask[None, :])

    # =========================================================================
    # CUDA-Graph-Safe Fused 3D Mode-C 0x3600 MoE Kernels (Zero CPU-GPU Syncs)
    # =========================================================================

    @triton.jit
    def _mode_c_moe_w13_swiglu_n24_kernel(
        x_ptr,
        w13_slab_ptr,
        w13_scales_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_map_ptr,
        inter_ptr,
        E,
        I,
        H,
        slab_stride,
        expert_map_len,
        stride_xm,
        stride_xk,
        stride_se,
        stride_sn,
        stride_im,
        stride_in,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        APPLY_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_EXPERT_MAP: tl.constexpr,
    ):
        """Fused Mode-C n16=48 (n8=24) 3D MoE W13 (gate+up) + SwiGLU kernel.

        Grid: (M * TOP_K, cdiv(I, BLOCK_N)). Zero host syncs, zero dynamic shapes,
        loads x[tok, :] once for both gate and up rows, Law-6 row-independent.
        """
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)
        tok_id = pid_mk // TOP_K

        eid = tl.load(topk_ids_ptr + pid_mk).to(tl.int64)
        if HAS_EXPERT_MAP:
            in_emap = (eid >= 0) & (eid < expert_map_len)
            eid = tl.load(expert_map_ptr + tl.where(in_emap, eid, 0), mask=in_emap, other=-1).to(tl.int64)
        valid_e = (eid >= 0) & (eid < E)
        safe_eid = tl.where(valid_e, eid, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < I
        mask_load = mask_n & valid_e

        row_bytes = (H // 8) * 3
        exp_slab_ptr = w13_slab_ptr + safe_eid * slab_stride
        gate_row_base = offs_n[:, None].to(tl.int64) * row_bytes
        up_row_base = (offs_n[:, None].to(tl.int64) + I) * row_bytes

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_s = tl.arange(0, 4)
        offs_x = tl.arange(0, 32)
        num_iters = H // 32
        x_row_ptr = x_ptr + tok_id.to(tl.int64) * stride_xm

        rw_in = 1.0
        if APPLY_WEIGHT_ON_INPUT:
            rw_in = tl.load(topk_weights_ptr + pid_mk).to(tl.float32)

        for it in range(0, num_iters):
            k_base = it * 32
            b_base = it * 12

            x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_xk).to(tl.float32)
            if APPLY_WEIGHT_ON_INPUT:
                x32 = x32 * rw_in
            x_e, x_o = tl.split(tl.reshape(x32, (16, 2)))
            x_04, x_26 = tl.split(tl.reshape(x_e, (8, 2)))
            x_15, x_37 = tl.split(tl.reshape(x_o, (8, 2)))
            x0, x4 = tl.split(tl.reshape(x_04, (4, 2)))
            x2, x6 = tl.split(tl.reshape(x_26, (4, 2)))
            x1, x5 = tl.split(tl.reshape(x_15, (4, 2)))
            x3, x7 = tl.split(tl.reshape(x_37, (4, 2)))

            # Gate rows [0..I-1]
            sg_off = gate_row_base + b_base + offs_s[None, :] * 3
            gb0 = tl.load(exp_slab_ptr + sg_off + 0, mask=mask_load[:, None], other=0).to(tl.int32)
            gb1 = tl.load(exp_slab_ptr + sg_off + 1, mask=mask_load[:, None], other=0).to(tl.int32)
            gb2 = tl.load(exp_slab_ptr + sg_off + 2, mask=mask_load[:, None], other=0).to(tl.int32)
            dot_g = (
                _horner_r8_triton(gb0 & 7) * x0[None, :]
                + _horner_r8_triton((gb0 >> 3) & 7) * x1[None, :]
                + _horner_r8_triton(((gb0 >> 6) & 3) | ((gb1 & 1) << 2)) * x2[None, :]
                + _horner_r8_triton((gb1 >> 1) & 7) * x3[None, :]
                + _horner_r8_triton((gb1 >> 4) & 7) * x4[None, :]
                + _horner_r8_triton(((gb1 >> 7) & 1) | ((gb2 & 3) << 1)) * x5[None, :]
                + _horner_r8_triton((gb2 >> 2) & 7) * x6[None, :]
                + _horner_r8_triton((gb2 >> 5) & 7) * x7[None, :]
            )
            acc_g += tl.sum(dot_g, axis=1)

            # Up rows [I..2*I-1]
            su_off = up_row_base + b_base + offs_s[None, :] * 3
            ub0 = tl.load(exp_slab_ptr + su_off + 0, mask=mask_load[:, None], other=0).to(tl.int32)
            ub1 = tl.load(exp_slab_ptr + su_off + 1, mask=mask_load[:, None], other=0).to(tl.int32)
            ub2 = tl.load(exp_slab_ptr + su_off + 2, mask=mask_load[:, None], other=0).to(tl.int32)
            dot_u = (
                _horner_r8_triton(ub0 & 7) * x0[None, :]
                + _horner_r8_triton((ub0 >> 3) & 7) * x1[None, :]
                + _horner_r8_triton(((ub0 >> 6) & 3) | ((ub1 & 1) << 2)) * x2[None, :]
                + _horner_r8_triton((ub1 >> 1) & 7) * x3[None, :]
                + _horner_r8_triton((ub1 >> 4) & 7) * x4[None, :]
                + _horner_r8_triton(((ub1 >> 7) & 1) | ((ub2 & 3) << 1)) * x5[None, :]
                + _horner_r8_triton((ub2 >> 2) & 7) * x6[None, :]
                + _horner_r8_triton((ub2 >> 5) & 7) * x7[None, :]
            )
            acc_u += tl.sum(dot_u, axis=1)

        sc_base = w13_scales_ptr + safe_eid * stride_se
        sc_g = tl.load(sc_base + offs_n * stride_sn, mask=mask_load, other=0.0).to(tl.float32)
        sc_u = tl.load(sc_base + (offs_n + I) * stride_sn, mask=mask_load, other=0.0).to(tl.float32)
        g_val = acc_g * (sc_g * (1.0 / 127.0))
        u_val = acc_u * (sc_u * (1.0 / 127.0))
        act = tl.where(valid_e, (g_val * tl.sigmoid(g_val)) * u_val, 0.0)
        tl.store(inter_ptr + pid_mk.to(tl.int64) * stride_im + offs_n * stride_in, act, mask=mask_n)

    @triton.jit
    def _mode_c_moe_w13_swiglu_general_kernel(
        x_ptr,
        w13_slab_ptr,
        w13_scales_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_map_ptr,
        inter_ptr,
        E,
        I,
        H,
        slab_stride,
        expert_map_len,
        stride_xm,
        stride_xk,
        stride_se,
        stride_sn,
        stride_im,
        stride_in,
        TOP_K: tl.constexpr,
        N8: tl.constexpr,
        R0: tl.constexpr,
        R1: tl.constexpr,
        R2: tl.constexpr,
        R3: tl.constexpr,
        R4: tl.constexpr,
        R5: tl.constexpr,
        R6: tl.constexpr,
        R7: tl.constexpr,
        BLOCK_N: tl.constexpr,
        APPLY_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_EXPERT_MAP: tl.constexpr,
    ):
        """Fused Mode-C general n8 in [20..28] (including n16=44 -> n8=22) 3D MoE W13 + SwiGLU."""
        pid_mk = tl.program_id(0)
        pid_n = tl.program_id(1)
        tok_id = pid_mk // TOP_K

        eid = tl.load(topk_ids_ptr + pid_mk).to(tl.int64)
        if HAS_EXPERT_MAP:
            in_emap = (eid >= 0) & (eid < expert_map_len)
            eid = tl.load(expert_map_ptr + tl.where(in_emap, eid, 0), mask=in_emap, other=-1).to(tl.int64)
        valid_e = (eid >= 0) & (eid < E)
        safe_eid = tl.where(valid_e, eid, 0)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < I
        mask_load = mask_n & valid_e

        words_per_row = H // 8
        exp_slab_ptr = w13_slab_ptr + safe_eid * slab_stride
        gate_word_base = offs_n[:, None].to(tl.int64) * words_per_row
        up_word_base = (offs_n[:, None].to(tl.int64) + I) * words_per_row

        acc_g = tl.zeros((BLOCK_N,), dtype=tl.float32)
        acc_u = tl.zeros((BLOCK_N,), dtype=tl.float32)
        offs_s = tl.arange(0, 4)
        offs_x = tl.arange(0, 32)
        num_iters = H // 32
        x_row_ptr = x_ptr + tok_id.to(tl.int64) * stride_xm
        word_mask: tl.constexpr = (1 << N8) - 1

        rw_in = 1.0
        if APPLY_WEIGHT_ON_INPUT:
            rw_in = tl.load(topk_weights_ptr + pid_mk).to(tl.float32)

        for it in range(0, num_iters):
            k_base = it * 32
            s_base = it * 4

            x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_xk).to(tl.float32)
            if APPLY_WEIGHT_ON_INPUT:
                x32 = x32 * rw_in
            x_e, x_o = tl.split(tl.reshape(x32, (16, 2)))
            x_04, x_26 = tl.split(tl.reshape(x_e, (8, 2)))
            x_15, x_37 = tl.split(tl.reshape(x_o, (8, 2)))
            x0, x4 = tl.split(tl.reshape(x_04, (4, 2)))
            x2, x6 = tl.split(tl.reshape(x_26, (4, 2)))
            x1, x5 = tl.split(tl.reshape(x_15, (4, 2)))
            x3, x7 = tl.split(tl.reshape(x_37, (4, 2)))

            m_b = mask_load[:, None]

            # Gate rows
            gw_idx = gate_word_base + s_base + offs_s[None, :]
            g_grp = gw_idx >> 3
            g_boff = (gw_idx & 7) * N8
            g_bs = g_grp * N8 + (g_boff >> 3)
            if N8 <= 25:
                g_sh = (g_boff & 7).to(tl.int32)
                gb0 = tl.load(exp_slab_ptr + g_bs + 0, mask=m_b & (g_bs + 0 < slab_stride), other=0).to(tl.int32)
                gb1 = tl.load(exp_slab_ptr + g_bs + 1, mask=m_b & (g_bs + 1 < slab_stride), other=0).to(tl.int32)
                gb2 = tl.load(exp_slab_ptr + g_bs + 2, mask=m_b & (g_bs + 2 < slab_stride), other=0).to(tl.int32)
                gb3 = tl.load(exp_slab_ptr + g_bs + 3, mask=m_b & (g_bs + 3 < slab_stride), other=0).to(tl.int32)
                g_rem = ((gb0 | (gb1 << 8) | (gb2 << 16) | (gb3 << 24)) >> g_sh) & word_mask
            else:
                g_sh = (g_boff & 7).to(tl.int64)
                gb0 = tl.load(exp_slab_ptr + g_bs + 0, mask=m_b & (g_bs + 0 < slab_stride), other=0).to(tl.int64)
                gb1 = tl.load(exp_slab_ptr + g_bs + 1, mask=m_b & (g_bs + 1 < slab_stride), other=0).to(tl.int64)
                gb2 = tl.load(exp_slab_ptr + g_bs + 2, mask=m_b & (g_bs + 2 < slab_stride), other=0).to(tl.int64)
                gb3 = tl.load(exp_slab_ptr + g_bs + 3, mask=m_b & (g_bs + 3 < slab_stride), other=0).to(tl.int64)
                gb4 = tl.load(exp_slab_ptr + g_bs + 4, mask=m_b & (g_bs + 4 < slab_stride), other=0).to(tl.int64)
                g_rem = (((gb0 | (gb1 << 8) | (gb2 << 16) | (gb3 << 24) | (gb4 << 32)) >> g_sh) & word_mask).to(tl.int32)

            gc0 = g_rem % R0; g_rem = g_rem // R0
            gc1 = g_rem % R1; g_rem = g_rem // R1
            gc2 = g_rem % R2; g_rem = g_rem // R2
            gc3 = g_rem % R3; g_rem = g_rem // R3
            gc4 = g_rem % R4; g_rem = g_rem // R4
            gc5 = g_rem % R5; g_rem = g_rem // R5
            gc6 = g_rem % R6; g_rem = g_rem // R6
            gc7 = g_rem % R7
            dot_g = (
                _horner_general_triton(gc0, R0) * x0[None, :]
                + _horner_general_triton(gc1, R1) * x1[None, :]
                + _horner_general_triton(gc2, R2) * x2[None, :]
                + _horner_general_triton(gc3, R3) * x3[None, :]
                + _horner_general_triton(gc4, R4) * x4[None, :]
                + _horner_general_triton(gc5, R5) * x5[None, :]
                + _horner_general_triton(gc6, R6) * x6[None, :]
                + _horner_general_triton(gc7, R7) * x7[None, :]
            )
            acc_g += tl.sum(dot_g, axis=1)

            # Up rows
            uw_idx = up_word_base + s_base + offs_s[None, :]
            u_grp = uw_idx >> 3
            u_boff = (uw_idx & 7) * N8
            u_bs = u_grp * N8 + (u_boff >> 3)
            if N8 <= 25:
                u_sh = (u_boff & 7).to(tl.int32)
                ub0 = tl.load(exp_slab_ptr + u_bs + 0, mask=m_b & (u_bs + 0 < slab_stride), other=0).to(tl.int32)
                ub1 = tl.load(exp_slab_ptr + u_bs + 1, mask=m_b & (u_bs + 1 < slab_stride), other=0).to(tl.int32)
                ub2 = tl.load(exp_slab_ptr + u_bs + 2, mask=m_b & (u_bs + 2 < slab_stride), other=0).to(tl.int32)
                ub3 = tl.load(exp_slab_ptr + u_bs + 3, mask=m_b & (u_bs + 3 < slab_stride), other=0).to(tl.int32)
                u_rem = ((ub0 | (ub1 << 8) | (ub2 << 16) | (ub3 << 24)) >> u_sh) & word_mask
            else:
                u_sh = (u_boff & 7).to(tl.int64)
                ub0 = tl.load(exp_slab_ptr + u_bs + 0, mask=m_b & (u_bs + 0 < slab_stride), other=0).to(tl.int64)
                ub1 = tl.load(exp_slab_ptr + u_bs + 1, mask=m_b & (u_bs + 1 < slab_stride), other=0).to(tl.int64)
                ub2 = tl.load(exp_slab_ptr + u_bs + 2, mask=m_b & (u_bs + 2 < slab_stride), other=0).to(tl.int64)
                ub3 = tl.load(exp_slab_ptr + u_bs + 3, mask=m_b & (u_bs + 3 < slab_stride), other=0).to(tl.int64)
                ub4 = tl.load(exp_slab_ptr + u_bs + 4, mask=m_b & (u_bs + 4 < slab_stride), other=0).to(tl.int64)
                u_rem = (((ub0 | (ub1 << 8) | (ub2 << 16) | (ub3 << 24) | (ub4 << 32)) >> u_sh) & word_mask).to(tl.int32)

            uc0 = u_rem % R0; u_rem = u_rem // R0
            uc1 = u_rem % R1; u_rem = u_rem // R1
            uc2 = u_rem % R2; u_rem = u_rem // R2
            uc3 = u_rem % R3; u_rem = u_rem // R3
            uc4 = u_rem % R4; u_rem = u_rem // R4
            uc5 = u_rem % R5; u_rem = u_rem // R5
            uc6 = u_rem % R6; u_rem = u_rem // R6
            uc7 = u_rem % R7
            dot_u = (
                _horner_general_triton(uc0, R0) * x0[None, :]
                + _horner_general_triton(uc1, R1) * x1[None, :]
                + _horner_general_triton(uc2, R2) * x2[None, :]
                + _horner_general_triton(uc3, R3) * x3[None, :]
                + _horner_general_triton(uc4, R4) * x4[None, :]
                + _horner_general_triton(uc5, R5) * x5[None, :]
                + _horner_general_triton(uc6, R6) * x6[None, :]
                + _horner_general_triton(uc7, R7) * x7[None, :]
            )
            acc_u += tl.sum(dot_u, axis=1)

        sc_base = w13_scales_ptr + safe_eid * stride_se
        sc_g = tl.load(sc_base + offs_n * stride_sn, mask=mask_load, other=0.0).to(tl.float32)
        sc_u = tl.load(sc_base + (offs_n + I) * stride_sn, mask=mask_load, other=0.0).to(tl.float32)
        g_val = acc_g * (sc_g * (1.0 / 127.0))
        u_val = acc_u * (sc_u * (1.0 / 127.0))
        act = tl.where(valid_e, (g_val * tl.sigmoid(g_val)) * u_val, 0.0)
        tl.store(inter_ptr + pid_mk.to(tl.int64) * stride_im + offs_n * stride_in, act, mask=mask_n)

    @triton.jit
    def _mode_c_moe_w2_reduce_n24_kernel(
        inter_ptr,
        w2_slab_ptr,
        w2_scales_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_map_ptr,
        out_ptr,
        E,
        H,
        I,
        slab_stride,
        expert_map_len,
        stride_im,
        stride_ik,
        stride_se,
        stride_sn,
        stride_om,
        stride_on,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        APPLY_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_EXPERT_MAP: tl.constexpr,
    ):
        """Fused Mode-C n16=48 (n8=24) 3D MoE W2 + deterministic FP32 top-k weighted reduction.

        Grid: (M, cdiv(H, BLOCK_N)). Zero atomics, zero host syncs, bit-exact across M=1..32.
        """
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < H

        row_bytes = (I // 8) * 3
        row_byte_base = offs_n[:, None].to(tl.int64) * row_bytes
        offs_s = tl.arange(0, 4)
        offs_x = tl.arange(0, 32)
        num_iters = I // 32

        out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for slot in range(0, TOP_K):
            mk = pid_m * TOP_K + slot
            eid = tl.load(topk_ids_ptr + mk).to(tl.int64)
            if HAS_EXPERT_MAP:
                in_emap = (eid >= 0) & (eid < expert_map_len)
                eid = tl.load(expert_map_ptr + tl.where(in_emap, eid, 0), mask=in_emap, other=-1).to(tl.int64)
            valid_e = (eid >= 0) & (eid < E)
            safe_eid = tl.where(valid_e, eid, 0)
            mask_load = mask_n & valid_e

            rw = 1.0
            if not APPLY_WEIGHT_ON_INPUT:
                rw = tl.load(topk_weights_ptr + mk).to(tl.float32)

            exp_slab_ptr = w2_slab_ptr + safe_eid * slab_stride
            x_row_ptr = inter_ptr + mk.to(tl.int64) * stride_im
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

            for it in range(0, num_iters):
                k_base = it * 32
                b_base = it * 12

                x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_ik).to(tl.float32)
                x_e, x_o = tl.split(tl.reshape(x32, (16, 2)))
                x_04, x_26 = tl.split(tl.reshape(x_e, (8, 2)))
                x_15, x_37 = tl.split(tl.reshape(x_o, (8, 2)))
                x0, x4 = tl.split(tl.reshape(x_04, (4, 2)))
                x2, x6 = tl.split(tl.reshape(x_26, (4, 2)))
                x1, x5 = tl.split(tl.reshape(x_15, (4, 2)))
                x3, x7 = tl.split(tl.reshape(x_37, (4, 2)))

                s_off = row_byte_base + b_base + offs_s[None, :] * 3
                b0 = tl.load(exp_slab_ptr + s_off + 0, mask=mask_load[:, None], other=0).to(tl.int32)
                b1 = tl.load(exp_slab_ptr + s_off + 1, mask=mask_load[:, None], other=0).to(tl.int32)
                b2 = tl.load(exp_slab_ptr + s_off + 2, mask=mask_load[:, None], other=0).to(tl.int32)

                dot = (
                    _horner_r8_triton(b0 & 7) * x0[None, :]
                    + _horner_r8_triton((b0 >> 3) & 7) * x1[None, :]
                    + _horner_r8_triton(((b0 >> 6) & 3) | ((b1 & 1) << 2)) * x2[None, :]
                    + _horner_r8_triton((b1 >> 1) & 7) * x3[None, :]
                    + _horner_r8_triton((b1 >> 4) & 7) * x4[None, :]
                    + _horner_r8_triton(((b1 >> 7) & 1) | ((b2 & 3) << 1)) * x5[None, :]
                    + _horner_r8_triton((b2 >> 2) & 7) * x6[None, :]
                    + _horner_r8_triton((b2 >> 5) & 7) * x7[None, :]
                )
                acc += tl.sum(dot, axis=1)

            sc = tl.load(w2_scales_ptr + safe_eid * stride_se + offs_n * stride_sn, mask=mask_load, other=0.0).to(tl.float32)
            out_acc += tl.where(valid_e, acc * (sc * (1.0 / 127.0)) * rw, 0.0)

        tl.store(out_ptr + pid_m.to(tl.int64) * stride_om + offs_n * stride_on, out_acc, mask=mask_n)

    @triton.jit
    def _mode_c_moe_w2_reduce_general_kernel(
        inter_ptr,
        w2_slab_ptr,
        w2_scales_ptr,
        topk_ids_ptr,
        topk_weights_ptr,
        expert_map_ptr,
        out_ptr,
        E,
        H,
        I,
        slab_stride,
        expert_map_len,
        stride_im,
        stride_ik,
        stride_se,
        stride_sn,
        stride_om,
        stride_on,
        TOP_K: tl.constexpr,
        N8: tl.constexpr,
        R0: tl.constexpr,
        R1: tl.constexpr,
        R2: tl.constexpr,
        R3: tl.constexpr,
        R4: tl.constexpr,
        R5: tl.constexpr,
        R6: tl.constexpr,
        R7: tl.constexpr,
        BLOCK_N: tl.constexpr,
        APPLY_WEIGHT_ON_INPUT: tl.constexpr,
        HAS_EXPERT_MAP: tl.constexpr,
    ):
        """Fused Mode-C general n8 in [20..28] (including n16=44 -> n8=22) 3D MoE W2 + reduction."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < H

        words_per_row = I // 8
        row_word_base = offs_n[:, None].to(tl.int64) * words_per_row
        offs_s = tl.arange(0, 4)
        offs_x = tl.arange(0, 32)
        num_iters = I // 32
        word_mask: tl.constexpr = (1 << N8) - 1

        out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for slot in range(0, TOP_K):
            mk = pid_m * TOP_K + slot
            eid = tl.load(topk_ids_ptr + mk).to(tl.int64)
            if HAS_EXPERT_MAP:
                in_emap = (eid >= 0) & (eid < expert_map_len)
                eid = tl.load(expert_map_ptr + tl.where(in_emap, eid, 0), mask=in_emap, other=-1).to(tl.int64)
            valid_e = (eid >= 0) & (eid < E)
            safe_eid = tl.where(valid_e, eid, 0)
            mask_load = mask_n & valid_e
            m_b = mask_load[:, None]

            rw = 1.0
            if not APPLY_WEIGHT_ON_INPUT:
                rw = tl.load(topk_weights_ptr + mk).to(tl.float32)

            exp_slab_ptr = w2_slab_ptr + safe_eid * slab_stride
            x_row_ptr = inter_ptr + mk.to(tl.int64) * stride_im
            acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

            for it in range(0, num_iters):
                k_base = it * 32
                s_base = it * 4

                x32 = tl.load(x_row_ptr + (k_base + offs_x) * stride_ik).to(tl.float32)
                x_e, x_o = tl.split(tl.reshape(x32, (16, 2)))
                x_04, x_26 = tl.split(tl.reshape(x_e, (8, 2)))
                x_15, x_37 = tl.split(tl.reshape(x_o, (8, 2)))
                x0, x4 = tl.split(tl.reshape(x_04, (4, 2)))
                x2, x6 = tl.split(tl.reshape(x_26, (4, 2)))
                x1, x5 = tl.split(tl.reshape(x_15, (4, 2)))
                x3, x7 = tl.split(tl.reshape(x_37, (4, 2)))

                w_idx = row_word_base + s_base + offs_s[None, :]
                grp = w_idx >> 3
                boff = (w_idx & 7) * N8
                bs = grp * N8 + (boff >> 3)
                if N8 <= 25:
                    sh = (boff & 7).to(tl.int32)
                    b0 = tl.load(exp_slab_ptr + bs + 0, mask=m_b & (bs + 0 < slab_stride), other=0).to(tl.int32)
                    b1 = tl.load(exp_slab_ptr + bs + 1, mask=m_b & (bs + 1 < slab_stride), other=0).to(tl.int32)
                    b2 = tl.load(exp_slab_ptr + bs + 2, mask=m_b & (bs + 2 < slab_stride), other=0).to(tl.int32)
                    b3 = tl.load(exp_slab_ptr + bs + 3, mask=m_b & (bs + 3 < slab_stride), other=0).to(tl.int32)
                    rem = ((b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)) >> sh) & word_mask
                else:
                    sh = (boff & 7).to(tl.int64)
                    b0 = tl.load(exp_slab_ptr + bs + 0, mask=m_b & (bs + 0 < slab_stride), other=0).to(tl.int64)
                    b1 = tl.load(exp_slab_ptr + bs + 1, mask=m_b & (bs + 1 < slab_stride), other=0).to(tl.int64)
                    b2 = tl.load(exp_slab_ptr + bs + 2, mask=m_b & (bs + 2 < slab_stride), other=0).to(tl.int64)
                    b3 = tl.load(exp_slab_ptr + bs + 3, mask=m_b & (bs + 3 < slab_stride), other=0).to(tl.int64)
                    b4 = tl.load(exp_slab_ptr + bs + 4, mask=m_b & (bs + 4 < slab_stride), other=0).to(tl.int64)
                    rem = (((b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)) >> sh) & word_mask).to(tl.int32)

                c0 = rem % R0; rem = rem // R0
                c1 = rem % R1; rem = rem // R1
                c2 = rem % R2; rem = rem // R2
                c3 = rem % R3; rem = rem // R3
                c4 = rem % R4; rem = rem // R4
                c5 = rem % R5; rem = rem // R5
                c6 = rem % R6; rem = rem // R6
                c7 = rem % R7
                dot = (
                    _horner_general_triton(c0, R0) * x0[None, :]
                    + _horner_general_triton(c1, R1) * x1[None, :]
                    + _horner_general_triton(c2, R2) * x2[None, :]
                    + _horner_general_triton(c3, R3) * x3[None, :]
                    + _horner_general_triton(c4, R4) * x4[None, :]
                    + _horner_general_triton(c5, R5) * x5[None, :]
                    + _horner_general_triton(c6, R6) * x6[None, :]
                    + _horner_general_triton(c7, R7) * x7[None, :]
                )
                acc += tl.sum(dot, axis=1)

            sc = tl.load(w2_scales_ptr + safe_eid * stride_se + offs_n * stride_sn, mask=mask_load, other=0.0).to(tl.float32)
            out_acc += tl.where(valid_e, acc * (sc * (1.0 / 127.0)) * rw, 0.0)

        tl.store(out_ptr + pid_m.to(tl.int64) * stride_om + offs_n * stride_on, out_acc, mask=mask_n)

    # =========================================================================
    # Zero-Host-Sync Tied Embedding Lookup Kernels (100% CUDA-Graph Safe)
    # =========================================================================

    @triton.jit
    def _fp8_row_embed_lookup_kernel(
        input_ids_ptr,
        w_fp8_ptr,
        w_scales_ptr,
        out_ptr,
        H,
        stride_wn,
        stride_wk,
        stride_on,
        stride_ok,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        row_id = tl.load(input_ids_ptr + pid_t).to(tl.int64)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        w_code = tl.load(w_fp8_ptr + row_id * stride_wn + offs_h * stride_wk, mask=mask_h, other=0).to(tl.int32)
        scale = tl.load(w_scales_ptr + row_id).to(tl.float32)
        val = _decode_signed_e4m3_triton(w_code) * scale
        tl.store(out_ptr + pid_t * stride_on + offs_h * stride_ok, val, mask=mask_h)

    @triton.jit
    def _pinned_embed_lookup_kernel(
        input_ids_ptr,
        w_ptr,
        out_ptr,
        V,
        H,
        stride_wn,
        stride_wk,
        stride_on,
        stride_ok,
        BLOCK_H: tl.constexpr,
    ):
        pid_t = tl.program_id(0)
        pid_h = tl.program_id(1)
        row_id = tl.load(input_ids_ptr + pid_t).to(tl.int64)
        valid_row = (row_id >= 0) & (row_id < V)
        safe_row = tl.where(valid_row, row_id, 0)
        offs_h = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        val = tl.load(
            w_ptr + safe_row * stride_wn + offs_h * stride_wk,
            mask=mask_h & valid_row,
            other=0.0,
        )
        tl.store(out_ptr + pid_t * stride_on + offs_h * stride_ok, val, mask=mask_h)

    @triton.jit
    def _zipf_embed_lookup_kernel(
        input_ids_ptr,
        inv_perm_ptr,
        t0_weight_ptr,
        t0_scales_ptr,
        t1_packed_ptr,
        t1_scales_ptr,
        t2_slab_ptr,
        t2_scales_ptr,
        out_ptr,
        H,
        o1,
        o2,
        t1_s_global,
        t2_slab_len,
        stride_t0n,
        stride_t1wn,
        stride_t1sn,
        stride_on,
        T0_IS_BF16: tl.constexpr,
        T1_KIND: tl.constexpr,      # 0=none, 1=nvfp4, 2=int4
        T1_GROUP_SIZE: tl.constexpr,
        T2_N8: tl.constexpr,        # 0=none, 20..28
        R0: tl.constexpr,
        R1: tl.constexpr,
        R2: tl.constexpr,
        R3: tl.constexpr,
        R4: tl.constexpr,
        R5: tl.constexpr,
        R6: tl.constexpr,
        R7: tl.constexpr,
    ):
        """Zero-sync GPU-branched Zipf-MCKP tied embedding lookup (32 elems per CTA)."""
        pid_t = tl.program_id(0)
        pid_b = tl.program_id(1)  # 32-element block index along H
        h_base = pid_b * 32
        offs_32 = tl.arange(0, 32)
        offs_16 = tl.arange(0, 16)

        tid = tl.load(input_ids_ptr + pid_t).to(tl.int64)
        pos = tl.load(inv_perm_ptr + tid).to(tl.int64)

        if pos < o1:
            if T0_IS_BF16:
                val = tl.load(t0_weight_ptr + pos * stride_t0n + h_base + offs_32).to(tl.float32)
            else:
                code = tl.load(t0_weight_ptr + pos * stride_t0n + h_base + offs_32).to(tl.int32)
                sc = tl.load(t0_scales_ptr + pos).to(tl.float32)
                val = _decode_signed_e4m3_triton(code) * sc
            tl.store(out_ptr + pid_t * stride_on + h_base + offs_32, val)
        elif pos < o2:
            r1 = pos - o1
            packed = tl.load(t1_packed_ptr + r1 * stride_t1wn + (h_base // 2) + offs_16).to(tl.int32)
            if T1_KIND == 1:
                w_lo = _decode_e2m1_triton(packed & 0xF)
                w_hi = _decode_e2m1_triton((packed >> 4) & 0xF)
                # 32 elements = 2 microblocks of 16 (first 8 bytes -> blk0, last 8 bytes -> blk1)
                s0 = _decode_ue4m3_triton(tl.load(t1_scales_ptr + r1 * stride_t1sn + (h_base // 16)).to(tl.int32)) * t1_s_global
                s1 = _decode_ue4m3_triton(tl.load(t1_scales_ptr + r1 * stride_t1sn + (h_base // 16) + 1).to(tl.int32)) * t1_s_global
                sc = tl.where(offs_16 < 8, s0, s1)
                v_even = w_lo * sc
                v_odd = w_hi * sc
            else:
                w_lo = (packed & 0xF).to(tl.float32) - 8.0
                w_hi = ((packed >> 4) & 0xF).to(tl.float32) - 8.0
                g_idx = h_base // T1_GROUP_SIZE
                sc = tl.load(t1_scales_ptr + r1 * stride_t1sn + g_idx).to(tl.float32)
                v_even = w_lo * sc
                v_odd = w_hi * sc
            tl.store(out_ptr + pid_t * stride_on + h_base + offs_16 * 2, v_even)
            tl.store(out_ptr + pid_t * stride_on + h_base + offs_16 * 2 + 1, v_odd)
        else:
            if T2_N8 > 0:
                r2 = pos - o2
                row_sc = tl.load(t2_scales_ptr + r2).to(tl.float32) * (1.0 / 127.0)
                offs_s = tl.arange(0, 4)
                if T2_N8 == 24:
                    row_bytes = (H // 8) * 3
                    s_off = r2 * row_bytes + (h_base // 8) * 3 + offs_s * 3
                    b0 = tl.load(t2_slab_ptr + s_off + 0).to(tl.int32)
                    b1 = tl.load(t2_slab_ptr + s_off + 1).to(tl.int32)
                    b2 = tl.load(t2_slab_ptr + s_off + 2).to(tl.int32)
                    v0 = _horner_r8_triton(b0 & 7) * row_sc
                    v1 = _horner_r8_triton((b0 >> 3) & 7) * row_sc
                    v2 = _horner_r8_triton(((b0 >> 6) & 3) | ((b1 & 1) << 2)) * row_sc
                    v3 = _horner_r8_triton((b1 >> 1) & 7) * row_sc
                    v4 = _horner_r8_triton((b1 >> 4) & 7) * row_sc
                    v5 = _horner_r8_triton(((b1 >> 7) & 1) | ((b2 & 3) << 1)) * row_sc
                    v6 = _horner_r8_triton((b2 >> 2) & 7) * row_sc
                    v7 = _horner_r8_triton((b2 >> 5) & 7) * row_sc
                else:
                    words_per_row = H // 8
                    w_idx = r2 * words_per_row + (h_base // 8) + offs_s
                    grp = w_idx >> 3
                    in_grp = w_idx & 7
                    bit_off = in_grp * T2_N8
                    byte_start = grp * T2_N8 + (bit_off >> 3)
                    bit_shift = (bit_off & 7).to(tl.int64)
                    word_mask = (1 << T2_N8) - 1
                    b0 = tl.load(t2_slab_ptr + byte_start + 0, mask=(byte_start + 0 < t2_slab_len), other=0).to(tl.int64)
                    b1 = tl.load(t2_slab_ptr + byte_start + 1, mask=(byte_start + 1 < t2_slab_len), other=0).to(tl.int64)
                    b2 = tl.load(t2_slab_ptr + byte_start + 2, mask=(byte_start + 2 < t2_slab_len), other=0).to(tl.int64)
                    b3 = tl.load(t2_slab_ptr + byte_start + 3, mask=(byte_start + 3 < t2_slab_len), other=0).to(tl.int64)
                    b4 = tl.load(t2_slab_ptr + byte_start + 4, mask=(byte_start + 4 < t2_slab_len), other=0).to(tl.int64)
                    raw = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)
                    rem = ((raw >> bit_shift) & word_mask).to(tl.int32)
                    c0 = rem % R0; rem = rem // R0
                    c1 = rem % R1; rem = rem // R1
                    c2 = rem % R2; rem = rem // R2
                    c3 = rem % R3; rem = rem // R3
                    c4 = rem % R4; rem = rem // R4
                    c5 = rem % R5; rem = rem // R5
                    c6 = rem % R6; rem = rem // R6
                    c7 = rem % R7
                    v0 = _horner_general_triton(c0, R0) * row_sc
                    v1 = _horner_general_triton(c1, R1) * row_sc
                    v2 = _horner_general_triton(c2, R2) * row_sc
                    v3 = _horner_general_triton(c3, R3) * row_sc
                    v4 = _horner_general_triton(c4, R4) * row_sc
                    v5 = _horner_general_triton(c5, R5) * row_sc
                    v6 = _horner_general_triton(c6, R6) * row_sc
                    v7 = _horner_general_triton(c7, R7) * row_sc

                base_out = out_ptr + pid_t * stride_on + h_base + offs_s * 8
                tl.store(base_out + 0, v0)
                tl.store(base_out + 1, v1)
                tl.store(base_out + 2, v2)
                tl.store(base_out + 3, v3)
                tl.store(base_out + 4, v4)
                tl.store(base_out + 5, v5)
                tl.store(base_out + 6, v6)
                tl.store(base_out + 7, v7)

    # =========================================================================
    # Fused Tiled Tensor-Core GEMM Kernels (M=1..64+, Deterministic Split-K)
    # Native float16 (sm_75+) / bfloat16 (sm_80+) Tensor Cores, CUDA-Graph Safe
    # =========================================================================

    @triton.jit
    def _splitk_reduce_kernel(
        partials_ptr,
        row_scale_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        s_global,
        M,
        N,
        stride_ps,
        stride_pm,
        stride_pn,
        stride_om,
        stride_on,
        SPLIT_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_ROW_SCALE: tl.constexpr,
        HAS_S_GLOBAL: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Deterministic Split-K reduction + optional scale/bias/dest_idx epilogue (Law 6 exact)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_n = offs_n < N
        base = pid_m.to(tl.int64) * stride_pm + offs_n.to(tl.int64) * stride_pn
        acc = tl.load(partials_ptr + base, mask=mask_n, other=0.0)
        for s in tl.static_range(1, SPLIT_K):
            acc = acc + tl.load(partials_ptr + s * stride_ps + base, mask=mask_n, other=0.0)
        if HAS_S_GLOBAL:
            acc = acc * s_global
        if HAS_ROW_SCALE:
            acc = acc * tl.load(row_scale_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
        if HAS_DEST_IDX:
            out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
        else:
            out_cols = offs_n.to(tl.int64)
        if HAS_BIAS:
            acc = acc + tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
        tl.store(out_ptr + pid_m.to(tl.int64) * stride_om + out_cols * stride_on, acc, mask=mask_n)

    @triton.jit
    def _nvfp4_gemm_kernel(
        x_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        s_global,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Fused tiled NVFP4 (G=16, E2M1, UE4M3) Tensor-Core GEMM with deterministic Split-K."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        NUM_SUB: tl.constexpr = BLOCK_K // 16
        HALF_K: tl.constexpr = BLOCK_K // 2
        offs_k = tl.arange(0, BLOCK_K)
        offs_b = tl.arange(0, HALF_K)
        offs_s = tl.arange(0, NUM_SUB)

        k_per_split = K // SPLIT_K
        k_start = pid_k * k_per_split
        k_end = k_start + k_per_split

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_base in range(k_start, k_end, BLOCK_K):
            x_tile = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + (k_base + offs_k[None, :]) * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )
            b_base = k_base // 2
            s_base = k_base // 16
            packed = tl.load(
                w_packed_ptr + offs_n[:, None].to(tl.int64) * stride_wn + (b_base + offs_b[None, :]) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            w_lo = _decode_e2m1_triton(packed & 0xF)
            w_hi = _decode_e2m1_triton((packed >> 4) & 0xF)
            w_u = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_N, NUM_SUB, 16))

            sc_code = tl.load(
                w_scales_ptr + offs_n[:, None].to(tl.int64) * stride_sn + (s_base + offs_s[None, :]) * stride_sk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            scale = _decode_ue4m3_triton(sc_code)
            w_tile = tl.reshape(w_u * scale[:, :, None], (BLOCK_N, BLOCK_K)).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if SPLIT_K == 1:
            acc = acc * s_global
            if HAS_DEST_IDX:
                out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
            else:
                out_cols = offs_n.to(tl.int64)
            if HAS_BIAS:
                b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
                acc = acc + b_val[None, :]
            tl.store(
                out_ptr + offs_m[:, None].to(tl.int64) * stride_om + out_cols[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                out_ptr + pid_k * stride_os + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _int4_gemm_kernel(
        x_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        GROUP_SIZE: tl.constexpr,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Fused tiled Mode-N-INT4 uint4b8 Tensor-Core GEMM with deterministic Split-K."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        HALF_K: tl.constexpr = BLOCK_K // 2
        offs_k = tl.arange(0, BLOCK_K)
        offs_b = tl.arange(0, HALF_K)

        k_per_split = K // SPLIT_K
        k_start = pid_k * k_per_split
        k_end = k_start + k_per_split

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_base in range(k_start, k_end, BLOCK_K):
            x_tile = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + (k_base + offs_k[None, :]) * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )
            b_base = k_base // 2
            g_idx = k_base // GROUP_SIZE
            packed = tl.load(
                w_packed_ptr + offs_n[:, None].to(tl.int64) * stride_wn + (b_base + offs_b[None, :]) * stride_wk,
                mask=mask_n[:, None],
                other=0x88,
            ).to(tl.int32)
            w_lo = (packed & 0xF).to(tl.float32) - 8.0
            w_hi = ((packed >> 4) & 0xF).to(tl.float32) - 8.0
            scale = tl.load(
                w_scales_ptr + offs_n.to(tl.int64) * stride_sn + g_idx * stride_sk,
                mask=mask_n,
                other=0.0,
            ).to(tl.float32)
            w_tile = (tl.reshape(tl.join(w_lo, w_hi), (BLOCK_N, BLOCK_K)) * scale[:, None]).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if SPLIT_K == 1:
            if HAS_DEST_IDX:
                out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
            else:
                out_cols = offs_n.to(tl.int64)
            if HAS_BIAS:
                b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
                acc = acc + b_val[None, :]
            tl.store(
                out_ptr + offs_m[:, None].to(tl.int64) * stride_om + out_cols[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                out_ptr + pid_k * stride_os + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _mxfp4_gemm_kernel(
        x_rot_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Fused tiled Mode-M MXFP4 (G=32, E2M1, UE8M0) Tensor-Core GEMM with Split-K."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        NUM_SUB: tl.constexpr = BLOCK_K // 32
        HALF_K: tl.constexpr = BLOCK_K // 2
        offs_k = tl.arange(0, BLOCK_K)
        offs_b = tl.arange(0, HALF_K)
        offs_s = tl.arange(0, NUM_SUB)

        k_per_split = K // SPLIT_K
        k_start = pid_k * k_per_split
        k_end = k_start + k_per_split

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_base in range(k_start, k_end, BLOCK_K):
            x_tile = tl.load(
                x_rot_ptr + offs_m[:, None] * stride_xm + (k_base + offs_k[None, :]) * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )
            b_base = k_base // 2
            s_base = k_base // 32
            packed = tl.load(
                w_packed_ptr + offs_n[:, None] * stride_wn + (b_base + offs_b[None, :]) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            w_lo = _decode_e2m1_triton(packed & 0xF)
            w_hi = _decode_e2m1_triton((packed >> 4) & 0xF)
            w_u = tl.reshape(tl.join(w_lo, w_hi), (BLOCK_N, NUM_SUB, 32))

            sc_code = tl.load(
                w_scales_ptr + offs_n[:, None] * stride_sn + (s_base + offs_s[None, :]) * stride_sk,
                mask=mask_n[:, None],
                other=127,
            ).to(tl.int32)
            scale = _decode_ue8m0_triton(sc_code)
            w_tile = tl.reshape(w_u * scale[:, :, None], (BLOCK_N, BLOCK_K)).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if SPLIT_K == 1:
            if HAS_BIAS:
                b_val = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc = acc + b_val[None, :]
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                out_ptr + pid_k * stride_os + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _mxfp6_gemm_u32_kernel(
        x_rot_ptr,
        w_i32_ptr,
        w_scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Zero-permute coalesced int32 Mode-M MXFP6-E3M2 Tensor-Core GEMM with Split-K."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        offs_k = tl.arange(0, 32)
        offs_g = tl.arange(0, 2)
        blks_per_split = (K // 32) // SPLIT_K
        blk_start = pid_k * blks_per_split
        blk_end = blk_start + blks_per_split

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for blk in range(blk_start, blk_end):
            k_base = blk * 32
            w_base = blk * 6

            x_tile = tl.load(
                x_rot_ptr + offs_m[:, None] * stride_xm + (k_base + offs_k[None, :]) * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )

            g_off = w_base + offs_g[None, :] * 3
            u0 = tl.load(w_i32_ptr + offs_n[:, None] * stride_wn + (g_off + 0) * stride_wk, mask=mask_n[:, None], other=0)
            u1 = tl.load(w_i32_ptr + offs_n[:, None] * stride_wn + (g_off + 1) * stride_wk, mask=mask_n[:, None], other=0)
            u2 = tl.load(w_i32_ptr + offs_n[:, None] * stride_wn + (g_off + 2) * stride_wk, mask=mask_n[:, None], other=0)

            w0 = _decode_e3m2_triton(u0 & 0x3F)
            w1 = _decode_e3m2_triton((u0 >> 6) & 0x3F)
            w2 = _decode_e3m2_triton((u0 >> 12) & 0x3F)
            w3 = _decode_e3m2_triton((u0 >> 18) & 0x3F)
            w4 = _decode_e3m2_triton((u0 >> 24) & 0x3F)
            w5 = _decode_e3m2_triton(((u0 >> 30) & 0x03) | ((u1 & 0x0F) << 2))
            w6 = _decode_e3m2_triton((u1 >> 4) & 0x3F)
            w7 = _decode_e3m2_triton((u1 >> 10) & 0x3F)
            w8 = _decode_e3m2_triton((u1 >> 16) & 0x3F)
            w9 = _decode_e3m2_triton((u1 >> 22) & 0x3F)
            w10 = _decode_e3m2_triton(((u1 >> 28) & 0x0F) | ((u2 & 0x03) << 4))
            w11 = _decode_e3m2_triton((u2 >> 2) & 0x3F)
            w12 = _decode_e3m2_triton((u2 >> 8) & 0x3F)
            w13 = _decode_e3m2_triton((u2 >> 14) & 0x3F)
            w14 = _decode_e3m2_triton((u2 >> 20) & 0x3F)
            w15 = _decode_e3m2_triton((u2 >> 26) & 0x3F)

            # Bit-reversal coarse-to-fine join -> exact [0..15] order per chunk with ZERO tl.permute!
            l08 = tl.join(w0, w8)
            l4c = tl.join(w4, w12)
            l2a = tl.join(w2, w10)
            l6e = tl.join(w6, w14)
            l19 = tl.join(w1, w9)
            l5d = tl.join(w5, w13)
            l3b = tl.join(w3, w11)
            l7f = tl.join(w7, w15)
            l048c = tl.join(l08, l4c)
            l26ae = tl.join(l2a, l6e)
            l159d = tl.join(l19, l5d)
            l37bf = tl.join(l3b, l7f)
            w_32 = tl.reshape(tl.join(tl.join(l048c, l26ae), tl.join(l159d, l37bf)), (BLOCK_N, 32))

            sc_code = tl.load(
                w_scales_ptr + offs_n * stride_sn + blk * stride_sk,
                mask=mask_n,
                other=127,
            ).to(tl.int32)
            scale = _decode_ue8m0_triton(sc_code)
            w_tile = (w_32 * scale[:, None]).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if SPLIT_K == 1:
            if HAS_BIAS:
                b_val = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
                acc = acc + b_val[None, :]
            tl.store(
                out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                out_ptr + pid_k * stride_os + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )

    @triton.jit
    def _mxfp6_gemm_kernel(
        x_rot_ptr,
        w_packed_ptr,
        w_scales_ptr,
        bias_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_sn,
        stride_sk,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_BIAS: tl.constexpr,
    ):
        """Fused tiled Mode-M MXFP6-E3M2 (G=32, UE8M0) Tensor-Core GEMM (M > 16, zero HBM dequant)."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        offs_k = tl.arange(0, 32)
        offs_q = tl.arange(0, 8)
        num_blocks = K // 32

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for blk in range(0, num_blocks):
            k_base = blk * 32
            b_base = blk * 24

            x_tile = tl.load(
                x_rot_ptr + offs_m[:, None] * stride_xm + (k_base + offs_k[None, :]) * stride_xk,
                mask=mask_m[:, None],
                other=0.0,
            )

            q_off = b_base + offs_q[None, :] * 3
            b0 = tl.load(
                w_packed_ptr + offs_n[:, None] * stride_wn + (q_off + 0) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            b1 = tl.load(
                w_packed_ptr + offs_n[:, None] * stride_wn + (q_off + 1) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)
            b2 = tl.load(
                w_packed_ptr + offs_n[:, None] * stride_wn + (q_off + 2) * stride_wk,
                mask=mask_n[:, None],
                other=0,
            ).to(tl.int32)

            w0 = _decode_e3m2_triton(b0 & 0x3F)
            w1 = _decode_e3m2_triton(((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2))
            w2 = _decode_e3m2_triton(((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4))
            w3 = _decode_e3m2_triton((b2 >> 2) & 0x3F)

            # Interleave [w0, w1, w2, w3] across 8 quads -> [BLOCK_N, 32] with zero permute
            w_32 = tl.reshape(tl.join(tl.join(w0, w2), tl.join(w1, w3)), (BLOCK_N, 32))
            sc_code = tl.load(
                w_scales_ptr + offs_n * stride_sn + blk * stride_sk,
                mask=mask_n,
                other=127,
            ).to(tl.int32)
            scale = _decode_ue8m0_triton(sc_code)
            w_tile = (w_32 * scale[:, None]).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if HAS_BIAS:
            b_val = tl.load(bias_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc + b_val[None, :]
        tl.store(
            out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on,
            acc,
            mask=mask_m[:, None] & mask_n[None, :],
        )

    @triton.jit
    def _fp8_row_gemm_kernel(
        x_ptr,
        w_fp8_ptr,
        w_scales_ptr,
        bias_ptr,
        dest_idx_ptr,
        out_ptr,
        M,
        N,
        K,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_os,
        stride_om,
        stride_on,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        SPLIT_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DEST_IDX: tl.constexpr,
    ):
        """Fused tiled signed FP8 E4M3FN per-row Tensor-Core GEMM with deterministic Split-K."""
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        pid_k = tl.program_id(2)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < M
        mask_n = offs_n < N

        k_per_split = K // SPLIT_K
        k_start = pid_k * k_per_split
        k_end = k_start + k_per_split

        offs_k = tl.arange(0, BLOCK_K)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_base in range(k_start, k_end, BLOCK_K):
            k_idx = k_base + offs_k
            mask_k = k_idx < k_end
            x_tile = tl.load(
                x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + k_idx[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            )
            w_code = tl.load(
                w_fp8_ptr + offs_n[:, None].to(tl.int64) * stride_wn + k_idx[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0,
            ).to(tl.int32)
            w_tile = _decode_signed_e4m3_triton(w_code).to(x_tile.dtype)
            acc = tl.dot(x_tile, tl.trans(w_tile), acc)

        if SPLIT_K == 1:
            row_scale = tl.load(w_scales_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
            acc = acc * row_scale[None, :]
            if HAS_DEST_IDX:
                out_cols = tl.load(dest_idx_ptr + offs_n, mask=mask_n, other=0).to(tl.int64)
            else:
                out_cols = offs_n.to(tl.int64)
            if HAS_BIAS:
                b_val = tl.load(bias_ptr + out_cols, mask=mask_n, other=0.0).to(tl.float32)
                acc = acc + b_val[None, :]
            tl.store(
                out_ptr + offs_m[:, None].to(tl.int64) * stride_om + out_cols[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )
        else:
            tl.store(
                out_ptr + pid_k * stride_os + offs_m[:, None].to(tl.int64) * stride_om + offs_n[None, :] * stride_on,
                acc,
                mask=mask_m[:, None] & mask_n[None, :],
            )


# =============================================================================
# Ultra-Thin CUDA-Graph-Safe Triton Fast Launchers (Zero Host Syncs / Zero Casts)
# =============================================================================


def _select_m_tile(m: int) -> int:
    # Keep M_TILE=1 in the FP32-accumulated GEMV kernels so M=1 and M=2..16 execute the
    # exact same compiled PTX/FMA schedule (Law 6 exact 0.0 diff even in float32); BF16/FP16
    # multi-token decode & prefill use the unified Tensor-Core `fast_*_gemm` kernels directly.
    return 1


def _select_split_k(m: int, n: int, k: int, block_k: int) -> int:
    """Deterministic Split-K factor (identical across M=1..16 -> Law 6 bit-exact!)."""
    if m <= 32 and n <= 2048 and k >= 2048:
        k_tiles = k // block_k
        if n <= 1024 and k >= 3072 and (k_tiles % 4 == 0):
            return 4
        if k_tiles % 2 == 0:
            return 2
    return 1


def _reduce_split_k(
    partials: torch.Tensor,
    out: torch.Tensor,
    split_k: int,
    *,
    s_global: float = 1.0,
    has_s_global: bool = False,
    row_scales: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    m, n = partials.shape[1], partials.shape[2]
    if m == 0 or n == 0:
        return out
    dev = out.device
    has_rs = row_scales is not None
    has_b = bias is not None
    has_d = dest_idx is not None
    rs_ptr = row_scales if has_rs else _get_dummy_tensor(dev, torch.float32)
    b_ptr = bias if has_b else _get_dummy_tensor(dev, out.dtype)
    d_ptr = dest_idx if has_d else _get_dummy_tensor(dev, torch.int64)
    block_n = 128 if n >= 128 else 64
    _splitk_reduce_kernel[(m, (n + block_n - 1) // block_n)](
        partials,
        rs_ptr,
        b_ptr,
        d_ptr,
        out,
        float(s_global),
        m,
        n,
        partials.stride(0),
        partials.stride(1),
        partials.stride(2),
        out.stride(0),
        out.stride(1),
        SPLIT_K=split_k,
        BLOCK_N=block_n,
        HAS_ROW_SCALE=has_rs,
        HAS_S_GLOBAL=has_s_global,
        HAS_BIAS=has_b,
        HAS_DEST_IDX=has_d,
        num_warps=4,
    )
    return out


def fast_block_u32_triton(
    x2d: torch.Tensor,
    rot_seed: int,
    out_dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """GPU-native 1-launch 5-stage butterfly block-local H_32 transform (zero H2D, CUDA-graph safe)."""
    if rot_seed == 0:
        return x2d if (out_dtype is None or x2d.dtype == out_dtype) else x2d.to(out_dtype)
    m, k = x2d.shape
    nb = k // 32
    block_b = 4 if (nb % 4 == 0) else (2 if (nb % 2 == 0) else 1)
    dt = torch.float32 if out_dtype is None else out_dtype
    out = torch.empty((m, k), device=x2d.device, dtype=dt)
    _block_u32_triton_kernel[(m, nb // block_b)](
        x2d,
        out,
        int(rot_seed),
        x2d.stride(0),
        x2d.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_b,
        num_warps=2 if block_b >= 4 else 1,
    )
    return out


def fast_nvfp4_gemv(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    s_global: float,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused NVFP4 GEMV (M_TILE weight reuse, Law 6 exact)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    block_n, num_warps = _select_block_n(n)
    bpi = 8 if (k % 128 == 0) else (4 if (k % 64 == 0) else 2)
    m_tile = _select_m_tile(m)
    grid = ((m + m_tile - 1) // m_tile, (n + block_n - 1) // block_n)
    _nvfp4_gemv_kernel[grid](
        x2d,
        w_packed,
        w_scales,
        b_ptr,
        d_ptr,
        out,
        float(s_global),
        m,
        n,
        k,
        x2d.stride(0),
        x2d.stride(1),
        w_packed.stride(0),
        w_packed.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCKS_PER_ITER=bpi,
        M_TILE=m_tile,
        HAS_BIAS=has_bias,
        HAS_DEST_IDX=has_dest,
        num_warps=num_warps,
    )
    return out


def fast_nvfp4_gemm(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    s_global: float,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused tiled NVFP4 Tensor-Core GEMM (Split-K, Law 6 exact M<=16)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 64 if (n >= 4096 or m > 16) else 32
    block_k = 128 if (n >= 4096 and k % 128 == 0) else (64 if (k % 64 == 0) else 32)
    split_k = _select_split_k(m, n, k, block_k)
    grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n, split_k)
    if split_k == 1:
        _nvfp4_gemm_kernel[grid](
            x2d, w_packed, w_scales, b_ptr, d_ptr, out, float(s_global), m, n, k,
            x2d.stride(0), x2d.stride(1), w_packed.stride(0), w_packed.stride(1),
            w_scales.stride(0), w_scales.stride(1), 0, out.stride(0), out.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1,
            HAS_BIAS=has_bias, HAS_DEST_IDX=has_dest,
            num_warps=4, num_stages=3,
        )
        return out
    partials = torch.empty((split_k, m, n), device=x2d.device, dtype=torch.float32)
    _nvfp4_gemm_kernel[grid](
        x2d, w_packed, w_scales, b_ptr, d_ptr, partials, float(s_global), m, n, k,
        x2d.stride(0), x2d.stride(1), w_packed.stride(0), w_packed.stride(1),
        w_scales.stride(0), w_scales.stride(1), partials.stride(0), partials.stride(1), partials.stride(2),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
        HAS_BIAS=False, HAS_DEST_IDX=False,
        num_warps=4, num_stages=3,
    )
    return _reduce_split_k(partials, out, split_k, s_global=s_global, has_s_global=True, bias=bias, dest_idx=dest_idx)


def fast_int4_gemv(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    group_size: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused Mode-N-INT4 uint4b8 GEMV (M_TILE weight reuse)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    block_n, num_warps = _select_block_n(n)
    m_tile = _select_m_tile(m)
    grid = ((m + m_tile - 1) // m_tile, (n + block_n - 1) // block_n)
    _int4_uint4b8_gemv_kernel[grid](
        x2d,
        w_packed,
        w_scales,
        b_ptr,
        d_ptr,
        out,
        m,
        n,
        k,
        GROUP_SIZE=int(group_size),
        stride_xm=x2d.stride(0),
        stride_xk=x2d.stride(1),
        stride_wn=w_packed.stride(0),
        stride_wk=w_packed.stride(1),
        stride_sn=w_scales.stride(0),
        stride_sk=w_scales.stride(1),
        stride_om=out.stride(0),
        stride_on=out.stride(1),
        BLOCK_N=block_n,
        M_TILE=m_tile,
        HAS_BIAS=has_bias,
        HAS_DEST_IDX=has_dest,
        num_warps=num_warps,
    )
    return out


def fast_int4_gemm(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    group_size: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused tiled Mode-N-INT4 Tensor-Core GEMM (Split-K, Law 6 exact M<=16)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 64 if (n >= 4096 or m > 16) else 32
    gs = int(group_size)
    block_k = 128 if (n >= 4096 and gs >= 128 and k % 128 == 0) else (64 if (gs >= 64 and k % 64 == 0) else 32)
    split_k = _select_split_k(m, n, k, block_k)
    grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n, split_k)
    if split_k == 1:
        _int4_gemm_kernel[grid](
            x2d, w_packed, w_scales, b_ptr, d_ptr, out, m, n, k, GROUP_SIZE=gs,
            stride_xm=x2d.stride(0), stride_xk=x2d.stride(1),
            stride_wn=w_packed.stride(0), stride_wk=w_packed.stride(1),
            stride_sn=w_scales.stride(0), stride_sk=w_scales.stride(1),
            stride_os=0, stride_om=out.stride(0), stride_on=out.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1,
            HAS_BIAS=has_bias, HAS_DEST_IDX=has_dest,
            num_warps=4, num_stages=3,
        )
        return out
    partials = torch.empty((split_k, m, n), device=x2d.device, dtype=torch.float32)
    _int4_gemm_kernel[grid](
        x2d, w_packed, w_scales, b_ptr, d_ptr, partials, m, n, k, GROUP_SIZE=gs,
        stride_xm=x2d.stride(0), stride_xk=x2d.stride(1),
        stride_wn=w_packed.stride(0), stride_wk=w_packed.stride(1),
        stride_sn=w_scales.stride(0), stride_sk=w_scales.stride(1),
        stride_os=partials.stride(0), stride_om=partials.stride(1), stride_on=partials.stride(2),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
        HAS_BIAS=False, HAS_DEST_IDX=False,
        num_warps=4, num_stages=3,
    )
    return _reduce_split_k(partials, out, split_k, bias=bias, dest_idx=dest_idx)


def fast_mxfp4_gemv(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    rot_seed: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused block-H_32 + MXFP4 GEMV (M_TILE weight reuse)."""
    m = x2d.shape[0]
    x_rot = fast_block_u32_triton(x2d, rot_seed)
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    block_n, num_warps = _select_block_n(n)
    bpi = 4 if (k % 128 == 0) else (2 if (k % 64 == 0) else 1)
    m_tile = _select_m_tile(m)
    grid = ((m + m_tile - 1) // m_tile, (n + block_n - 1) // block_n)
    _mxfp4_gemv_kernel[grid](
        x_rot,
        w_packed,
        w_scales,
        b_ptr,
        d_ptr,
        out,
        m,
        n,
        k,
        x_rot.stride(0),
        x_rot.stride(1),
        w_packed.stride(0),
        w_packed.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCKS_PER_ITER=bpi,
        M_TILE=m_tile,
        HAS_BIAS=has_bias,
        HAS_DEST_IDX=has_dest,
        num_warps=num_warps,
    )
    return out


def fast_mxfp4_gemm(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    rot_seed: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused block-H_32 + tiled MXFP4 Tensor-Core GEMM (Split-K)."""
    m = x2d.shape[0]
    x_rot = fast_block_u32_triton(x2d, rot_seed, out_dtype=x2d.dtype)
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    has_bias = bias is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 64 if (n >= 4096 or m > 16) else 32
    block_k = 128 if (n >= 4096 and k % 128 == 0) else (64 if (k % 64 == 0) else 32)
    split_k = _select_split_k(m, n, k, block_k)
    grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n, split_k)
    if split_k == 1:
        _mxfp4_gemm_kernel[grid](
            x_rot, w_packed, w_scales, b_ptr, out, m, n, k,
            x_rot.stride(0), x_rot.stride(1), w_packed.stride(0), w_packed.stride(1),
            w_scales.stride(0), w_scales.stride(1), 0, out.stride(0), out.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1, HAS_BIAS=has_bias,
            num_warps=4, num_stages=3,
        )
        return out
    partials = torch.empty((split_k, m, n), device=x2d.device, dtype=torch.float32)
    _mxfp4_gemm_kernel[grid](
        x_rot, w_packed, w_scales, b_ptr, partials, m, n, k,
        x_rot.stride(0), x_rot.stride(1), w_packed.stride(0), w_packed.stride(1),
        w_scales.stride(0), w_scales.stride(1), partials.stride(0), partials.stride(1), partials.stride(2),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k, HAS_BIAS=False,
        num_warps=4, num_stages=3,
    )
    return _reduce_split_k(partials, out, split_k, bias=bias)


def fast_mxfp6_gemv(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    rot_seed: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe coalesced int32 block-H_32 + MXFP6-E3M2 GEMV (~15.8 us M=1)."""
    m = x2d.shape[0]
    x_rot = fast_block_u32_triton(x2d, rot_seed)
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)

    if (w_packed.data_ptr() % 4 == 0) and (w_packed.stride(0) % 4 == 0) and (w_packed.stride(1) == 1):
        w_i32 = w_packed.view(torch.int32)
        bpi = 2 if (k % 64 == 0) else 1
        block_n = 32 if (bpi == 2 and n >= 64) else 16
        num_warps = 4 if block_n == 32 else 2
        grid = (m, (n + block_n - 1) // block_n)
        _mxfp6_gemv_u32_kernel[grid](
            x_rot,
            w_i32,
            w_scales,
            b_ptr,
            d_ptr,
            out,
            m,
            n,
            k,
            x_rot.stride(0),
            x_rot.stride(1),
            w_i32.stride(0),
            w_i32.stride(1),
            w_scales.stride(0),
            w_scales.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_N=block_n,
            BLOCKS_PER_ITER=bpi,
            HAS_BIAS=has_bias,
            HAS_DEST_IDX=has_dest,
            num_warps=num_warps,
        )
        return out

    block_n, num_warps = _select_block_n(n)
    grid = (m, (n + block_n - 1) // block_n)
    _mxfp6_gemv_kernel[grid](
        x_rot,
        w_packed,
        w_scales,
        b_ptr,
        d_ptr,
        out,
        n,
        k,
        x_rot.stride(0),
        x_rot.stride(1),
        w_packed.stride(0),
        w_packed.stride(1),
        w_scales.stride(0),
        w_scales.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        HAS_BIAS=has_bias,
        HAS_DEST_IDX=has_dest,
        num_warps=num_warps,
    )
    return out


def fast_mxfp6_gemm(
    x2d: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    rot_seed: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused block-H_32 + tiled MXFP6-E3M2 Tensor-Core GEMM (Split-K)."""
    m = x2d.shape[0]
    x_rot = fast_block_u32_triton(x2d, rot_seed, out_dtype=x2d.dtype)
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    has_bias = bias is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 64
    if (w_packed.data_ptr() % 4 == 0) and (w_packed.stride(0) % 4 == 0) and (w_packed.stride(1) == 1):
        w_i32 = w_packed.view(torch.int32)
        split_k = _select_split_k(m, n, k, 32)
        grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n, split_k)
        if split_k == 1:
            _mxfp6_gemm_u32_kernel[grid](
                x_rot, w_i32, w_scales, b_ptr, out, m, n, k,
                x_rot.stride(0), x_rot.stride(1), w_i32.stride(0), w_i32.stride(1),
                w_scales.stride(0), w_scales.stride(1), 0, out.stride(0), out.stride(1),
                BLOCK_M=block_m, BLOCK_N=block_n, SPLIT_K=1, HAS_BIAS=has_bias,
                num_warps=4, num_stages=3,
            )
            return out
        partials = torch.empty((split_k, m, n), device=x2d.device, dtype=torch.float32)
        _mxfp6_gemm_u32_kernel[grid](
            x_rot, w_i32, w_scales, b_ptr, partials, m, n, k,
            x_rot.stride(0), x_rot.stride(1), w_i32.stride(0), w_i32.stride(1),
            w_scales.stride(0), w_scales.stride(1), partials.stride(0), partials.stride(1), partials.stride(2),
            BLOCK_M=block_m, BLOCK_N=block_n, SPLIT_K=split_k, HAS_BIAS=False,
            num_warps=4, num_stages=3,
        )
        return _reduce_split_k(partials, out, split_k, bias=bias)
    grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n)
    _mxfp6_gemm_kernel[grid](
        x_rot, w_packed, w_scales, b_ptr, out, m, n, k,
        x_rot.stride(0), x_rot.stride(1), w_packed.stride(0), w_packed.stride(1),
        w_scales.stride(0), w_scales.stride(1), out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, HAS_BIAS=has_bias,
        num_warps=4, num_stages=2,
    )
    return out


def fast_fp8_row_gemv(
    x2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused signed FP8 E4M3FN per-row GEMV (M_TILE weight reuse)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    w_u8 = w_fp8.view(torch.uint8) if w_fp8.dtype != torch.uint8 else w_fp8
    block_n, num_warps = _select_block_n(n)
    block_k = 128 if (k % 128 == 0) else (64 if (k % 64 == 0) else 32)
    m_tile = _select_m_tile(m)
    grid = ((m + m_tile - 1) // m_tile, (n + block_n - 1) // block_n)
    _fp8_row_gemv_kernel[grid](
        x2d,
        w_u8,
        w_scales,
        b_ptr,
        d_ptr,
        out,
        m,
        n,
        k,
        x2d.stride(0),
        x2d.stride(1),
        w_u8.stride(0),
        w_u8.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        M_TILE=m_tile,
        HAS_BIAS=has_bias,
        HAS_DEST_IDX=has_dest,
        num_warps=num_warps,
    )
    return out


def fast_fp8_row_gemm(
    x2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused tiled signed FP8 E4M3FN Tensor-Core GEMM (Split-K)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    w_u8 = w_fp8.view(torch.uint8) if w_fp8.dtype != torch.uint8 else w_fp8
    block_m = 16 if m <= 16 else (32 if m <= 32 else 64)
    block_n = 64 if (n >= 4096 or m > 16) else 32
    block_k = 128 if (n >= 4096 and k % 128 == 0) else (64 if (k % 64 == 0) else 32)
    split_k = _select_split_k(m, n, k, block_k)
    grid = ((m + block_m - 1) // block_m, (n + block_n - 1) // block_n, split_k)
    if split_k == 1:
        _fp8_row_gemm_kernel[grid](
            x2d, w_u8, w_scales, b_ptr, d_ptr, out, m, n, k,
            x2d.stride(0), x2d.stride(1), w_u8.stride(0), w_u8.stride(1),
            0, out.stride(0), out.stride(1),
            BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=1,
            HAS_BIAS=has_bias, HAS_DEST_IDX=has_dest,
            num_warps=4, num_stages=3,
        )
        return out
    partials = torch.empty((split_k, m, n), device=x2d.device, dtype=torch.float32)
    _fp8_row_gemm_kernel[grid](
        x2d, w_u8, w_scales, b_ptr, d_ptr, partials, m, n, k,
        x2d.stride(0), x2d.stride(1), w_u8.stride(0), w_u8.stride(1),
        partials.stride(0), partials.stride(1), partials.stride(2),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SPLIT_K=split_k,
        HAS_BIAS=False, HAS_DEST_IDX=False,
        num_warps=4, num_stages=3,
    )
    return _reduce_split_k(partials, out, split_k, row_scales=w_scales, bias=bias, dest_idx=dest_idx)


def fast_fp8_block_gemv(
    x2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    block_n_scale: int,
    block_k_scale: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused native Block-FP8 (E4M3FN + weight_scale_inv) GEMV."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    w_u8 = w_fp8.view(torch.uint8) if w_fp8.dtype != torch.uint8 else w_fp8
    block_n, num_warps = _select_block_n(n)
    # Pick largest power-of-2 BLOCK_K <= 128 that evenly divides block_k_scale so each K-tile has 1 scale col
    block_k = 128
    while block_k > 16 and (block_k_scale % block_k != 0):
        block_k //= 2
    grid = (m, (n + block_n - 1) // block_n)
    _fp8_block_gemv_kernel[grid](
        x2d,
        w_u8,
        w_scales,
        b_ptr,
        d_ptr,
        out,
        n,
        k,
        BLK_N=int(block_n_scale),
        BLK_K=int(block_k_scale),
        stride_xm=x2d.stride(0),
        stride_xk=x2d.stride(1),
        stride_wn=w_u8.stride(0),
        stride_wk=w_u8.stride(1),
        stride_sn=w_scales.stride(0),
        stride_sk=w_scales.stride(1),
        stride_om=out.stride(0),
        stride_on=out.stride(1),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        HAS_BIAS=has_bias,
        HAS_DEST_IDX=has_dest,
        num_warps=num_warps,
    )
    return out


_MODE_C_HORNER_LUT_CACHE: Dict[Tuple[str, int, int], torch.Tensor] = {}


def _get_mode_c_horner_lut(radix: int, device: torch.device) -> torch.Tensor:
    """Return cached 1D float32 Horner integer-level LUT `[-127, 127]` on `device` (CUDA-graph safe)."""
    key = (device.type, int(device.index or 0), int(radix))
    lut = _MODE_C_HORNER_LUT_CACHE.get(key)
    if lut is None:
        codes = torch.arange(radix, device=device, dtype=torch.int32)
        u = (2.0 * codes.to(torch.float32) / float(radix - 1)) - 1.0
        lut = torch.round(u * (54.0 + 73.0 * (u * u))).clamp(-127, 127).to(torch.float32).contiguous()
        _MODE_C_HORNER_LUT_CACHE[key] = lut
    return lut


def fast_mode_c_v2_h32(x2d: torch.Tensor) -> torch.Tensor:
    """Zero-sync GPU-native SplitMix32 sign + block-local H_32 transform for Mode-C v2 activations."""
    m, k = int(x2d.shape[0]), int(x2d.shape[1])
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    out = torch.empty((m, k), device=x2d.device, dtype=torch.float32)
    if m == 0 or k == 0:
        return out
    n_blk = k // 32
    block_b = 4 if (n_blk % 4 == 0) else (2 if (n_blk % 2 == 0) else 1)
    grid = (m, n_blk // block_b)
    _mode_c_v2_h32_transform_kernel[grid](
        x2d,
        out,
        x2d.stride(0),
        x2d.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_B=block_b,
        num_warps=4,
    )
    return out


def _mode_c_v2_kernel_consts(n16: int) -> Tuple[int, int, int]:
    spec = MODE_C_V2_SPECS[int(n16)]
    bits_f = float(spec["bits"])
    bits_code = 158 if bits_f == 1.58 else int(round(bits_f))
    return bits_code, int(spec["group_size"]), int(spec["block_bytes"])


def fast_mode_c_gemv(
    x2d: torch.Tensor,
    slab_payload: torch.Tensor,
    row_scales: torch.Tensor,
    n16: int,
    n: int,
    k: int,
    bias: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    dest_idx: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, CUDA-graph-safe fused Mode-C 0x3600 GEMV/GEMM (v1 coalesced-K LUT + v2 H_32 Lloyd-Max)."""
    m = x2d.shape[0]
    if out is None:
        out = torch.empty((m, n), device=x2d.device, dtype=x2d.dtype)
    if m == 0 or n == 0:
        return out
    has_bias = bias is not None
    has_dest = dest_idx is not None
    b_ptr = bias if has_bias else _get_dummy_tensor(x2d.device, x2d.dtype)
    d_ptr = dest_idx if has_dest else _get_dummy_tensor(x2d.device, torch.int64)
    slab_1d = slab_payload[0] if slab_payload.ndim == 2 else slab_payload
    scales_1d = row_scales[0] if row_scales.ndim == 2 else row_scales

    if is_mode_c_v2(n16):
        bits_code, gs, bbytes = _mode_c_v2_kernel_consts(n16)
        x_rot = fast_mode_c_v2_h32(x2d)
        block_n = 16 if (bits_code == 158 or n < 8192) else 32
        grid_v2 = (m, (n + block_n - 1) // block_n)
        _mode_c_v2_gemv_kernel[grid_v2](
            x_rot,
            slab_1d,
            scales_1d,
            b_ptr,
            d_ptr,
            out,
            n,
            k,
            x_rot.stride(0),
            x_rot.stride(1),
            out.stride(0),
            out.stride(1),
            BITS_CODE=bits_code,
            GROUP_SIZE=gs,
            BLOCK_BYTES=bbytes,
            BLOCK_N=block_n,
            HAS_BIAS=has_bias,
            HAS_DEST_IDX=has_dest,
            num_warps=4,
        )
        return out

    n8 = int(n16) // 2
    r_tuple = _MIXED_RADIX_TABLE[n8]

    # Fast coalesced-K uint32 paths on CUDA (and XPU) when slab is 4-byte aligned (always true for 4 KiB FRK1 slabs)
    slab_bytes = int(slab_1d.numel())
    can_u32 = (slab_bytes >= 4) and (slab_bytes % 4 == 0) and (slab_1d.data_ptr() % 4 == 0) and (k >= 64)
    if can_u32 and x2d.device.type == "cuda":
        slab_u32 = slab_1d.view(torch.uint32)
        slab_u32_len = int(slab_u32.numel())
        if m >= 4 and x2d.dtype in (torch.bfloat16, torch.float16):
            r0, r1, r2, r3, r4, r5, r6, r7 = r_tuple
            bn_dot = 32 if n >= 32 else 16
            bw_dot = 8
            grid_dot = ((n + bn_dot - 1) // bn_dot, (m + 15) // 16)
            _mode_c_tensorcore_gemm_kernel[grid_dot](
                x2d,
                slab_u32,
                scales_1d,
                b_ptr,
                d_ptr,
                out,
                m,
                n,
                k,
                slab_u32_len,
                x2d.stride(0),
                x2d.stride(1),
                out.stride(0),
                out.stride(1),
                N8=n8,
                R0=r0,
                R1=r1,
                R2=r2,
                R3=r3,
                R4=r4,
                R5=r5,
                R6=r6,
                R7=r7,
                BLOCK_M=16,
                BLOCK_N=bn_dot,
                BLOCK_W=bw_dot,
                HAS_BIAS=has_bias,
                HAS_DEST_IDX=has_dest,
                num_warps=4,
            )
            return out

        # M in [1..3] (or float32 x2d): 2D coalesced-K LUT GEMV (4.1x faster at M=1, ~152 GB/s on RTX 3060!)
        r_hi, r_lo = r_tuple[0], r_tuple[-1]
        k_hi = sum(1 for v in r_tuple if v == r_hi)
        lut_hi = _get_mode_c_horner_lut(r_hi, x2d.device)
        lut_lo = _get_mode_c_horner_lut(r_lo, x2d.device)
        bw_c = 64 if (k // 8) >= 64 else 32
        bn_c = 4 if n8 >= 22 else 8
        nw_c = 4 if bn_c == 4 else 8
        grid_c = (m, (n + bn_c - 1) // bn_c)
        _mode_c_coalesced_lut_gemv_kernel[grid_c](
            x2d,
            slab_u32,
            scales_1d,
            lut_hi,
            lut_lo,
            b_ptr,
            d_ptr,
            out,
            n,
            k,
            slab_u32_len,
            x2d.stride(0),
            x2d.stride(1),
            out.stride(0),
            out.stride(1),
            N8=n8,
            R_HI=r_hi,
            R_LO=r_lo,
            K_HI=k_hi,
            BLOCK_W=bw_c,
            BLOCK_N=bn_c,
            HAS_BIAS=has_bias,
            HAS_DEST_IDX=has_dest,
            num_warps=nw_c,
        )
        return out

    block_n, num_warps = _select_block_n(n)
    grid = (m, (n + block_n - 1) // block_n)
    if n8 == 24:
        _mode_c_n24_gemv_kernel[grid](
            x2d,
            slab_1d,
            scales_1d,
            b_ptr,
            d_ptr,
            out,
            n,
            k,
            x2d.stride(0),
            x2d.stride(1),
            out.stride(0),
            out.stride(1),
            BLOCK_N=block_n,
            HAS_BIAS=has_bias,
            HAS_DEST_IDX=has_dest,
            num_warps=num_warps,
        )
    else:
        r0, r1, r2, r3, r4, r5, r6, r7 = r_tuple
        _mode_c_general_gemv_kernel[grid](
            x2d,
            slab_1d,
            scales_1d,
            b_ptr,
            d_ptr,
            out,
            n,
            k,
            int(slab_1d.numel()),
            x2d.stride(0),
            x2d.stride(1),
            out.stride(0),
            out.stride(1),
            N8=n8,
            R0=r0,
            R1=r1,
            R2=r2,
            R3=r3,
            R4=r4,
            R5=r5,
            R6=r6,
            R7=r7,
            BLOCK_N=block_n,
            HAS_BIAS=has_bias,
            HAS_DEST_IDX=has_dest,
            num_warps=num_warps,
        )
    return out


def fast_mode_c_moe(
    x2d: torch.Tensor,
    w13_slab: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_slab: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    n16_13: int,
    n16_2: int,
    inter_size: int,
    hidden_size: int,
    apply_router_weight_on_input: bool = False,
    expert_map: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-sync, 100% CUDA-graph-safe fused 3D Mode-C 0x3600 MoE (W13 SwiGLU + W2 top-k reduce)."""
    m = int(x2d.shape[0])
    if m == 0:
        return torch.empty_like(x2d)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()
    if not topk_weights.is_contiguous():
        topk_weights = topk_weights.contiguous()

    top_k = int(topk_ids.shape[1])
    num_experts = int(w13_slab.shape[0])
    if top_k == 0 or num_experts == 0:
        return torch.zeros_like(x2d)

    has_emap = expert_map is not None
    emap_len = int(expert_map.numel()) if has_emap else 0
    emap_ptr = expert_map if (has_emap and emap_len > 0) else _get_dummy_tensor(x2d.device, torch.int32)
    inter = torch.empty((m * top_k, inter_size), device=x2d.device, dtype=x2d.dtype)
    out = torch.empty((m, hidden_size), device=x2d.device, dtype=x2d.dtype)

    block_n1 = 16 if inter_size <= 4096 else 32
    grid1 = (m * top_k, (inter_size + block_n1 - 1) // block_n1)
    if is_mode_c_v2(n16_13):
        bc13, gs13, bb13 = _mode_c_v2_kernel_consts(n16_13)
        x_rot = fast_mode_c_v2_h32(x2d)
        _mode_c_v2_moe_w13_swiglu_kernel[grid1](
            x_rot,
            w13_slab,
            w13_scales,
            topk_ids,
            topk_weights,
            emap_ptr,
            inter,
            num_experts,
            inter_size,
            hidden_size,
            int(w13_slab.stride(0)),
            emap_len,
            x_rot.stride(0),
            x_rot.stride(1),
            w13_scales.stride(0),
            w13_scales.stride(1),
            inter.stride(0),
            inter.stride(1),
            TOP_K=top_k,
            BITS_CODE=bc13,
            GROUP_SIZE=gs13,
            BLOCK_BYTES=bb13,
            BLOCK_N=block_n1,
            APPLY_WEIGHT_ON_INPUT=bool(apply_router_weight_on_input),
            HAS_EXPERT_MAP=has_emap,
            num_warps=4,
        )
    else:
        n8_13 = int(n16_13) // 2
        if n8_13 == 24:
            _mode_c_moe_w13_swiglu_n24_kernel[grid1](
                x2d,
                w13_slab,
                w13_scales,
                topk_ids,
                topk_weights,
                emap_ptr,
                inter,
                num_experts,
                inter_size,
                hidden_size,
                int(w13_slab.stride(0)),
                emap_len,
                x2d.stride(0),
                x2d.stride(1),
                w13_scales.stride(0),
                w13_scales.stride(1),
                inter.stride(0),
                inter.stride(1),
                TOP_K=top_k,
                BLOCK_N=block_n1,
                APPLY_WEIGHT_ON_INPUT=bool(apply_router_weight_on_input),
                HAS_EXPERT_MAP=has_emap,
                num_warps=4,
            )
        else:
            r0, r1, r2, r3, r4, r5, r6, r7 = _MIXED_RADIX_TABLE[n8_13]
            _mode_c_moe_w13_swiglu_general_kernel[grid1](
                x2d,
                w13_slab,
                w13_scales,
                topk_ids,
                topk_weights,
                emap_ptr,
                inter,
                num_experts,
                inter_size,
                hidden_size,
                int(w13_slab.stride(0)),
                emap_len,
                x2d.stride(0),
                x2d.stride(1),
                w13_scales.stride(0),
                w13_scales.stride(1),
                inter.stride(0),
                inter.stride(1),
                TOP_K=top_k,
                N8=n8_13,
                R0=r0,
                R1=r1,
                R2=r2,
                R3=r3,
                R4=r4,
                R5=r5,
                R6=r6,
                R7=r7,
                BLOCK_N=block_n1,
                APPLY_WEIGHT_ON_INPUT=bool(apply_router_weight_on_input),
                HAS_EXPERT_MAP=has_emap,
                num_warps=4,
            )

    block_n2 = 16 if hidden_size <= 4096 else 32
    grid2 = (m, (hidden_size + block_n2 - 1) // block_n2)
    if is_mode_c_v2(n16_2):
        bc2, gs2, bb2 = _mode_c_v2_kernel_consts(n16_2)
        inter_rot = fast_mode_c_v2_h32(inter)
        _mode_c_v2_moe_w2_reduce_kernel[grid2](
            inter_rot,
            w2_slab,
            w2_scales,
            topk_ids,
            topk_weights,
            emap_ptr,
            out,
            num_experts,
            hidden_size,
            inter_size,
            int(w2_slab.stride(0)),
            emap_len,
            inter_rot.stride(0),
            inter_rot.stride(1),
            w2_scales.stride(0),
            w2_scales.stride(1),
            out.stride(0),
            out.stride(1),
            TOP_K=top_k,
            BITS_CODE=bc2,
            GROUP_SIZE=gs2,
            BLOCK_BYTES=bb2,
            BLOCK_N=block_n2,
            APPLY_WEIGHT_ON_INPUT=bool(apply_router_weight_on_input),
            HAS_EXPERT_MAP=has_emap,
            num_warps=4,
        )
    else:
        n8_2 = int(n16_2) // 2
        if n8_2 == 24:
            _mode_c_moe_w2_reduce_n24_kernel[grid2](
                inter,
                w2_slab,
                w2_scales,
                topk_ids,
                topk_weights,
                emap_ptr,
                out,
                num_experts,
                hidden_size,
                inter_size,
                int(w2_slab.stride(0)),
                emap_len,
                inter.stride(0),
                inter.stride(1),
                w2_scales.stride(0),
                w2_scales.stride(1),
                out.stride(0),
                out.stride(1),
                TOP_K=top_k,
                BLOCK_N=block_n2,
                APPLY_WEIGHT_ON_INPUT=bool(apply_router_weight_on_input),
                HAS_EXPERT_MAP=has_emap,
                num_warps=4,
            )
        else:
            r0, r1, r2, r3, r4, r5, r6, r7 = _MIXED_RADIX_TABLE[n8_2]
            _mode_c_moe_w2_reduce_general_kernel[grid2](
                inter,
                w2_slab,
                w2_scales,
                topk_ids,
                topk_weights,
                emap_ptr,
                out,
                num_experts,
                hidden_size,
                inter_size,
                int(w2_slab.stride(0)),
                emap_len,
                inter.stride(0),
                inter.stride(1),
                w2_scales.stride(0),
                w2_scales.stride(1),
                out.stride(0),
                out.stride(1),
                TOP_K=top_k,
                N8=n8_2,
                R0=r0,
                R1=r1,
                R2=r2,
                R3=r3,
                R4=r4,
                R5=r5,
                R6=r6,
                R7=r7,
                BLOCK_N=block_n2,
                APPLY_WEIGHT_ON_INPUT=bool(apply_router_weight_on_input),
                HAS_EXPERT_MAP=has_emap,
                num_warps=4,
            )
    return out


def fast_fp8_row_embed_lookup(
    flat_ids: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scales: torch.Tensor,
    hidden_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-sync GPU embedding lookup from per-row signed FP8 weights."""
    num_tok = int(flat_ids.numel())
    out = torch.empty((num_tok, hidden_size), device=w_fp8.device, dtype=out_dtype)
    w_u8 = w_fp8.view(torch.uint8) if w_fp8.dtype != torch.uint8 else w_fp8
    block_h = 128 if hidden_size >= 128 else 64
    grid = (num_tok, (hidden_size + block_h - 1) // block_h)
    _fp8_row_embed_lookup_kernel[grid](
        flat_ids,
        w_u8,
        w_scales,
        out,
        hidden_size,
        w_u8.stride(0),
        w_u8.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_H=block_h,
        num_warps=2,
    )
    return out


def fast_pinned_embed_lookup(
    flat_ids: torch.Tensor,
    w_pinned: torch.Tensor,
    vocab_size: int,
    hidden_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-copy, zero-VRAM, CUDA-graph-safe GPU gather from a pinned host embedding table."""
    num_tok = int(flat_ids.numel())
    out = torch.empty((num_tok, hidden_size), device=flat_ids.device, dtype=out_dtype)
    if num_tok == 0:
        return out
    block_h = 1024 if hidden_size >= 1024 else 256
    grid = (num_tok, (hidden_size + block_h - 1) // block_h)
    _pinned_embed_lookup_kernel[grid](
        flat_ids,
        w_pinned,
        out,
        int(vocab_size),
        int(hidden_size),
        w_pinned.stride(0),
        w_pinned.stride(1),
        out.stride(0),
        out.stride(1),
        BLOCK_H=block_h,
        num_warps=4,
    )
    return out


def fast_zipf_embed_lookup(
    flat_ids: torch.Tensor,
    inv_perm: torch.Tensor,
    hidden_size: int,
    o1: int,
    o2: int,
    tier0_dtype: str,
    tier0_weight: torch.Tensor,
    tier0_scales: Optional[torch.Tensor],
    t1_kind: int,
    t1_packed: Optional[torch.Tensor],
    t1_scales: Optional[torch.Tensor],
    t1_s_global: float,
    t1_group_size: int,
    t2_n8: int,
    t2_slab: Optional[torch.Tensor],
    t2_scales: Optional[torch.Tensor],
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Zero-host-sync, 100% CUDA-graph-safe Zipf-MCKP tied embedding lookup."""
    dev = inv_perm.device
    num_tok = int(flat_ids.numel())
    out = torch.empty((num_tok, hidden_size), device=dev, dtype=out_dtype)
    t0_is_bf16 = tier0_dtype == "bf16"
    t0_w_ptr = tier0_weight if o1 > 0 else _get_dummy_tensor(dev, torch.bfloat16 if t0_is_bf16 else torch.uint8)
    t0_s_ptr = tier0_scales if (o1 > 0 and tier0_scales is not None) else _get_dummy_tensor(dev, torch.float32)
    t1_w_ptr = t1_packed if (t1_kind != 0 and t1_packed is not None) else _get_dummy_tensor(dev, torch.uint8)
    t1_s_dtype = torch.uint8 if t1_kind == 1 else torch.float16
    t1_s_ptr = t1_scales if (t1_kind != 0 and t1_scales is not None) else _get_dummy_tensor(dev, t1_s_dtype)
    if t2_n8 > 0 and t2_slab is not None and t2_scales is not None:
        t2_slab_1d = t2_slab[0] if t2_slab.ndim == 2 else t2_slab
        t2_sc_1d = t2_scales[0] if t2_scales.ndim == 2 else t2_scales
        t2_len = int(t2_slab_1d.numel())
        r0, r1, r2, r3, r4, r5, r6, r7 = _MIXED_RADIX_TABLE[t2_n8]
    else:
        t2_slab_1d = _get_dummy_tensor(dev, torch.uint8)
        t2_sc_1d = _get_dummy_tensor(dev, torch.float16)
        t2_len = 0
        r0 = r1 = r2 = r3 = r4 = r5 = r6 = r7 = 8

    grid = (num_tok, hidden_size // 32)
    _zipf_embed_lookup_kernel[grid](
        flat_ids,
        inv_perm,
        t0_w_ptr,
        t0_s_ptr,
        t1_w_ptr,
        t1_s_ptr,
        t2_slab_1d,
        t2_sc_1d,
        out,
        hidden_size,
        int(o1),
        int(o2),
        float(t1_s_global),
        t2_len,
        t0_w_ptr.stride(0) if t0_w_ptr.ndim == 2 else hidden_size,
        t1_w_ptr.stride(0) if t1_w_ptr.ndim == 2 else (hidden_size // 2),
        t1_s_ptr.stride(0) if t1_s_ptr.ndim == 2 else max(1, hidden_size // max(16, t1_group_size)),
        out.stride(0),
        T0_IS_BF16=t0_is_bf16,
        T1_KIND=int(t1_kind),
        T1_GROUP_SIZE=int(t1_group_size),
        T2_N8=int(t2_n8),
        R0=r0,
        R1=r1,
        R2=r2,
        R3=r3,
        R4=r4,
        R5=r5,
        R6=r6,
        R7=r7,
        num_warps=1,
    )
    return out


# =============================================================================
# Row-Independent Deterministic Pure-PyTorch Fallbacks
# =============================================================================


def _deterministic_rowwise_gemv_fp32(x_2d: torch.Tensor, w_2d: torch.Tensor) -> torch.Tensor:
    """Bit-consistent FP32 GEMV whose K-reduction order is 100% independent of batch M.

    Guarantees that token row `m` inside an M=2..16 speculative verify batch produces
    bit-exact identical outputs (max_abs_diff == 0.0) to running M=1 decode (Law 6).
    """
    m, k = x_2d.shape
    n = w_2d.shape[0]
    xf = x_2d.to(torch.float32)
    wf = w_2d.to(torch.float32)
    out = torch.zeros((m, n), device=x_2d.device, dtype=torch.float32)
    # Fixed 32-element K-chunk loop identical for every M
    for k0 in range(0, k, 32):
        k1 = min(k0 + 32, k)
        prod = xf[:, None, k0:k1] * wf[None, :, k0:k1]  # [M, N, 32]
        out = out + prod.sum(dim=-1)
    return out


def torch_mode_n_linear(
    x: torch.Tensor,
    weight: Union[NVFP4Tensor, INT4Uint4b8Tensor],
    bias: Optional[torch.Tensor] = None,
    deterministic_verify: bool = False,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for Mode-N (NVFP4 or uint4b8 INT4) linear projection."""
    if validate_inputs:
        assert_finite_weight(x, "x")
        if bias is not None:
            assert_finite_weight(bias, "bias")
    orig_shape = x.shape
    k = weight.shape[1]
    if orig_shape[-1] != k:
        raise ValueError(f"Input last dim {orig_shape[-1]} != weight K={k}")
    x2d = x.reshape(-1, k)
    if isinstance(weight, NVFP4Tensor):
        w_f = dequantize_nvfp4(weight, dtype=torch.float32).to(device=x.device)
    elif isinstance(weight, INT4Uint4b8Tensor):
        w_f = dequantize_int4_uint4b8(weight, dtype=torch.float32).to(device=x.device)
    else:
        raise TypeError(f"Unsupported Mode-N weight type: {type(weight).__name__}")

    if deterministic_verify or x2d.shape[0] <= 16:
        y = _deterministic_rowwise_gemv_fp32(x2d, w_f)
    else:
        y = torch.matmul(x2d.to(torch.float32), w_f.T)
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=torch.float32)
    return y.reshape(*orig_shape[:-1], weight.shape[0]).to(x.dtype)


def torch_mode_m_linear(
    x: torch.Tensor,
    weight: MXTensor,
    bias: Optional[torch.Tensor] = None,
    deterministic_verify: bool = False,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch reference for Mode-M (MXFP4 / MXFP6 + block-local H_32) linear."""
    if validate_inputs:
        assert_finite_weight(x, "x")
        if bias is not None:
            assert_finite_weight(bias, "bias")
    orig_shape = x.shape
    k = weight.shape[1]
    if orig_shape[-1] != k:
        raise ValueError(f"Input last dim {orig_shape[-1]} != weight K={k}")
    x2d = x.reshape(-1, k)
    x_rot = apply_block_u32(x2d.to(torch.float32), rot_seed=weight.rot_seed)
    w_rot = dequantize_mx(weight, dtype=torch.float32, undo_rotation=False).to(device=x.device)
    if deterministic_verify or x2d.shape[0] <= 16:
        y = _deterministic_rowwise_gemv_fp32(x_rot, w_rot)
    else:
        y = torch.matmul(x_rot, w_rot.T)
    if bias is not None:
        y = y + bias.to(device=x.device, dtype=torch.float32)
    return y.reshape(*orig_shape[:-1], weight.shape[0]).to(x.dtype)


# =============================================================================
# Public Dispatched Kernels (Triton on CUDA when available, else exact PyTorch)
# =============================================================================


def mode_n_linear(
    x: torch.Tensor,
    weight: Union[NVFP4Tensor, INT4Uint4b8Tensor],
    bias: Optional[torch.Tensor] = None,
    use_triton: Optional[bool] = None,
    deterministic_verify: bool = False,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Mode-N fused dequant-GEMV (Triton on CUDA, exact PyTorch fallback elsewhere)."""
    if validate_inputs:
        assert_finite_weight(x, "x")
        if bias is not None:
            assert_finite_weight(bias, "bias")
    orig_shape = x.shape
    n, k = weight.shape
    if orig_shape[-1] != k:
        raise ValueError(f"Input last dim {orig_shape[-1]} != weight K={k}")
    x2d = x if x.ndim == 2 else x.reshape(-1, k)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()

    want_triton = triton_available(x.device) if use_triton is None else bool(use_triton)
    if want_triton and triton_available(x.device) and weight.w_packed.is_cuda:
        m_cur = x2d.shape[0]
        if isinstance(weight, NVFP4Tensor):
            if m_cur <= 16 or deterministic_verify:
                out = fast_nvfp4_gemv(x2d, weight.w_packed, weight.w_scales, weight.s_global, n, k, bias=bias)
            else:
                out = fast_nvfp4_gemm(x2d, weight.w_packed, weight.w_scales, weight.s_global, n, k, bias=bias)
        elif isinstance(weight, INT4Uint4b8Tensor):
            if m_cur <= 16 or deterministic_verify:
                out = fast_int4_gemv(x2d, weight.w_packed, weight.w_scales, weight.group_size, n, k, bias=bias)
            else:
                out = fast_int4_gemm(x2d, weight.w_packed, weight.w_scales, weight.group_size, n, k, bias=bias)
        else:
            raise TypeError(f"Unsupported Mode-N weight type: {type(weight).__name__}")
        return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], n)

    return torch_mode_n_linear(
        x,
        weight,
        bias=bias,
        deterministic_verify=deterministic_verify,
        validate_inputs=validate_inputs,
    )


def mode_m_linear(
    x: torch.Tensor,
    weight: MXTensor,
    bias: Optional[torch.Tensor] = None,
    use_triton: Optional[bool] = None,
    deterministic_verify: bool = False,
    validate_inputs: bool = True,
) -> torch.Tensor:
    """Mode-M fused block-H_32 + MXFP4/MXFP6 dequant-GEMV (Triton on CUDA, PyTorch fallback)."""
    if validate_inputs:
        assert_finite_weight(x, "x")
        if bias is not None:
            assert_finite_weight(bias, "bias")
    orig_shape = x.shape
    n, k = weight.shape
    if orig_shape[-1] != k:
        raise ValueError(f"Input last dim {orig_shape[-1]} != weight K={k}")
    x2d = x if x.ndim == 2 else x.reshape(-1, k)
    if not x2d.is_contiguous():
        x2d = x2d.contiguous()

    want_triton = triton_available(x.device) if use_triton is None else bool(use_triton)
    if want_triton and triton_available(x.device) and weight.w_packed.is_cuda:
        m_cur = x2d.shape[0]
        if weight.bits == 4:
            if m_cur <= 16 or deterministic_verify:
                out = fast_mxfp4_gemv(x2d, weight.w_packed, weight.w_scales, weight.rot_seed, n, k, bias=bias)
            else:
                out = fast_mxfp4_gemm(x2d, weight.w_packed, weight.w_scales, weight.rot_seed, n, k, bias=bias)
        else:
            if m_cur <= 16 or deterministic_verify:
                out = fast_mxfp6_gemv(x2d, weight.w_packed, weight.w_scales, weight.rot_seed, n, k, bias=bias)
            else:
                out = fast_mxfp6_gemm(x2d, weight.w_packed, weight.w_scales, weight.rot_seed, n, k, bias=bias)
        return out if x.ndim == 2 else out.reshape(*orig_shape[:-1], n)

    return torch_mode_m_linear(
        x,
        weight,
        bias=bias,
        deterministic_verify=deterministic_verify,
        validate_inputs=validate_inputs,
    )


def spec_verify_linear(
    x: torch.Tensor,
    weight: Union[NVFP4Tensor, INT4Uint4b8Tensor, MXTensor],
    bias: Optional[torch.Tensor] = None,
    verify_spec: Optional[VerifyPathSpec] = None,
    use_triton: Optional[bool] = None,
    validate_inputs: bool = False,
) -> torch.Tensor:
    """Bit-consistent M=1..16 speculative verification linear path (enforces Law 6).

    Validates `verify_spec` against Law 6 and dispatches through a single row-independent
    FP32-accumulated kernel for every M in [1, 16] so M=1 decode and M=2..16 verify match
    bit-for-bit (`max_abs_diff == 0.0`). Default `validate_inputs=False` ensures zero
    host syncs and 100% CUDA-graph capture safety on the hot decode path.
    """
    if verify_spec is not None:
        validate_law_6_verify_consistency(verify_spec)
    m = x.shape[0] if x.ndim == 2 else (x.numel() // x.shape[-1])
    if m > 16:
        raise ValueError(f"spec_verify_linear is for M in [1, 16], got M={m}")
    if isinstance(weight, (NVFP4Tensor, INT4Uint4b8Tensor)):
        return mode_n_linear(
            x,
            weight,
            bias=bias,
            use_triton=use_triton,
            deterministic_verify=True,
            validate_inputs=validate_inputs,
        )
    if isinstance(weight, MXTensor):
        return mode_m_linear(
            x,
            weight,
            bias=bias,
            use_triton=use_triton,
            deterministic_verify=True,
            validate_inputs=validate_inputs,
        )
    raise TypeError(f"Unsupported weight type for spec_verify_linear: {type(weight).__name__}")


# =============================================================================
# Two-Bucket Hot/Cold MoE Grouped GEMM
# =============================================================================


@dataclass
class MoETwoBucketOutput:
    """Output & bucket telemetry from two-bucket hot/cold MoE grouped GEMM."""

    output: torch.Tensor       # [T, N]
    hot_pair_count: int
    cold_pair_count: int


def moe_two_bucket_forward(
    x: torch.Tensor,
    router_weight: torch.Tensor,
    hot_experts: Mapping[int, Union[NVFP4Tensor, INT4Uint4b8Tensor, MXTensor]],
    cold_experts: Mapping[int, ModeCSlabTensor],
    top_k: int = 2,
    use_triton: Optional[bool] = None,
) -> MoETwoBucketOutput:
    """Two-bucket Hot/Cold MoE grouped GEMM.

    - Enforces Law 5: `router_weight` MUST be FP32.
    - Sorts active (token, expert) assignments into:
        * `bucket_hot`: native Mode-N / Mode-M experts (grouped execution).
        * `bucket_cold`: Mode-C 0x3600 register-unpacked experts (M_e << 32, Law 2).
      Zero intra-tile warp divergence between native MMA and Mode-C register unpack!
    """
    assert_finite_weight(x, "x")
    assert_finite_weight(router_weight, "router_weight")
    if router_weight.dtype != torch.float32:
        raise NonCompositionLawError(
            5,
            "NO_CROSS_DOMAIN_PRECISION_EXTRAPOLATION",
            f"MoE router_weight must be float32 (Law 5), got {router_weight.dtype}",
        )
    if x.ndim != 2 or router_weight.ndim != 2 or x.shape[1] != router_weight.shape[1]:
        raise ValueError("x [T, K] and router_weight [E, K] must share hidden dim K")

    t_len, k_dim = x.shape
    overlap = set(hot_experts.keys()) & set(cold_experts.keys())
    if overlap:
        raise ValueError(f"Experts cannot be in both hot and cold buckets: {sorted(overlap)}")

    sample_exp = next(iter(hot_experts.values()), None) or next(iter(cold_experts.values()), None)
    if sample_exp is None:
        raise ValueError("At least one hot or cold expert must be provided")
    out_dim = sample_exp.shape[-2]

    # Strictly FP32 router logits & softmax gating (Law 5)
    router_logits = torch.matmul(x.to(torch.float32), router_weight.to(device=x.device).T)  # [T, E]
    top_vals, top_idx = torch.topk(router_logits, k=top_k, dim=-1)  # [T, top_k]
    gates = torch.softmax(top_vals, dim=-1)  # [T, top_k] FP32

    hot_bucket: Dict[int, Tuple[list[int], list[float]]] = {}
    cold_bucket: Dict[int, Tuple[list[int], list[float]]] = {}
    hot_pairs = 0
    cold_pairs = 0

    top_idx_cpu = top_idx.tolist()
    gates_cpu = gates.tolist()
    for tok in range(t_len):
        for slot in range(top_k):
            eid = int(top_idx_cpu[tok][slot])
            gval = float(gates_cpu[tok][slot])
            if eid in hot_experts:
                toks, ws = hot_bucket.setdefault(eid, ([], []))
                toks.append(tok)
                ws.append(gval)
                hot_pairs += 1
            elif eid in cold_experts:
                toks, ws = cold_bucket.setdefault(eid, ([], []))
                toks.append(tok)
                ws.append(gval)
                cold_pairs += 1
            else:
                raise KeyError(f"Routed expert {eid} missing from both hot_experts and cold_experts")

    out = torch.zeros((t_len, out_dim), device=x.device, dtype=torch.float32)

    for eid, (tok_list, gate_list) in hot_bucket.items():
        tok_idx = torch.tensor(tok_list, device=x.device, dtype=torch.long)
        g_vec = torch.tensor(gate_list, device=x.device, dtype=torch.float32).unsqueeze(-1)
        xe = x[tok_idx]
        ew = hot_experts[eid]
        if isinstance(ew, (NVFP4Tensor, INT4Uint4b8Tensor)):
            ye = mode_n_linear(xe, ew, use_triton=use_triton, validate_inputs=False).to(torch.float32)
        elif isinstance(ew, MXTensor):
            ye = mode_m_linear(xe, ew, use_triton=use_triton, validate_inputs=False).to(torch.float32)
        else:
            raise TypeError(f"Unsupported hot expert weight type: {type(ew).__name__}")
        out.index_add_(0, tok_idx, ye * g_vec)

    for eid, (tok_list, gate_list) in cold_bucket.items():
        if len(tok_list) >= 32:
            raise NonCompositionLawError(
                2,
                "NO_STATEFUL_TRELLIS_BEFORE_NATIVE_MMA",
                f"Cold expert {eid} received {len(tok_list)} >= 32 tokens in Mode-C bucket; "
                "promote high-traffic experts to hot Mode-N/Mode-M bucket.",
            )
        tok_idx = torch.tensor(tok_list, device=x.device, dtype=torch.long)
        g_vec = torch.tensor(gate_list, device=x.device, dtype=torch.float32).unsqueeze(-1)
        xe = x[tok_idx]
        w_cold = dequantize_mode_c(cold_experts[eid], dtype=torch.float32).to(device=x.device)
        ye = _deterministic_rowwise_gemv_fp32(xe, w_cold)
        out.index_add_(0, tok_idx, ye * g_vec)

    return MoETwoBucketOutput(
        output=out.to(x.dtype),
        hot_pair_count=hot_pairs,
        cold_pair_count=cold_pairs,
    )


def verify_triton_parity(
    x: torch.Tensor,
    weight: Union[NVFP4Tensor, INT4Uint4b8Tensor, MXTensor],
    atol: float = 1e-4,
) -> Tuple[bool, float]:
    """Compare Triton kernel output against exact pure-PyTorch fallback on CUDA."""
    if not triton_available(x.device):
        raise RuntimeError("Triton/CUDA not available for parity check")
    if isinstance(weight, (NVFP4Tensor, INT4Uint4b8Tensor)):
        y_triton = mode_n_linear(x, weight, use_triton=True)
        y_torch = torch_mode_n_linear(x, weight, deterministic_verify=True)
    elif isinstance(weight, MXTensor):
        y_triton = mode_m_linear(x, weight, use_triton=True)
        y_torch = torch_mode_m_linear(x, weight, deterministic_verify=True)
    else:
        raise TypeError(f"Unsupported weight type: {type(weight).__name__}")
    max_diff = float((y_triton.to(torch.float32) - y_torch.to(torch.float32)).abs().max().item())
    return (max_diff <= atol), max_diff
