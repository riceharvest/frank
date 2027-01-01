"""Fused Register-Level Triton Quantization Kernels for Frank (CUDA + Intel XPU).

Eliminates intermediate memory traffic, int64 `torch.bucketize` allocations, and repeated
Python-loop kernel launches across all core Frank weight codecs:
  - Mode-N NVFP4 (4/6 + +/-2 ULP UE4M3 ScaleSearch, optional `hessian_diag`, error-only sweep)
  - Mode-N NVFP4 RTN (fast sensitivity scan)
  - Mode-N-INT4 uint4b8 & GateRQ 4-bit PLE (7-alpha MSE clip search + nibble pack)
  - Mode-M MXFP4 (E2M1, G=32, UE8M0 Midmax {-1, 0, +1} + nibble pack)
  - Mode-M MXFP6-E3M2 (6-bit E3M2, G=32, UE8M0 Midmax {-1, 0, +1} + 4->3 byte pack)
  - Signed E4M3FN FP8 per-row quantization directly from BF16/FP16/FP32 (zero FP32 copy!)

Portable across NVIDIA CUDA and Intel XPU (explicit dual-GPU Triton driver selection so
systems with both NVIDIA and Intel GPUs never fail with Triton's "2 active drivers" error).
Falls back cleanly to pure PyTorch on CPU or when Triton is unavailable.
"""
from __future__ import annotations

from typing import Optional, Tuple
import torch

try:
    import triton
    import triton.language as tl

    HAVE_QUANT_TRITON = True
except Exception:  # pragma: no cover
    triton = None
    tl = None
    HAVE_QUANT_TRITON = False

_ACTIVE_DRIVER_TYPE: Optional[str] = None
_DRIVER_INIT_FAILED: set[str] = set()


def _ensure_triton_driver(dev_type: str) -> bool:
    """Ensure Triton's active backend driver matches `dev_type` ('cuda' or 'xpu').

    On multi-vendor GPU hosts (e.g. Intel Arc B70 + NVIDIA RTX 3060), Triton's default
    auto-detection raises `RuntimeError: 2 active drivers`. Selecting the matching driver
    explicitly avoids that error and enables Triton on whichever accelerator the tensor lives on.
    """
    global _ACTIVE_DRIVER_TYPE
    if not HAVE_QUANT_TRITON or dev_type not in ("cuda", "xpu"):
        return False
    if dev_type in _DRIVER_INIT_FAILED:
        return False
    if _ACTIVE_DRIVER_TYPE == dev_type:
        return True
    try:
        if dev_type == "xpu":
            from triton.backends.intel.driver import XPUDriver

            triton.runtime.driver.set_active(XPUDriver())
        elif dev_type == "cuda":
            from triton.backends.nvidia.driver import CudaDriver

            triton.runtime.driver.set_active(CudaDriver())
        _ACTIVE_DRIVER_TYPE = dev_type
        return True
    except Exception:
        # Fallback: maybe single-driver environment already works with default driver
        try:
            _ = triton.runtime.driver.active
            _ACTIVE_DRIVER_TYPE = dev_type
            return True
        except Exception:
            _DRIVER_INIT_FAILED.add(dev_type)
            return False


def quant_triton_available(device: torch.device) -> bool:
    """Return True if fused Triton quantization kernels can run on `device`."""
    if not HAVE_QUANT_TRITON:
        return False
    if device.type not in ("cuda", "xpu"):
        return False
    return _ensure_triton_driver(device.type)


if HAVE_QUANT_TRITON:

    @triton.jit
    def _round_even(x):
        """Portable IEEE-754 round-to-nearest-even (exact for positive and negative floats)."""
        fl = tl.floor(x)
        frac = x - fl
        is_odd = (fl - 2.0 * tl.floor(fl * 0.5)) != 0.0
        return fl + tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), 1.0, 0.0)

    @triton.jit
    def _ue4m3_encode(x):
        """Bit-exact UE4M3 encode [0, 448.0] -> int32 [0..126] (IEEE round-to-nearest-even)."""
        xc = tl.minimum(tl.maximum(x, 0.0), 448.0)
        is_sub = xc < 0.015625  # 2^-6
        sub_code = _round_even(xc * 512.0).to(tl.int32)

        u = tl.cast(xc, tl.uint32, bitcast=True)
        lsb = (u >> 20) & 1
        u_r = u + 0x0007FFFF + lsb
        norm_code = ((u_r - (120 << 23)) >> 20).to(tl.int32)
        norm_code = tl.minimum(tl.maximum(norm_code, 8), 126)
        return tl.where(is_sub, sub_code, norm_code)

    @triton.jit
    def _ue4m3_decode(code):
        """Bit-exact UE4M3 decode int32 [0..126] -> float32 (zero LUT)."""
        exp = code >> 3
        mant = code & 7
        sub_val = mant.to(tl.float32) * (1.0 / 512.0)
        bits = ((exp + 120).to(tl.uint32) << 23) | (mant.to(tl.uint32) << 20)
        norm_val = tl.cast(bits, tl.float32, bitcast=True)
        return tl.where(exp == 0, sub_val, norm_val)

    @triton.jit
    def _ue8m0_decode(code):
        """Bit-exact UE8M0 decode int32 [0..254] -> float32 2^(code - 127) (zero LUT)."""
        bits = code.to(tl.uint32) << 23
        norm_val = tl.cast(bits, tl.float32, bitcast=True)
        # code == 0 -> 2^-127 = 5.877471754111438e-39 (FP32 subnormal)
        return tl.where(code == 0, 5.877471754111438e-39, norm_val)

    @triton.jit
    def _e2m1_val_pos(ax):
        """Bit-exact positive E2M1 quantization value (tie-to-even) in 7 register ops."""
        return (
            tl.where(ax > 0.25, 0.5, 0.0)
            + tl.where(ax >= 0.75, 0.5, 0.0)
            + tl.where(ax > 1.25, 0.5, 0.0)
            + tl.where(ax >= 1.75, 0.5, 0.0)
            + tl.where(ax > 2.5, 1.0, 0.0)
            + tl.where(ax >= 3.5, 1.0, 0.0)
            + tl.where(ax > 5.0, 2.0, 0.0)
        )

    @triton.jit
    def _e2m1_code(x):
        """Bit-exact signed E2M1 4-bit code [0..15] (tie-to-even, -0.0 -> 0)."""
        ax = tl.abs(x)
        mag = (
            (ax > 0.25).to(tl.int32)
            + (ax >= 0.75).to(tl.int32)
            + (ax > 1.25).to(tl.int32)
            + (ax >= 1.75).to(tl.int32)
            + (ax > 2.5).to(tl.int32)
            + (ax >= 3.5).to(tl.int32)
            + (ax > 5.0).to(tl.int32)
        )
        sign = tl.where(x < 0.0, 8, 0)
        return tl.where(mag == 0, 0, sign | mag)

    @triton.jit
    def _e3m2_encode_mag(ax):
        """Bit-exact positive E3M2 magnitude code [0..31] (exp bias=3, 2 mant bits, max=28.0)."""
        xc = tl.minimum(tl.maximum(ax, 0.0), 28.0)
        is_sub = xc < 0.25  # 2^-2
        # Subnormal step = 0.0625 = 1/16; midpoint between 3 (0.1875) and 4 (0.25) is 0.21875 = 3.5/16
        sub_code = _round_even(xc * 16.0).to(tl.int32)

        u = tl.cast(xc, tl.uint32, bitcast=True)
        lsb = (u >> 21) & 1
        u_r = u + 0x000FFFFF + lsb
        norm_code = ((u_r - (124 << 23)) >> 21).to(tl.int32)
        norm_code = tl.minimum(tl.maximum(norm_code, 4), 31)
        return tl.where(is_sub, sub_code, norm_code)

    @triton.jit
    def _e3m2_decode_mag(mag):
        """Bit-exact positive E3M2 decode int32 [0..31] -> float32 (zero LUT)."""
        exp = mag >> 2
        mant = mag & 3
        sub_val = mant.to(tl.float32) * 0.0625
        bits = ((exp + 124).to(tl.uint32) << 23) | (mant.to(tl.uint32) << 21)
        norm_val = tl.cast(bits, tl.float32, bitcast=True)
        return tl.where(exp == 0, sub_val, norm_val)

    # -------------------------------------------------------------------------
    # 1. Mode-N NVFP4 Fused 4/6 + +/-2 ULP ScaleSearch Kernel
    # -------------------------------------------------------------------------
    @triton.jit
    def _nvfp4_quant_kernel(
        W_ptr,
        H_ptr,
        OUT_P_ptr,
        OUT_S_ptr,
        OUT_ERR_ptr,
        s_global,
        total_blocks,
        blocks_per_row,
        HAS_HDIAG: tl.constexpr,
        WRITE_OUT: tl.constexpr,
        WRITE_ERR: tl.constexpr,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        b_mask = b_offs < total_blocks

        p_offs = tl.arange(0, 8)
        base_e = b_offs[:, None].to(tl.int64) * 16 + p_offs[None, :].to(tl.int64) * 2
        mask_2d = b_mask[:, None]

        w_lo = tl.load(W_ptr + base_e, mask=mask_2d, other=0.0).to(tl.float32)
        w_hi = tl.load(W_ptr + base_e + 1, mask=mask_2d, other=0.0).to(tl.float32)

        if HAS_HDIAG:
            col_b = b_offs % blocks_per_row
            h_base = col_b[:, None].to(tl.int64) * 16 + p_offs[None, :].to(tl.int64) * 2
            h_lo = tl.maximum(tl.load(H_ptr + h_base, mask=mask_2d, other=0.0).to(tl.float32), 0.0)
            h_hi = tl.maximum(tl.load(H_ptr + h_base + 1, mask=mask_2d, other=0.0).to(tl.float32), 0.0)
        else:
            h_lo = 1.0
            h_hi = 1.0

        ax_lo = tl.abs(w_lo)
        ax_hi = tl.abs(w_hi)
        amax = tl.maximum(tl.max(ax_lo, axis=1), tl.max(ax_hi, axis=1))
        nonzero = amax > 0.0

        best_err = tl.full([B_PER_PROG], float("inf"), dtype=tl.float32)
        best_code = tl.zeros([B_PER_PROG], dtype=tl.int32)
        has_best = tl.zeros([B_PER_PROG], dtype=tl.int1)

        for t_idx in tl.static_range(2):
            tau = 4.0 if t_idx == 0 else 6.0
            raw_sc = amax / (tau * s_global)
            base_c = _ue4m3_encode(raw_sc)
            base_c = tl.where(nonzero & (base_c == 0), 1, base_c)
            for d_idx in tl.static_range(5):
                delta = d_idx - 2
                min_c = tl.where((base_c == 0) & (delta == 0), 0, 1)
                cand_c = tl.minimum(tl.maximum(base_c + delta, min_c), 126)
                cand_c = tl.where(nonzero, cand_c, 0)
                cand_s = _ue4m3_decode(cand_c) * s_global
                safe_s = tl.where(cand_s > 0.0, cand_s, 1.0)[:, None]
                cs_2d = cand_s[:, None]

                q_lo = _e2m1_val_pos(ax_lo / safe_s) * cs_2d
                q_hi = _e2m1_val_pos(ax_hi / safe_s) * cs_2d
                d_lo = ax_lo - q_lo
                d_hi = ax_hi - q_hi
                if HAS_HDIAG:
                    err = tl.sum(d_lo * d_lo * h_lo + d_hi * d_hi * h_hi, axis=1)
                else:
                    err = tl.sum(d_lo * d_lo + d_hi * d_hi, axis=1)

                imp = (err < best_err) | (~has_best)
                best_err = tl.where(imp, err, best_err)
                best_code = tl.where(imp, cand_c, best_code)
                has_best = has_best | imp

        if WRITE_ERR:
            tl.store(OUT_ERR_ptr + b_offs.to(tl.int64), best_err, mask=b_mask)

        if WRITE_OUT:
            best_s = _ue4m3_decode(best_code) * s_global
            safe_best = tl.where(best_s > 0.0, best_s, 1.0)[:, None]
            c_lo = tl.where(nonzero[:, None], _e2m1_code(w_lo / safe_best), 0)
            c_hi = tl.where(nonzero[:, None], _e2m1_code(w_hi / safe_best), 0)
            packed = (c_lo | (c_hi << 4)).to(tl.uint8)

            out_p_offs = b_offs[:, None].to(tl.int64) * 8 + p_offs[None, :].to(tl.int64)
            tl.store(OUT_P_ptr + out_p_offs, packed, mask=mask_2d)
            tl.store(OUT_S_ptr + b_offs.to(tl.int64), best_code.to(tl.uint8), mask=b_mask)

    # -------------------------------------------------------------------------
    # 1b. Fast NVFP4 RTN Error Kernel (for O(ms) layer sensitivity ranking)
    # -------------------------------------------------------------------------
    @triton.jit
    def _nvfp4_rtn_err_kernel(
        W_ptr,
        OUT_ERR_ptr,
        s_global,
        total_blocks,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        b_mask = b_offs < total_blocks
        p_offs = tl.arange(0, 8)
        base_e = b_offs[:, None].to(tl.int64) * 16 + p_offs[None, :].to(tl.int64) * 2
        mask_2d = b_mask[:, None]

        ax_lo = tl.abs(tl.load(W_ptr + base_e, mask=mask_2d, other=0.0).to(tl.float32))
        ax_hi = tl.abs(tl.load(W_ptr + base_e + 1, mask=mask_2d, other=0.0).to(tl.float32))
        amax = tl.maximum(tl.max(ax_lo, axis=1), tl.max(ax_hi, axis=1))
        nonzero = amax > 0.0

        sc = _ue4m3_encode(amax / (6.0 * s_global))
        sc = tl.where(nonzero & (sc == 0), 1, sc)
        sc = tl.where(nonzero, sc, 0)
        sf = _ue4m3_decode(sc) * s_global
        safe_s = tl.where(sf > 0.0, sf, 1.0)[:, None]
        sf_2d = sf[:, None]

        d_lo = ax_lo - _e2m1_val_pos(ax_lo / safe_s) * sf_2d
        d_hi = ax_hi - _e2m1_val_pos(ax_hi / safe_s) * sf_2d
        err = tl.sum(d_lo * d_lo + d_hi * d_hi, axis=1)
        tl.store(OUT_ERR_ptr + b_offs.to(tl.int64), err, mask=b_mask)

    # -------------------------------------------------------------------------
    # 2. Mode-N-INT4 uint4b8 & GateRQ 4-bit PLE Fused 7-Alpha Clip Kernel
    # -------------------------------------------------------------------------
    @triton.jit
    def _int4_uint4b8_quant_kernel(
        W_ptr,
        H_ptr,
        OUT_P_ptr,
        OUT_S_ptr,
        total_groups,
        groups_per_row,
        HAS_HDIAG: tl.constexpr,
        G_HALF: tl.constexpr,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        g_mask = g_offs < total_groups

        p_offs = tl.arange(0, G_HALF)
        base_e = g_offs[:, None].to(tl.int64) * (2 * G_HALF) + p_offs[None, :].to(tl.int64) * 2
        mask_2d = g_mask[:, None]

        w_lo = tl.load(W_ptr + base_e, mask=mask_2d, other=0.0).to(tl.float32)
        w_hi = tl.load(W_ptr + base_e + 1, mask=mask_2d, other=0.0).to(tl.float32)

        if HAS_HDIAG:
            col_g = g_offs % groups_per_row
            h_base = col_g[:, None].to(tl.int64) * (2 * G_HALF) + p_offs[None, :].to(tl.int64) * 2
            h_lo = tl.maximum(tl.load(H_ptr + h_base, mask=mask_2d, other=0.0).to(tl.float32), 0.0)
            h_hi = tl.maximum(tl.load(H_ptr + h_base + 1, mask=mask_2d, other=0.0).to(tl.float32), 0.0)
        else:
            h_lo = 1.0
            h_hi = 1.0

        amax = tl.maximum(tl.max(tl.abs(w_lo), axis=1), tl.max(tl.abs(w_hi), axis=1))
        nonzero = amax > 0.0
        fp16_tiny = 6.103515625e-05  # 2^-14

        best_err = tl.full([B_PER_PROG], float("inf"), dtype=tl.float32)
        best_sf = tl.zeros([B_PER_PROG], dtype=tl.float32)
        has_best = tl.zeros([B_PER_PROG], dtype=tl.int1)

        # Exact default clip_alphas = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)
        for a_idx in tl.static_range(7):
            alpha = 0.70 + 0.05 * a_idx
            s_raw = tl.minimum(tl.maximum(amax * alpha / 7.0, 0.0), 65504.0)
            s_f = s_raw.to(tl.float16).to(tl.float32)
            s_f = tl.where(nonzero & (s_f == 0.0), fp16_tiny, s_f)
            safe_s = tl.where(s_f > 0.0, s_f, 1.0)[:, None]
            sf_2d = s_f[:, None]

            q_lo = tl.minimum(tl.maximum(_round_even(w_lo / safe_s), -8.0), 7.0)
            q_hi = tl.minimum(tl.maximum(_round_even(w_hi / safe_s), -8.0), 7.0)
            q_lo = tl.where(nonzero[:, None], q_lo, 0.0)
            q_hi = tl.where(nonzero[:, None], q_hi, 0.0)

            d_lo = w_lo - q_lo * sf_2d
            d_hi = w_hi - q_hi * sf_2d
            if HAS_HDIAG:
                err = tl.sum(d_lo * d_lo * h_lo + d_hi * d_hi * h_hi, axis=1)
            else:
                err = tl.sum(d_lo * d_lo + d_hi * d_hi, axis=1)

            imp = (err < best_err) | (~has_best)
            best_err = tl.where(imp, err, best_err)
            best_sf = tl.where(imp, s_f, best_sf)
            has_best = has_best | imp

        safe_best = tl.where(best_sf > 0.0, best_sf, 1.0)[:, None]
        q_lo = tl.minimum(tl.maximum(_round_even(w_lo / safe_best), -8.0), 7.0)
        q_hi = tl.minimum(tl.maximum(_round_even(w_hi / safe_best), -8.0), 7.0)
        u_lo = tl.where(nonzero[:, None], (q_lo + 8.0).to(tl.int32), 8)
        u_hi = tl.where(nonzero[:, None], (q_hi + 8.0).to(tl.int32), 8)
        packed = (u_lo | (u_hi << 4)).to(tl.uint8)

        out_p_offs = g_offs[:, None].to(tl.int64) * G_HALF + p_offs[None, :].to(tl.int64)
        tl.store(OUT_P_ptr + out_p_offs, packed, mask=mask_2d)
        tl.store(OUT_S_ptr + g_offs.to(tl.int64), best_sf.to(tl.float16), mask=g_mask)

    # -------------------------------------------------------------------------
    # 3. Mode-M MXFP4 Fused Midmax {-1, 0, +1} + Nibble Pack Kernel (G=32)
    # -------------------------------------------------------------------------
    @triton.jit
    def _mxfp4_quant_kernel(
        W_ptr,
        OUT_P_ptr,
        OUT_S_ptr,
        OUT_ERR_ptr,
        cmid_val,
        total_blocks,
        WRITE_OUT: tl.constexpr,
        WRITE_ERR: tl.constexpr,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        b_mask = b_offs < total_blocks

        p_offs = tl.arange(0, 16)
        base_e = b_offs[:, None].to(tl.int64) * 32 + p_offs[None, :].to(tl.int64) * 2
        mask_2d = b_mask[:, None]

        w_lo = tl.load(W_ptr + base_e, mask=mask_2d, other=0.0).to(tl.float32)
        w_hi = tl.load(W_ptr + base_e + 1, mask=mask_2d, other=0.0).to(tl.float32)

        ax_lo = tl.abs(w_lo)
        ax_hi = tl.abs(w_hi)
        amax = tl.maximum(tl.max(ax_lo, axis=1), tl.max(ax_hi, axis=1))
        nonzero = amax > 0.0
        safe_amax = tl.where(nonzero, amax, 1.0)
        e0 = tl.ceil(tl.log2(safe_amax / cmid_val)).to(tl.int32)

        best_err = tl.full([B_PER_PROG], float("inf"), dtype=tl.float32)
        best_code = tl.zeros([B_PER_PROG], dtype=tl.int32)
        has_best = tl.zeros([B_PER_PROG], dtype=tl.int1)

        for d_idx in tl.static_range(3):
            delta = d_idx - 1
            cand_c = tl.minimum(tl.maximum(e0 + delta + 127, 0), 254)
            cand_c = tl.where(nonzero, cand_c, 0)
            cand_s = _ue8m0_decode(cand_c)
            safe_s = tl.where(nonzero, cand_s, 1.0)[:, None]
            cs_2d = cand_s[:, None]

            q_lo = _e2m1_val_pos(ax_lo / safe_s) * cs_2d
            q_hi = _e2m1_val_pos(ax_hi / safe_s) * cs_2d
            d_lo = ax_lo - q_lo
            d_hi = ax_hi - q_hi
            err = tl.sum(d_lo * d_lo + d_hi * d_hi, axis=1)

            imp = (err < best_err) | (~has_best)
            best_err = tl.where(imp, err, best_err)
            best_code = tl.where(imp, cand_c, best_code)
            has_best = has_best | imp

        if WRITE_ERR:
            tl.store(OUT_ERR_ptr + b_offs.to(tl.int64), best_err, mask=b_mask)

        if WRITE_OUT:
            best_s = _ue8m0_decode(best_code)
            safe_best = tl.where(nonzero, best_s, 1.0)[:, None]
            c_lo = tl.where(nonzero[:, None], _e2m1_code(w_lo / safe_best), 0)
            c_hi = tl.where(nonzero[:, None], _e2m1_code(w_hi / safe_best), 0)
            packed = (c_lo | (c_hi << 4)).to(tl.uint8)

            out_p_offs = b_offs[:, None].to(tl.int64) * 16 + p_offs[None, :].to(tl.int64)
            tl.store(OUT_P_ptr + out_p_offs, packed, mask=mask_2d)
            tl.store(OUT_S_ptr + b_offs.to(tl.int64), best_code.to(tl.uint8), mask=b_mask)

    # -------------------------------------------------------------------------
    # 4. Mode-M MXFP6-E3M2 Fused Midmax {-1, 0, +1} + 6-Bit Pack Kernel (G=32)
    # -------------------------------------------------------------------------
    @triton.jit
    def _mxfp6_quant_kernel(
        W_ptr,
        OUT_P_ptr,
        OUT_S_ptr,
        OUT_ERR_ptr,
        cmid_val,
        total_blocks,
        WRITE_OUT: tl.constexpr,
        WRITE_ERR: tl.constexpr,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        b_mask = b_offs < total_blocks

        # 8 quads of 4 elements = 32 elements -> 8 triples of 3 packed bytes = 24 bytes
        q_offs = tl.arange(0, 8)
        base_q = b_offs[:, None].to(tl.int64) * 32 + q_offs[None, :].to(tl.int64) * 4
        mask_2d = b_mask[:, None]

        w0 = tl.load(W_ptr + base_q + 0, mask=mask_2d, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + base_q + 1, mask=mask_2d, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + base_q + 2, mask=mask_2d, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + base_q + 3, mask=mask_2d, other=0.0).to(tl.float32)

        ax0 = tl.abs(w0)
        ax1 = tl.abs(w1)
        ax2 = tl.abs(w2)
        ax3 = tl.abs(w3)
        amax = tl.maximum(
            tl.maximum(tl.max(ax0, axis=1), tl.max(ax1, axis=1)),
            tl.maximum(tl.max(ax2, axis=1), tl.max(ax3, axis=1)),
        )
        nonzero = amax > 0.0
        safe_amax = tl.where(nonzero, amax, 1.0)
        e0 = tl.ceil(tl.log2(safe_amax / cmid_val)).to(tl.int32)

        best_err = tl.full([B_PER_PROG], float("inf"), dtype=tl.float32)
        best_code = tl.zeros([B_PER_PROG], dtype=tl.int32)
        has_best = tl.zeros([B_PER_PROG], dtype=tl.int1)

        for d_idx in tl.static_range(3):
            delta = d_idx - 1
            cand_c = tl.minimum(tl.maximum(e0 + delta + 127, 0), 254)
            cand_c = tl.where(nonzero, cand_c, 0)
            cand_s = _ue8m0_decode(cand_c)
            safe_s = tl.where(nonzero, cand_s, 1.0)[:, None]
            cs_2d = cand_s[:, None]

            d0 = ax0 - _e3m2_decode_mag(_e3m2_encode_mag(ax0 / safe_s)) * cs_2d
            d1 = ax1 - _e3m2_decode_mag(_e3m2_encode_mag(ax1 / safe_s)) * cs_2d
            d2 = ax2 - _e3m2_decode_mag(_e3m2_encode_mag(ax2 / safe_s)) * cs_2d
            d3 = ax3 - _e3m2_decode_mag(_e3m2_encode_mag(ax3 / safe_s)) * cs_2d
            err = tl.sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3, axis=1)

            imp = (err < best_err) | (~has_best)
            best_err = tl.where(imp, err, best_err)
            best_code = tl.where(imp, cand_c, best_code)
            has_best = has_best | imp

        if WRITE_ERR:
            tl.store(OUT_ERR_ptr + b_offs.to(tl.int64), best_err, mask=b_mask)

        if WRITE_OUT:
            best_s = _ue8m0_decode(best_code)
            safe_best = tl.where(nonzero, best_s, 1.0)[:, None]
            nz_2d = nonzero[:, None]

            m0 = tl.where(nz_2d, _e3m2_encode_mag(ax0 / safe_best), 0)
            m1 = tl.where(nz_2d, _e3m2_encode_mag(ax1 / safe_best), 0)
            m2 = tl.where(nz_2d, _e3m2_encode_mag(ax2 / safe_best), 0)
            m3 = tl.where(nz_2d, _e3m2_encode_mag(ax3 / safe_best), 0)

            c0 = tl.where(m0 == 0, 0, m0 | tl.where(w0 < 0.0, 32, 0))
            c1 = tl.where(m1 == 0, 0, m1 | tl.where(w1 < 0.0, 32, 0))
            c2 = tl.where(m2 == 0, 0, m2 | tl.where(w2 < 0.0, 32, 0))
            c3 = tl.where(m3 == 0, 0, m3 | tl.where(w3 < 0.0, 32, 0))

            b0 = (c0 | ((c1 & 3) << 6)).to(tl.uint8)
            b1 = ((c1 >> 2) | ((c2 & 15) << 4)).to(tl.uint8)
            b2 = ((c2 >> 4) | (c3 << 2)).to(tl.uint8)

            out_q = b_offs[:, None].to(tl.int64) * 24 + q_offs[None, :].to(tl.int64) * 3
            tl.store(OUT_P_ptr + out_q + 0, b0, mask=mask_2d)
            tl.store(OUT_P_ptr + out_q + 1, b1, mask=mask_2d)
            tl.store(OUT_P_ptr + out_q + 2, b2, mask=mask_2d)
            tl.store(OUT_S_ptr + b_offs.to(tl.int64), best_code.to(tl.uint8), mask=b_mask)

    # -------------------------------------------------------------------------
    # 5. Fused Signed E4M3FN FP8 Per-Row Quantization Directly From BF16/FP16/FP32
    #    1-pass fully parallel 2D-tiled kernel given precomputed row_amax (100% coalesced!)
    # -------------------------------------------------------------------------
    @triton.jit
    def _fp8_row_quant_apply_kernel(
        W_ptr,
        AMAX_ptr,
        OUT_P_ptr,
        OUT_S_ptr,
        N,
        K,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0)
        k_tile = tl.program_id(1)
        if row >= N:
            return
        row_amax = tl.load(AMAX_ptr + row.to(tl.int64)).to(tl.float32)
        nonzero = row_amax > 0.0
        row_scale = tl.where(nonzero, row_amax / 448.0, 0.0)
        if k_tile == 0:
            tl.store(OUT_S_ptr + row.to(tl.int64), row_scale)
        safe_scale = tl.where(nonzero, row_scale, 1.0)
        k_offs = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = k_offs < K
        base = row.to(tl.int64) * K + k_offs.to(tl.int64)
        w_tile = tl.load(W_ptr + base, mask=k_mask, other=0.0).to(tl.float32)
        scaled = w_tile / safe_scale
        mag = _ue4m3_encode(tl.abs(scaled))
        sign = tl.where(scaled < 0.0, 128, 0)
        code = tl.where(nonzero & (mag != 0), sign | mag, 0).to(tl.uint8)
        tl.store(OUT_P_ptr + base, code, mask=k_mask)

    # -------------------------------------------------------------------------
    # 6. Fused E2M1 / E4M3FN Source Dequantization Kernels (MXFP4 & ModelOpt NVFP4)
    #    Transfers compact uint8 payloads to GPU and unpacks in registers at HBM BW.
    # -------------------------------------------------------------------------
    @triton.jit
    def _e2m1_decode_code(code):
        """Bit-exact signed E2M1 4-bit code [0..15] -> float32 (zero LUT)."""
        mag = code & 7
        val = (
            tl.where(mag == 1, 0.5, 0.0)
            + tl.where(mag == 2, 1.0, 0.0)
            + tl.where(mag == 3, 1.5, 0.0)
            + tl.where(mag == 4, 2.0, 0.0)
            + tl.where(mag == 5, 3.0, 0.0)
            + tl.where(mag == 6, 4.0, 0.0)
            + tl.where(mag == 7, 6.0, 0.0)
        )
        return tl.where((code & 8) != 0, -val, val)

    @triton.jit
    def _e4m3fn_decode_u8(code):
        """Bit-exact signed FP8 E4M3FN uint8 -> float32 (zero LUT)."""
        sign_bit = (code & 128).to(tl.uint32) << 24
        mag = code & 127
        exp = mag >> 3
        mant = mag & 7
        sub_val = mant.to(tl.float32) * (1.0 / 512.0)
        norm_bits = sign_bit | ((exp + 120).to(tl.uint32) << 23) | (mant.to(tl.uint32) << 20)
        norm_val = tl.cast(norm_bits, tl.float32, bitcast=True)
        signed_sub = tl.where((code & 128) != 0, -sub_val, sub_val)
        return tl.where(exp == 0, signed_sub, norm_val)

    @triton.jit
    def _dequant_mxfp4_kernel(
        W_U8_ptr,
        SC_U8_ptr,
        OUT_ptr,
        total_blocks,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        b_mask = b_offs < total_blocks

        sc_u8 = tl.load(SC_U8_ptr + b_offs.to(tl.int64), mask=b_mask, other=127).to(tl.int32)
        sc = _ue8m0_decode(sc_u8)[:, None]

        p_offs = tl.arange(0, 16)
        in_idx = b_offs[:, None].to(tl.int64) * 16 + p_offs[None, :].to(tl.int64)
        mask_2d = b_mask[:, None]
        packed = tl.load(W_U8_ptr + in_idx, mask=mask_2d, other=0).to(tl.int32)

        lo = _e2m1_decode_code(packed & 0xF) * sc
        hi = _e2m1_decode_code((packed >> 4) & 0xF) * sc

        out_base = b_offs[:, None].to(tl.int64) * 32 + p_offs[None, :].to(tl.int64) * 2
        tl.store(OUT_ptr + out_base, lo, mask=mask_2d)
        tl.store(OUT_ptr + out_base + 1, hi, mask=mask_2d)

    @triton.jit
    def _dequant_nvfp4_modelopt_kernel(
        W_U8_ptr,
        SC_U8_ptr,
        OUTER_ptr,
        OUT_ptr,
        total_blocks,
        blocks_per_outer,
        OUTER_SCALAR: tl.constexpr,
        B_PER_PROG: tl.constexpr,
    ):
        pid = tl.program_id(0)
        b_offs = pid * B_PER_PROG + tl.arange(0, B_PER_PROG)
        b_mask = b_offs < total_blocks

        sc_u8 = tl.load(SC_U8_ptr + b_offs.to(tl.int64), mask=b_mask, other=0).to(tl.int32)
        sc_micro = _e4m3fn_decode_u8(sc_u8)
        if OUTER_SCALAR:
            outer_val = tl.load(OUTER_ptr).to(tl.float32)
            sc = (sc_micro * outer_val)[:, None]
        else:
            outer_idx = b_offs.to(tl.int64) // blocks_per_outer
            outer_val = tl.load(OUTER_ptr + outer_idx, mask=b_mask, other=1.0).to(tl.float32)
            sc = (sc_micro * outer_val)[:, None]

        p_offs = tl.arange(0, 8)
        in_idx = b_offs[:, None].to(tl.int64) * 8 + p_offs[None, :].to(tl.int64)
        mask_2d = b_mask[:, None]
        packed = tl.load(W_U8_ptr + in_idx, mask=mask_2d, other=0).to(tl.int32)

        lo = _e2m1_decode_code(packed & 0xF) * sc
        hi = _e2m1_decode_code((packed >> 4) & 0xF) * sc

        out_base = b_offs[:, None].to(tl.int64) * 16 + p_offs[None, :].to(tl.int64) * 2
        tl.store(OUT_ptr + out_base, lo, mask=mask_2d)
        tl.store(OUT_ptr + out_base + 1, hi, mask=mask_2d)

    # -------------------------------------------------------------------------
    # 7. Fused Register-Level Mode-C 0x3600 Quantize + Mixed-Radix Bit-Pack
    #    ONE universal kernel for all 16 n16 widths (fast <0.5s JIT compile!).
    #    Directly reads BF16/FP16/FP32 and writes 4 KiB-aligned slab_payload!
    # -------------------------------------------------------------------------
    @triton.jit
    def _horner_code_dyn(wn, MID_ptr, r_minus_1):
        """Bit-exact `torch.bucketize(wn, mid_R, right=False)` with dynamic radix (<=12)."""
        code = tl.zeros_like(wn).to(tl.int32)
        for m in range(0, r_minus_1):
            mid_v = tl.load(MID_ptr + m)
            code += (wn > mid_v).to(tl.int32)
        return code

    @triton.jit
    def _mode_c_pack_8words_kernel(
        W_ptr,
        RS_ptr,
        MID_HI_ptr,
        MID_LO_ptr,
        OUT_SLAB_ptr,
        N,
        K,
        SLAB_STRIDE,
        UNPADDED_BYTES,
        n8,
        r_hi,
        r_lo,
        k_hi,
        G_PER_PROG: tl.constexpr,
    ):
        e = tl.program_id(1).to(tl.int64)
        g_offs = tl.program_id(0) * G_PER_PROG + tl.arange(0, G_PER_PROG)
        words_per_row = K // 8
        num_words = N * words_per_row
        num_groups = (num_words + 7) // 8
        g_mask = g_offs < num_groups

        e_w_base = e * N * K
        e_rs_base = e * N
        e_slab_base = e * SLAB_STRIDE
        g8 = g_offs * 8

        bit_buf = tl.zeros((G_PER_PROG,), dtype=tl.uint64)
        bit_cnt = 0
        out_byte_off = g_offs.to(tl.int64) * n8
        r_hi_m1 = r_hi - 1
        r_lo_m1 = r_lo - 1
        r_hi_u = r_hi.to(tl.uint32)
        r_lo_u = r_lo.to(tl.uint32)

        for wi in range(0, 8):
            word_idx = g8 + wi
            valid = g_mask & (word_idx < num_words)
            safe_wi = tl.where(valid, word_idx, 0)
            row = safe_wi // words_per_row
            tile = safe_wi - row * words_per_row

            rs_f = tl.load(RS_ptr + e_rs_base + row.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
            nz = valid & (rs_f > 0.0)
            safe_rs = tl.where(nz, rs_f, 1.0)
            w_base = e_w_base + (row.to(tl.int64) * words_per_row + tile.to(tl.int64)) * 8

            acc = tl.zeros((G_PER_PROG,), dtype=tl.uint32)
            for lane_rev in range(0, 8):
                lane = 7 - lane_rev
                wv = tl.load(W_ptr + w_base + lane, mask=nz, other=0.0).to(tl.float32)
                wn = tl.minimum(tl.maximum(tl.div_rn(wv, safe_rs), -1.0), 1.0)
                if lane < k_hi:
                    c = _horner_code_dyn(wn, MID_HI_ptr, r_hi_m1)
                    acc = acc * r_hi_u + tl.where(nz, c, 0).to(tl.uint32)
                else:
                    c = _horner_code_dyn(wn, MID_LO_ptr, r_lo_m1)
                    acc = acc * r_lo_u + tl.where(nz, c, 0).to(tl.uint32)

            w_val = tl.where(nz, acc, tl.cast(0, tl.uint32)).to(tl.uint64)
            bit_buf = bit_buf | (w_val << bit_cnt)
            bit_cnt += n8

            # Flush all complete bytes (at most 4 bytes per word since n8 <= 28 -> bit_cnt <= 35)
            for _ in tl.static_range(0, 4):
                if bit_cnt >= 8:
                    byte_v = (bit_buf & 0xFF).to(tl.uint8)
                    b_mask = g_mask & (out_byte_off < UNPADDED_BYTES)
                    tl.store(OUT_SLAB_ptr + e_slab_base + out_byte_off, byte_v, mask=b_mask)
                    bit_buf = bit_buf >> 8
                    bit_cnt -= 8
                    out_byte_off += 1

    # -------------------------------------------------------------------------
    # 8. Fused Mode-C Per-Row Multi-Clip Search Kernel (with optional H_diag)
    #    ONE universal kernel for all 16 n16 widths; evaluates up to 4 clips in 1 pass!
    # -------------------------------------------------------------------------
    @triton.jit
    def _mode_c_clip_search_kernel(
        W_ptr,          # [R_total, K] BF16/FP16/FP32
        AMAX_ptr,       # [R_total] float32 row amax
        H_ptr,          # [K] float32 (or dummy)
        MID_HI_ptr,     # [R_HI - 1] float32
        LEV_HI_ptr,     # [R_HI] float32
        MID_LO_ptr,     # [R_LO - 1] float32
        LEV_LO_ptr,     # [R_LO] float32
        CLIP0,
        CLIP1,
        CLIP2,
        CLIP3,
        OUT_RS_ptr,     # [R_total] float16 winning row scale
        OUT_BEST_ERR_ptr,  # [R_total] float32 winning row mean error
        OUT_RTN_ERR_ptr,   # [R_total] float32 clip=1.0 row mean error
        OUT_BEST_CLIP_ptr, # [R_total] float32 winning clip factor
        R_total,
        K,
        r_hi,
        r_lo,
        k_hi,
        N_CLIPS: tl.constexpr,
        HAS_HDIAG: tl.constexpr,
        BLOCK_TILES: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= R_total:
            return
        amax = tl.load(AMAX_ptr + row).to(tl.float32)
        if amax <= 0.0:
            tl.store(OUT_RS_ptr + row, tl.cast(0.0, tl.float16))
            tl.store(OUT_BEST_ERR_ptr + row, 0.0)
            tl.store(OUT_RTN_ERR_ptr + row, 0.0)
            tl.store(OUT_BEST_CLIP_ptr + row, 1.0)
            return

        fp16_max = 65504.0
        fp16_tiny = 6.103515625e-05

        s0 = tl.cast(tl.minimum(tl.maximum(amax * CLIP0, 0.0), fp16_max), tl.float16).to(tl.float32)
        s0 = tl.where(s0 == 0.0, fp16_tiny, s0)
        s1 = tl.cast(tl.minimum(tl.maximum(amax * CLIP1, 0.0), fp16_max), tl.float16).to(tl.float32)
        s1 = tl.where(s1 == 0.0, fp16_tiny, s1)
        s2 = tl.cast(tl.minimum(tl.maximum(amax * CLIP2, 0.0), fp16_max), tl.float16).to(tl.float32)
        s2 = tl.where(s2 == 0.0, fp16_tiny, s2)
        s3 = tl.cast(tl.minimum(tl.maximum(amax * CLIP3, 0.0), fp16_max), tl.float16).to(tl.float32)
        s3 = tl.where(s3 == 0.0, fp16_tiny, s3)

        err0 = 0.0
        err1 = 0.0
        err2 = 0.0
        err3 = 0.0

        row_base = row * K
        num_tiles = K // 8
        t_offs = tl.arange(0, BLOCK_TILES)
        r_hi_m1 = r_hi - 1
        r_lo_m1 = r_lo - 1

        for t0 in range(0, num_tiles, BLOCK_TILES):
            t_idx = t0 + t_offs
            t_mask = t_idx < num_tiles
            base_k = t_idx.to(tl.int64) * 8

            for lane in range(0, 8):
                k_pos = base_k + lane
                wv = tl.load(W_ptr + row_base + k_pos, mask=t_mask, other=0.0).to(tl.float32)
                if HAS_HDIAG:
                    hv = tl.load(H_ptr + k_pos, mask=t_mask, other=0.0).to(tl.float32)
                else:
                    hv = 1.0

                is_hi = lane < k_hi
                mid_p = MID_HI_ptr if is_hi else MID_LO_ptr
                lev_p = LEV_HI_ptr if is_hi else LEV_LO_ptr
                rm1 = r_hi_m1 if is_hi else r_lo_m1

                c0 = _horner_code_dyn(tl.minimum(tl.maximum(tl.div_rn(wv, s0), -1.0), 1.0), mid_p, rm1)
                d0 = tl.where(t_mask, wv - tl.load(lev_p + c0) * s0, 0.0)
                err0 += tl.sum(d0 * d0 * hv, axis=0)

                if N_CLIPS >= 2:
                    c1 = _horner_code_dyn(tl.minimum(tl.maximum(tl.div_rn(wv, s1), -1.0), 1.0), mid_p, rm1)
                    d1 = tl.where(t_mask, wv - tl.load(lev_p + c1) * s1, 0.0)
                    err1 += tl.sum(d1 * d1 * hv, axis=0)

                if N_CLIPS >= 3:
                    c2 = _horner_code_dyn(tl.minimum(tl.maximum(tl.div_rn(wv, s2), -1.0), 1.0), mid_p, rm1)
                    d2 = tl.where(t_mask, wv - tl.load(lev_p + c2) * s2, 0.0)
                    err2 += tl.sum(d2 * d2 * hv, axis=0)

                if N_CLIPS >= 4:
                    c3 = _horner_code_dyn(tl.minimum(tl.maximum(tl.div_rn(wv, s3), -1.0), 1.0), mid_p, rm1)
                    d3 = tl.where(t_mask, wv - tl.load(lev_p + c3) * s3, 0.0)
                    err3 += tl.sum(d3 * d3 * hv, axis=0)

        inv_k = 1.0 / tl.cast(K, tl.float32)
        m0 = err0 * inv_k
        best_m = m0
        best_s = s0
        best_c = CLIP0

        if N_CLIPS >= 2:
            m1 = err1 * inv_k
            imp1 = m1 < best_m
            best_m = tl.where(imp1, m1, best_m)
            best_s = tl.where(imp1, s1, best_s)
            best_c = tl.where(imp1, CLIP1, best_c)

        if N_CLIPS >= 3:
            m2 = err2 * inv_k
            imp2 = m2 < best_m
            best_m = tl.where(imp2, m2, best_m)
            best_s = tl.where(imp2, s2, best_s)
            best_c = tl.where(imp2, CLIP2, best_c)

        if N_CLIPS >= 4:
            m3 = err3 * inv_k
            imp3 = m3 < best_m
            best_m = tl.where(imp3, m3, best_m)
            best_s = tl.where(imp3, s3, best_s)
            best_c = tl.where(imp3, CLIP3, best_c)

        tl.store(OUT_RS_ptr + row, tl.cast(best_s, tl.float16))
        tl.store(OUT_BEST_ERR_ptr + row, best_m)
        tl.store(OUT_RTN_ERR_ptr + row, m0)
        tl.store(OUT_BEST_CLIP_ptr + row, best_c)

    # -------------------------------------------------------------------------
    # 9. Fused Register-Level Mode-C 0x3600 Unpack + Horner Dequant Kernel
    #    ONE universal kernel for all 16 n16 widths -> directly writes float32/bf16!
    # -------------------------------------------------------------------------
    @triton.jit
    def _mode_c_dequant_kernel(
        SLAB_ptr,       # [E, SLAB_STRIDE] uint8
        RS_ptr,         # [E, N] float16
        LEV_HI_ptr,     # [R_HI] float32
        LEV_LO_ptr,     # [R_LO] float32
        OUT_ptr,        # [E, N, K] float32/bf16
        N,
        K,
        SLAB_STRIDE,
        UNPADDED_BYTES,
        n8,
        r_hi,
        r_lo,
        k_hi,
        W_PER_PROG: tl.constexpr,
    ):
        e = tl.program_id(1).to(tl.int64)
        w_offs = tl.program_id(0) * W_PER_PROG + tl.arange(0, W_PER_PROG)
        words_per_row = K // 8
        num_words = N * words_per_row
        w_mask = w_offs < num_words
        safe_wi = tl.where(w_mask, w_offs, 0)

        # Unpack n8-bit word from packed uint8 stream using exact bit position
        bit_off = safe_wi.to(tl.int64) * n8
        byte_start = bit_off >> 3
        bit_shift = (bit_off & 7).to(tl.uint32)
        e_slab_base = e * SLAB_STRIDE

        # Read up to 5 bytes (since bit_shift <= 7 and n8 <= 28 -> bit_shift + n8 <= 35 <= 40 bits)
        b0 = tl.load(SLAB_ptr + e_slab_base + byte_start + 0, mask=w_mask & (byte_start + 0 < UNPADDED_BYTES), other=0).to(tl.uint64)
        b1 = tl.load(SLAB_ptr + e_slab_base + byte_start + 1, mask=w_mask & (byte_start + 1 < UNPADDED_BYTES), other=0).to(tl.uint64)
        b2 = tl.load(SLAB_ptr + e_slab_base + byte_start + 2, mask=w_mask & (byte_start + 2 < UNPADDED_BYTES), other=0).to(tl.uint64)
        b3 = tl.load(SLAB_ptr + e_slab_base + byte_start + 3, mask=w_mask & (byte_start + 3 < UNPADDED_BYTES), other=0).to(tl.uint64)
        b4 = tl.load(SLAB_ptr + e_slab_base + byte_start + 4, mask=w_mask & (byte_start + 4 < UNPADDED_BYTES), other=0).to(tl.uint64)

        raw64 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24) | (b4 << 32)
        mask_n8 = (tl.cast(1, tl.uint64) << n8) - tl.cast(1, tl.uint64)
        rem = ((raw64 >> bit_shift.to(tl.uint64)) & mask_n8).to(tl.uint32)

        row = safe_wi // words_per_row
        tile = safe_wi - row * words_per_row
        rs_f = tl.load(RS_ptr + e * N + row.to(tl.int64), mask=w_mask, other=0.0).to(tl.float32)
        out_base = e * N * K + (row.to(tl.int64) * words_per_row + tile.to(tl.int64)) * 8
        r_hi_u = r_hi.to(tl.uint32)
        r_lo_u = r_lo.to(tl.uint32)

        for lane in range(0, 8):
            if lane < k_hi:
                q = rem // r_hi_u
                code = (rem - q * r_hi_u).to(tl.int32)
                rem = q
                val = tl.load(LEV_HI_ptr + code) * rs_f
            else:
                q = rem // r_lo_u
                code = (rem - q * r_lo_u).to(tl.int32)
                rem = q
                val = tl.load(LEV_LO_ptr + code) * rs_f
            tl.store(OUT_ptr + out_base + lane, val, mask=w_mask)

    @triton.jit
    def _mode_c_rtn_words_dequant_kernel(
        W_ptr,
        RS_ptr,
        MID_HI_ptr,
        MID_LO_ptr,
        LEV_HI_ptr,
        LEV_LO_ptr,
        OUT_W_ptr,
        OUT_HAT_ptr,
        N,
        W_cols,
        total_words,
        r_hi,
        r_lo,
        k_hi,
        W_PER_PROG: tl.constexpr,
    ):
        """Fused Mode-C quantize -> (packed mixed-radix word int64, dequantized float32) for [N, W_cols]."""
        pid = tl.program_id(0).to(tl.int64)
        w_offs = pid * W_PER_PROG + tl.arange(0, W_PER_PROG)
        w_mask = w_offs < total_words

        words_per_row = W_cols // 8
        row_idx = w_offs // words_per_row
        col_word = w_offs - row_idx * words_per_row

        rs_f = tl.load(RS_ptr + row_idx, mask=w_mask, other=0.0).to(tl.float32)
        nz = rs_f > 0.0
        safe_rs = tl.where(nz, rs_f, 1.0)

        base_in = row_idx * W_cols + col_word * 8
        acc = tl.zeros_like(w_offs).to(tl.int64)
        stride_acc = tl.zeros_like(w_offs).to(tl.int64) + 1
        r_hi_m1 = r_hi - 1
        r_lo_m1 = r_lo - 1

        for lane in range(0, 8):
            wv = tl.load(W_ptr + base_in + lane, mask=w_mask, other=0.0).to(tl.float32)
            wn = tl.minimum(tl.maximum(tl.div_rn(wv, safe_rs), -1.0), 1.0)
            if lane < k_hi:
                code = _horner_code_dyn(wn, MID_HI_ptr, r_hi_m1)
                lev = tl.load(LEV_HI_ptr + code)
                rad = r_hi
            else:
                code = _horner_code_dyn(wn, MID_LO_ptr, r_lo_m1)
                lev = tl.load(LEV_LO_ptr + code)
                rad = r_lo
            code = tl.where(nz, code, 0)
            hat = tl.where(nz, lev * rs_f, 0.0)
            tl.store(OUT_HAT_ptr + base_in + lane, hat, mask=w_mask)
            acc = acc + code.to(tl.int64) * stride_acc
            stride_acc = stride_acc * rad

        tl.store(OUT_W_ptr + w_offs, acc, mask=w_mask)

    @triton.jit
    def _pack_words_to_slab_kernel(
        WORDS_ptr,
        OUT_ptr,
        num_words,
        unpadded_bytes,
        n8,
    ):
        """Bit-pack `[num_words]` int64/uint32 words (each `n8` bits) into `[unpadded_bytes]` uint8."""
        grp = tl.program_id(0).to(tl.int64)
        w0 = grp * 8
        if w0 >= num_words:
            return
        byte_out = grp * n8
        bit_buf = tl.cast(0, tl.uint64)
        bits_in = 0
        for g in range(0, 8):
            wi = w0 + g
            word_val = tl.load(WORDS_ptr + wi, mask=(wi < num_words), other=0).to(tl.uint64)
            bit_buf = bit_buf | (word_val << bits_in)
            bits_in += n8
            while bits_in >= 8:
                bval = (bit_buf & tl.cast(0xFF, tl.uint64)).to(tl.uint8)
                tl.store(OUT_ptr + byte_out, bval, mask=(byte_out < unpadded_bytes))
                byte_out += 1
                bit_buf = bit_buf >> 8
                bits_in -= 8
        if bits_in > 0:
            bval = (bit_buf & tl.cast(0xFF, tl.uint64)).to(tl.uint8)
            tl.store(OUT_ptr + byte_out, bval, mask=(byte_out < unpadded_bytes))


# =============================================================================
# Python Launchers (Clean API for mode_n.py, mode_m.py, zipf_mckp.py)
# =============================================================================


def triton_quantize_nvfp4(
    weight: torch.Tensor,
    s_global: float,
    hessian_diag: Optional[torch.Tensor] = None,
    *,
    write_out: bool = True,
    write_err: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Launch fused NVFP4 4/6 + +/-2 ULP ScaleSearch kernel on CUDA or XPU."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    num_blocks = n * (k // 16)
    dev = weight.device
    w_c = weight.contiguous()
    h_c = hessian_diag.to(device=dev, dtype=torch.float32).contiguous() if hessian_diag is not None else None

    out_p = torch.empty((n, k // 2), device=dev, dtype=torch.uint8) if write_out else None
    out_s = torch.empty((n, k // 16), device=dev, dtype=torch.uint8) if write_out else None
    out_err = torch.empty((n, k // 16), device=dev, dtype=torch.float32) if write_err else None
    dummy = out_s if out_s is not None else (out_err if out_err is not None else w_c)

    b_per_prog = 64 if num_blocks >= 4096 else 16
    grid = ((num_blocks + b_per_prog - 1) // b_per_prog,)
    _nvfp4_quant_kernel[grid](
        w_c,
        h_c if h_c is not None else dummy,
        out_p if out_p is not None else dummy,
        out_s if out_s is not None else dummy,
        out_err if out_err is not None else dummy,
        float(s_global),
        num_blocks,
        k // 16,
        HAS_HDIAG=(h_c is not None),
        WRITE_OUT=write_out,
        WRITE_ERR=write_err,
        B_PER_PROG=b_per_prog,
    )
    return out_p, out_s, out_err


def triton_nvfp4_rtn_mse(weight: torch.Tensor, s_global: float) -> float:
    """Compute exact NVFP4 RTN mean squared error in one register-fused pass (zero output alloc)."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    num_blocks = n * (k // 16)
    dev = weight.device
    w_c = weight.contiguous()
    out_err = torch.empty((num_blocks,), device=dev, dtype=torch.float32)
    b_per_prog = 64 if num_blocks >= 4096 else 16
    grid = ((num_blocks + b_per_prog - 1) // b_per_prog,)
    _nvfp4_rtn_err_kernel[grid](w_c, out_err, float(s_global), num_blocks, B_PER_PROG=b_per_prog)
    return float(out_err.sum().item()) / float(max(1, n * k))


def triton_quantize_int4_uint4b8(
    weight: torch.Tensor,
    group_size: int = 128,
    hessian_diag: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch fused Mode-N-INT4 / GateRQ 4-bit uint4b8 7-alpha clip kernel on CUDA or XPU."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    groups_per_row = k // group_size
    total_groups = n * groups_per_row
    dev = weight.device
    w_c = weight.contiguous()
    h_c = hessian_diag.to(device=dev, dtype=torch.float32).contiguous() if hessian_diag is not None else None

    out_p = torch.empty((n, k // 2), device=dev, dtype=torch.uint8)
    out_s = torch.empty((n, groups_per_row), device=dev, dtype=torch.float16)

    g_half = group_size // 2
    if group_size == 128:
        b_per_prog = 16 if total_groups >= 1024 else 4
    elif group_size == 64:
        b_per_prog = 32 if total_groups >= 1024 else 8
    else:
        b_per_prog = 64 if total_groups >= 1024 else 16

    grid = ((total_groups + b_per_prog - 1) // b_per_prog,)
    _int4_uint4b8_quant_kernel[grid](
        w_c,
        h_c if h_c is not None else out_s,
        out_p,
        out_s,
        total_groups,
        groups_per_row,
        HAS_HDIAG=(h_c is not None),
        G_HALF=g_half,
        B_PER_PROG=b_per_prog,
    )
    return out_p, out_s


def triton_quantize_mx(
    w_rot: torch.Tensor,
    bits: int,
    cmid_val: float,
    *,
    write_out: bool = True,
    write_err: bool = False,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Launch fused Mode-M MXFP4 (bits=4) or MXFP6-E3M2 (bits=6) Midmax kernel on CUDA or XPU."""
    n, k = int(w_rot.shape[0]), int(w_rot.shape[1])
    num_blocks = n * (k // 32)
    dev = w_rot.device
    w_c = w_rot.contiguous()

    packed_cols = (k // 2) if bits == 4 else ((3 * k) // 4)
    out_p = torch.empty((n, packed_cols), device=dev, dtype=torch.uint8) if write_out else None
    out_s = torch.empty((n, k // 32), device=dev, dtype=torch.uint8) if write_out else None
    out_err = torch.empty((n, k // 32), device=dev, dtype=torch.float32) if write_err else None
    dummy = out_s if out_s is not None else (out_err if out_err is not None else w_c)

    b_per_prog = 32 if num_blocks >= 2048 else 8
    grid = ((num_blocks + b_per_prog - 1) // b_per_prog,)
    kernel = _mxfp4_quant_kernel if bits == 4 else _mxfp6_quant_kernel
    kernel[grid](
        w_c,
        out_p if out_p is not None else dummy,
        out_s if out_s is not None else dummy,
        out_err if out_err is not None else dummy,
        float(cmid_val),
        num_blocks,
        WRITE_OUT=write_out,
        WRITE_ERR=write_err,
        B_PER_PROG=b_per_prog,
    )
    return out_p, out_s, out_err


def triton_quantize_fp8_row(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Launch 2D-parallel fused signed E4M3FN FP8 per-row quantization directly from BF16/FP16/FP32."""
    n, k = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    w_c = weight.contiguous()
    # Fast native reduction on BF16/FP16/FP32 (zero full-matrix FP32 allocation!)
    row_amax = w_c.abs().amax(dim=-1).to(torch.float32).contiguous()
    out_p = torch.empty((n, k), device=dev, dtype=torch.uint8)
    out_s = torch.empty((n,), device=dev, dtype=torch.float32)
    block_k = 1024 if k >= 1024 else (512 if k >= 512 else 256)
    grid = (n, (k + block_k - 1) // block_k)
    _fp8_row_quant_apply_kernel[grid](w_c, row_amax, out_p, out_s, n, k, BLOCK_K=block_k)
    return out_p, out_s


# =============================================================================
# Mode-C 0x3600 & Source Dequantization Launchers
# =============================================================================

# (r_hi, r_lo, k_hi) for every valid n8 = n16 // 2 in mode_c._MIXED_RADIX_TABLE
_MODE_C_RADIX_SPEC = {
    12: (3, 2, 6),
    14: (4, 3, 3),
    15: (4, 3, 5),
    16: (4, 4, 8),
    17: (5, 4, 3),
    18: (5, 4, 5),
    19: (5, 5, 8),
    20: (6, 5, 5),
    21: (6, 6, 8),
    22: (7, 6, 5),
    23: (7, 7, 8),
    24: (8, 8, 8),
    25: (9, 8, 5),
    26: (10, 9, 3),
    27: (11, 10, 2),
    28: (12, 11, 2),
}

_HORNER_TABLE_CACHE: dict[Tuple[str, int, int], Tuple[torch.Tensor, torch.Tensor]] = {}


def _get_horner_tables(radix: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return cached `(levels [radix], midpoints [radix-1])` float32 tensors on `device`."""
    key = (device.type, device.index if device.index is not None else 0, int(radix))
    cached = _HORNER_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    codes = torch.arange(radix, device=device, dtype=torch.int32)
    u = (2.0 * codes.to(torch.float32) / float(radix - 1)) - 1.0
    lv = torch.round(u * (54.0 + 73.0 * (u * u))).clamp(-127, 127).to(torch.int8).to(torch.float32) / 127.0
    mid = (0.5 * (lv[:-1] + lv[1:])).contiguous()
    lv = lv.contiguous()
    _HORNER_TABLE_CACHE[key] = (lv, mid)
    return lv, mid


def triton_quantize_mode_c_pack(
    w3: torch.Tensor,
    row_scales_fp16: torch.Tensor,
    n16: int,
    unpadded_expert_bytes: int,
    slab_stride_bytes: int,
) -> torch.Tensor:
    """Fused Mode-C 0x3600 quantize + mixed-radix bit-pack directly into `[E, slab_stride_bytes]` uint8."""
    e_cnt, n, k = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    n8 = int(n16) // 2
    r_hi, r_lo, k_hi = _MODE_C_RADIX_SPEC[n8]
    dev = w3.device
    _ensure_triton_driver(dev.type)
    w_c = w3.contiguous()
    rs_c = row_scales_fp16.to(device=dev, dtype=torch.float16).contiguous()
    _, mid_hi = _get_horner_tables(r_hi, dev)
    _, mid_lo = _get_horner_tables(r_lo, dev)

    slabs = torch.zeros((e_cnt, slab_stride_bytes), device=dev, dtype=torch.uint8)
    num_words = n * (k // 8)
    num_groups = (num_words + 7) // 8
    g_per_prog = 64 if num_groups >= 1024 else 16
    grid = ((num_groups + g_per_prog - 1) // g_per_prog, e_cnt)
    _mode_c_pack_8words_kernel[grid](
        w_c,
        rs_c,
        mid_hi,
        mid_lo,
        slabs,
        n,
        k,
        slab_stride_bytes,
        unpadded_expert_bytes,
        n8,
        r_hi,
        r_lo,
        k_hi,
        G_PER_PROG=g_per_prog,
    )
    return slabs


def triton_dequant_mode_c(
    slab_payload: torch.Tensor,
    row_scales_fp16: torch.Tensor,
    shape: Tuple[int, ...],
    n16: int,
    unpadded_expert_bytes: int,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fused GPU Mode-C 0x3600 unpack + Horner register decode directly to float32/bf16."""
    if len(shape) == 2:
        e_cnt, n, k = 1, int(shape[0]), int(shape[1])
    else:
        e_cnt, n, k = int(shape[0]), int(shape[1]), int(shape[2])
    n8 = int(n16) // 2
    r_hi, r_lo, k_hi = _MODE_C_RADIX_SPEC[n8]
    dev = slab_payload.device
    _ensure_triton_driver(dev.type)
    sl_c = slab_payload.contiguous()
    rs_c = row_scales_fp16.to(device=dev, dtype=torch.float16).contiguous()
    lev_hi, _ = _get_horner_tables(r_hi, dev)
    lev_lo, _ = _get_horner_tables(r_lo, dev)

    out = torch.empty((e_cnt, n, k), device=dev, dtype=dtype)
    num_words = n * (k // 8)
    w_per_prog = 256 if num_words >= 4096 else 64
    grid = ((num_words + w_per_prog - 1) // w_per_prog, e_cnt)
    _mode_c_dequant_kernel[grid](
        sl_c,
        rs_c,
        lev_hi,
        lev_lo,
        out,
        n,
        k,
        int(sl_c.shape[-1]),
        int(unpadded_expert_bytes),
        n8,
        r_hi,
        r_lo,
        k_hi,
        W_PER_PROG=w_per_prog,
    )
    return out[0] if len(shape) == 2 else out


def triton_mode_c_clip_search(
    w3: torch.Tensor,
    n16: int,
    clip_percentiles: Tuple[float, ...],
    hessian_diag: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused multi-clip Mode-C row-scale search (up to 4 clips, clip0=1.0 RTN anchor).

    Returns `(best_rs_fp16 [E, N], best_err [E, N], rtn_err [E, N], best_clip [E, N])`.
    """
    e_cnt, n, k = int(w3.shape[0]), int(w3.shape[1]), int(w3.shape[2])
    n8 = int(n16) // 2
    r_hi, r_lo, k_hi = _MODE_C_RADIX_SPEC[n8]
    dev = w3.device
    _ensure_triton_driver(dev.type)
    w_flat = w3.contiguous().reshape(e_cnt * n, k)
    r_total = e_cnt * n
    row_amax = w_flat.abs().amax(dim=-1).to(torch.float32).contiguous()
    h_c = hessian_diag.to(device=dev, dtype=torch.float32).contiguous() if hessian_diag is not None else row_amax

    lev_hi, mid_hi = _get_horner_tables(r_hi, dev)
    lev_lo, mid_lo = _get_horner_tables(r_lo, dev)

    # Ensure 1.0 is always slot 0 (RTN anchor) and deduplicate remaining clips
    ordered = [1.0] + [float(c) for c in sorted(set(float(x) for x in clip_percentiles), reverse=True) if abs(float(c) - 1.0) > 1e-9]
    if len(ordered) > 4:
        ordered = ordered[:4]
    n_clips = len(ordered)
    c0 = ordered[0]
    c1 = ordered[1] if n_clips >= 2 else 1.0
    c2 = ordered[2] if n_clips >= 3 else 1.0
    c3 = ordered[3] if n_clips >= 4 else 1.0

    out_rs = torch.empty((r_total,), device=dev, dtype=torch.float16)
    out_best_err = torch.empty((r_total,), device=dev, dtype=torch.float32)
    out_rtn_err = torch.empty((r_total,), device=dev, dtype=torch.float32)
    out_best_clip = torch.empty((r_total,), device=dev, dtype=torch.float32)

    num_tiles = k // 8
    block_tiles = 64 if num_tiles >= 64 else (32 if num_tiles >= 32 else 16)
    _mode_c_clip_search_kernel[(r_total,)](
        w_flat,
        row_amax,
        h_c,
        mid_hi,
        lev_hi,
        mid_lo,
        lev_lo,
        c0,
        c1,
        c2,
        c3,
        out_rs,
        out_best_err,
        out_rtn_err,
        out_best_clip,
        r_total,
        k,
        r_hi,
        r_lo,
        k_hi,
        N_CLIPS=n_clips,
        HAS_HDIAG=(hessian_diag is not None),
        BLOCK_TILES=block_tiles,
    )
    return (
        out_rs.reshape(e_cnt, n),
        out_best_err.reshape(e_cnt, n),
        out_rtn_err.reshape(e_cnt, n),
        out_best_clip.reshape(e_cnt, n),
    )


def triton_dequant_mxfp4(
    w_u8: torch.Tensor,
    w_scale_ue8m0: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused GPU register-level MXFP4 (`G=32` UE8M0) source dequantizer."""
    if w_u8.dtype == torch.int32:
        w_u8 = w_u8.view(torch.uint8)
    orig_shape = tuple(w_u8.shape[:-1]) + (int(w_u8.shape[-1]) * 2,)
    k = orig_shape[-1]
    if k % 32 != 0:
        raise ValueError(f"MXFP4 K must be divisible by 32, got {k}")
    dev = w_u8.device
    _ensure_triton_driver(dev.type)
    w_c = w_u8.contiguous()
    sc_c = w_scale_ue8m0.to(device=dev, dtype=torch.uint8).contiguous()
    total_blocks = w_c.numel() // 16
    out = torch.empty(orig_shape, device=dev, dtype=dtype)
    b_per_prog = 64 if total_blocks >= 4096 else 16
    grid = ((total_blocks + b_per_prog - 1) // b_per_prog,)
    _dequant_mxfp4_kernel[grid](w_c, sc_c, out, total_blocks, B_PER_PROG=b_per_prog)
    return out


def triton_dequant_nvfp4_modelopt(
    w_u8: torch.Tensor,
    w_scale_e4m3: torch.Tensor,
    eff_outer: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Fused GPU register-level ModelOpt/compressed-tensors NVFP4 (`G=16` E4M3FN) source dequantizer."""
    if w_u8.dtype == torch.int32:
        w_u8 = w_u8.view(torch.uint8)
    orig_shape = tuple(w_u8.shape[:-1]) + (int(w_u8.shape[-1]) * 2,)
    k = orig_shape[-1]
    if k % 16 != 0:
        raise ValueError(f"NVFP4 K must be divisible by 16, got {k}")
    dev = w_u8.device
    _ensure_triton_driver(dev.type)
    w_c = w_u8.contiguous()
    sc_u8 = (
        w_scale_e4m3.to(device=dev).view(torch.uint8).contiguous()
        if w_scale_e4m3.dtype != torch.uint8
        else w_scale_e4m3.to(device=dev).contiguous()
    )
    outer_c = eff_outer.to(device=dev, dtype=torch.float32).contiguous().reshape(-1)
    total_blocks = w_c.numel() // 8
    outer_scalar = outer_c.numel() == 1
    blocks_per_outer = total_blocks if outer_scalar else max(1, total_blocks // outer_c.numel())
    out = torch.empty(orig_shape, device=dev, dtype=dtype)
    b_per_prog = 64 if total_blocks >= 4096 else 16
    grid = ((total_blocks + b_per_prog - 1) // b_per_prog,)
    _dequant_nvfp4_modelopt_kernel[grid](
        w_c,
        sc_u8,
        outer_c,
        out,
        total_blocks,
        blocks_per_outer,
        OUTER_SCALAR=outer_scalar,
        B_PER_PROG=b_per_prog,
    )
    return out


def triton_mode_c_rtn_words_and_dequant(
    w_2d: torch.Tensor,
    row_scales_fp16: torch.Tensor,
    n16: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused GPU Mode-C quantize -> `(packed_words [N, W//8] int64, w_hat [N, W] float32)`."""
    n, w_cols = int(w_2d.shape[0]), int(w_2d.shape[1])
    n8 = int(n16) // 2
    r_hi, r_lo, k_hi = _MODE_C_RADIX_SPEC[n8]
    dev = w_2d.device
    _ensure_triton_driver(dev.type)

    lev_hi, mid_hi = _get_horner_tables(r_hi, dev)
    lev_lo, mid_lo = _get_horner_tables(r_lo, dev)

    w_c = w_2d.contiguous()
    rs_c = row_scales_fp16.to(device=dev, dtype=torch.float16).contiguous().reshape(-1)
    total_words = n * (w_cols // 8)
    out_words = torch.empty((n, w_cols // 8), device=dev, dtype=torch.int64)
    out_hat = torch.empty((n, w_cols), device=dev, dtype=torch.float32)

    w_per_prog = 128 if total_words >= 4096 else 32
    grid = ((total_words + w_per_prog - 1) // w_per_prog,)
    _mode_c_rtn_words_dequant_kernel[grid](
        w_c,
        rs_c,
        mid_hi,
        mid_lo,
        lev_hi,
        lev_lo,
        out_words,
        out_hat,
        n,
        w_cols,
        total_words,
        r_hi,
        r_lo,
        k_hi,
        W_PER_PROG=w_per_prog,
    )
    return out_words, out_hat


def triton_pack_words_to_slab(
    packed_words: torch.Tensor,
    n16: int,
    unpadded_expert_bytes: int,
    slab_stride_bytes: int,
) -> torch.Tensor:
    """Bit-pack `[N, K//8]` mixed-radix words into `[1, slab_stride_bytes]` uint8 on GPU."""
    n8 = int(n16) // 2
    dev = packed_words.device
    _ensure_triton_driver(dev.type)
    w_flat = packed_words.reshape(-1).contiguous()
    num_words = int(w_flat.numel())
    slabs = torch.zeros((1, slab_stride_bytes), device=dev, dtype=torch.uint8)
    num_groups = (num_words + 7) // 8
    _pack_words_to_slab_kernel[(num_groups,)](w_flat, slabs, num_words, unpadded_expert_bytes, n8)
    return slabs
