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
