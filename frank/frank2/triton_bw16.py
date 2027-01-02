"""Fused Register-Level Triton Kernels for `GS-BW16` and `VR-BW16` (CUDA + Intel XPU).

Includes:
  - `_gs_bw16_search_kernel`: evaluates all `K_s` scales, algebraic 32-codeword RM(1,4)
    `round_bw16`, and exact-inradius-guarded `TAU16` Voronoi modulo folding in registers.
  - `_gs_bw16_voronoi_mod_kernel`: fused stateless `GS-BW16` decode Voronoi folding.
  - `_bw16_coset_kernel`: single-pass `round_bw16` returning `(a in 0..31, z in D_16, p)`
    for `VR-BW16` (`16x` fewer `round_bw16` calls than `GS-BW16`!).
  - `_vr_bw16_pack_rows_kernel` & `_vr_bw16_unpack_rows_kernel`: Law-2 row-parallel
    canonical Huffman bitstream pack/unpack (1 program per row, zero cross-row sync).

Falls back cleanly to bit-exact pure-PyTorch Butterfly RM(1,4) + CPU codecs when Triton
is unavailable or on CPU.
"""
from __future__ import annotations

from typing import Tuple
import torch

from ..quant_triton import HAVE_QUANT_TRITON, quant_triton_available

if HAVE_QUANT_TRITON:
    import triton
    import triton.language as tl

    @triton.jit
    def _triton_round_d16(u, lanes16):
        f = tl.floor(u + 0.5)
        diff = u - f
        odd = (tl.sum(f, axis=1).to(tl.int32) & 1) != 0
        j_star = tl.argmax(tl.abs(diff), axis=1)
        is_j = j_star[:, None] == lanes16[None, :]
        step = tl.where(diff >= 0.0, 1.0, -1.0)
        return tl.where(is_j & odd[:, None], f + step, f)

    @triton.jit
    def _triton_round_bw16_coset(v, lanes16, BLOCK_M: tl.constexpr):
        y0 = 0.5 * v
        f0 = tl.floor(y0 + 0.5)
        u0 = y0 - f0
        d0 = 4.0 * (u0 * u0)
        pen0 = 4.0 * (1.0 - 2.0 * tl.abs(u0))
        p0 = f0.to(tl.int32) & 1

        y1 = 0.5 * (v - 1.0)
        f1 = tl.floor(y1 + 0.5)
        u1 = y1 - f1
        d1 = 4.0 * (u1 * u1)
        pen1 = 4.0 * (1.0 - 2.0 * tl.abs(u1))
        p1 = f1.to(tl.int32) & 1

        best_score = tl.full((BLOCK_M,), float("inf"), dtype=tl.float32)
        best_a = tl.zeros((BLOCK_M,), dtype=tl.int32)

        for a in range(32):
            c0 = (a >> 4) & 1
            x = (a & 15) & lanes16
            x2 = x ^ (x >> 2)
            par_j = (x2 ^ (x2 >> 1)) & 1
            is1 = (c0 ^ par_j) != 0

            dc = tl.where(is1[None, :], d1, d0)
            pc = tl.where(is1[None, :], p1, p0)
            penc = tl.where(is1[None, :], pen1, pen0)

            base_d = tl.sum(dc, axis=1)
            par = tl.sum(pc, axis=1) & 1
            min_p = tl.min(penc, axis=1)
            score = base_d + par.to(tl.float32) * min_p

            better = score < best_score
            best_score = tl.where(better, score, best_score)
            best_a = tl.where(better, a, best_a)

        bx = (best_a & 15)[:, None] & lanes16[None, :]
        bx2 = bx ^ (bx >> 2)
        cw = (((best_a >> 4) & 1)[:, None] ^ ((bx2 ^ (bx2 >> 1)) & 1)).to(tl.float32)
        z = _triton_round_d16(0.5 * (v - cw), lanes16)
        p = cw + 2.0 * z
        return best_a, z, p

    @triton.jit
    def _gs_bw16_search_kernel(
        v_ptr,
        s_ptr,
        tau_ptr,
        out_k_ptr,
        out_pm_ptr,
        out_hat_ptr,
        M,
        K_S: tl.constexpr,
        Q_F: tl.constexpr,
        INV_Q: tl.constexpr,
        INRAD2: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        lanes16 = tl.arange(0, 16)

        v = tl.load(
            v_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        tau = tl.load(tau_ptr + lanes16).to(tl.float32)

        best_err = tl.full((BLOCK_M,), float("inf"), dtype=tl.float32)
        best_k = tl.zeros((BLOCK_M,), dtype=tl.int32)
        best_pm = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
        best_hat = tl.zeros((BLOCK_M, 16), dtype=tl.float32)

        for ki in range(K_S):
            sk = tl.load(s_ptr + ki).to(tl.float32)
            safe_sk = tl.maximum(sk, 6.103515625e-05)
            _, _, p = _triton_round_bw16_coset(v / safe_sk, lanes16, BLOCK_M)
            diff_tau = p - tau[None, :]
            r2 = tl.sum(diff_tau * diff_tau, axis=1)
            need_mod = r2 >= INRAD2
            if tl.max(need_mod.to(tl.int32), axis=0) != 0:
                _, _, q_r = _triton_round_bw16_coset(diff_tau * INV_Q, lanes16, BLOCK_M)
                pm = tl.where(need_mod[:, None], p - Q_F * q_r, p)
            else:
                pm = p
            hat = pm * sk
            diff = v - hat
            err = tl.sum(diff * diff, axis=1)
            better = err < best_err
            best_err = tl.where(better, err, best_err)
            best_k = tl.where(better, ki, best_k)
            best_pm = tl.where(better[:, None], pm, best_pm)
            best_hat = tl.where(better[:, None], hat, best_hat)

        tl.store(out_k_ptr + offs_m, best_k.to(tl.int64), mask=mask_m)
        tl.store(
            out_pm_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            best_pm,
            mask=mask_m[:, None],
        )
        tl.store(
            out_hat_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            best_hat,
            mask=mask_m[:, None],
        )

    @triton.jit
    def _gs_bw16_voronoi_mod_kernel(
        p_ptr,
        tau_ptr,
        out_ptr,
        M,
        Q_F: tl.constexpr,
        INV_Q: tl.constexpr,
        INRAD2: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        lanes16 = tl.arange(0, 16)

        p = tl.load(
            p_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        tau = tl.load(tau_ptr + lanes16).to(tl.float32)
        diff_tau = p - tau[None, :]
        r2 = tl.sum(diff_tau * diff_tau, axis=1)
        need_mod = r2 >= INRAD2
        if tl.max(need_mod.to(tl.int32), axis=0) != 0:
            _, _, q_r = _triton_round_bw16_coset(diff_tau * INV_Q, lanes16, BLOCK_M)
            pm = tl.where(need_mod[:, None], p - Q_F * q_r, p)
        else:
            pm = p
        tl.store(
            out_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            pm,
            mask=mask_m[:, None],
        )

    @triton.jit
    def _bw16_coset_kernel(
        v_ptr,
        out_a_ptr,
        out_z_ptr,
        out_p_ptr,
        M,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        lanes16 = tl.arange(0, 16)

        v = tl.load(
            v_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.float32)
        a, z, p = _triton_round_bw16_coset(v, lanes16, BLOCK_M)
        tl.store(out_a_ptr + offs_m, a, mask=mask_m)
        tl.store(
            out_z_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            z.to(tl.int32),
            mask=mask_m[:, None],
        )
        tl.store(
            out_p_ptr + offs_m[:, None] * 16 + lanes16[None, :],
            p,
            mask=mask_m[:, None],
        )

    @triton.jit
    def _vr_bw16_unpack_rows_kernel(
        stream_ptr,
        row_offs_ptr,
        row_lens_ptr,
        a_first_code_ptr,
        a_limit_code_ptr,
        a_first_idx_ptr,
        a_syms_ptr,
        p_first_code_ptr,
        p_limit_code_ptr,
        p_first_idx_ptr,
        p_syms_ptr,
        out_a_ptr,
        out_m_ptr,
        n_rows,
        n_blk,
    ):
        """Law-2 row-parallel canonical Huffman decoder: 1 Triton program decodes 1 row independently."""
        row_id = tl.program_id(0)
        if row_id >= n_rows:
            return
        byte_start = tl.load(row_offs_ptr + row_id).to(tl.int64)
        byte_len = tl.load(row_lens_ptr + row_id).to(tl.int64)
        byte_pos = tl.zeros((), dtype=tl.int64)
        bit_buf = tl.zeros((), dtype=tl.int64)
        bit_cnt = tl.zeros((), dtype=tl.int32)

        row_blk_base = row_id.to(tl.int64) * n_blk
        for b in range(n_blk):
            # Refill bit buffer up to >= 24 bits
            while (bit_cnt <= 24) and (byte_pos < byte_len):
                nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                bit_buf = (bit_buf << 8) | nb
                bit_cnt += 8
                byte_pos += 1

            # Decode coset `a` from T_a (max_len=15)
            code_a = tl.zeros((), dtype=tl.int32)
            sym_a = tl.zeros((), dtype=tl.int32)
            found_a = tl.zeros((), dtype=tl.int32)
            for l in range(1, 16):
                if found_a == 0:
                    bit_cnt -= 1
                    bit = ((bit_buf >> bit_cnt) & 1).to(tl.int32)
                    code_a = (code_a << 1) | bit
                    lim = tl.load(a_limit_code_ptr + l)
                    if code_a < lim:
                        fc = tl.load(a_first_code_ptr + l)
                        fi = tl.load(a_first_idx_ptr + l)
                        sym_a = tl.load(a_syms_ptr + fi + (code_a - fc)).to(tl.int32)
                        found_a = 1
            tl.store(out_a_ptr + row_blk_base + b, sym_a)

            # Decode 8 pairs (16 ranks) from T_p + escapes
            m_base = (row_blk_base + b) * 16
            for j in range(8):
                while (bit_cnt <= 24) and (byte_pos < byte_len):
                    nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                    bit_buf = (bit_buf << 8) | nb
                    bit_cnt += 8
                    byte_pos += 1

                code_p = tl.zeros((), dtype=tl.int32)
                sym_p = tl.zeros((), dtype=tl.int32)
                found_p = tl.zeros((), dtype=tl.int32)
                for l in range(1, 16):
                    if found_p == 0:
                        bit_cnt -= 1
                        bit = ((bit_buf >> bit_cnt) & 1).to(tl.int32)
                        code_p = (code_p << 1) | bit
                        lim = tl.load(p_limit_code_ptr + l)
                        if code_p < lim:
                            fc = tl.load(p_first_code_ptr + l)
                            fi = tl.load(p_first_idx_ptr + l)
                            sym_p = tl.load(p_syms_ptr + fi + (code_p - fc)).to(tl.int32)
                            found_p = 1

                m0 = (sym_p >> 4) & 15
                m1 = sym_p & 15

                if m0 == 15:
                    while (bit_cnt < 24) and (byte_pos < byte_len):
                        nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                        bit_buf = (bit_buf << 8) | nb
                        bit_cnt += 8
                        byte_pos += 1
                    bit_cnt -= 8
                    e8 = ((bit_buf >> bit_cnt) & 0xFF).to(tl.int32)
                    if e8 < 255:
                        m0 = e8
                    else:
                        while (bit_cnt < 16) and (byte_pos < byte_len):
                            nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                            bit_buf = (bit_buf << 8) | nb
                            bit_cnt += 8
                            byte_pos += 1
                        bit_cnt -= 16
                        m0 = ((bit_buf >> bit_cnt) & 0xFFFF).to(tl.int32)

                if m1 == 15:
                    while (bit_cnt < 24) and (byte_pos < byte_len):
                        nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                        bit_buf = (bit_buf << 8) | nb
                        bit_cnt += 8
                        byte_pos += 1
                    bit_cnt -= 8
                    e8 = ((bit_buf >> bit_cnt) & 0xFF).to(tl.int32)
                    if e8 < 255:
                        m1 = e8
                    else:
                        while (bit_cnt < 16) and (byte_pos < byte_len):
                            nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                            bit_buf = (bit_buf << 8) | nb
                            bit_cnt += 8
                            byte_pos += 1
                        bit_cnt -= 16
                        m1 = ((bit_buf >> bit_cnt) & 0xFFFF).to(tl.int32)

                tl.store(out_m_ptr + m_base + 2 * j, m0)
                tl.store(out_m_ptr + m_base + 2 * j + 1, m1)


    @triton.jit
    def _vr_bw16_unpack_rows_ctx4_kernel(
        stream_ptr,
        row_offs_ptr,
        row_lens_ptr,
        a_first_code_ptr,
        a_limit_code_ptr,
        a_first_idx_ptr,
        a_syms_ptr,
        p4_first_code_ptr,   # [4 * 16] int32 (ctx * 16 + l)
        p4_limit_code_ptr,   # [4 * 16] int32
        p4_first_idx_ptr,    # [4 * 16] int32
        p4_syms_ptr,         # [4 * 256] int32 (ctx * 256 + idx)
        out_a_ptr,
        out_m_ptr,
        N_ROWS,
        N_BLK,
    ):
        """Row-parallel Triton `VR-BW16 v2` 4-table context-split decoder (`T_ee/T_oo/T_eo/T_tail`).

        Rule-Keeper #430 Guard #1: decode BOTH `m_hi` (+ escape) and `m_lo` (+ escape) FIRST,
        and ONLY THEN swap `(m_{2j}, m_{2j+1}) = (m_lo, m_hi)` when `swp == 1` (`j < 7`).
        """
        r = tl.program_id(0)
        if r >= N_ROWS:
            return
        byte_start = tl.load(row_offs_ptr + r).to(tl.int64)
        byte_len = tl.load(row_lens_ptr + r).to(tl.int64)
        byte_pos = tl.zeros((), dtype=tl.int64)
        bit_buf = tl.zeros((), dtype=tl.int64)
        bit_cnt = tl.zeros((), dtype=tl.int32)

        row_blk_base = r.to(tl.int64) * N_BLK
        for b in range(N_BLK):
            while (bit_cnt <= 24) and (byte_pos < byte_len):
                nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                bit_buf = (bit_buf << 8) | nb
                bit_cnt += 8
                byte_pos += 1

            code_a = tl.zeros((), dtype=tl.int32)
            sym_a = tl.zeros((), dtype=tl.int32)
            found_a = tl.zeros((), dtype=tl.int32)
            for l in range(1, 16):
                if found_a == 0:
                    bit_cnt -= 1
                    bit = ((bit_buf >> bit_cnt) & 1).to(tl.int32)
                    code_a = (code_a << 1) | bit
                    lim = tl.load(a_limit_code_ptr + l)
                    if code_a < lim:
                        fc = tl.load(a_first_code_ptr + l)
                        fi = tl.load(a_first_idx_ptr + l)
                        sym_a = tl.load(a_syms_ptr + fi + (code_a - fc)).to(tl.int32)
                        found_a = 1
            tl.store(out_a_ptr + row_blk_base + b, sym_a)

            c0_bit = (sym_a >> 4) & 1
            b0 = sym_a & 1
            lin_hi = (sym_a >> 1) & 7

            m_base = (row_blk_base + b) * 16
            for j in range(8):
                # Exact register context & swap derivation from `sym_a` & `j`:
                # For j < 7: c_even = c0_bit ^ parity(lin_hi & j), c_odd = c_even ^ b0.
                #   b0 == 0 -> (0,0) ctx=0 or (1,1) ctx=1, swp=0
                #   b0 == 1 -> ctx=2 (T_eo), swp=c_even (1 iff (1,0))
                # For j == 7: ctx=3 (T_tail), swp=0.
                x_par = lin_hi & j
                par_x = (x_par ^ (x_par >> 1) ^ (x_par >> 2)) & 1
                c_even = c0_bit ^ par_x
                ctx = tl.where(j == 7, 3, tl.where(b0 == 1, 2, c_even))
                swp = tl.where((j < 7) & (b0 == 1), c_even, 0)
                ctx_off16 = ctx * 16
                ctx_off256 = ctx * 256

                while (bit_cnt <= 24) and (byte_pos < byte_len):
                    nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                    bit_buf = (bit_buf << 8) | nb
                    bit_cnt += 8
                    byte_pos += 1

                code_p = tl.zeros((), dtype=tl.int32)
                sym_p = tl.zeros((), dtype=tl.int32)
                found_p = tl.zeros((), dtype=tl.int32)
                for l in range(1, 16):
                    if found_p == 0:
                        bit_cnt -= 1
                        bit = ((bit_buf >> bit_cnt) & 1).to(tl.int32)
                        code_p = (code_p << 1) | bit
                        lim = tl.load(p4_limit_code_ptr + ctx_off16 + l)
                        if code_p < lim:
                            fc = tl.load(p4_first_code_ptr + ctx_off16 + l)
                            fi = tl.load(p4_first_idx_ptr + ctx_off16 + l)
                            sym_p = tl.load(p4_syms_ptr + ctx_off256 + fi + (code_p - fc)).to(tl.int32)
                            found_p = 1

                v_hi = (sym_p >> 4) & 15
                v_lo = sym_p & 15

                if v_hi == 15:
                    while (bit_cnt < 24) and (byte_pos < byte_len):
                        nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                        bit_buf = (bit_buf << 8) | nb
                        bit_cnt += 8
                        byte_pos += 1
                    bit_cnt -= 8
                    e8 = ((bit_buf >> bit_cnt) & 0xFF).to(tl.int32)
                    if e8 < 255:
                        v_hi = e8
                    else:
                        while (bit_cnt < 16) and (byte_pos < byte_len):
                            nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                            bit_buf = (bit_buf << 8) | nb
                            bit_cnt += 8
                            byte_pos += 1
                        bit_cnt -= 16
                        v_hi = ((bit_buf >> bit_cnt) & 0xFFFF).to(tl.int32)

                if v_lo == 15:
                    while (bit_cnt < 24) and (byte_pos < byte_len):
                        nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                        bit_buf = (bit_buf << 8) | nb
                        bit_cnt += 8
                        byte_pos += 1
                    bit_cnt -= 8
                    e8 = ((bit_buf >> bit_cnt) & 0xFF).to(tl.int32)
                    if e8 < 255:
                        v_lo = e8
                    else:
                        while (bit_cnt < 16) and (byte_pos < byte_len):
                            nb = tl.load(stream_ptr + byte_start + byte_pos).to(tl.int64) & 0xFF
                            bit_buf = (bit_buf << 8) | nb
                            bit_cnt += 8
                            byte_pos += 1
                        bit_cnt -= 16
                        v_lo = ((bit_buf >> bit_cnt) & 0xFFFF).to(tl.int32)

                m0 = tl.where(swp == 1, v_lo, v_hi)
                m1 = tl.where(swp == 1, v_hi, v_lo)
                tl.store(out_m_ptr + m_base + 2 * j, m0)
                tl.store(out_m_ptr + m_base + 2 * j + 1, m1)


def triton_bw16_available(device: torch.device) -> bool:
    return quant_triton_available(device)


def triton_gs_bw16_search(
    v: torch.Tensor,
    s_table_f32: torch.Tensor,
    tau16: torch.Tensor,
    q: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Triton `GS-BW16` search returning `(best_k [M] int64, best_pm [M, 16], best_hat [M, 16])`."""
    v_c = v.contiguous()
    s_c = s_table_f32.contiguous()
    t_c = tau16.contiguous()
    m = int(v_c.shape[0])
    k_s = int(s_c.shape[0])
    out_k = torch.empty((m,), device=v.device, dtype=torch.int64)
    out_pm = torch.empty((m, 16), device=v.device, dtype=torch.float32)
    out_hat = torch.empty((m, 16), device=v.device, dtype=torch.float32)
    if m == 0:
        return out_k, out_pm, out_hat

    block_m = 64
    grid = ((m + block_m - 1) // block_m,)
    qf = float(q)
    _gs_bw16_search_kernel[grid](
        v_c,
        s_c,
        t_c,
        out_k,
        out_pm,
        out_hat,
        m,
        K_S=k_s,
        Q_F=qf,
        INV_Q=1.0 / qf,
        INRAD2=2.0 * qf * qf - 1.0e-3,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return out_k, out_pm, out_hat


def triton_bw16_voronoi_mod(
    p_raw: torch.Tensor,
    tau16: torch.Tensor,
    q: int,
) -> torch.Tensor:
    """Fused Triton `bw16_voronoi_mod(p_raw, q, tau16)` for fast stateless decode."""
    p_c = p_raw.contiguous()
    t_c = tau16.contiguous()
    m = int(p_c.shape[0])
    out = torch.empty((m, 16), device=p_raw.device, dtype=torch.float32)
    if m == 0:
        return out

    block_m = 64
    grid = ((m + block_m - 1) // block_m,)
    qf = float(q)
    _gs_bw16_voronoi_mod_kernel[grid](
        p_c,
        t_c,
        out,
        m,
        Q_F=qf,
        INV_Q=1.0 / qf,
        INRAD2=2.0 * qf * qf - 1.0e-3,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return out


def triton_bw16_coset(v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass fused Triton `round_bw16` returning `(a [M] int32, z [M, 16] int32, p [M, 16] fp32)`."""
    v_c = v.contiguous()
    m = int(v_c.shape[0])
    out_a = torch.empty((m,), device=v.device, dtype=torch.int32)
    out_z = torch.empty((m, 16), device=v.device, dtype=torch.int32)
    out_p = torch.empty((m, 16), device=v.device, dtype=torch.float32)
    if m == 0:
        return out_a, out_z, out_p

    block_m = 64
    grid = ((m + block_m - 1) // block_m,)
    _bw16_coset_kernel[grid](
        v_c,
        out_a,
        out_z,
        out_p,
        m,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return out_a, out_z, out_p


def triton_vr_bw16_unpack_rows(
    bitstream: torch.Tensor,
    row_offs: torch.Tensor,
    row_lens: torch.Tensor,
    a_tables: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    p_tables: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_rows: int,
    n_blk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-parallel Triton canonical Huffman unpack returning `(a [n_rows, n_blk], m [n_rows, n_blk, 16])`."""
    dev = bitstream.device
    out_a = torch.empty((n_rows, n_blk), device=dev, dtype=torch.int32)
    out_m = torch.empty((n_rows, n_blk, 16), device=dev, dtype=torch.int32)
    if n_rows == 0 or n_blk == 0:
        return out_a, out_m
    a_fc, a_lim, a_fi, a_sym = a_tables
    p_fc, p_lim, p_fi, p_sym = p_tables
    _vr_bw16_unpack_rows_kernel[(n_rows,)](
        bitstream.contiguous(),
        row_offs.contiguous(),
        row_lens.contiguous(),
        a_fc,
        a_lim,
        a_fi,
        a_sym,
        p_fc,
        p_lim,
        p_fi,
        p_sym,
        out_a,
        out_m,
        n_rows,
        n_blk,
        num_warps=1,
    )
    return out_a, out_m


def triton_vr_bw16_unpack_rows_ctx4(
    bitstream: torch.Tensor,
    row_offs: torch.Tensor,
    row_lens: torch.Tensor,
    a_tables: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    p4_tables: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    n_rows: int,
    n_blk: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-parallel Triton `VR-BW16 v2` 4-table context-split unpack (`T_ee/T_oo/T_eo/T_tail`)."""
    dev = bitstream.device
    out_a = torch.empty((n_rows, n_blk), device=dev, dtype=torch.int32)
    out_m = torch.empty((n_rows, n_blk, 16), device=dev, dtype=torch.int32)
    if n_rows == 0 or n_blk == 0:
        return out_a, out_m
    a_fc, a_lim, a_fi, a_sym = a_tables
    p4_fc, p4_lim, p4_fi, p4_sym = p4_tables
    _vr_bw16_unpack_rows_ctx4_kernel[(n_rows,)](
        bitstream.contiguous(),
        row_offs.contiguous(),
        row_lens.contiguous(),
        a_fc,
        a_lim,
        a_fi,
        a_sym,
        p4_fc,
        p4_lim,
        p4_fi,
        p4_sym,
        out_a,
        out_m,
        n_rows,
        n_blk,
        num_warps=1,
    )
    return out_a, out_m
