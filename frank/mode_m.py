"""Frank Mode-M: MXFP4 (4.25 bpw) & MXFP6-E3M2 (6.25 bpw) with Block-Local H_32 + Midmax.

Implements OCP MX v1.1.0 compliant microscaling (G=32, UE8M0 power-of-two scales)
enhanced by:
  - Strictly block-local 5-stage Walsh-Hadamard transform U_g = diag(s_g) H_32
    (aligned 1:1 with G=32 UE8M0 blocks, zero inter-block outlier leakage, 0 B sign storage
    via deterministic PRNG seed `rot_seed`).
  - Midmax scale initialization (c_mid = 7.0 for MXFP4 E2M1, c_mid = 28.0 for MXFP6 E3M2)
    with {e_0 - 1, e_0, e_0 + 1} local exponent refinement against L2 or Hessian curvature.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple
import math
import torch

from .laws import (
    FrankMode,
    assert_finite_weight,
    assert_nested_group_geometry,
)
from .mode_n import (
    decode_e2m1_codes,
    pack_nibbles,
    quantize_e2m1_codes,
    unpack_nibbles,
)

UE8M0_BIAS = 127
MXFP4_CMID = 7.0
MXFP6_E3M2_MAX = 28.0
MXFP6_CMID = 28.0


def _build_e3m2_tables() -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact OCP MX FP6 E3M2 codebook (6-bit: 1 sign, 3 exp bias=3, 2 mantissa).

    Positive codes 0..31:
      - exp == 0: subnormal = (mant / 4) * 2^-2 = mant * 0.0625 -> {0, 0.0625, 0.125, 0.1875}
      - 1 <= exp <= 7: normal = (1 + mant / 4) * 2^(exp - 3) -> up to 1.75 * 16 = 28.0
    Negative codes 32..63: -pos[code - 32].
    """
    pos = []
    for code in range(32):
        exp = (code >> 2) & 0x7
        mant = code & 0x3
        if exp == 0:
            v = (mant / 4.0) * (2.0 ** -2)
        else:
            v = (1.0 + mant / 4.0) * (2.0 ** (exp - 3))
        pos.append(v)
    pos_t = torch.tensor(pos, dtype=torch.float32)
    all_t = torch.cat([pos_t, -pos_t], dim=0)
    thr_t = 0.5 * (pos_t[:-1] + pos_t[1:])
    return pos_t, all_t, thr_t


E3M2_POS_VALUES, E3M2_ALL_VALUES, E3M2_THRESHOLDS = _build_e3m2_tables()
_DEVICE_E3M2_TABLES: dict[torch.device, torch.Tensor] = {}
_DEVICE_E3M2_THRESHOLDS: dict[torch.device, torch.Tensor] = {}
_DEVICE_H32_MATS: dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}
_BLOCK_SIGNS_CACHE: dict[Tuple[int, int, str, torch.dtype], torch.Tensor] = {}


def _get_e3m2_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return E3M2_ALL_VALUES
    tbl = _DEVICE_E3M2_TABLES.get(device)
    if tbl is None:
        tbl = E3M2_ALL_VALUES.to(device=device)
        _DEVICE_E3M2_TABLES[device] = tbl
    return tbl


def _get_e3m2_thresholds(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return E3M2_THRESHOLDS
    tbl = _DEVICE_E3M2_THRESHOLDS.get(device)
    if tbl is None:
        tbl = E3M2_THRESHOLDS.to(device=device)
        _DEVICE_E3M2_THRESHOLDS[device] = tbl
    return tbl


def quantize_e3m2_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize float tensor to 6-bit E3M2 codes (uint8 in [0, 63])."""
    thr = _get_e3m2_thresholds(x.device)
    xf = x.to(torch.float32)
    sign = (xf < 0).to(torch.uint8) << 5
    ax = xf.abs()
    mag = torch.bucketize(ax, thr, right=False).to(torch.uint8)
    code = torch.where(mag == 0, torch.zeros_like(mag), sign | mag)
    return code


def decode_e3m2_codes(codes: torch.Tensor) -> torch.Tensor:
    """Decode 6-bit E3M2 codes (uint8 in [0, 63]) to float32."""
    tbl = _get_e3m2_table(codes.device)
    return tbl[(codes & 0x3F).to(torch.int32)]


def pack_fp6(codes: torch.Tensor) -> torch.Tensor:
    """Pack 6-bit codes [..., K] (K % 4 == 0) into [..., 3*K//4] uint8 (4 codes -> 3 bytes)."""
    if codes.shape[-1] % 4 != 0:
        raise ValueError(f"Last dimension must be divisible by 4 for FP6 packing, got {codes.shape[-1]}")
    c = (codes.to(torch.uint8) & 0x3F).reshape(*codes.shape[:-1], codes.shape[-1] // 4, 4)
    c0, c1, c2, c3 = c[..., 0], c[..., 1], c[..., 2], c[..., 3]
    b0 = c0 | ((c1 & 0x03) << 6)
    b1 = (c1 >> 2) | ((c2 & 0x0F) << 4)
    b2 = (c2 >> 4) | (c3 << 2)
    out = torch.stack((b0, b1, b2), dim=-1).reshape(*codes.shape[:-1], (codes.shape[-1] * 3) // 4)
    return out.contiguous()


def unpack_fp6(packed: torch.Tensor) -> torch.Tensor:
    """Unpack [..., 3*K//4] uint8 into [..., K] uint8 6-bit codes in [0, 63]."""
    if packed.dtype != torch.uint8:
        raise TypeError(f"packed must be uint8, got {packed.dtype}")
    if packed.shape[-1] % 3 != 0:
        raise ValueError(f"Packed FP6 byte width must be divisible by 3, got {packed.shape[-1]}")
    b = packed.reshape(*packed.shape[:-1], packed.shape[-1] // 3, 3)
    b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
    c0 = b0 & 0x3F
    c1 = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    c2 = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    c3 = (b2 >> 2) & 0x3F
    out = torch.stack((c0, c1, c2, c3), dim=-1).reshape(*packed.shape[:-1], (packed.shape[-1] // 3) * 4)
    return out.contiguous()


def encode_ue8m0(exp_unbiased: torch.Tensor) -> torch.Tensor:
    """Encode unbiased integer exponent e into UE8M0 uint8 (e + 127, clamped to [0, 254])."""
    return torch.clamp(exp_unbiased.to(torch.int32) + UE8M0_BIAS, min=0, max=254).to(torch.uint8)


def decode_ue8m0(codes: torch.Tensor, validate: bool = True) -> torch.Tensor:
    """Decode UE8M0 uint8 codes in [0, 254] to float32 power-of-two scales 2^(code - 127)."""
    if codes.dtype != torch.uint8:
        raise TypeError(f"UE8M0 codes must be uint8, got {codes.dtype}")
    if validate and (codes == 255).any():
        raise ValueError("UE8M0 contains NaN code 255")
    exp = codes.to(torch.float32) - float(UE8M0_BIAS)
    return torch.exp2(exp)


# =============================================================================
# Strictly Block-Local 5-Stage Walsh-Hadamard H_32 + Deterministic Signs
# =============================================================================


def hadamard32_butterfly(x: torch.Tensor) -> torch.Tensor:
    """Apply exact normalized 32-point Walsh-Hadamard transform H_32 via 5 butterfly stages.

    Mirrors the 5-instruction warp `__shfl_xor_sync` butterfly (stride 1, 2, 4, 8, 16)
    with normalization factor 1 / sqrt(32). Operates on the last dimension (must be 32).
    """
    if x.shape[-1] != 32:
        raise ValueError(f"hadamard32_butterfly expects last dim 32, got {x.shape[-1]}")
    y = x.to(torch.float32)
    orig_shape = y.shape
    for stage in range(5):
        stride = 1 << stage
        y = y.reshape(*orig_shape[:-1], 32 // (2 * stride), 2, stride)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*orig_shape)
    return y * (1.0 / math.sqrt(32.0))


def build_h32_matrix(device: Optional[torch.device] = None, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Explicit 32x32 orthonormal H_32 matrix (symmetric & involutory: H_32^2 = I_32), cached per device."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (dev, dtype)
    cached = _DEVICE_H32_MATS.get(key)
    if cached is not None:
        return cached
    eye = torch.eye(32, device=torch.device("cpu"), dtype=torch.float32)
    h32 = hadamard32_butterfly(eye).to(device=dev, dtype=dtype).contiguous()
    _DEVICE_H32_MATS[key] = h32
    return h32


def generate_block_signs(
    num_blocks: int,
    rot_seed: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic +/-1 sign vectors s_g of shape [num_blocks, 32] (0 B storage).

    Uses a SplitMix64-style deterministic PRNG keyed only by `rot_seed` so CPU and
    CUDA/XPU produce bit-identical sign vectors independent of PyTorch RNG backend.
    """
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (int(num_blocks), int(rot_seed), str(dev), dtype)
    cached = _BLOCK_SIGNS_CACHE.get(key)
    if cached is not None:
        return cached
    if rot_seed == 0:
        signs = torch.ones((num_blocks, 32), device=dev, dtype=dtype)
    else:
        idx = torch.arange(num_blocks * 32, dtype=torch.int64)
        # Deterministic bit-mixing (bijective splitmix-like hash in uint64 arithmetic via int64)
        z = (idx + int(rot_seed) * 0x9E3779B9) & 0x7FFFFFFFFFFFFFFF
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0x7FFFFFFFFFFFFFFF
        z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0x7FFFFFFFFFFFFFFF
        z = z ^ (z >> 16)
        bits = (z & 1).to(dtype)
        signs = (bits * 2.0 - 1.0).reshape(num_blocks, 32).to(device=dev).contiguous()
    if len(_BLOCK_SIGNS_CACHE) > 64:
        _BLOCK_SIGNS_CACHE.clear()
    _BLOCK_SIGNS_CACHE[key] = signs
    return signs


def apply_block_u32(x: torch.Tensor, rot_seed: int) -> torch.Tensor:
    """Apply block-local orthogonal transform U_g = diag(s_g) H_32 on the right:
    tilde_x_g = x_g @ U_g = (x_g * s_g) @ H_32.

    If rot_seed == 0, U_g = I_32 (identity).
    Input shape: [..., K] with K % 32 == 0.
    """
    k = x.shape[-1]
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)
    if rot_seed == 0:
        return x.to(torch.float32)
    num_blocks = k // 32
    signs = generate_block_signs(num_blocks, rot_seed, device=x.device, dtype=torch.float32)
    xb = x.to(torch.float32).reshape(*x.shape[:-1], num_blocks, 32)
    if x.device.type in ("cuda", "xpu"):
        h32 = build_h32_matrix(device=x.device, dtype=torch.float32)
        return torch.matmul(xb * signs, h32).reshape(*x.shape)
    return hadamard32_butterfly(xb * signs).reshape(*x.shape)


def apply_block_u32_inverse(x_rot: torch.Tensor, rot_seed: int) -> torch.Tensor:
    """Apply inverse U_g^T = H_32 diag(s_g) on the right:
    x_g = (x_rot_g @ H_32) * s_g.

    Satisfies apply_block_u32_inverse(apply_block_u32(x, seed), seed) == x.
    """
    k = x_rot.shape[-1]
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)
    if rot_seed == 0:
        return x_rot.to(torch.float32)
    num_blocks = k // 32
    signs = generate_block_signs(num_blocks, rot_seed, device=x_rot.device, dtype=torch.float32)
    xb = x_rot.to(torch.float32).reshape(*x_rot.shape[:-1], num_blocks, 32)
    if x_rot.device.type in ("cuda", "xpu"):
        h32 = build_h32_matrix(device=x_rot.device, dtype=torch.float32)
        return (torch.matmul(xb, h32) * signs).reshape(*x_rot.shape)
    return (hadamard32_butterfly(xb) * signs).reshape(*x_rot.shape)


@dataclass
class MXTensor:
    """Quantized Mode-M MXFP4 (4.25 bpw) or MXFP6-E3M2 (6.25 bpw) weight tensor."""

    w_packed: torch.Tensor  # [N, K//2] uint8 (MXFP4) or [N, 3*K//4] uint8 (MXFP6)
    w_scales: torch.Tensor  # [N, K//32] uint8 (UE8M0)
    shape: Tuple[int, int]
    rot_seed: int = 1337
    bits: int = 4  # 4 (MXFP4 E2M1) or 6 (MXFP6 E3M2)
    group_size: int = 32
    fusion_group: int = 0
    mode: FrankMode = FrankMode.MODE_M_MXFP4_H32

    @property
    def effective_bpw(self) -> float:
        n, k = self.shape
        return 8.0 * (self.w_packed.numel() + self.w_scales.numel()) / float(n * k)

    def dequantize(
        self, dtype: torch.dtype = torch.float32, undo_rotation: bool = True
    ) -> torch.Tensor:
        return dequantize_mx(self, dtype=dtype, undo_rotation=undo_rotation)


def quantize_mxfp4_naive_rtn(
    weight: torch.Tensor, fusion_group: int = 0
) -> MXTensor:
    """Baseline naive RTN MXFP4 (no H_32 rotation, ceiling max/6.0 scale) for benchmarks."""
    assert_finite_weight(weight, "weight")
    if weight.ndim != 2:
        raise ValueError(f"MX weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    wf = weight.to(torch.float32)
    blocks = wf.reshape(n, k // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    nonzero_blk = amax > 0.0
    safe_amax = torch.where(nonzero_blk, amax, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(safe_amax / 6.0)).to(torch.int32)
    scale_codes = torch.where(nonzero_blk, encode_ue8m0(exp), torch.zeros_like(exp, dtype=torch.uint8))
    scales = decode_ue8m0(scale_codes)
    safe_scales = torch.where(nonzero_blk, scales, torch.ones_like(scales)).unsqueeze(-1)
    q_codes = quantize_e2m1_codes(blocks / safe_scales)
    q_codes = torch.where(nonzero_blk.unsqueeze(-1), q_codes, torch.zeros_like(q_codes))

    return MXTensor(
        w_packed=pack_nibbles(q_codes.reshape(n, k)),
        w_scales=scale_codes.contiguous(),
        shape=(n, k),
        rot_seed=0,
        bits=4,
        fusion_group=fusion_group,
        mode=FrankMode.MODE_M_MXFP4_H32,
    )


def _quantize_mx_core(
    weight: torch.Tensor,
    bits: int,
    rot_seed: int = 1337,
    fusion_group: int = 0,
    hessian_blocks: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    c_mid: Optional[float] = None,
    fisher_seed_candidates: int = 4,
) -> MXTensor:
    assert_finite_weight(weight, "weight")
    if weight.ndim != 2:
        raise ValueError(f"MX weight must be 2D [N, K], got shape {tuple(weight.shape)}")
    if bits not in (4, 6):
        raise ValueError(f"Mode-M supports bits in (4, 6), got {bits}")

    n, k = weight.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)
    num_blocks = k // 32

    rf: Optional[torch.Tensor] = None
    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (n,):
            raise ValueError(f"row_fisher must have shape ({n},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        rf = row_fisher.to(device=weight.device, dtype=torch.float32)

    q_fn = quantize_e2m1_codes if bits == 4 else quantize_e3m2_codes
    d_fn = decode_e2m1_codes if bits == 4 else decode_e3m2_codes
    cmid_val = (MXFP4_CMID if bits == 4 else MXFP6_CMID) if c_mid is None else float(c_mid)
    mode = FrankMode.MODE_M_MXFP4_H32 if bits == 4 else FrankMode.MODE_M_MXFP6_H32

    use_triton = hessian_blocks is None and weight.device.type in ("cuda", "xpu")
    if use_triton:
        from .quant_triton import quant_triton_available, triton_quantize_mx

        use_triton = quant_triton_available(weight.device)

    if use_triton:
        # Row-chunked GPU H_32 rotation + register-fused Triton Midmax & packing (peak VRAM < 450 MB!)
        chunk_rows = max(1, min(n, max(1, 33_554_432 // max(1, k))))
        packed_cols = (k // 2) if bits == 4 else ((3 * k) // 4)

        def _run_seed_triton(seed_val: int, write_out: bool = True, write_err: bool = False):
            out_p = torch.empty((n, packed_cols), device=weight.device, dtype=torch.uint8) if write_out else None
            out_s = torch.empty((n, num_blocks), device=weight.device, dtype=torch.uint8) if write_out else None
            out_e = torch.empty((n, num_blocks), device=weight.device, dtype=torch.float32) if write_err else None
            for r0 in range(0, n, chunk_rows):
                r1 = min(n, r0 + chunk_rows)
                w_rot_c = apply_block_u32(weight[r0:r1], rot_seed=seed_val)
                cp, cs, ce = triton_quantize_mx(
                    w_rot_c, bits=bits, cmid_val=cmid_val, write_out=write_out, write_err=write_err
                )
                if write_out and out_p is not None and out_s is not None and cp is not None and cs is not None:
                    out_p[r0:r1] = cp
                    out_s[r0:r1] = cs
                if write_err and out_e is not None and ce is not None:
                    out_e[r0:r1] = ce
                del w_rot_c, cp, cs, ce
            return out_e, out_s, out_p

        if rf is not None and rot_seed != 0 and fisher_seed_candidates > 1 and int(fusion_group) == 0:
            best_obj = float("inf")
            chosen_seed = rot_seed
            for offset in range(int(fisher_seed_candidates)):
                cand_seed = int(rot_seed) + offset
                err_mat, _, _ = _run_seed_triton(cand_seed, write_out=False, write_err=True)
                assert err_mat is not None
                obj = float((err_mat.sum(dim=-1) * rf).sum().item())
                if obj < best_obj:
                    best_obj = obj
                    chosen_seed = cand_seed
            rot_seed = chosen_seed
        _, best_scale_codes, packed = _run_seed_triton(rot_seed, write_out=True, write_err=False)
        assert best_scale_codes is not None and packed is not None
        return MXTensor(
            w_packed=packed.contiguous(),
            w_scales=best_scale_codes.contiguous(),
            shape=(n, k),
            rot_seed=rot_seed,
            bits=bits,
            fusion_group=fusion_group,
            mode=mode,
        )

    chunk_rows = max(1, min(n, max(1, 16_777_216 // max(1, k))))
    packed_cols = (k // 2) if bits == 4 else ((3 * k) // 4)

    def _run_seed(seed_val: int, need_codes: bool = True) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h_rot_blk: Optional[torch.Tensor] = None
        if hessian_blocks is not None:
            assert_finite_weight(hessian_blocks, "hessian_blocks")
            if hessian_blocks.shape != (num_blocks, 32, 32):
                raise ValueError(
                    f"hessian_blocks must have shape ({num_blocks}, 32, 32), got {tuple(hessian_blocks.shape)}"
                )
            if seed_val != 0:
                h32 = build_h32_matrix(device=weight.device, dtype=torch.float32)
                signs = generate_block_signs(num_blocks, seed_val, device=weight.device, dtype=torch.float32)
                u_g = signs.unsqueeze(-1) * h32.unsqueeze(0)
                hb = hessian_blocks.to(device=weight.device, dtype=torch.float32)
                h_rot_blk = torch.einsum("bji,bjk,bkl->bil", u_g, hb, u_g)
            else:
                h_rot_blk = hessian_blocks.to(device=weight.device, dtype=torch.float32)

        out_err = torch.empty((n, num_blocks), device=weight.device, dtype=torch.float32)
        out_sc = torch.empty((n, num_blocks), device=weight.device, dtype=torch.uint8)
        out_packed = torch.empty((n, packed_cols), device=weight.device, dtype=torch.uint8) if need_codes else None

        for r0 in range(0, n, chunk_rows):
            r1 = min(n, r0 + chunk_rows)
            w_rot_c = apply_block_u32(weight[r0:r1].to(torch.float32), rot_seed=seed_val)
            blk_c = w_rot_c.reshape(r1 - r0, num_blocks, 32)
            amax_c = blk_c.abs().amax(dim=-1)
            nz_c = amax_c > 0.0
            safe_amax = torch.where(nz_c, amax_c, torch.ones_like(amax_c))
            e0 = torch.ceil(torch.log2(safe_amax / cmid_val)).to(torch.int32)

            best_err = torch.full((r1 - r0, num_blocks), float("inf"), device=weight.device, dtype=torch.float32)
            best_sc = torch.zeros((r1 - r0, num_blocks), device=weight.device, dtype=torch.uint8)
            has_best = torch.zeros((r1 - r0, num_blocks), device=weight.device, dtype=torch.bool)

            for delta in (-1, 0, 1):
                cand_codes = encode_ue8m0(e0 + delta)
                cand_codes = torch.where(nz_c, cand_codes, torch.zeros_like(cand_codes))
                cand_scales = decode_ue8m0(cand_codes, validate=False)
                safe_s = torch.where(nz_c, cand_scales, torch.ones_like(cand_scales)).unsqueeze(-1)

                q_codes = q_fn(blk_c / safe_s)
                q_codes = torch.where(nz_c.unsqueeze(-1), q_codes, torch.zeros_like(q_codes))
                w_hat = d_fn(q_codes) * cand_scales.unsqueeze(-1)
                diff = blk_c - w_hat

                if h_rot_blk is not None:
                    hd = torch.einsum("nbi,bij->nbj", diff, h_rot_blk)
                    err = (diff * hd).sum(dim=-1)
                else:
                    err = (diff * diff).sum(dim=-1)

                improved = (err < best_err) | (~has_best)
                best_err = torch.where(improved, err, best_err)
                best_sc = torch.where(improved, cand_codes, best_sc)
                has_best = has_best | improved

            out_err[r0:r1] = best_err
            out_sc[r0:r1] = best_sc
            if need_codes and out_packed is not None:
                bs = decode_ue8m0(best_sc, validate=False)
                safe_bs = torch.where(nz_c, bs, torch.ones_like(bs)).unsqueeze(-1)
                qc_final = q_fn(blk_c / safe_bs)
                qc_final = torch.where(nz_c.unsqueeze(-1), qc_final, torch.zeros_like(qc_final))
                flat_q = qc_final.reshape(r1 - r0, k)
                out_packed[r0:r1] = pack_nibbles(flat_q) if bits == 4 else pack_fp6(flat_q)

        return out_err, out_sc, out_packed

    if rf is not None and rot_seed != 0 and fisher_seed_candidates > 1 and int(fusion_group) == 0:
        best_obj = float("inf")
        chosen_seed = rot_seed
        for offset in range(int(fisher_seed_candidates)):
            cand_seed = int(rot_seed) + offset
            err_mat, _, _ = _run_seed(cand_seed, need_codes=False)
            obj = float((err_mat.sum(dim=-1) * rf).sum().item())
            if obj < best_obj:
                best_obj = obj
                chosen_seed = cand_seed
        rot_seed = chosen_seed
    _, best_scale_codes, packed = _run_seed(rot_seed, need_codes=True)
    assert packed is not None
    return MXTensor(
        w_packed=packed.contiguous(),
        w_scales=best_scale_codes.contiguous(),
        shape=(n, k),
        rot_seed=rot_seed,
        bits=bits,
        fusion_group=fusion_group,
        mode=mode,
    )


def quantize_mxfp4_3d_moe(
    weight_3d: torch.Tensor,
    *,
    rot_seed: int = 1337,
    device: Optional[torch.device] = None,
    chunk_experts: Optional[int] = None,
) -> MXTensor:
    """Fast GPU-batched 3D packed MoE `[E, N, K]` MXFP4+H_32 quantizer (GPU isfinite + zero torch.cat)."""
    from .mode_n import _gpu_chunk_experts

    if not isinstance(weight_3d, torch.Tensor):
        raise TypeError(f"weight_3d must be a torch.Tensor, got {type(weight_3d).__name__}")
    if weight_3d.numel() == 0:
        raise ValueError(f"weight_3d must be non-empty, got shape {tuple(weight_3d.shape)}")
    if weight_3d.ndim != 3:
        raise ValueError(f"Expected 3D MoE tensor [E, N, K], got {tuple(weight_3d.shape)}")
    e_cnt, n_out, k_in = int(weight_3d.shape[0]), int(weight_3d.shape[1]), int(weight_3d.shape[2])
    assert_nested_group_geometry(k_in, group_size=16, superblock_size=32)

    dev = weight_3d.device if device is None else device
    total_rows = e_cnt * n_out
    w2d_src = weight_3d.detach().reshape(total_rows, k_in)
    if chunk_experts is None:
        chunk_e = _gpu_chunk_experts(dev, e_cnt, n_out, k_in, w2d_src.element_size())
    else:
        chunk_e = max(1, min(e_cnt, int(chunk_experts)))

    if chunk_e == e_cnt and dev.type in ("cuda", "xpu"):
        w_dev = w2d_src.to(device=dev)
        qt = quantize_mxfp4(w_dev, rot_seed=int(rot_seed), fusion_group=0)
        out = MXTensor(
            w_packed=qt.w_packed.to("cpu").contiguous(),
            w_scales=qt.w_scales.to("cpu").contiguous(),
            shape=(total_rows, k_in),
            rot_seed=qt.rot_seed,
            bits=4,
            fusion_group=0,
            mode=FrankMode.MODE_M_MXFP4_H32,
        )
        del w_dev, qt
        return out

    w_p_all = torch.empty((total_rows, k_in // 2), dtype=torch.uint8)
    w_s_all = torch.empty((total_rows, k_in // 32), dtype=torch.uint8)
    for e0 in range(0, e_cnt, chunk_e):
        e1 = min(e_cnt, e0 + chunk_e)
        r0 = e0 * n_out
        r1 = e1 * n_out
        wc = w2d_src[r0:r1].to(device=dev)
        qc = quantize_mxfp4(wc, rot_seed=int(rot_seed), fusion_group=0)
        w_p_all[r0:r1].copy_(qc.w_packed.to("cpu"))
        w_s_all[r0:r1].copy_(qc.w_scales.to("cpu"))
        del wc, qc

    return MXTensor(
        w_packed=w_p_all,
        w_scales=w_s_all,
        shape=(total_rows, k_in),
        rot_seed=int(rot_seed),
        bits=4,
        fusion_group=0,
        mode=FrankMode.MODE_M_MXFP4_H32,
    )


def quantize_mxfp4(
    weight: torch.Tensor,
    rot_seed: int = 1337,
    fusion_group: int = 0,
    hessian_blocks: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
) -> MXTensor:
    """Mode-M MXFP4 (4.25 bpw) with block-local H_32 + Midmax + optional output-Fisher D_G."""
    return _quantize_mx_core(
        weight,
        bits=4,
        rot_seed=rot_seed,
        fusion_group=fusion_group,
        hessian_blocks=hessian_blocks,
        row_fisher=row_fisher,
    )


def quantize_mxfp6(
    weight: torch.Tensor,
    rot_seed: int = 1337,
    fusion_group: int = 0,
    hessian_blocks: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
) -> MXTensor:
    """Mode-M MXFP6-E3M2 (6.25 bpw) with block-local H_32 + Midmax + optional output-Fisher D_G."""
    return _quantize_mx_core(
        weight,
        bits=6,
        rot_seed=rot_seed,
        fusion_group=fusion_group,
        hessian_blocks=hessian_blocks,
        row_fisher=row_fisher,
    )


def quantize_mx_block_candidates(
    wb_rot: torch.Tensor,
    s_b: torch.Tensor,
    bits: int = 4,
    cmid_val: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize one [N, 32] H_32-rotated block searching UE8M0 {e0-1, e0, e0+1} under Schur precision S_b [32, 32].

    Returns `(best_scale_codes [N], best_q_codes [N, 32], best_w_hat [N, 32])`.
    """
    if wb_rot.ndim != 2 or wb_rot.shape[1] != 32:
        raise ValueError(f"Expected [N, 32] block, got {tuple(wb_rot.shape)}")
    if bits not in (4, 6):
        raise ValueError(f"Mode-M supports bits in (4, 6), got {bits}")

    n = int(wb_rot.shape[0])
    dev = wb_rot.device
    wb_f = wb_rot.to(torch.float32)
    s_b_f = s_b.to(device=dev, dtype=torch.float32)
    q_fn = quantize_e2m1_codes if bits == 4 else quantize_e3m2_codes
    d_fn = decode_e2m1_codes if bits == 4 else decode_e3m2_codes
    cmid = (MXFP4_CMID if bits == 4 else MXFP6_CMID) if cmid_val is None else float(cmid_val)

    amax = wb_f.abs().amax(dim=-1)
    nz = amax > 0.0
    safe_amax = torch.where(nz, amax, torch.ones_like(amax))
    e0 = torch.ceil(torch.log2(safe_amax / cmid)).to(torch.int32)

    best_err = torch.full((n,), float("inf"), device=dev, dtype=torch.float32)
    best_sc = torch.zeros((n,), device=dev, dtype=torch.uint8)
    best_qc = torch.zeros((n, 32), device=dev, dtype=torch.uint8)
    best_what = torch.zeros((n, 32), device=dev, dtype=torch.float32)
    has_best = torch.zeros((n,), device=dev, dtype=torch.bool)

    for delta in (-1, 0, 1):
        cand_codes = encode_ue8m0(e0 + delta)
        cand_codes = torch.where(nz, cand_codes, torch.zeros_like(cand_codes))
        cand_scales = decode_ue8m0(cand_codes, validate=False)
        safe_s = torch.where(nz, cand_scales, torch.ones_like(cand_scales)).unsqueeze(-1)
        qc = q_fn(wb_f / safe_s)
        qc = torch.where(nz.unsqueeze(-1), qc, torch.zeros_like(qc))
        what = d_fn(qc) * cand_scales.unsqueeze(-1)
        diff = wb_f - what
        err = (diff * torch.matmul(diff, s_b_f)).sum(dim=-1)
        imp = (err < best_err) | (~has_best)
        best_err = torch.where(imp, err, best_err)
        best_sc = torch.where(imp, cand_codes, best_sc)
        best_qc = torch.where(imp.unsqueeze(-1), qc, best_qc)
        best_what = torch.where(imp.unsqueeze(-1), what, best_what)
        has_best = has_best | imp

    return best_sc, best_qc, best_what


def dequantize_mx(
    qtensor: MXTensor,
    dtype: torch.dtype = torch.float32,
    undo_rotation: bool = True,
    validate: bool = True,
) -> torch.Tensor:
    """Dequantize a Mode-M MXTensor back to float tensor.

    When `undo_rotation=False`, returns the weight in the block-Hadamard basis
    (ready to dot with H_32-rotated activations).
    """
    n, k = qtensor.shape
    if qtensor.bits == 4:
        codes = unpack_nibbles(qtensor.w_packed).reshape(n, k // 32, 32)
        vals = decode_e2m1_codes(codes)
    elif qtensor.bits == 6:
        codes = unpack_fp6(qtensor.w_packed).reshape(n, k // 32, 32)
        vals = decode_e3m2_codes(codes)
    else:
        raise ValueError(f"Unsupported MX bits={qtensor.bits}")

    scales = decode_ue8m0(qtensor.w_scales, validate=validate).unsqueeze(-1)
    w_rot = (vals * scales).reshape(n, k)
    if undo_rotation and qtensor.rot_seed != 0:
        w_out = apply_block_u32_inverse(w_rot, rot_seed=qtensor.rot_seed)
    else:
        w_out = w_rot
    return w_out.to(dtype)
