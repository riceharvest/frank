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


def _get_e3m2_table(device: torch.device) -> torch.Tensor:
    if device.type == "cpu":
        return E3M2_ALL_VALUES
    tbl = _DEVICE_E3M2_TABLES.get(device)
    if tbl is None:
        tbl = E3M2_ALL_VALUES.to(device=device)
        _DEVICE_E3M2_TABLES[device] = tbl
    return tbl


def quantize_e3m2_codes(x: torch.Tensor) -> torch.Tensor:
    """Quantize float tensor to 6-bit E3M2 codes (uint8 in [0, 63])."""
    thr = E3M2_THRESHOLDS.to(device=x.device, dtype=torch.float32)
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
    """Explicit 32x32 orthonormal H_32 matrix (symmetric & involutory: H_32^2 = I_32)."""
    eye = torch.eye(32, device=device, dtype=torch.float32)
    return hadamard32_butterfly(eye).to(dtype)


def generate_block_signs(
    num_blocks: int,
    rot_seed: int,
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Deterministic +/-1 sign vectors s_g of shape [num_blocks, 32] (0 B storage).

    Uses a SplitMix64-style deterministic PRNG keyed only by `rot_seed` so CPU and
    CUDA produce bit-identical sign vectors independent of PyTorch RNG backend.
    """
    if rot_seed == 0:
        return torch.ones((num_blocks, 32), device=device, dtype=dtype)
    idx = torch.arange(num_blocks * 32, dtype=torch.int64)
    # Deterministic bit-mixing (bijective splitmix-like hash in uint64 arithmetic via int64)
    z = (idx + int(rot_seed) * 0x9E3779B9) & 0x7FFFFFFFFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0x7FFFFFFFFFFFFFFF
    z = ((z ^ (z >> 16)) * 0x45D9F3B) & 0x7FFFFFFFFFFFFFFF
    z = z ^ (z >> 16)
    bits = (z & 1).to(dtype)
    signs = (bits * 2.0 - 1.0).reshape(num_blocks, 32)
    return signs.to(device=device)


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

    def _run_seed(seed_val: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Block-local 5-shuffle H_32 transform aligned 1:1 with G=32 UE8M0 blocks
        w_rot = apply_block_u32(weight.to(torch.float32), rot_seed=seed_val)
        blocks = w_rot.reshape(n, num_blocks, 32)
        amax = blocks.abs().amax(dim=-1)
        nonzero_blk = amax > 0.0
        safe_amax = torch.where(nonzero_blk, amax, torch.ones_like(amax))
        e0 = torch.ceil(torch.log2(safe_amax / cmid_val)).to(torch.int32)

        h_rot_blk: Optional[torch.Tensor] = None
        if hessian_blocks is not None:
            assert_finite_weight(hessian_blocks, "hessian_blocks")
            if hessian_blocks.shape != (num_blocks, 32, 32):
                raise ValueError(
                    f"hessian_blocks must have shape ({num_blocks}, 32, 32), got {tuple(hessian_blocks.shape)}"
                )
            if seed_val != 0:
                h32 = build_h32_matrix(device=w_rot.device, dtype=torch.float32)
                signs = generate_block_signs(num_blocks, seed_val, device=w_rot.device, dtype=torch.float32)
                u_g = signs.unsqueeze(-1) * h32.unsqueeze(0)
                hb = hessian_blocks.to(device=w_rot.device, dtype=torch.float32)
                h_rot_blk = torch.einsum("bji,bjk,bkl->bil", u_g, hb, u_g)
            else:
                h_rot_blk = hessian_blocks.to(device=w_rot.device, dtype=torch.float32)

        best_err = torch.full((n, num_blocks), float("inf"), device=w_rot.device, dtype=torch.float32)
        best_scale_codes = torch.zeros((n, num_blocks), device=w_rot.device, dtype=torch.uint8)
        best_q_codes = torch.zeros((n, num_blocks, 32), device=w_rot.device, dtype=torch.uint8)

        # Midmax refinement over {e0 - 1, e0, e0 + 1}
        for delta in (-1, 0, 1):
            cand_codes = encode_ue8m0(e0 + delta)
            cand_codes = torch.where(nonzero_blk, cand_codes, torch.zeros_like(cand_codes))
            cand_scales = decode_ue8m0(cand_codes)
            safe_s = torch.where(nonzero_blk, cand_scales, torch.ones_like(cand_scales)).unsqueeze(-1)

            q_codes = q_fn(blocks / safe_s)
            q_codes = torch.where(nonzero_blk.unsqueeze(-1), q_codes, torch.zeros_like(q_codes))
            w_hat = d_fn(q_codes) * cand_scales.unsqueeze(-1)
            diff = blocks - w_hat

            if h_rot_blk is not None:
                hd = torch.einsum("nbi,bij->nbj", diff, h_rot_blk)
                err = (diff * hd).sum(dim=-1)
            else:
                err = (diff * diff).sum(dim=-1)

            improved = err < best_err
            best_err = torch.where(improved, err, best_err)
            best_scale_codes = torch.where(improved, cand_codes, best_scale_codes)
            best_q_codes = torch.where(improved.unsqueeze(-1), q_codes, best_q_codes)

        return best_err, best_scale_codes, best_q_codes

    # When row_fisher is supplied with a nonzero rot_seed and NOT part of a fused projection group
    # (fusion_group == 0), pick the best block-local H_32 sign seed minimizing Fisher-weighted error
    # D_G[i] * err[i] (+0 B runtime cost!). Fused groups (qkv_proj / gate_up_proj) MUST share one
    # identical rot_seed across all members so vLLM attaches pre-quantized payloads with zero requant.
    if rf is not None and rot_seed != 0 and fisher_seed_candidates > 1 and int(fusion_group) == 0:
        best_obj = float("inf")
        chosen_seed = rot_seed
        best_scale_codes = None
        best_q_codes = None
        for offset in range(int(fisher_seed_candidates)):
            cand_seed = int(rot_seed) + offset
            err_mat, sc, qc = _run_seed(cand_seed)
            obj = float((err_mat.sum(dim=-1) * rf).sum().item())
            if obj < best_obj:
                best_obj = obj
                chosen_seed = cand_seed
                best_scale_codes = sc
                best_q_codes = qc
        assert best_scale_codes is not None and best_q_codes is not None
        rot_seed = chosen_seed
    else:
        _, best_scale_codes, best_q_codes = _run_seed(rot_seed)

    flat_q = best_q_codes.reshape(n, k)
    packed = pack_nibbles(flat_q) if bits == 4 else pack_fp6(flat_q)
    mode = FrankMode.MODE_M_MXFP4_H32 if bits == 4 else FrankMode.MODE_M_MXFP6_H32
    return MXTensor(
        w_packed=packed,
        w_scales=best_scale_codes.contiguous(),
        shape=(n, k),
        rot_seed=rot_seed,
        bits=bits,
        fusion_group=fusion_group,
        mode=mode,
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
