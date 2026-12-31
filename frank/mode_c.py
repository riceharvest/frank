"""Frank Mode-C: 2.50-3.50 bpw Zero-SLM 0x3600 4 KiB-Aligned Cold-MoE Slab Codec.

Strictly restricted by Law 2 to cold MoE experts (M_e << 32) and B=1 local
ultra-fit capacity tiers.

Key design properties:
  - Fractional 1/8 bpw grid: n16 in {40, 42, 44, 46, 48, 50, 52, 54, 56}
    corresponding to 2.500 .. 3.500 bpw (step 0.125 bpw).
  - Each 16-element micro-tile splits into two 8-element sub-tiles of n8 = n16 // 2
    bits (20..28 bits, fitting in a single uint32 register).
  - Mixed-radix packing packs 8 algebraic codebook indices into exact n8 bits with
    zero SLM LUTs: register decode evaluates the 0x3600 Horner cubic polynomial
    f(u) = u * (c0 + c1 * u^2) directly to int8 in [-127, +127].
  - Raw expert payloads are padded to exact 4 KiB (4096 B) boundaries for zero-pad
    O_DIRECT NVMe/host streaming, with RAM-resident FP16 row scales.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import math
import torch

from .laws import (
    FrankMode,
    assert_finite_weight,
    assert_nested_group_geometry,
)

MODE_C_MAGIC = 0x3600
SLAB_ALIGNMENT_BYTES = 4096
VALID_N16_VALUES = (40, 42, 44, 46, 48, 50, 52, 54, 56)

# Mixed-radix bases for 8 lanes per sub-tile (n8 = n16 // 2 in [20..28])
# Every tuple has length 8 and prod(radices) <= 2^n8 with near-100% bit efficiency.
_MIXED_RADIX_TABLE: Dict[int, Tuple[int, ...]] = {
    20: (6, 6, 6, 6, 6, 5, 5, 5),      # 972,000 <= 2^20 = 1,048,576 (2.500 bpw)
    21: (6, 6, 6, 6, 6, 6, 6, 6),      # 1,679,616 <= 2^21 = 2,097,152 (2.625 bpw)
    22: (7, 7, 7, 7, 7, 6, 6, 6),      # 3,630,312 <= 2^22 = 4,194,304 (2.750 bpw)
    23: (7, 7, 7, 7, 7, 7, 7, 7),      # 5,764,801 <= 2^23 = 8,388,608 (2.875 bpw)
    24: (8, 8, 8, 8, 8, 8, 8, 8),      # 16,777,216 == 2^24 (3.000 bpw)
    25: (9, 9, 9, 9, 9, 8, 8, 8),      # 30,233,088 <= 2^25 = 33,554,432 (3.125 bpw)
    26: (10, 10, 10, 9, 9, 9, 9, 9),   # 59,049,000 <= 2^26 = 67,108,864 (3.250 bpw)
    27: (11, 11, 10, 10, 10, 10, 10, 10),  # 121,000,000 <= 2^27 = 134,217,728 (3.375 bpw)
    28: (12, 12, 11, 11, 11, 11, 11, 11),  # 255,104,784 <= 2^28 = 268,435,456 (3.500 bpw)
}

# 0x3600 Horner polynomial shaping constants:
# Maps normalized u in [-1, 1] -> int8 in [-127, +127] via u * (c0 + c1 * u^2)
# where c0 + c1 = 127.0, giving higher resolution near 0 (Gaussian weight density)
# and smooth coverage of heavy tails without any SLM lookup table!
# 0x3600 / 256.0 = 54.0 -> c0 = 54.0, c1 = 73.0 (54 + 73 = 127).
HORNER_C0 = float(MODE_C_MAGIC >> 8)  # 54.0
HORNER_C1 = 127.0 - HORNER_C0         # 73.0


def horner_0x3600_decode_int8(code: torch.Tensor, radix: int) -> torch.Tensor:
    """Zero-SLM algebraic register decode: map integer code in [0, radix-1]
    to int8 in [-127, +127] using Horner's method f(u) = round(u * (54 + 73 * u^2)).
    """
    u = (2.0 * code.to(torch.float32) / float(radix - 1)) - 1.0
    val = u * (HORNER_C0 + HORNER_C1 * (u * u))
    return torch.round(val).clamp(-127, 127).to(torch.int8)


def _horner_levels_float(radix: int, device: torch.device) -> torch.Tensor:
    codes = torch.arange(radix, device=device, dtype=torch.int32)
    return horner_0x3600_decode_int8(codes, radix).to(torch.float32) / 127.0


def pad_to_4kib(nbytes: int) -> int:
    """Round byte size up to exact 4 KiB (4096 B) boundary."""
    return ((int(nbytes) + SLAB_ALIGNMENT_BYTES - 1) // SLAB_ALIGNMENT_BYTES) * SLAB_ALIGNMENT_BYTES


def _pack_bits_u32(words: torch.Tensor, nbits: int) -> torch.Tensor:
    """Pack 1D int64/uint32 array of `nbits`-wide integers into a compact uint8 byte stream."""
    words_cpu = words.to(device="cpu", dtype=torch.int64).contiguous()
    num_words = words_cpu.numel()
    total_bits = num_words * nbits
    total_bytes = (total_bits + 7) // 8
    if num_words == 0:
        return torch.empty((0,), dtype=torch.uint8)

    # Vectorized bit-packing in blocks of 8 words (8 * nbits bits = nbits bytes, exact byte alignment!)
    pad_words = (-num_words) % 8
    if pad_words:
        words_cpu = torch.cat([words_cpu, torch.zeros(pad_words, dtype=torch.int64)])
    groups = words_cpu.reshape(-1, 8)  # [G, 8]
    # Pack 8 words of nbits bits (up to 8*28 = 224 bits = 28 bytes) into nbits bytes per group
    # Process via byte shifts cleanly using python/numpy uint8 accumulator
    import numpy as np

    g_np = groups.numpy()  # [G, 8], int64
    num_groups = g_np.shape[0]
    out = np.zeros((num_groups, nbits), dtype=np.uint8)
    for w_idx in range(8):
        bit_offset = w_idx * nbits
        byte_start = bit_offset // 8
        bit_shift = bit_offset % 8
        shifted = g_np[:, w_idx] << bit_shift
        # At most ceil((nbits + bit_shift) / 8) <= 5 bytes touched per word
        span = (nbits + bit_shift + 7) // 8
        for b in range(span):
            out[:, byte_start + b] |= ((shifted >> (8 * b)) & 0xFF).astype(np.uint8)
    flat = out.reshape(-1)[:total_bytes].copy()
    return torch.from_numpy(flat)


def _unpack_bits_u32(data: torch.Tensor, num_words: int, nbits: int) -> torch.Tensor:
    """Unpack compact uint8 byte stream back into 1D int64 tensor of `num_words` values on `data.device`."""
    device = data.device
    if num_words == 0:
        return torch.empty((0,), device=device, dtype=torch.int64)
    padded_words = ((num_words + 7) // 8) * 8
    num_groups = padded_words // 8
    needed_bytes = num_groups * nbits
    raw = data.to(dtype=torch.uint8).contiguous().reshape(-1)
    if raw.numel() < needed_bytes:
        padded = torch.zeros(needed_bytes, device=device, dtype=torch.uint8)
        padded[: raw.numel()] = raw
        raw = padded
    else:
        raw = raw[:needed_bytes]

    # Fast exact path for nbits == 24 (3.000 bpw, 3 bytes per word)
    if nbits == 24:
        b = raw[: num_words * 3].reshape(num_words, 3).to(torch.int64)
        return b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)

    g_bytes = raw.reshape(num_groups, nbits).to(torch.int64)
    words = torch.empty((num_groups, 8), device=device, dtype=torch.int64)
    mask = (1 << nbits) - 1
    for w_idx in range(8):
        bit_offset = w_idx * nbits
        byte_start = bit_offset // 8
        bit_shift = bit_offset % 8
        span = (nbits + bit_shift + 7) // 8
        acc = g_bytes[:, byte_start]
        for b in range(1, span):
            acc = acc | (g_bytes[:, byte_start + b] << (8 * b))
        words[:, w_idx] = (acc >> bit_shift) & mask
    return words.reshape(-1)[:num_words]


@dataclass
class ModeCSlabTensor:
    """Mode-C 4 KiB-aligned zero-SLM 0x3600 slab tensor (2D matrix or 3D cold-MoE stack)."""

    slab_payload: torch.Tensor  # [E_cold, slab_stride_4kib] uint8 (each expert 4 KiB aligned!)
    row_scales: torch.Tensor    # [E_cold, N] float16 (RAM-resident metadata)
    shape: Tuple[int, ...]      # (N, K) or (E_cold, N, K)
    n16: int                    # 40..56 step 2 (bpw = n16 / 16)
    magic: int = MODE_C_MAGIC
    unpadded_expert_bytes: int = 0
    slab_stride_bytes: int = 0
    mode: FrankMode = FrankMode.MODE_C_SLAB

    @property
    def target_bpw(self) -> float:
        return float(self.n16) / 16.0

    @property
    def effective_bpw(self) -> float:
        total_params = 1
        for d in self.shape:
            total_params *= d
        total_bytes = int(self.slab_payload.numel() + self.row_scales.numel() * 2)
        return 8.0 * total_bytes / float(total_params)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return dequantize_mode_c(self, dtype=dtype)


def quantize_mode_c(
    weight: torch.Tensor,
    n16: int = 48,
    clip_percentile: float = 1.0,
) -> ModeCSlabTensor:
    """Quantize a 2D [N, K] weight or 3D [E_cold, N, K] cold-MoE stack to Mode-C 0x3600 slab.

    Args:
        weight: Float tensor of shape [N, K] or [E_cold, N, K] with K % 32 == 0.
        n16: Bits per 16-element micro-tile in {40, 42, ..., 56} (2.50..3.50 bpw).
        clip_percentile: Row-wise max-abs clipping multiplier in (0, 1].
    """
    assert_finite_weight(weight, "weight")
    if n16 not in VALID_N16_VALUES:
        raise ValueError(f"n16 must be one of {VALID_N16_VALUES}, got {n16}")
    if weight.ndim not in (2, 3):
        raise ValueError(f"Mode-C weight must be 2D [N, K] or 3D [E, N, K], got {tuple(weight.shape)}")
    if not (0.0 < clip_percentile <= 1.0):
        raise ValueError(f"clip_percentile must be in (0, 1], got {clip_percentile}")

    orig_shape = tuple(weight.shape)
    if weight.ndim == 2:
        w3 = weight.unsqueeze(0)
    else:
        w3 = weight
    e_cold, n, k = w3.shape
    assert_nested_group_geometry(k, group_size=16, superblock_size=32)

    n8 = n16 // 2
    radices = _MIXED_RADIX_TABLE[n8]
    compute_dev = w3.device if w3.device.type == "cuda" else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)
    level_cache: Dict[int, torch.Tensor] = {}
    for r in radices:
        if r not in level_cache:
            level_cache[r] = _horner_levels_float(r, device=compute_dev)

    row_scales_fp16 = torch.empty((e_cold, n), device="cpu", dtype=torch.float16)
    packed_words = torch.empty((e_cold, n, k // 8), device="cpu", dtype=torch.int64)
    row_chunk = 4096

    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        wf = w3[:, r0:r1, :].to(device=compute_dev, dtype=torch.float32)

        row_amax = wf.abs().amax(dim=-1) * float(clip_percentile)  # [E, chunk]
        row_scales_f = row_amax.clamp(min=0.0, max=fp16_max)
        rs_fp16 = row_scales_f.to(torch.float16)
        rs_eval = rs_fp16.to(torch.float32)
        nonzero_row = row_amax > 0.0
        rs_eval = torch.where(
            nonzero_row & (rs_eval == 0.0),
            torch.full_like(rs_eval, fp16_tiny),
            rs_eval,
        )
        row_scales_fp16[:, r0:r1] = rs_eval.to(torch.float16).cpu()

        safe_scale = torch.where(nonzero_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)
        w_norm = (wf / safe_scale).clamp(-1.0, 1.0)
        w_norm = torch.where(nonzero_row.unsqueeze(-1), w_norm, torch.zeros_like(w_norm))

        # Reshape into 8-element sub-tiles: [E, chunk, K // 8, 8]
        subtiles = w_norm.reshape(e_cold, r1 - r0, k // 8, 8)
        pw_chunk = torch.zeros((e_cold, r1 - r0, k // 8), device=compute_dev, dtype=torch.int64)
        stride = 1
        for lane_idx, r in enumerate(radices):
            levels = level_cache[r]  # [r]
            code = (subtiles[..., lane_idx].unsqueeze(-1) - levels).abs().argmin(dim=-1)
            pw_chunk = pw_chunk + code.to(torch.int64) * stride
            stride *= r
        packed_words[:, r0:r1, :] = pw_chunk.cpu()
        del wf, w_norm, subtiles, pw_chunk

    num_words_per_expert = n * (k // 8)
    unpadded_expert_bytes = (num_words_per_expert * n8 + 7) // 8
    slab_stride_bytes = pad_to_4kib(unpadded_expert_bytes)

    slabs = torch.zeros((e_cold, slab_stride_bytes), dtype=torch.uint8)
    for e in range(e_cold):
        packed_bytes = _pack_bits_u32(packed_words[e].reshape(-1), nbits=n8)
        slabs[e, : packed_bytes.numel()] = packed_bytes

    return ModeCSlabTensor(
        slab_payload=slabs.to(device=weight.device).contiguous(),
        row_scales=row_scales_fp16.to(device=weight.device).contiguous(),
        shape=orig_shape,
        n16=n16,
        magic=MODE_C_MAGIC,
        unpadded_expert_bytes=unpadded_expert_bytes,
        slab_stride_bytes=slab_stride_bytes,
    )


def dequantize_mode_c_to_int8(slab: ModeCSlabTensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Decode Mode-C 0x3600 slab directly to (int8_weights in [-127, 127], fp16_row_scales).

    Executes the zero-SLM Horner cubic polynomial in registers without any LUT.
    """
    if slab.magic != MODE_C_MAGIC:
        raise ValueError(f"Invalid Mode-C magic 0x{slab.magic:04x}, expected 0x{MODE_C_MAGIC:04x}")
    if slab.slab_payload.shape[-1] % SLAB_ALIGNMENT_BYTES != 0:
        raise ValueError(
            f"Mode-C slab payload stride {slab.slab_payload.shape[-1]} is not 4 KiB aligned"
        )
    if len(slab.shape) == 2:
        e_cold, (n, k) = 1, slab.shape
    else:
        e_cold, n, k = slab.shape

    n8 = slab.n16 // 2
    radices = _MIXED_RADIX_TABLE[n8]
    num_words_per_expert = n * (k // 8)
    device = slab.slab_payload.device

    out_int8 = torch.empty((e_cold, n, k // 8, 8), device=device, dtype=torch.int8)
    for e in range(e_cold):
        words = _unpack_bits_u32(
            slab.slab_payload[e, : slab.unpadded_expert_bytes],
            num_words=num_words_per_expert,
            nbits=n8,
        ).to(device=device)
        words = words.reshape(n, k // 8)
        rem = words
        for lane_idx, r in enumerate(radices):
            code = rem % r
            rem = rem // r
            out_int8[e, :, :, lane_idx] = horner_0x3600_decode_int8(code, r)

    out_int8 = out_int8.reshape(e_cold, n, k)
    if len(slab.shape) == 2:
        return out_int8[0], slab.row_scales[0]
    return out_int8, slab.row_scales


def dequantize_mode_c(slab: ModeCSlabTensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize Mode-C 0x3600 slab to dense float tensor."""
    q_i8, scales = dequantize_mode_c_to_int8(slab)
    w = (q_i8.to(torch.float32) / 127.0) * scales.to(torch.float32).unsqueeze(-1)
    return w.to(dtype)
