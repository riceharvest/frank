"""Frank Mode-C: 1.50-3.50 bpw Zero-SLM 0x3600 4 KiB-Aligned Slab Codec.

Strictly restricted by Law 2 to cold MoE experts (M_e << 32) and B=1 local
ultra-fit capacity tiers.

Key design properties:
  - Fractional 1/8 bpw grid: n16 in {24, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56}
    corresponding to 1.500 .. 3.500 bpw.
  - Each 16-element micro-tile splits into two 8-element sub-tiles of n8 = n16 // 2
    bits (12..28 bits, fitting in a single uint32 register).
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
VALID_N16_VALUES = (24, 28, 30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56)

# Mixed-radix bases for 8 lanes per sub-tile (n8 = n16 // 2 in [12, 14..28])
# Every tuple has length 8 and prod(radices) <= 2^n8 with near-100% bit efficiency.
_MIXED_RADIX_TABLE: Dict[int, Tuple[int, ...]] = {
    12: (3, 3, 3, 3, 3, 3, 2, 2),      # 2,916 <= 2^12 = 4,096 (1.500 bpw)
    14: (4, 4, 4, 3, 3, 3, 3, 3),      # 15,552 <= 2^14 = 16,384 (1.750 bpw)
    15: (4, 4, 4, 4, 4, 3, 3, 3),      # 27,648 <= 2^15 = 32,768 (1.875 bpw)
    16: (4, 4, 4, 4, 4, 4, 4, 4),      # 65,536 == 2^16 (2.000 bpw, exact 2-bit)
    17: (5, 5, 5, 4, 4, 4, 4, 4),      # 128,000 <= 2^17 = 131,072 (2.125 bpw)
    18: (5, 5, 5, 5, 5, 4, 4, 4),      # 200,000 <= 2^18 = 262,144 (2.250 bpw)
    19: (5, 5, 5, 5, 5, 5, 5, 5),      # 390,625 <= 2^19 = 524,288 (2.375 bpw)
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
    """Pack 1D int64/uint32 array of `nbits`-wide integers into a compact uint8 byte stream on `words.device`."""
    dev = words.device
    num_words = words.numel()
    total_bits = num_words * nbits
    total_bytes = (total_bits + 7) // 8
    if num_words == 0:
        return torch.empty((0,), device=dev, dtype=torch.uint8)

    if nbits == 16:
        w_i = words.reshape(-1).to(torch.int32)
        b0 = (w_i & 0xFF).to(torch.uint8)
        b1 = ((w_i >> 8) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1), dim=-1).reshape(-1).contiguous()

    if nbits == 24:
        w_i = words.reshape(-1).to(torch.int32)
        b0 = (w_i & 0xFF).to(torch.uint8)
        b1 = ((w_i >> 8) & 0xFF).to(torch.uint8)
        b2 = ((w_i >> 16) & 0xFF).to(torch.uint8)
        return torch.stack((b0, b1, b2), dim=-1).reshape(-1).contiguous()

    # Vectorized bit-packing in blocks of 8 words directly on `words.device` (no host roundtrip!)
    w_flat = words.reshape(-1).to(torch.int64)
    pad_words = (-num_words) % 8
    if pad_words:
        w_flat = torch.cat([w_flat, torch.zeros(pad_words, device=dev, dtype=torch.int64)])
    groups = w_flat.reshape(-1, 8)
    num_groups = groups.shape[0]
    out = torch.zeros((num_groups, nbits), device=dev, dtype=torch.uint8)
    for w_idx in range(8):
        bit_offset = w_idx * nbits
        byte_start = bit_offset // 8
        bit_shift = bit_offset % 8
        shifted = groups[:, w_idx] << bit_shift
        span = (nbits + bit_shift + 7) // 8
        for b in range(span):
            out[:, byte_start + b] |= ((shifted >> (8 * b)) & 0xFF).to(torch.uint8)
    return out.reshape(-1)[:total_bytes].contiguous()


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

    # Fast exact paths for byte-aligned widths (16-bit = 2.000 bpw, 24-bit = 3.000 bpw)
    if nbits == 16:
        b = raw[: num_words * 2].reshape(num_words, 2).to(torch.int64)
        return b[:, 0] | (b[:, 1] << 8)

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


def _resolve_mode_c_compute_device(src_device: torch.device) -> torch.device:
    if src_device.type in ("cuda", "xpu"):
        return src_device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def quantize_mode_c(
    weight: torch.Tensor,
    n16: int = 48,
    clip_percentile: float = 1.0,
) -> ModeCSlabTensor:
    """Quantize a 2D [N, K] weight or 3D [E_cold, N, K] cold-MoE stack to Mode-C 0x3600 slab.

    Args:
        weight: Float tensor of shape [N, K] or [E_cold, N, K] with K % 32 == 0.
        n16: Bits per 16-element micro-tile in {24, 28, ..., 56} (1.50..3.50 bpw).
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
    compute_dev = _resolve_mode_c_compute_device(w3.device)
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    rad_groups: Dict[int, list[int]] = {}
    strides: list[int] = []
    stride_acc = 1
    for lane_idx, r in enumerate(radices):
        rad_groups.setdefault(r, []).append(lane_idx)
        strides.append(stride_acc)
        stride_acc *= r
    strides_t = torch.tensor(strides, device=compute_dev, dtype=torch.int64)

    level_cache: Dict[int, torch.Tensor] = {}
    mid_cache: Dict[int, torch.Tensor] = {}
    for r in rad_groups:
        lv = _horner_levels_float(r, device=compute_dev)
        level_cache[r] = lv
        mid_cache[r] = 0.5 * (lv[:-1] + lv[1:])

    num_words_per_expert = n * (k // 8)
    unpadded_expert_bytes = (num_words_per_expert * n8 + 7) // 8
    slab_stride_bytes = pad_to_4kib(unpadded_expert_bytes)

    from .quant_triton import quant_triton_available, triton_quantize_mode_c_pack

    if quant_triton_available(compute_dev):
        elem_b = max(2, int(w3.element_size()))
        # Bound GPU working chunk to ~1 GiB (fits comfortably on 12 GB RTX 3060 & 32 GB B70)
        max_elems_chunk = (1024 * 1024 * 1024) // elem_b
        e_chunk = max(1, min(e_cold, max(1, max_elems_chunk // max(1, n * k))))
        if e_chunk >= e_cold and w3.device == compute_dev:
            w_dev = w3.contiguous()
            row_amax = w_dev.abs().amax(dim=-1).to(torch.float32) * float(clip_percentile)
            rs_eval = row_amax.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
            nonzero_row = row_amax > 0.0
            rs_eval = torch.where(nonzero_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
            rs_fp16 = rs_eval.to(torch.float16).contiguous()
            slabs = triton_quantize_mode_c_pack(
                w_dev,
                rs_fp16,
                n16=n16,
                unpadded_expert_bytes=unpadded_expert_bytes,
                slab_stride_bytes=slab_stride_bytes,
            )
            return ModeCSlabTensor(
                slab_payload=slabs,
                row_scales=rs_fp16,
                shape=orig_shape,
                n16=n16,
                magic=MODE_C_MAGIC,
                unpadded_expert_bytes=unpadded_expert_bytes,
                slab_stride_bytes=slab_stride_bytes,
            )

        row_scales_fp16 = torch.empty((e_cold, n), device=weight.device, dtype=torch.float16)
        slabs = torch.empty((e_cold, slab_stride_bytes), device=weight.device, dtype=torch.uint8)
        for e0 in range(0, e_cold, e_chunk):
            e1 = min(e_cold, e0 + e_chunk)
            w_src = w3[e0:e1].contiguous()
            if w_src.device.type == "cpu":
                if w_src.numel() * elem_b >= 1_048_576:
                    try:
                        w_dev = w_src.pin_memory().to(device=compute_dev, non_blocking=True)
                    except Exception:
                        w_dev = w_src.to(device=compute_dev)
                else:
                    w_dev = w_src.to(device=compute_dev)
            else:
                w_dev = w_src.to(device=compute_dev)
            row_amax = w_dev.abs().amax(dim=-1).to(torch.float32) * float(clip_percentile)
            rs_eval = row_amax.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
            nonzero_row = row_amax > 0.0
            rs_eval = torch.where(nonzero_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
            rs_fp16_c = rs_eval.to(torch.float16).contiguous()
            slabs_c = triton_quantize_mode_c_pack(
                w_dev,
                rs_fp16_c,
                n16=n16,
                unpadded_expert_bytes=unpadded_expert_bytes,
                slab_stride_bytes=slab_stride_bytes,
            )
            row_scales_fp16[e0:e1].copy_(rs_fp16_c.to(device=weight.device))
            slabs[e0:e1].copy_(slabs_c.to(device=weight.device))
            del w_dev, rs_fp16_c, slabs_c
        return ModeCSlabTensor(
            slab_payload=slabs,
            row_scales=row_scales_fp16,
            shape=orig_shape,
            n16=n16,
            magic=MODE_C_MAGIC,
            unpadded_expert_bytes=unpadded_expert_bytes,
            slab_stride_bytes=slab_stride_bytes,
        )

    row_scales_fp16 = torch.empty((e_cold, n), device=weight.device, dtype=torch.float16)
    slabs = torch.zeros((e_cold, slab_stride_bytes), device=weight.device, dtype=torch.uint8)

    # Bound peak VRAM to <= 64 MB per chunk across both experts and rows
    elems_per_row = max(1, k)
    expert_chunk = max(1, min(e_cold, max(1, 16_777_216 // max(1, n * elems_per_row))))
    row_chunk = max(1, min(n, max(1, 16_777_216 // max(1, expert_chunk * elems_per_row))))
    single_radix = len(rad_groups) == 1
    only_r = radices[0]

    for e0 in range(0, e_cold, expert_chunk):
        e1 = min(e_cold, e0 + expert_chunk)
        ce = e1 - e0
        pw_chunk_e = torch.empty((ce, n, k // 8), device=compute_dev, dtype=torch.int64)
        rs_chunk_e = torch.empty((ce, n), device=compute_dev, dtype=torch.float16)

        for r0 in range(0, n, row_chunk):
            r1 = min(n, r0 + row_chunk)
            wf = w3[e0:e1, r0:r1, :].to(device=compute_dev, dtype=torch.float32)

            row_amax = wf.abs().amax(dim=-1) * float(clip_percentile)  # [ce, chunk]
            rs_eval = row_amax.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
            nonzero_row = row_amax > 0.0
            rs_eval = torch.where(
                nonzero_row & (rs_eval == 0.0),
                torch.full_like(rs_eval, fp16_tiny),
                rs_eval,
            )
            rs_chunk_e[:, r0:r1] = rs_eval.to(torch.float16)

            safe_scale = torch.where(nonzero_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)
            w_norm = (wf / safe_scale).clamp(-1.0, 1.0)
            nz_3d = nonzero_row.unsqueeze(-1).unsqueeze(-1)
            if single_radix:
                codes = torch.bucketize(w_norm, mid_cache[only_r], right=False)
                codes_3d = torch.where(
                    nz_3d,
                    codes.reshape(ce, r1 - r0, k // 8, 8),
                    torch.zeros((1, 1, 1, 1), device=compute_dev, dtype=torch.int64),
                )
            else:
                wn_3d = w_norm.reshape(ce, r1 - r0, k // 8, 8)
                codes_3d = torch.zeros((ce, r1 - r0, k // 8, 8), device=compute_dev, dtype=torch.int64)
                for r, idxs in rad_groups.items():
                    c_r = torch.bucketize(wn_3d[..., idxs], mid_cache[r], right=False)
                    c_r = torch.where(nz_3d, c_r, torch.zeros_like(c_r))
                    codes_3d[..., idxs] = c_r
            pw_chunk_e[:, r0:r1, :] = (codes_3d * strides_t).sum(dim=-1)
            del wf, w_norm, codes_3d

        row_scales_fp16[e0:e1] = rs_chunk_e.to(device=weight.device)
        for ei in range(ce):
            packed_bytes = _pack_bits_u32(pw_chunk_e[ei].reshape(-1), nbits=n8)
            slabs[e0 + ei, : packed_bytes.numel()] = packed_bytes.to(device=weight.device)
        del pw_chunk_e, rs_chunk_e

    return ModeCSlabTensor(
        slab_payload=slabs.contiguous(),
        row_scales=row_scales_fp16.contiguous(),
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
    if slab.magic != MODE_C_MAGIC:
        raise ValueError(f"Invalid Mode-C magic 0x{slab.magic:04x}, expected 0x{MODE_C_MAGIC:04x}")
    if slab.slab_payload.shape[-1] % SLAB_ALIGNMENT_BYTES != 0:
        raise ValueError(
            f"Mode-C slab payload stride {slab.slab_payload.shape[-1]} is not 4 KiB aligned"
        )
    from .quant_triton import quant_triton_available, triton_dequant_mode_c

    if quant_triton_available(slab.slab_payload.device) and dtype in (torch.float32, torch.bfloat16, torch.float16):
        return triton_dequant_mode_c(
            slab.slab_payload,
            slab.row_scales,
            shape=slab.shape,
            n16=slab.n16,
            unpadded_expert_bytes=slab.unpadded_expert_bytes,
            dtype=dtype,
        )
    q_i8, scales = dequantize_mode_c_to_int8(slab)
    w = (q_i8.to(torch.float32) / 127.0) * scales.to(torch.float32).unsqueeze(-1)
    return w.to(dtype)


@dataclass
class _ModeCHessianBlockPlan:
    """Precomputed Block-512 & batched 16x16 Schur inverses reusable across clips & experts."""

    k: int
    outer_block: int
    work_dtype: torch.dtype
    woodbury: Optional[Tuple[float, float, torch.Tensor]]
    h_inv: Optional[torch.Tensor]
    blocks: Tuple[Tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor], ...]


def _build_mode_c_hessian_plan(
    k: int,
    dev: torch.device,
    *,
    h_inv: Optional[torch.Tensor] = None,
    woodbury: Optional[Tuple[float, float, torch.Tensor]] = None,
    outer_block: int = 512,
    use_float64_cpu: bool = False,
) -> _ModeCHessianBlockPlan:
    work_dtype = (
        torch.float32
        if dev.type in ("cuda", "xpu") or not use_float64_cpu
        else torch.float64
    )
    ob = max(32, int(outer_block))
    w_z_work = woodbury[2].to(device=dev, dtype=work_dtype) if woodbury is not None else None
    wb_work = (float(woodbury[0]), float(woodbury[1]), w_z_work) if (woodbury is not None and w_z_work is not None) else None
    h_inv_work = h_inv.to(device=dev, dtype=work_dtype) if h_inv is not None else None

    blocks = []
    eye_ob = torch.eye(min(ob, k), device=dev, dtype=work_dtype)
    for b0 in range(0, k, ob):
        b1 = min(k, b0 + ob)
        bw = b1 - b0
        if wb_work is not None:
            w_lam, w_alpha, w_zw = wb_work
            z_b = w_zw[:, b0:b1]
            eye_b = eye_ob if bw == eye_ob.shape[0] else torch.eye(bw, device=dev, dtype=work_dtype)
            h_inv_bb = (1.0 / w_lam) * eye_b - w_alpha * torch.matmul(z_b.T, z_b)
        else:
            assert h_inv_work is not None
            h_inv_bb = h_inv_work[b0:b1, b0:b1]
        s_bb = torch.linalg.inv(h_inv_bb)
        ns = bw // 16
        h_inv_16 = h_inv_bb.reshape(ns, 16, ns, 16).diagonal(dim1=0, dim2=2).permute(2, 0, 1)
        s_16_all = torch.linalg.inv(h_inv_16)
        blocks.append((b0, b1, h_inv_bb, s_bb, s_16_all))

    return _ModeCHessianBlockPlan(
        k=k,
        outer_block=ob,
        work_dtype=work_dtype,
        woodbury=wb_work,
        h_inv=h_inv_work,
        blocks=tuple(blocks),
    )


def _quantize_mode_c_2d_with_optional_ldlq(
    weight_2d: torch.Tensor,
    *,
    n16: int = 48,
    clip_percentile: float = 1.0,
    h_inv: Optional[torch.Tensor] = None,
    woodbury: Optional[Tuple[float, float, torch.Tensor]] = None,
    hessian_plan: Optional[_ModeCHessianBlockPlan] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize 2D [N, K] to `(row_scales_fp16 [N], packed_words [N, K//8], w_hat_f32 [N, K])`.

    When `hessian_plan`, `h_inv`, or `woodbury` is supplied, performs zero-sync Block-512
    + batched 16x16 Schur-Replay error feedback across `n16` tiles (FP32 on GPU).
    """
    n, k = int(weight_2d.shape[0]), int(weight_2d.shape[1])
    n8 = n16 // 2
    radices = _MIXED_RADIX_TABLE[n8]
    dev = weight_2d.device
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)

    wf = weight_2d.detach().to(device=dev, dtype=torch.float32)
    row_amax = wf.abs().amax(dim=-1) * float(clip_percentile)
    rs_fp16 = row_amax.clamp(min=0.0, max=fp16_max).to(torch.float16)
    rs_eval = rs_fp16.to(torch.float32)
    nonzero_row = row_amax > 0.0
    rs_eval = torch.where(nonzero_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
    rs_fp16 = rs_eval.to(torch.float16)
    safe_scale = torch.where(nonzero_row, rs_eval, torch.ones_like(rs_eval))  # [N]

    rad_groups: Dict[int, list[int]] = {}
    strides: list[int] = []
    stride_acc = 1
    for lane_idx, r in enumerate(radices):
        rad_groups.setdefault(r, []).append(lane_idx)
        strides.append(stride_acc)
        stride_acc *= r
    strides_t = torch.tensor(strides, device=dev, dtype=torch.int64)

    level_cache: Dict[int, torch.Tensor] = {}
    mid_cache: Dict[int, torch.Tensor] = {}
    for r in rad_groups:
        lv = _horner_levels_float(r, device=dev)
        level_cache[r] = lv
        mid_cache[r] = 0.5 * (lv[:-1] + lv[1:])

    packed_words = torch.empty((n, k // 8), device=dev, dtype=torch.int64)
    w_hat_out = torch.empty((n, k), device=dev, dtype=torch.float32)
    nz_col = nonzero_row.unsqueeze(-1)
    nz_3d = nonzero_row.unsqueeze(-1).unsqueeze(-1)
    rs_col = rs_eval.unsqueeze(-1)
    rs_3d = rs_eval.unsqueeze(-1).unsqueeze(-1)

    if hessian_plan is None and h_inv is None and woodbury is None:
        from .quant_triton import quant_triton_available, triton_mode_c_rtn_words_and_dequant

        if quant_triton_available(dev):
            pw_tri, wh_tri = triton_mode_c_rtn_words_and_dequant(wf, rs_fp16, n16)
            return rs_fp16, pw_tri, wh_tri

        # Row-chunked bucketize RTN (zero [N, K//8, r] memory blowup!)
        row_chunk = max(1, min(n, max(1, 16_777_216 // max(1, k))))
        for r0 in range(0, n, row_chunk):
            r1 = min(n, r0 + row_chunk)
            ss_c = safe_scale[r0:r1].unsqueeze(-1)
            nz_c = nz_3d[r0:r1]
            rs_c3 = rs_3d[r0:r1]
            wn = (wf[r0:r1] / ss_c).clamp(-1.0, 1.0)
            if len(rad_groups) == 1:
                r = radices[0]
                codes = torch.bucketize(wn, mid_cache[r], right=False)
                codes_3d = torch.where(nz_c, codes.reshape(r1 - r0, k // 8, 8), torch.zeros((1, 1, 1), device=dev, dtype=torch.int64))
                wh = torch.where(nz_c, level_cache[r][codes_3d] * rs_c3, torch.zeros((1, 1, 1), device=dev, dtype=torch.float32))
            else:
                wn_3d = wn.reshape(r1 - r0, k // 8, 8)
                codes_3d = torch.zeros((r1 - r0, k // 8, 8), device=dev, dtype=torch.int64)
                wh = torch.zeros((r1 - r0, k // 8, 8), device=dev, dtype=torch.float32)
                for r, idxs in rad_groups.items():
                    c_r = torch.bucketize(wn_3d[:, :, idxs], mid_cache[r], right=False)
                    c_r = torch.where(nz_c, c_r, torch.zeros_like(c_r))
                    codes_3d[:, :, idxs] = c_r
                    wh[:, :, idxs] = torch.where(nz_c, level_cache[r][c_r] * rs_c3, torch.zeros((1, 1, 1), device=dev, dtype=torch.float32))
            packed_words[r0:r1] = (codes_3d * strides_t).sum(dim=-1)
            w_hat_out[r0:r1] = wh.reshape(r1 - r0, k)
        return rs_fp16, packed_words, w_hat_out

    plan = hessian_plan
    if plan is None:
        plan = _build_mode_c_hessian_plan(
            k,
            dev,
            h_inv=h_inv,
            woodbury=woodbury,
            outer_block=512,
            use_float64_cpu=(dev.type == "cpu" and (n * k) <= 16_000_000),
        )

    work_dtype = plan.work_dtype
    w_work = wf.to(work_dtype).clone()
    wb_work = plan.woodbury
    h_inv_work = plan.h_inv
    ss_col = safe_scale.unsqueeze(-1)
    single_radix = len(rad_groups) == 1
    only_r = radices[0]
    from .quant_triton import quant_triton_available, triton_mode_c_rtn_words_and_dequant

    use_tri_sub = quant_triton_available(dev)

    for b0, b1, h_inv_bb, s_bb, s_16_all in plan.blocks:
        bw = b1 - b0
        ns = bw // 16
        w_orig_b = w_work[:, b0:b1].clone()
        w_blk = w_work[:, b0:b1]
        w_hat_b = torch.empty((n, bw), device=dev, dtype=work_dtype)

        for sub in range(ns):
            sc0 = sub * 16
            sc1 = sc0 + 16
            wb_s = w_blk[:, sc0:sc1]
            pw_idx = (b0 // 8) + 2 * sub
            if use_tri_sub:
                pw_sub, wh_16 = triton_mode_c_rtn_words_and_dequant(wb_s.to(torch.float32), rs_fp16, n16)
                packed_words[:, pw_idx : pw_idx + 2] = pw_sub
            else:
                wn = (wb_s.to(torch.float32) / ss_col).clamp(-1.0, 1.0)
                if single_radix:
                    codes_16 = torch.bucketize(wn, mid_cache[only_r], right=False)
                    codes_2x8 = torch.where(nz_3d, codes_16.reshape(n, 2, 8), torch.zeros((1, 1, 1), device=dev, dtype=torch.int64))
                    wh_16 = torch.where(nz_col, level_cache[only_r][codes_16] * rs_col, torch.zeros((1, 1), device=dev, dtype=torch.float32))
                else:
                    wn_2x8 = wn.reshape(n, 2, 8)
                    codes_2x8 = torch.zeros((n, 2, 8), device=dev, dtype=torch.int64)
                    wh_2x8 = torch.zeros((n, 2, 8), device=dev, dtype=torch.float32)
                    for r, idxs in rad_groups.items():
                        c_r = torch.bucketize(wn_2x8[:, :, idxs], mid_cache[r], right=False)
                        c_r = torch.where(nz_c if False else nz_3d, c_r, torch.zeros_like(c_r))
                        codes_2x8[:, :, idxs] = c_r
                        wh_2x8[:, :, idxs] = torch.where(nz_3d, level_cache[r][c_r] * rs_3d, torch.zeros((1, 1, 1), device=dev, dtype=torch.float32))
                    wh_16 = wh_2x8.reshape(n, 16)
                packed_words[:, pw_idx : pw_idx + 2] = (codes_2x8 * strides_t).sum(dim=-1)
            wh_16_w = wh_16.to(work_dtype)
            w_hat_b[:, sc0:sc1] = wh_16_w
            w_hat_out[:, b0 + sc0 : b0 + sc1] = wh_16

            if sc1 < bw:
                err_sub = wb_s - wh_16_w
                w_blk[:, sc1:] -= torch.matmul(
                    torch.matmul(err_sub, s_16_all[sub]),
                    h_inv_bb[sc0:sc1, sc1:],
                )

        if b1 < k:
            err_b = w_orig_b - w_hat_b
            if wb_work is not None:
                _, w_alpha, w_zw = wb_work
                coeff = float(w_alpha) * torch.matmul(torch.matmul(err_b, s_bb), w_zw[:, b0:b1].T)
                w_work[:, b1:] += torch.matmul(coeff, w_zw[:, b1:])
            else:
                assert h_inv_work is not None
                w_work[:, b1:] -= torch.matmul(torch.matmul(err_b, s_bb), h_inv_work[b0:b1, b1:])

    return rs_fp16, packed_words, w_hat_out


def pack_mode_c_2d_rows(
    row_scales_fp16: torch.Tensor,
    packed_words: torch.Tensor,
    n16: int,
    shape: Tuple[int, int],
) -> ModeCSlabTensor:
    """Pack `[N]` FP16 row scales and `[N, K//8]` mixed-radix words into a 4 KiB-aligned `ModeCSlabTensor`."""
    n, k = shape
    n8 = n16 // 2
    num_words = n * (k // 8)
    unpadded_expert_bytes = (num_words * n8 + 7) // 8
    slab_stride_bytes = pad_to_4kib(unpadded_expert_bytes)
    dev = packed_words.device
    from .quant_triton import quant_triton_available, triton_pack_words_to_slab

    if quant_triton_available(dev):
        slabs = triton_pack_words_to_slab(packed_words, n16, unpadded_expert_bytes, slab_stride_bytes)
    else:
        slabs = torch.zeros((1, slab_stride_bytes), device=dev, dtype=torch.uint8)
        packed_bytes = _pack_bits_u32(packed_words.reshape(-1), nbits=n8)
        slabs[0, : packed_bytes.numel()] = packed_bytes
    return ModeCSlabTensor(
        slab_payload=slabs.contiguous(),
        row_scales=row_scales_fp16.reshape(1, n).to(device=dev, dtype=torch.float16).contiguous(),
        shape=(n, k),
        n16=n16,
        magic=MODE_C_MAGIC,
        unpadded_expert_bytes=unpadded_expert_bytes,
        slab_stride_bytes=slab_stride_bytes,
    )


def __getattr__(name: str):
    if name in (
        "ModeCSchurReplayResult",
        "schur_replay_mode_c_quantize",
        "CompactRecipeDefaults",
        "get_compact_recipe_defaults",
        "Q2RecipeDefaults",
        "get_q2_recipe_defaults",
    ):
        from . import calibrate

        return getattr(calibrate, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
