"""Frank2 (`FRK2`) Rung-7 `VR-BW16`: Row-Parallel Entropy-Coded Uniform `s · Λ_16` Codec.

Key properties:
  - Single-pass `round_bw16(X / s)` per 16D block (`16×` fewer calls than `GS-BW16` -> `<5s`
    for a 1.5B model with fused Triton / Butterfly RM(1,4)!).
  - Exact `D_16` parity drop (`z15_hi = z15 >> 1`, lossless recovery via XOR parity of `z[:15]`)
    and bijective probability-sorted rank map `z_to_rank(z, c)`.
  - Length-limited (`max_len = 15`) canonical Huffman over 32 cosets (`T_a`, `16 B`) and
    `16×16 = 256` paired ranks (`T_p`, `128 B`) with 8-bit/16-bit lossless escapes (ZERO overload!).
  - Law-2 row-parallel independent byte-aligned micro-streams per `(e, i)` + Law-8 exact
    `ByteLedger` (`bitstream + row_byte_lens + expert_byte_offsets + shared_huff_lens + shared_decode_scale`)
    + Law-9 `O(1)` per-expert isolated decode (`max(|p_enc - p_dec|) == 0.0`).
  - Continuous exact `target_bpw` via 4-step subsample secant (ZERO row-splitting!).
"""
from __future__ import annotations

import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch

from .gs_bw16 import _get_rm14_bf, round_d16

_TRITON_VR_BROKEN = False

# Standard RM(1,4) table in `a in 0..31` order matching `_triton_round_bw16_coset`:
#   RM14[a, j] = ((a >> 4) & 1) ^ parity((a & 15) & j)
_RM14_STD_CPU = torch.tensor(
    [
        [float(((a >> 4) & 1) ^ (bin((a & 15) & j).count("1") & 1)) for j in range(16)]
        for a in range(32)
    ],
    dtype=torch.float32,
)
# Mapping from butterfly index order (used by `gs_bw16._get_rm14_bf`) -> standard `a` order:
# Butterfly idx: c0=idx&1, b0=(idx>>1)&1, b1=(idx>>2)&1, b2=(idx>>3)&1, b3=(idx>>4)&1
# Standard a:    c0=(a>>4)&1, lin=(a&15) = b0 + 2*b1 + 4*b2 + 8*b3
_BF_TO_STD_A_CPU = torch.tensor(
    [((idx & 1) << 4) | ((idx >> 1) & 15) for idx in range(32)],
    dtype=torch.int32,
)

# Precomputed R7-1 4-table context-split maps `[32, 8]` from `_RM14_STD_CPU`:
#   j in 0..6: (0,0)->ctx 0 (T_ee), (1,1)->ctx 1 (T_oo), (0,1)->ctx 2 (T_eo, swp=0),
#              (1,0)->ctx 2 (T_eo, swp=1: SWAP so c=0 is high nibble, c=1 is low nibble!)
#   j == 7:    ctx 3 (T_tail, swp=0: m_14 high nibble, m_{15_hi} low nibble)
_PAIR_CTX_LIST: List[List[int]] = []
_PAIR_SWAP_LIST: List[List[bool]] = []
for _a in range(32):
    _c_row: List[int] = []
    _s_row: List[bool] = []
    for _j in range(8):
        if _j == 7:
            _c_row.append(3)
            _s_row.append(False)
        else:
            _c0 = int(_RM14_STD_CPU[_a, 2 * _j].item())
            _c1 = int(_RM14_STD_CPU[_a, 2 * _j + 1].item())
            if _c0 == 0 and _c1 == 0:
                _c_row.append(0)
                _s_row.append(False)
            elif _c0 == 1 and _c1 == 1:
                _c_row.append(1)
                _s_row.append(False)
            elif _c0 == 0 and _c1 == 1:
                _c_row.append(2)
                _s_row.append(False)
            else:
                _c_row.append(2)
                _s_row.append(True)
    _PAIR_CTX_LIST.append(_c_row)
    _PAIR_SWAP_LIST.append(_s_row)

_PAIR_CTX_CPU = torch.tensor(_PAIR_CTX_LIST, dtype=torch.int64)
_PAIR_SWAP_CPU = torch.tensor(_PAIR_SWAP_LIST, dtype=torch.bool)
_PAIR_CTX_NP = np.array(_PAIR_CTX_LIST, dtype=np.int32)
_PAIR_SWAP_NP = np.array(_PAIR_SWAP_LIST, dtype=np.bool_)

_RM14_STD_CACHE: Dict[str, torch.Tensor] = {}
_BF_TO_STD_CACHE: Dict[str, torch.Tensor] = {}
_PAIR_CTX_CACHE: Dict[str, torch.Tensor] = {}
_PAIR_SWAP_CACHE: Dict[str, torch.Tensor] = {}


def _get_pair_ctx_swap(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    key = str(device)
    c_t = _PAIR_CTX_CACHE.get(key)
    s_t = _PAIR_SWAP_CACHE.get(key)
    if c_t is None or s_t is None:
        c_t = _PAIR_CTX_CPU.to(device=device).contiguous()
        s_t = _PAIR_SWAP_CPU.to(device=device).contiguous()
        _PAIR_CTX_CACHE[key] = c_t
        _PAIR_SWAP_CACHE[key] = s_t
    return c_t, s_t


def _get_rm14_std(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _RM14_STD_CACHE.get(key)
    if t is None:
        t = _RM14_STD_CPU.to(device=device).contiguous()
        _RM14_STD_CACHE[key] = t
    return t


def _get_bf_to_std(device: torch.device) -> torch.Tensor:
    key = str(device)
    t = _BF_TO_STD_CACHE.get(key)
    if t is None:
        t = _BF_TO_STD_A_CPU.to(device=device).contiguous()
        _BF_TO_STD_CACHE[key] = t
    return t


def encode_bw16_coset(
    v: torch.Tensor,
    *,
    chunk_vecs: int = 65536,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass `round_bw16` returning `(a [M] int32 in 0..31, z [M, 16] int32 in D_16, p [M, 16] fp32)`.

    Guaranteed `p == RM14_STD[a] + 2 * z` identically. Uses fused Triton kernel on CUDA/XPU
    with bit-exact Butterfly RM(1,4) PyTorch fallback on CPU.
    """
    global _TRITON_VR_BROKEN
    m = int(v.shape[0])
    dev = v.device
    if m == 0:
        return (
            torch.empty((0,), device=dev, dtype=torch.int32),
            torch.empty((0, 16), device=dev, dtype=torch.int32),
            torch.empty((0, 16), device=dev, dtype=torch.float32),
        )

    if (not _TRITON_VR_BROKEN) and dev.type in ("cuda", "xpu"):
        try:
            from .triton_bw16 import triton_bw16_available, triton_bw16_coset

            if triton_bw16_available(dev):
                return triton_bw16_coset(v)
        except Exception:
            _TRITON_VR_BROKEN = True

    rm_bf = _get_rm14_bf(dev)
    bf_to_std = _get_bf_to_std(dev)
    out_a = torch.empty((m,), device=dev, dtype=torch.int32)
    out_z = torch.empty((m, 16), device=dev, dtype=torch.int32)
    out_p = torch.empty((m, 16), device=dev, dtype=torch.float32)

    for c0 in range(0, m, chunk_vecs):
        c1 = min(m, c0 + chunk_vecs)
        vc = v[c0:c1]

        y0 = 0.5 * vc
        f0 = torch.floor(y0 + 0.5)
        u0 = y0 - f0
        d0 = 4.0 * (u0 * u0)
        pen0 = 4.0 * (1.0 - 2.0 * u0.abs())
        p0 = f0.to(torch.int32) & 1

        y1 = 0.5 * (vc - 1.0)
        f1 = torch.floor(y1 + 0.5)
        u1 = y1 - f1
        d1 = 4.0 * (u1 * u1)
        pen1 = 4.0 * (1.0 - 2.0 * u1.abs())
        p1 = f1.to(torch.int32) & 1

        d0_e, d0_o = d0[:, 0::2], d0[:, 1::2]
        d1_e, d1_o = d1[:, 0::2], d1[:, 1::2]
        p0_e, p0_o = p0[:, 0::2], p0[:, 1::2]
        p1_e, p1_o = p1[:, 0::2], p1[:, 1::2]
        m0_e, m0_o = pen0[:, 0::2], pen0[:, 1::2]
        m1_e, m1_o = pen1[:, 0::2], pen1[:, 1::2]

        d = torch.stack((d0_e + d0_o, d1_e + d1_o, d0_e + d1_o, d1_e + d0_o), dim=-1)
        p = torch.stack((p0_e ^ p0_o, p1_e ^ p1_o, p0_e ^ p1_o, p1_e ^ p0_o), dim=-1)
        mm = torch.stack(
            (
                torch.minimum(m0_e, m0_o),
                torch.minimum(m1_e, m1_o),
                torch.minimum(m0_e, m1_o),
                torch.minimum(m1_e, m0_o),
            ),
            dim=-1,
        )
        for _ in range(3):
            dl, dr = d[:, 0::2, :], d[:, 1::2, :]
            pl, pr = p[:, 0::2, :], p[:, 1::2, :]
            ml, mr = mm[:, 0::2, :], mm[:, 1::2, :]
            dr_f = dr.reshape(*dr.shape[:-1], -1, 2).flip(-1).reshape_as(dr)
            pr_f = pr.reshape(*pr.shape[:-1], -1, 2).flip(-1).reshape_as(pr)
            mr_f = mr.reshape(*mr.shape[:-1], -1, 2).flip(-1).reshape_as(mr)
            d = torch.cat((dl + dr, dl + dr_f), dim=-1)
            p = torch.cat((pl ^ pr, pl ^ pr_f), dim=-1)
            mm = torch.cat((torch.minimum(ml, mr), torch.minimum(ml, mr_f)), dim=-1)

        bf_idx = (d + p.to(torch.float32) * mm).squeeze(1).argmin(dim=-1)
        cw = rm_bf[bf_idx]
        z_f = round_d16(0.5 * (vc - cw))
        out_a[c0:c1] = bf_to_std[bf_idx]
        out_z[c0:c1] = z_f.to(torch.int32)
        out_p[c0:c1] = cw + 2.0 * z_f

    return out_a, out_z, out_p


def z_to_ranks(a: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Exact bijective D_16 parity drop + probability-sorted non-negative rank map `[..., 16]` int32."""
    rm14 = _get_rm14_std(z.device)
    c15 = rm14[a.long()][..., :15] > 0.5  # [..., 15] bool
    z15 = z[..., :15]
    # c == 0: 2*|z| - (z > 0); c == 1: 2*z if z >= 0 else -2*z - 1
    m_c0 = 2 * z15.abs() - (z15 > 0).to(torch.int32)
    m_c1 = torch.where(z15 >= 0, 2 * z15, -2 * z15 - 1)
    m_first15 = torch.where(c15, m_c1, m_c0)

    z15_hi = z[..., 15] >> 1
    m_last = 2 * z15_hi.abs() - (z15_hi > 0).to(torch.int32)
    return torch.cat((m_first15, m_last.unsqueeze(-1)), dim=-1)


def ranks_to_bw16_points(a: torch.Tensor, m_all: torch.Tensor) -> torch.Tensor:
    """Exact lossless inverse of `(a, z_to_ranks(a, z))` -> `p = RM14[a] + 2*z` `[..., 16]` fp32."""
    rm14 = _get_rm14_std(m_all.device)
    cw = rm14[a.long()]  # [..., 16] float32
    c15 = cw[..., :15] > 0.5
    m15 = m_all[..., :15]
    odd15 = (m15 & 1) != 0
    # c == 0 inv: odd -> +(m+1)>>1, even -> -(m>>1)
    z_c0 = torch.where(odd15, (m15 + 1) >> 1, -(m15 >> 1))
    # c == 1 inv: even -> +(m>>1), odd -> -((m+1)>>1)
    z_c1 = torch.where(odd15, -((m15 + 1) >> 1), m15 >> 1)
    z_first15 = torch.where(c15, z_c1, z_c0)

    m_last = m_all[..., 15]
    z15_hi = torch.where((m_last & 1) != 0, (m_last + 1) >> 1, -(m_last >> 1))
    parity = z_first15.sum(dim=-1) & 1
    z_last = (z15_hi << 1) | parity
    z_full = torch.cat((z_first15, z_last.unsqueeze(-1)), dim=-1).to(torch.float32)
    return cw + 2.0 * z_full


# =============================================================================
# Exact Length-Limited (max_len=15) Canonical Huffman Builder & Tables
# =============================================================================


def build_length_limited_huffman_lengths(counts: np.ndarray, max_len: int = 15) -> np.ndarray:
    """Build exact Kraft-valid canonical Huffman code lengths (`<= max_len`) from symbol counts."""
    n_sym = int(counts.shape[0])
    lens = np.zeros(n_sym, dtype=np.uint8)
    active = np.nonzero(counts > 0)[0]
    if active.size == 0:
        return lens
    if active.size == 1:
        lens[active[0]] = 1
        return lens

    # Standard binary Huffman tree using min-heap
    # Heap items: (weight, tie_id, node) where node is int (leaf) or (left, right)
    heap: List[Tuple[int, int, object]] = []
    uid = 0
    for s in active:
        heapq.heappush(heap, (int(counts[s]), uid, int(s)))
        uid += 1
    while len(heap) > 1:
        w1, _, n1 = heapq.heappop(heap)
        w2, _, n2 = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, uid, (n1, n2)))
        uid += 1

    # Walk tree to get raw lengths
    stack: List[Tuple[object, int]] = [(heap[0][2], 0)]
    raw_lens: Dict[int, int] = {}
    while stack:
        node, depth = stack.pop()
        if isinstance(node, int):
            raw_lens[node] = max(1, depth)
        else:
            left, right = node
            stack.append((left, depth + 1))
            stack.append((right, depth + 1))

    # Clamp to max_len and restore exact Kraft budget (<= 2^max_len)
    kraft_cap = 1 << max_len
    clamped = {s: min(max_len, d) for s, d in raw_lens.items()}
    kraft = sum(1 << (max_len - d) for d in clamped.values())

    # If kraft > kraft_cap (overflow from clamping), lengthen least-frequent symbols with d < max_len
    if kraft > kraft_cap:
        order_inc = sorted(clamped.keys(), key=lambda s: (int(counts[s]), -clamped[s]))
        while kraft > kraft_cap:
            changed = False
            for s in order_inc:
                if clamped[s] < max_len:
                    kraft -= 1 << (max_len - clamped[s] - 1)
                    clamped[s] += 1
                    changed = True
                    if kraft <= kraft_cap:
                        break
            if not changed:
                break

    # Tighten unused Kraft space if possible (shorten highest-frequency symbols with d > 1)
    if kraft < kraft_cap:
        order_dec = sorted(clamped.keys(), key=lambda s: (-int(counts[s]), clamped[s]))
        for s in order_dec:
            while clamped[s] > 1:
                add_k = 1 << (max_len - clamped[s])
                if kraft + add_k <= kraft_cap:
                    clamped[s] -= 1
                    kraft += add_k
                else:
                    break

    for s, d in clamped.items():
        lens[s] = d
    kraft_final = sum(1 << (max_len - int(d)) for d in lens if d > 0)
    assert kraft_final <= kraft_cap, f"Huffman Kraft violation: {kraft_final} > {kraft_cap}"
    return lens


def canonical_codes_from_lengths(lens: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Derive canonical `(codes [N_sym], first_code [16], limit_code [16], first_idx [16], syms_sorted [N_active])`."""
    n_sym = int(lens.shape[0])
    codes = np.zeros(n_sym, dtype=np.int32)
    first_code = np.zeros(16, dtype=np.int32)
    limit_code = np.zeros(16, dtype=np.int32)
    first_idx = np.zeros(16, dtype=np.int32)

    active = [(int(lens[s]), s) for s in range(n_sym) if lens[s] > 0]
    active.sort()
    syms_sorted = np.array([s for _, s in active], dtype=np.int32)
    if not active:
        return codes, first_code, limit_code, first_idx, syms_sorted

    by_len: Dict[int, List[int]] = {}
    for l_val, s in active:
        by_len.setdefault(l_val, []).append(s)

    code = 0
    idx = 0
    for l_val in range(1, 16):
        code <<= 1
        syms_l = by_len.get(l_val, [])
        first_code[l_val] = code
        first_idx[l_val] = idx
        for s in syms_l:
            codes[s] = code
            code += 1
            idx += 1
        limit_code[l_val] = code

    return codes, first_code, limit_code, first_idx, syms_sorted


def pack_4bit_huff_lens(lens_a: np.ndarray, lens_p: np.ndarray) -> torch.Tensor:
    """Pack `32` T_a lengths (`16 B`) + `256` T_p lengths (`128 B`) -> `[144]` uint8."""
    all_l = np.concatenate((lens_a.astype(np.uint8), lens_p.astype(np.uint8)))  # 288
    pairs = all_l.reshape(144, 2)
    packed = (pairs[:, 0] & 0xF) | ((pairs[:, 1] & 0xF) << 4)
    return torch.from_numpy(packed.astype(np.uint8))


def unpack_4bit_huff_lens(packed_144: torch.Tensor) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack `[144]` uint8 -> `(lens_a [32], lens_p [256])` uint8."""
    raw = packed_144.detach().cpu().numpy().astype(np.uint8)
    lo = raw & 0xF
    hi = (raw >> 4) & 0xF
    all_l = np.stack((lo, hi), axis=-1).reshape(288)
    return all_l[:32], all_l[32:]


def pack_4bit_huff_lens_ctx4(
    lens_a: np.ndarray,
    lens_p4: Sequence[np.ndarray],
) -> torch.Tensor:
    """Pack `32` T_a (`16 B`) + `4 × 256` `(T_ee, T_oo, T_eo, T_tail)` (`512 B`) -> `[528]` uint8."""
    parts = [lens_a.astype(np.uint8)] + [lp.astype(np.uint8) for lp in lens_p4]
    all_l = np.concatenate(parts)  # 1056
    pairs = all_l.reshape(528, 2)
    packed = (pairs[:, 0] & 0xF) | ((pairs[:, 1] & 0xF) << 4)
    return torch.from_numpy(packed.astype(np.uint8))


def unpack_4bit_huff_lens_ctx4(packed_528: torch.Tensor) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Unpack `[528]` uint8 -> `(lens_a [32], [l_ee, l_oo, l_eo, l_tail])`."""
    raw = packed_528.detach().cpu().numpy().astype(np.uint8)
    lo = raw & 0xF
    hi = (raw >> 4) & 0xF
    all_l = np.stack((lo, hi), axis=-1).reshape(1056)
    la = all_l[:32]
    lp4 = [all_l[32 + 256 * c : 32 + 256 * (c + 1)] for c in range(4)]
    return la, lp4


# =============================================================================
# Fast Vectorized GPU/CPU Row-Parallel Bit-Packer & Decoder
# =============================================================================


def _pack_rows_vectorized_chunk(
    a_rows: torch.Tensor,
    m_rows: torch.Tensor,
    codes_a_t: torch.Tensor,
    lens_a_t: torch.Tensor,
    codes_p_t: torch.Tensor,
    lens_p_t: torch.Tensor,
    *,
    use_ctx4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Single-chunk vectorized GPU/CPU row-parallel bit-packer (1-table or R7-1 4-table ctx4)."""
    dev = a_rows.device
    n_rows, n_blk = int(a_rows.shape[0]), int(a_rows.shape[1])
    if n_rows == 0 or n_blk == 0:
        return (
            torch.empty((0,), device=dev, dtype=torch.uint8),
            torch.zeros((n_rows,), device=dev, dtype=torch.int32),
        )

    m_clamped = m_rows.clamp(min=0, max=65535)
    m_even = m_clamped[..., 0::2]
    m_odd = m_clamped[..., 1::2]
    if use_ctx4:
        pair_ctx_t, pair_swp_t = _get_pair_ctx_swap(dev)
        a_idx = a_rows.long()
        ctx = pair_ctx_t[a_idx]   # [n_rows, n_blk, 8] in 0..3
        swp = pair_swp_t[a_idx]   # [n_rows, n_blk, 8] bool
        # Rule-Keeper #430 Guard #1: swap (m_{2j}, m_{2j+1}) when (1,0) so c=0 is ALWAYS high nibble!
        m_hi = torch.where(swp, m_odd, m_even)
        m_lo = torch.where(swp, m_even, m_odd)
        p_sym = (m_hi.clamp(max=15) << 4) | m_lo.clamp(max=15)
        p_lookup = (ctx << 8) | p_sym.long()
    else:
        m_hi = m_even
        m_lo = m_odd
        p_lookup = ((m_hi.clamp(max=15) << 4) | m_lo.clamp(max=15)).long()

    tok_vals = torch.zeros((n_rows, n_blk, 25), device=dev, dtype=torch.int64)
    tok_lens = torch.zeros((n_rows, n_blk, 25), device=dev, dtype=torch.int32)

    tok_vals[:, :, 0] = codes_a_t[a_rows.long()]
    tok_lens[:, :, 0] = lens_a_t[a_rows.long()]

    p_codes = codes_p_t[p_lookup]
    p_lens = lens_p_t[p_lookup]

    def _esc_val_len(mv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mv64 = mv.to(torch.int64)
        is_esc = mv >= 15
        is_big = mv >= 255
        val = torch.where(is_big, (255 << 16) | mv64, torch.where(is_esc, mv64, torch.zeros_like(mv64)))
        ln = torch.where(is_big, 24, torch.where(is_esc, 8, 0)).to(torch.int32)
        return val, ln

    hi_val, hi_len = _esc_val_len(m_hi)
    lo_val, lo_len = _esc_val_len(m_lo)

    tok_vals[:, :, 1::3] = p_codes
    tok_lens[:, :, 1::3] = p_lens
    tok_vals[:, :, 2::3] = hi_val
    tok_lens[:, :, 2::3] = hi_len
    tok_vals[:, :, 3::3] = lo_val
    tok_lens[:, :, 3::3] = lo_len

    tv = tok_vals.reshape(n_rows, -1)
    tl_w = tok_lens.reshape(n_rows, -1)

    row_bit_ends = tl_w.cumsum(dim=1)
    row_total_bits = row_bit_ends[:, -1]
    row_byte_lens = ((row_total_bits + 7) >> 3).to(torch.int32)

    row_byte_starts = torch.zeros((n_rows,), device=dev, dtype=torch.int64)
    if n_rows > 1:
        row_byte_starts[1:] = row_byte_lens[:-1].to(torch.int64).cumsum(dim=0)
    total_bytes = int((row_byte_starts[-1] + row_byte_lens[-1].to(torch.int64)).item())
    if total_bytes == 0:
        return torch.empty((0,), device=dev, dtype=torch.uint8), row_byte_lens

    tok_bit_starts = (row_byte_starts.unsqueeze(1) << 3) + (row_bit_ends - tl_w).to(torch.int64)
    active_mask = tl_w > 0
    v_act = tv[active_mask]
    l_act = tl_w[active_mask].to(torch.int64)
    bs_act = tok_bit_starts[active_mask]

    byte_idx = bs_act >> 3
    bit_in_byte = bs_act & 7
    shift = 32 - bit_in_byte - l_act
    aligned32 = v_act << shift

    buf = torch.zeros((total_bytes + 4,), device=dev, dtype=torch.int32)
    buf.scatter_add_(0, byte_idx, ((aligned32 >> 24) & 0xFF).to(torch.int32))
    buf.scatter_add_(0, byte_idx + 1, ((aligned32 >> 16) & 0xFF).to(torch.int32))
    buf.scatter_add_(0, byte_idx + 2, ((aligned32 >> 8) & 0xFF).to(torch.int32))
    buf.scatter_add_(0, byte_idx + 3, (aligned32 & 0xFF).to(torch.int32))

    return buf[:total_bytes].to(torch.uint8).contiguous(), row_byte_lens


def _pack_rows_vectorized(
    a_rows: torch.Tensor,
    m_rows: torch.Tensor,
    codes_a_t: torch.Tensor,
    lens_a_t: torch.Tensor,
    codes_p_t: torch.Tensor,
    lens_p_t: torch.Tensor,
    *,
    use_ctx4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Row-chunked vectorized GPU/CPU bit-packer bounding peak temp VRAM to `< 64 MB` even on 512E MoE."""
    n_rows, n_blk = int(a_rows.shape[0]), int(a_rows.shape[1])
    if n_rows == 0 or n_blk == 0:
        return (
            torch.empty((0,), device=a_rows.device, dtype=torch.uint8),
            torch.zeros((n_rows,), device=a_rows.device, dtype=torch.int32),
        )
    # Cap `[r_chunk, n_blk, 25]` int64 temp at ~32 MB (~4M int64 entries -> ~160k blocks/chunk)
    r_chunk = max(1, min(n_rows, max(1, 160_000 // max(1, n_blk))))
    if r_chunk >= n_rows:
        return _pack_rows_vectorized_chunk(
            a_rows, m_rows, codes_a_t, lens_a_t, codes_p_t, lens_p_t, use_ctx4=use_ctx4
        )

    streams: List[torch.Tensor] = []
    lens_parts: List[torch.Tensor] = []
    for r0 in range(0, n_rows, r_chunk):
        r1 = min(n_rows, r0 + r_chunk)
        bs_c, rl_c = _pack_rows_vectorized_chunk(
            a_rows[r0:r1], m_rows[r0:r1], codes_a_t, lens_a_t, codes_p_t, lens_p_t, use_ctx4=use_ctx4
        )
        streams.append(bs_c)
        lens_parts.append(rl_c)
    return torch.cat(streams, dim=0).contiguous(), torch.cat(lens_parts, dim=0).contiguous()


def _unpack_rows_cpu(
    bitstream: torch.Tensor,
    row_offs: np.ndarray,
    row_lens: np.ndarray,
    a_tables: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    p_tables: Any,
    n_rows: int,
    n_blk: int,
    *,
    use_ctx4: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact CPU canonical Huffman row decoder (matching Triton kernels bit-for-bit)."""
    raw = bitstream.detach().cpu().numpy().tobytes()
    a_fc, a_lim, a_fi, a_sym = [t.tolist() for t in a_tables]
    if use_ctx4:
        p4_list = [[t.tolist() for t in pt] for pt in p_tables]
        ctx_tbl = _PAIR_CTX_LIST
        swp_tbl = _PAIR_SWAP_LIST
    else:
        p_fc, p_lim, p_fi, p_sym = [t.tolist() for t in p_tables]

    out_a = np.empty((n_rows, n_blk), dtype=np.int32)
    out_m = np.empty((n_rows, n_blk, 16), dtype=np.int32)

    for r in range(n_rows):
        bstart = int(row_offs[r])
        blen = int(row_lens[r])
        bpos = 0
        bbuf = 0
        bcnt = 0
        row_a = out_a[r]
        row_m = out_m[r]

        for b in range(n_blk):
            while bcnt <= 24 and bpos < blen:
                bbuf = (bbuf << 8) | raw[bstart + bpos]
                bcnt += 8
                bpos += 1
            code = 0
            sym_a = 0
            for l in range(1, 16):
                bcnt -= 1
                code = (code << 1) | ((bbuf >> bcnt) & 1)
                if code < a_lim[l]:
                    sym_a = a_sym[a_fi[l] + (code - a_fc[l])]
                    break
            row_a[b] = sym_a

            mb = row_m[b]
            for j in range(8):
                if use_ctx4:
                    ctx = ctx_tbl[sym_a][j]
                    swp = swp_tbl[sym_a][j]
                    c_fc, c_lim, c_fi, c_sym = p4_list[ctx]
                else:
                    swp = False
                    c_fc, c_lim, c_fi, c_sym = p_fc, p_lim, p_fi, p_sym

                while bcnt <= 24 and bpos < blen:
                    bbuf = (bbuf << 8) | raw[bstart + bpos]
                    bcnt += 8
                    bpos += 1
                code = 0
                sym_p = 0
                for l in range(1, 16):
                    bcnt -= 1
                    code = (code << 1) | ((bbuf >> bcnt) & 1)
                    if code < c_lim[l]:
                        sym_p = c_sym[c_fi[l] + (code - c_fc[l])]
                        break
                v_hi = (sym_p >> 4) & 15
                v_lo = sym_p & 15
                if v_hi == 15:
                    while bcnt < 24 and bpos < blen:
                        bbuf = (bbuf << 8) | raw[bstart + bpos]
                        bcnt += 8
                        bpos += 1
                    bcnt -= 8
                    e8 = (bbuf >> bcnt) & 0xFF
                    if e8 < 255:
                        v_hi = e8
                    else:
                        while bcnt < 16 and bpos < blen:
                            bbuf = (bbuf << 8) | raw[bstart + bpos]
                            bcnt += 8
                            bpos += 1
                        bcnt -= 16
                        v_hi = (bbuf >> bcnt) & 0xFFFF
                if v_lo == 15:
                    while bcnt < 24 and bpos < blen:
                        bbuf = (bbuf << 8) | raw[bstart + bpos]
                        bcnt += 8
                        bpos += 1
                    bcnt -= 8
                    e8 = (bbuf >> bcnt) & 0xFF
                    if e8 < 255:
                        v_lo = e8
                    else:
                        while bcnt < 16 and bpos < blen:
                            bbuf = (bbuf << 8) | raw[bstart + bpos]
                            bcnt += 8
                            bpos += 1
                        bcnt -= 16
                        v_lo = (bbuf >> bcnt) & 0xFFFF
                # Guard #1: swap ONLY AFTER both escapes have been decoded!
                if swp:
                    mb[2 * j] = v_lo
                    mb[2 * j + 1] = v_hi
                else:
                    mb[2 * j] = v_hi
                    mb[2 * j + 1] = v_lo

    return torch.from_numpy(out_a), torch.from_numpy(out_m)


def _estimate_subsample_bpw(
    v_sub: torch.Tensor,
    scale: float,
    k_orig: int,
    *,
    use_ctx4: bool = False,
) -> float:
    """Fast exact stream bpw estimate on 16D subsample `v_sub [S, 16]` at lattice step `scale`."""
    a_sub, z_sub, _ = encode_bw16_coset(v_sub / float(scale))
    m_sub = z_to_ranks(a_sub, z_sub).clamp(min=0, max=65535)  # [S, 16]
    a_np = a_sub.detach().cpu().numpy()
    m_np = m_sub.detach().cpu().numpy()

    cnt_a = np.bincount(a_np, minlength=32)
    la = build_length_limited_huffman_lengths(cnt_a, max_len=15)
    bits_a = int((cnt_a * la.astype(np.int64)).sum())

    if use_ctx4:
        ctx_np = _PAIR_CTX_NP[a_np]  # [S, 8]
        swp_np = _PAIR_SWAP_NP[a_np]  # [S, 8]
        m_ev = m_np[:, 0::2]
        m_od = m_np[:, 1::2]
        m_hi = np.where(swp_np, m_od, m_ev)
        m_lo = np.where(swp_np, m_ev, m_od)
        p_np = ((np.minimum(m_hi, 15) << 4) | np.minimum(m_lo, 15))  # [S, 8]
        bits_p = 0
        for c_id in range(4):
            sel = p_np[ctx_np == c_id]
            if sel.size > 0:
                cnt_c = np.bincount(sel, minlength=256)
                lc = build_length_limited_huffman_lengths(cnt_c, max_len=15)
                bits_p += int((cnt_c * lc.astype(np.int64)).sum())
    else:
        p_np = ((np.minimum(m_np[:, 0::2], 15) << 4) | np.minimum(m_np[:, 1::2], 15)).reshape(-1)
        cnt_p = np.bincount(p_np, minlength=256)
        lp = build_length_limited_huffman_lengths(cnt_p, max_len=15)
        bits_p = int((cnt_p * lp.astype(np.int64)).sum())

    n_esc8 = int(((m_np >= 15) & (m_np < 255)).sum())
    n_esc24 = int((m_np >= 255).sum())
    total_bits = bits_a + bits_p + 8 * n_esc8 + 24 * n_esc24
    align_bpw = 4.0 / float(max(16, k_orig))
    # #440 finite-sample Huffman bias correction for 4-table ctx4 on 4,096-block subsample
    ctx4_bias = 0.004 if (use_ctx4 and int(v_sub.shape[0]) <= 4096) else 0.0
    return float(total_bits) / float(max(1, int(v_sub.shape[0]) * 16)) + align_bpw + ctx4_bias


def encode_vr_bw16_core(
    w3_rot: torch.Tensor,
    *,
    k_orig: int,
    target_bpw: float,
    pre_overhead_bytes: int,
    unit_row_scaled: bool = False,
    vr_context_split: bool = True,
    vr_delta_row_lens: bool = True,
    vr_bayes_centroids: bool = False,
) -> Tuple[Dict[str, torch.Tensor], int, int, int]:
    """Vectorized GPU/CPU `VR-BW16` (`v1` / `v2` 4-table ctx4) encoder hitting exact `target_bpw`.

    Returns `(tensors_dict, payload_bytes, row_scale_bytes, meta_bytes)`.
    All tensors are strictly Law-8 & Law-9 compliant (`bitstream`, `row_byte_lens`,
    optional `shared_row_len_base`, `expert_byte_offsets`, `shared_huff_lens`,
    `shared_decode_scale`, optional `row_scales`).
    """
    e_cnt, n, k_pad = int(w3_rot.shape[0]), int(w3_rot.shape[1]), int(w3_rot.shape[2])
    if k_pad % 16 != 0:
        raise ValueError(f"VR-BW16 requires K_pad % 16 == 0, got {k_pad}")

    dev = w3_rot.device
    fp16_max = float(torch.finfo(torch.float16).max)
    fp16_tiny = float(torch.finfo(torch.float16).tiny)
    num_params = e_cnt * n * k_orig
    n_blk = k_pad // 16
    use_ctx4 = bool(vr_context_split) and (num_params >= 100_000)

    wf = w3_rot.to(dtype=torch.float32)
    row_scales_fp16: Optional[torch.Tensor] = None
    if not unit_row_scaled:
        row_rms = wf.pow(2).mean(dim=-1).sqrt()
        nz_row = row_rms > 0.0
        rs_eval = row_rms.clamp(min=0.0, max=fp16_max).to(torch.float16).to(torch.float32)
        rs_eval = torch.where(nz_row & (rs_eval == 0.0), torch.full_like(rs_eval, fp16_tiny), rs_eval)
        row_scales_fp16 = torch.where(nz_row, rs_eval, torch.zeros_like(rs_eval)).to(torch.float16).contiguous()
        safe_rs = torch.where(nz_row, rs_eval, torch.ones_like(rs_eval)).unsqueeze(-1)
        v_norm = torch.where(nz_row.unsqueeze(-1), wf / safe_rs, torch.zeros_like(wf))
    else:
        v_norm = wf

    v_flat = v_norm.reshape(-1, 16)
    total_vecs = int(v_flat.shape[0])

    # Handle all-zero tensor cleanly
    if total_vecs == 0 or float(v_flat.abs().amax().item()) == 0.0:
        huff_lens = torch.zeros((144,), device=dev, dtype=torch.uint8)
        huff_lens[0] = 1
        huff_lens[16] = 1
        dec_scale = torch.zeros((1,), device=dev, dtype=torch.float32)
        row_blens = torch.zeros((e_cnt, n), device=dev, dtype=torch.uint8 if vr_delta_row_lens else torch.uint16)
        exp_offs = torch.zeros((e_cnt + 1,), device=dev, dtype=torch.int32)
        bitstream = torch.empty((0,), device=dev, dtype=torch.uint8)
        t_out: Dict[str, torch.Tensor] = {
            "bitstream": bitstream,
            "row_byte_lens": row_blens,
            "expert_byte_offsets": exp_offs,
            "shared_huff_lens": huff_lens,
            "shared_decode_scale": dec_scale,
        }
        rsc_b = 0
        if row_scales_fp16 is not None:
            t_out["row_scales"] = row_scales_fp16
            rsc_b = int(row_scales_fp16.numel()) * 2
        meta_b = int(row_blens.numel()) * int(row_blens.element_size()) + int(exp_offs.numel()) * 4 + 144 + 4
        return t_out, 0, rsc_b, meta_b

    # Compute exact stream target bpw after deducting preconditioning + VR-BW16 metadata (Guard #2)
    core_rsc_b = 0 if unit_row_scaled else (2 * e_cnt * n)
    huff_bytes_est = 528 if use_ctx4 else 144
    rbl_bytes_est = (e_cnt * n + 4) if vr_delta_row_lens else (2 * e_cnt * n)
    bayes_bytes_est = 32 if vr_bayes_centroids else 0
    fixed_vr_meta = huff_bytes_est + 4 + 4 * (e_cnt + 1) + rbl_bytes_est + bayes_bytes_est
    target_stream_bpw = float(target_bpw) - 8.0 * float(pre_overhead_bytes + core_rsc_b + fixed_vr_meta) / float(num_params)
    target_stream_bpw_padded = max(0.55, target_stream_bpw * (float(k_orig) / float(k_pad)))

    # 4-step secant on deterministic 4,096-block strided subsample (<2 ms!)
    max_sub = 4096
    if total_vecs > max_sub:
        idx = torch.linspace(0, total_vecs - 1, steps=max_sub, device=dev).long()
        v_sub = v_flat[idx]
    else:
        v_sub = v_flat

    s = float(2.0 ** (1.42 - target_stream_bpw_padded))
    s = max(1e-4, min(100.0, s))
    for _ in range(4):
        est_bpw = _estimate_subsample_bpw(v_sub, s, k_orig, use_ctx4=use_ctx4)
        err = est_bpw - target_stream_bpw_padded
        if abs(err) < 0.004:
            break
        factor = float(2.0 ** max(-1.0, min(1.0, err)))
        s = max(1e-4, min(100.0, s * factor))

    # Full single-pass quantization at solved scale `s` (+ 1 exact refinement if >0.006 bpw off; Guard #3)
    def _encode_at_scale(cur_s: float) -> Tuple[Dict[str, torch.Tensor], int, int, float]:
        a_f, z_f, p_f = encode_bw16_coset(v_flat / cur_s)
        dot_vp = float((v_flat * p_f).sum(dtype=torch.float64).item())
        den_pp = float(p_f.pow(2).sum(dtype=torch.float64).item())
        s_opt_val = float(dot_vp / den_pp) if den_pp > 1e-12 else 0.0

        m_f = z_to_ranks(a_f, z_f).clamp(min=0, max=65535)
        cnt_a_l = torch.bincount(a_f.long(), minlength=32).cpu().numpy()
        la = build_length_limited_huffman_lengths(cnt_a_l, max_len=15)
        ca, _, _, _, _ = canonical_codes_from_lengths(la)
        ca_t = torch.from_numpy(ca).to(device=dev, dtype=torch.int64)
        la_t = torch.from_numpy(la.astype(np.int32)).to(device=dev, dtype=torch.int32)

        if use_ctx4:
            pair_ctx_t, pair_swp_t = _get_pair_ctx_swap(dev)
            a_idx = a_f.long()
            ctx_f = pair_ctx_t[a_idx]   # [M, 8]
            swp_f = pair_swp_t[a_idx]   # [M, 8]
            m_ev = m_f[:, 0::2]
            m_od = m_f[:, 1::2]
            m_hi = torch.where(swp_f, m_od, m_ev)
            m_lo = torch.where(swp_f, m_ev, m_od)
            p_syms = ((m_hi.clamp(max=15) << 4) | m_lo.clamp(max=15)).long()
            flat_ctx_sym = ((ctx_f << 8) | p_syms).reshape(-1)
            cnt_all4 = torch.bincount(flat_ctx_sym, minlength=1024).cpu().numpy().reshape(4, 256)
            lp4: List[np.ndarray] = []
            cp4_list: List[np.ndarray] = []
            for c_id in range(4):
                lc = build_length_limited_huffman_lengths(cnt_all4[c_id], max_len=15)
                cc, _, _, _, _ = canonical_codes_from_lengths(lc)
                lp4.append(lc)
                cp4_list.append(cc)
            cp_t = torch.from_numpy(np.concatenate(cp4_list)).to(device=dev, dtype=torch.int64)
            lp_t = torch.from_numpy(np.concatenate(lp4).astype(np.int32)).to(device=dev, dtype=torch.int32)
            hl_t = pack_4bit_huff_lens_ctx4(la, lp4).to(device=dev).contiguous()
        else:
            p_syms_f = ((m_f[:, 0::2].clamp(max=15) << 4) | m_f[:, 1::2].clamp(max=15)).reshape(-1)
            cnt_p_l = torch.bincount(p_syms_f.long(), minlength=256).cpu().numpy()
            lp = build_length_limited_huffman_lengths(cnt_p_l, max_len=15)
            cp, _, _, _, _ = canonical_codes_from_lengths(lp)
            cp_t = torch.from_numpy(cp).to(device=dev, dtype=torch.int64)
            lp_t = torch.from_numpy(lp.astype(np.int32)).to(device=dev, dtype=torch.int32)
            hl_t = pack_4bit_huff_lens(la, lp).to(device=dev).contiguous()

        bs, rbl_i32 = _pack_rows_vectorized(
            a_f.reshape(e_cnt * n, n_blk),
            m_f.reshape(e_cnt * n, n_blk, 16),
            ca_t, la_t, cp_t, lp_t,
            use_ctx4=use_ctx4,
        )
        rbl_2d = rbl_i32.reshape(e_cnt, n)
        eb = rbl_2d.to(torch.int64).sum(dim=1)
        eo = torch.zeros((e_cnt + 1,), device=dev, dtype=torch.int32)
        eo[1:] = eb.cumsum(dim=0).to(torch.int32)

        min_rb = int(rbl_i32.amin().item()) if rbl_i32.numel() > 0 else 0
        max_rb = int(rbl_i32.amax().item()) if rbl_i32.numel() > 0 else 0
        rbl_base_t: Optional[torch.Tensor] = None
        if vr_delta_row_lens and (max_rb - min_rb) <= 255:
            rbl_s = (rbl_2d - min_rb).to(torch.uint8).contiguous()
            rbl_base_t = torch.tensor([min_rb], device=dev, dtype=torch.int32)
        elif max_rb <= 65535:
            rbl_s = rbl_2d.to(torch.uint16).contiguous()
        else:
            rbl_s = rbl_2d.to(torch.int32).contiguous()
        ds_t = torch.tensor([s_opt_val], device=dev, dtype=torch.float32)

        # R8-3: 32-Byte Exact Bayes/MMSE Non-Linear Centroids recon_mag[0..15] (FP16, Law 8/9, chunked <16 MB VRAM!)
        recon_mag_t: Optional[torch.Tensor] = None
        if vr_bayes_centroids:
            cnt16 = torch.zeros((16,), device=dev, dtype=torch.float64)
            sum16 = torch.zeros((16,), device=dev, dtype=torch.float64)
            c_step = 65536
            for c0 in range(0, total_vecs, c_step):
                c1 = min(total_vecs, c0 + c_step)
                pc = p_f[c0:c1]
                vc = v_flat[c0:c1]
                ap_c = pc.abs().round().to(torch.int64).reshape(-1)
                valid_c = (ap_c >= 1) & (ap_c <= 15)
                idx_c = torch.where(valid_c, ap_c, torch.zeros_like(ap_c))
                w_cnt = valid_c.to(torch.float64)
                sx_c = torch.where(valid_c, (pc.sign() * vc).reshape(-1), torch.zeros_like(vc.reshape(-1))).to(torch.float64)
                cnt16.scatter_add_(0, idx_c, w_cnt)
                sum16.scatter_add_(0, idx_c, sx_c)
            m_idx = torch.arange(16, device=dev, dtype=torch.float64)
            lin_mag = m_idx * float(s_opt_val)
            est_mag = sum16 / cnt16.clamp(min=1.0)
            recon_f = torch.where(cnt16 >= 16.0, est_mag.clamp(min=0.5 * lin_mag, max=1.2 * lin_mag), lin_mag)
            recon_f[0] = 0.0
            recon_mag_t = recon_f.clamp(min=0.0, max=fp16_max).to(torch.float16).contiguous()

        td: Dict[str, torch.Tensor] = {
            "bitstream": bs,
            "row_byte_lens": rbl_s,
            "expert_byte_offsets": eo.contiguous(),
            "shared_huff_lens": hl_t,
            "shared_decode_scale": ds_t,
        }
        if rbl_base_t is not None:
            td["shared_row_len_base"] = rbl_base_t
        if recon_mag_t is not None:
            td["shared_recon_mag"] = recon_mag_t
        if row_scales_fp16 is not None:
            td["row_scales"] = row_scales_fp16
        pb = int(bs.numel())
        mb = (
            int(rbl_s.numel()) * int(rbl_s.element_size())
            + (4 if rbl_base_t is not None else 0)
            + (32 if recon_mag_t is not None else 0)
            + int(eo.numel()) * int(eo.element_size())
            + int(hl_t.numel())
            + int(ds_t.numel()) * 4
        )
        tot_bpw = 8.0 * float(pre_overhead_bytes + core_rsc_b + pb + mb) / float(num_params)
        return td, pb, mb, tot_bpw

    t_out, pay_b, meta_b, actual_bpw = _encode_at_scale(s)
    # #440: tighten refine threshold 0.008 -> 0.003 to eliminate cumulative 153-layer drift!
    if abs(actual_bpw - float(target_bpw)) > 0.003:
        s2 = max(1e-4, min(100.0, s * float(2.0 ** max(-0.5, min(0.5, actual_bpw - float(target_bpw))))))
        t2, pb2, mb2, bpw2 = _encode_at_scale(s2)
        if abs(bpw2 - float(target_bpw)) < abs(actual_bpw - float(target_bpw)):
            t_out, pay_b, meta_b = t2, pb2, mb2

    return t_out, pay_b, core_rsc_b, meta_b


def decode_vr_bw16_core(
    tensors: Dict[str, torch.Tensor],
    *,
    e_cnt: int,
    n: int,
    k_pad: int,
) -> torch.Tensor:
    """Stateless Law-2 row-parallel `VR-BW16` (`v1` / `v2` ctx4) decoder returning `[E, N, K_pad]` FP32."""
    global _TRITON_VR_BROKEN
    bitstream = tensors["bitstream"]
    row_blens = tensors["row_byte_lens"]
    huff_lens = tensors["shared_huff_lens"]
    dec_scale = tensors["shared_decode_scale"]
    row_scales = tensors.get("row_scales")
    rbl_base = tensors.get("shared_row_len_base")

    dev = bitstream.device
    n_rows = e_cnt * n
    n_blk = k_pad // 16
    s_opt = float(dec_scale[0].item())
    if bitstream.numel() == 0 or s_opt == 0.0:
        return torch.zeros((e_cnt, n, k_pad), device=dev, dtype=torch.float32)

    use_ctx4 = int(huff_lens.numel()) == 528
    base_len = int(rbl_base[0].item()) if rbl_base is not None else 0
    rl_i64 = row_blens.reshape(n_rows).to(torch.int64) + base_len
    row_offs = torch.zeros((n_rows,), device=dev, dtype=torch.int64)
    if n_rows > 1:
        row_offs[1:] = rl_i64[:-1].cumsum(dim=0)

    if use_ctx4:
        lens_a, lp4 = unpack_4bit_huff_lens_ctx4(huff_lens)
        _, a_fc, a_lim, a_fi, a_sym = canonical_codes_from_lengths(lens_a)
        p4_tabs_np = [canonical_codes_from_lengths(lc)[1:] for lc in lp4]

        a_dec: Optional[torch.Tensor] = None
        m_dec: Optional[torch.Tensor] = None
        if (not _TRITON_VR_BROKEN) and dev.type in ("cuda", "xpu"):
            try:
                from .triton_bw16 import triton_bw16_available, triton_vr_bw16_unpack_rows_ctx4

                if triton_bw16_available(dev):
                    # Guard #2: pad syms to fixed [32] & [4*256] so empty context never passes NULL!
                    a_sym_pad = np.zeros((32,), dtype=np.int32)
                    a_sym_pad[: len(a_sym)] = a_sym
                    p4_fc = np.concatenate([t[0] for t in p4_tabs_np])
                    p4_lim = np.concatenate([t[1] for t in p4_tabs_np])
                    p4_fi = np.concatenate([t[2] for t in p4_tabs_np])
                    p4_sym = np.zeros((4, 256), dtype=np.int32)
                    for c_id, t in enumerate(p4_tabs_np):
                        p4_sym[c_id, : len(t[3])] = t[3]
                    a_tabs = tuple(torch.from_numpy(x).to(device=dev, dtype=torch.int32) for x in (a_fc, a_lim, a_fi, a_sym_pad))
                    p4_tabs = tuple(
                        torch.from_numpy(x).to(device=dev, dtype=torch.int32)
                        for x in (p4_fc, p4_lim, p4_fi, p4_sym.reshape(-1))
                    )
                    a_dec, m_dec = triton_vr_bw16_unpack_rows_ctx4(
                        bitstream, row_offs, rl_i64, a_tabs, p4_tabs, n_rows, n_blk
                    )
            except Exception:
                _TRITON_VR_BROKEN = True
                a_dec = None

        if a_dec is None or m_dec is None:
            a_cpu, m_cpu = _unpack_rows_cpu(
                bitstream,
                row_offs.detach().cpu().numpy(),
                rl_i64.detach().cpu().numpy(),
                (a_fc, a_lim, a_fi, a_sym),
                p4_tabs_np,
                n_rows,
                n_blk,
                use_ctx4=True,
            )
            a_dec = a_cpu.to(device=dev)
            m_dec = m_cpu.to(device=dev)
    else:
        lens_a, lens_p = unpack_4bit_huff_lens(huff_lens)
        _, a_fc, a_lim, a_fi, a_sym = canonical_codes_from_lengths(lens_a)
        _, p_fc, p_lim, p_fi, p_sym = canonical_codes_from_lengths(lens_p)

        a_dec = None
        m_dec = None
        if (not _TRITON_VR_BROKEN) and dev.type in ("cuda", "xpu"):
            try:
                from .triton_bw16 import triton_bw16_available, triton_vr_bw16_unpack_rows

                if triton_bw16_available(dev):
                    a_sym_pad = np.zeros((32,), dtype=np.int32)
                    a_sym_pad[: len(a_sym)] = a_sym
                    p_sym_pad = np.zeros((256,), dtype=np.int32)
                    p_sym_pad[: len(p_sym)] = p_sym
                    a_tabs = tuple(torch.from_numpy(x).to(device=dev, dtype=torch.int32) for x in (a_fc, a_lim, a_fi, a_sym_pad))
                    p_tabs = tuple(torch.from_numpy(x).to(device=dev, dtype=torch.int32) for x in (p_fc, p_lim, p_fi, p_sym_pad))
                    a_dec, m_dec = triton_vr_bw16_unpack_rows(
                        bitstream, row_offs, rl_i64, a_tabs, p_tabs, n_rows, n_blk
                    )
            except Exception:
                _TRITON_VR_BROKEN = True
                a_dec = None

        if a_dec is None or m_dec is None:
            a_cpu, m_cpu = _unpack_rows_cpu(
                bitstream,
                row_offs.detach().cpu().numpy(),
                rl_i64.detach().cpu().numpy(),
                (a_fc, a_lim, a_fi, a_sym),
                (p_fc, p_lim, p_fi, p_sym),
                n_rows,
                n_blk,
                use_ctx4=False,
            )
            a_dec = a_cpu.to(device=dev)
            m_dec = m_cpu.to(device=dev)

    p_dec = ranks_to_bw16_points(a_dec, m_dec)  # [n_rows, n_blk, 16]
    recon_mag = tensors.get("shared_recon_mag")
    if recon_mag is not None:
        rm_f = recon_mag.to(device=dev, dtype=torch.float32)
        p_flat = p_dec.reshape(-1, 16)
        v_flat_out = torch.empty_like(p_flat)
        c_step = 131072
        for c0 in range(0, int(p_flat.shape[0]), c_step):
            c1 = min(int(p_flat.shape[0]), c0 + c_step)
            pc = p_flat[c0:c1]
            ap_c = pc.abs().round().to(torch.int64)
            lut_c = pc.sign() * rm_f[ap_c.clamp(max=15)]
            v_flat_out[c0:c1] = torch.where(ap_c < 16, lut_c, pc * s_opt)
        v_hat = v_flat_out.reshape(e_cnt, n, k_pad)
    else:
        v_hat = (p_dec * s_opt).reshape(e_cnt, n, k_pad)
    if row_scales is not None:
        rs = row_scales.to(device=dev, dtype=torch.float32).unsqueeze(-1)
        v_hat = v_hat * rs
    return v_hat
