"""Frank Zipf-MCKP Tiered lm_head / embed_tokens Allocator.

Solves the Multiple-Choice Knapsack Problem (MCKP) over vocabulary rows [V, H],
assigning each row to one of three precision tiers:
  - Tier 0 (hot):  FP8 (E4M3FN + per-row FP32 scale) or BF16
                   Hard-aligned with UniSpec's HotVocabHead shortlist so every
                   speculative hot token executes with lossless logits and zero
                   tail-vocab bandwidth!
  - Tier 1 (mid):  Mode-N NVFP4 (4.50 bpw) or Mode-N-INT4 uint4b8 (4.125 bpw)
  - Tier 2 (tail): Mode-C 0x3600 slab (default n16=48 -> 3.00 bpw)

Maintains an O(1) permutation/offset table (`perm`, `inv_perm`, `tier_offsets`)
so full lm_head forward executes in three contiguous tiered matmuls, while
`forward_hot_only(h)` touches ONLY Tier-0 for fast UniSpec verification.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Sequence, Tuple
import math
import torch

from .container import DEFAULT_ALIGNMENT, FRK1BlobSpec, FRK1TensorRecord
from .laws import FrankMode, assert_finite_weight, assert_nested_group_geometry
from .mode_c import SLAB_ALIGNMENT_BYTES, ModeCSlabTensor, dequantize_mode_c, quantize_mode_c
from .mode_n import (
    INT4Uint4b8Tensor,
    NVFP4Tensor,
    UE4M3_MAX_VAL,
    decode_ue4m3,
    encode_ue4m3,
    quantize_int4_uint4b8,
    quantize_nvfp4,
)


def _quantize_signed_e4m3_rows(w: torch.Tensor, row_chunk: int = 16384) -> Tuple[torch.Tensor, torch.Tensor]:
    """Portable bit-exact signed E4M3FN per-row quantization (1 byte/param + FP32 row scale).

    Uses register-fused Triton directly from BF16/FP16/FP32 on CUDA/XPU (zero FP32 full-matrix
    allocation!), and native `torch.float8_e4m3fn` with bounded row chunking on CPU.
    """
    if w.ndim == 2 and w.device.type in ("cuda", "xpu") and w.numel() > 0:
        from .quant_triton import quant_triton_available, triton_quantize_fp8_row

        if quant_triton_available(w.device):
            return triton_quantize_fp8_row(w.detach())

    n = int(w.shape[0])
    if n <= row_chunk or w.ndim != 2:
        wf = w.to(torch.float32)
        row_amax = wf.abs().amax(dim=-1)  # [N]
        nonzero = row_amax > 0.0
        row_scale = torch.where(nonzero, row_amax / UE4M3_MAX_VAL, torch.ones_like(row_amax))
        scaled = wf / row_scale.unsqueeze(-1)
        if hasattr(torch, "float8_e4m3fn"):
            raw_u8 = scaled.clamp(-UE4M3_MAX_VAL, UE4M3_MAX_VAL).to(torch.float8_e4m3fn).view(torch.uint8)
            # Canonicalize -0.0 (0x80) to +0.0 (0x00) and zero-out all-zero rows
            packed = torch.where((raw_u8 & 0x7F) == 0, torch.zeros_like(raw_u8), raw_u8)
            packed = torch.where(nonzero.unsqueeze(-1), packed, torch.zeros_like(packed))
        else:
            sign = (scaled < 0).to(torch.uint8) << 7
            mag_code = encode_ue4m3(scaled.abs())  # [0..126]
            packed = torch.where(mag_code == 0, torch.zeros_like(mag_code), sign | mag_code)
        row_scale = torch.where(nonzero, row_scale, torch.zeros_like(row_scale))
        return packed.contiguous(), row_scale.contiguous()

    k = int(w.shape[1])
    packed_out = torch.empty((n, k), device=w.device, dtype=torch.uint8)
    scale_out = torch.empty((n,), device=w.device, dtype=torch.float32)
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        p_c, s_c = _quantize_signed_e4m3_rows(w[r0:r1], row_chunk=row_chunk)
        packed_out[r0:r1] = p_c
        scale_out[r0:r1] = s_c
    return packed_out, scale_out


def _dequantize_signed_e4m3_rows(packed: torch.Tensor, row_scale: torch.Tensor) -> torch.Tensor:
    sign = torch.where((packed & 0x80) != 0, -1.0, 1.0)
    mag = decode_ue4m3(packed & 0x7F)
    return sign * mag * row_scale.to(torch.float32).unsqueeze(-1)


@dataclass
class ZipfMCKPAllocation:
    """Result of the Zipf-MCKP solver mapping every vocab ID to Tier {0, 1, 2}."""

    tier_assignments: torch.Tensor  # [V] int8 in {0, 1, 2}
    perm: torch.Tensor              # [V] int64: contiguous_idx -> orig_vocab_id
    inv_perm: torch.Tensor          # [V] int64: orig_vocab_id -> contiguous_idx
    tier_offsets: Tuple[int, int, int, int]  # (0, n0, n0+n1, V)
    estimated_bytes: int
    bf16_baseline_bytes: int

    @property
    def n_tier0(self) -> int:
        return self.tier_offsets[1] - self.tier_offsets[0]

    @property
    def n_tier1(self) -> int:
        return self.tier_offsets[2] - self.tier_offsets[1]

    @property
    def n_tier2(self) -> int:
        return self.tier_offsets[3] - self.tier_offsets[2]

    @property
    def bytes_saved_vs_bf16(self) -> int:
        return self.bf16_baseline_bytes - self.estimated_bytes


def default_zipf_importance(vocab_size: int, alpha: float = 1.05) -> torch.Tensor:
    """Standard Zipf prior p_v proportional to (rank + 1)^(-alpha), normalized to sum 1."""
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be positive, got {vocab_size}")
    ranks = torch.arange(1, vocab_size + 1, dtype=torch.float64)
    w = ranks.pow(-float(alpha))
    return (w / w.sum()).to(torch.float32)


def compute_no_mode_c_tail_tier_sizes(
    vocab_size: int,
    hidden_size: int,
    min_effective_bpw: float = 6.0,
    tier0_dtype: str = "fp8",
    tier1_mode: str = "nvfp4",
) -> Tuple[int, int]:
    """Compute `(tier0_size, tier1_size)` with zero Mode-C rows (`tier2_size == 0`)
    satisfying `effective_bpw >= min_effective_bpw` for `no_mode_c_tail` protection.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    assert_nested_group_geometry(hidden_size, group_size=16, superblock_size=32)
    b_t0 = (hidden_size + 4) if tier0_dtype == "fp8" else (hidden_size * 2)
    int4_gs = 128 if (hidden_size % 128 == 0) else 32
    b_t1 = (
        (hidden_size // 2 + hidden_size // 16)
        if tier1_mode == "nvfp4"
        else (hidden_size // 2 + (hidden_size // int4_gs) * 2)
    )
    target_payload_bytes = (float(min_effective_bpw) * float(vocab_size * hidden_size)) / 8.0 - float(vocab_size * 8)
    if b_t0 <= b_t1:
        return vocab_size, 0
    needed_t0 = math.ceil((target_payload_bytes - float(vocab_size * b_t1)) / float(b_t0 - b_t1))
    tier0_size = max(0, min(vocab_size, int(needed_t0)))
    tier1_size = vocab_size - tier0_size
    return tier0_size, tier1_size


def solve_zipf_mckp(
    vocab_size: int,
    hidden_size: int,
    importance: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    unispec_hot_vocab_ids: Optional[Sequence[int]] = None,
    max_bytes: Optional[int] = None,
    tier0_size: Optional[int] = None,
    tier1_size: Optional[int] = None,
    tier0_dtype: str = "fp8",
    tier1_mode: str = "nvfp4",
    tier2_n16: int = 48,
) -> ZipfMCKPAllocation:
    """Solve the Zipf-MCKP vocabulary row tier allocation problem.

    Guarantees that 100% of `unispec_hot_vocab_ids` are pinned to Tier 0 (hot FP8/BF16)
    so Frank's Tier-0 table aligns 1:1 with UniSpec's HotVocabHead shortlist.
    """
    if vocab_size <= 0:
        raise ValueError(f"vocab_size must be > 0, got {vocab_size}")
    assert_nested_group_geometry(hidden_size, group_size=16, superblock_size=32)
    if tier0_dtype not in ("fp8", "bf16"):
        raise ValueError(f"tier0_dtype must be 'fp8' or 'bf16', got {tier0_dtype!r}")
    if tier1_mode not in ("nvfp4", "int4"):
        raise ValueError(f"tier1_mode must be 'nvfp4' or 'int4', got {tier1_mode!r}")

    if importance is None:
        imp = default_zipf_importance(vocab_size)
    else:
        assert_finite_weight(importance, "importance")
        if importance.shape != (vocab_size,):
            raise ValueError(f"importance must have shape ({vocab_size},), got {tuple(importance.shape)}")
        if (importance < 0).any():
            raise ValueError("importance weights must be non-negative")
        imp = importance.detach().to("cpu", dtype=torch.float32)

    if row_fisher is not None:
        assert_finite_weight(row_fisher, "row_fisher")
        if row_fisher.shape != (vocab_size,):
            raise ValueError(f"row_fisher must have shape ({vocab_size},), got {tuple(row_fisher.shape)}")
        if (row_fisher < 0).any():
            raise ValueError("row_fisher must be non-negative")
        # Preserve cross-role output-Fisher D_G ratios (EXL3-KFC / KronQ) in MCKP ranking
        imp = imp * row_fisher.detach().to("cpu", dtype=torch.float32)

    # Exact per-row byte costs (must match quantize_zipf_mckp_vocab group_size logic!)
    int4_gs = 128 if (hidden_size % 128 == 0) else 32
    b_t0 = (hidden_size + 4) if tier0_dtype == "fp8" else (hidden_size * 2)
    b_t1 = (
        (hidden_size // 2 + hidden_size // 16)
        if tier1_mode == "nvfp4"
        else (hidden_size // 2 + (hidden_size // int4_gs) * 2)
    )
    b_t2 = (hidden_size * tier2_n16) // 128 + 2  # payload + FP16 row scale
    perm_overhead = vocab_size * 8  # perm + inv_perm (int32 each = 8B/row)

    # Empirical relative quantization distortion constants (MSE proxy per tier)
    d_t0 = 0.0002 if tier0_dtype == "fp8" else 0.0
    d_t1 = 0.0045 if tier1_mode == "nvfp4" else 0.0055
    d_t2 = 0.0220 * (48.0 / float(tier2_n16))

    hot_set = set()
    if unispec_hot_vocab_ids is not None:
        for vid in unispec_hot_vocab_ids:
            iv = int(vid)
            if iv < 0 or iv >= vocab_size:
                raise ValueError(f"unispec_hot_vocab_id {iv} out of range [0, {vocab_size})")
            hot_set.add(iv)

    tiers = torch.full((vocab_size,), 2, dtype=torch.int8)
    for vid in hot_set:
        tiers[vid] = 0

    bf16_baseline = vocab_size * hidden_size * 2

    if max_bytes is not None:
        # MCKP greedy optimal incremental upgrade (concave distortion-vs-bytes hull):
        # Start with mandatory hot_set in Tier 0 and all other rows in Tier 2.
        min_bytes = len(hot_set) * b_t0 + (vocab_size - len(hot_set)) * b_t2 + perm_overhead
        if max_bytes < min_bytes:
            raise ValueError(
                f"Zipf-MCKP budget {max_bytes} B is infeasible: minimum required for "
                f"{len(hot_set)} pinned Tier-0 rows + Tier-2 tail is {min_bytes} B."
            )
        remaining = max_bytes - min_bytes

        # Non-pinned candidates sorted by descending Zipf importance
        free_mask = tiers == 2
        free_ids = torch.nonzero(free_mask, as_tuple=False).squeeze(-1)
        if free_ids.numel() > 0:
            order = torch.argsort(imp[free_ids], descending=True)
            sorted_free = free_ids[order]
            # Upgrade slope Tier2 -> Tier1 vs Tier1 -> Tier0
            slope_2_to_1 = (d_t2 - d_t1) / float(max(1, b_t1 - b_t2))
            slope_1_to_0 = (d_t1 - d_t0) / float(max(1, b_t0 - b_t1))
            # Build candidate upgrades (benefit_per_byte, vocab_id, target_tier, delta_bytes)
            # Because slope_2_to_1 > slope_1_to_0 normally, first upgrade high-importance
            # rows 2->1 and top rows 1->0 in exact descending bang-per-byte order!
            delta_21 = b_t1 - b_t2
            delta_10 = b_t0 - b_t1

            # Vectorized two-pointer merge over sorted_free:
            # pointer i tracks next 2->1 upgrade (gain = imp[id] * slope_2_to_1)
            # pointer j tracks next 1->0 upgrade (eligible only when j < i, gain = imp[id] * slope_1_to_0)
            imp_sorted = imp[sorted_free].tolist()
            ids_sorted = sorted_free.tolist()
            n_free = len(ids_sorted)
            i = 0
            j = 0
            while remaining >= min(delta_21, delta_10):
                can_21 = (i < n_free) and (remaining >= delta_21)
                can_10 = (j < i) and (remaining >= delta_10)
                if not can_21 and not can_10:
                    break
                gain_21 = imp_sorted[i] * slope_2_to_1 if can_21 else -1.0
                gain_10 = imp_sorted[j] * slope_1_to_0 if can_10 else -1.0
                if gain_10 > gain_21:
                    tiers[ids_sorted[j]] = 0
                    remaining -= delta_10
                    j += 1
                else:
                    tiers[ids_sorted[i]] = 1
                    remaining -= delta_21
                    i += 1
    else:
        # Explicit tier sizes (defaults aligned with spec: 8192 hot, 32768 mid, rest tail)
        t0_target = max(len(hot_set), min(vocab_size, 8192 if tier0_size is None else int(tier0_size)))
        t1_target = min(vocab_size - t0_target, 32768 if tier1_size is None else int(tier1_size))
        free_ids = torch.nonzero(tiers == 2, as_tuple=False).squeeze(-1)
        if free_ids.numel() > 0:
            order = torch.argsort(imp[free_ids], descending=True)
            sorted_free = free_ids[order]
            extra_t0 = max(0, t0_target - len(hot_set))
            if extra_t0 > 0:
                tiers[sorted_free[:extra_t0]] = 0
            if t1_target > 0:
                tiers[sorted_free[extra_t0 : extra_t0 + t1_target]] = 1

    # Construct O(1) contiguous tier permutation table: [Tier 0 | Tier 1 | Tier 2]
    # Keep pinned UniSpec hot IDs first inside Tier 0 for direct prefix slicing
    t0_ids = torch.nonzero(tiers == 0, as_tuple=False).squeeze(-1)
    if hot_set and t0_ids.numel() > 0:
        is_pinned = torch.tensor([int(v) in hot_set for v in t0_ids.tolist()], dtype=torch.bool)
        t0_pinned = t0_ids[is_pinned]
        t0_other = t0_ids[~is_pinned]
        # Order pinned by original unispec_hot_vocab_ids order (deduplicated)
        seen = set()
        ordered_pinned = []
        for vid in unispec_hot_vocab_ids or ():
            iv = int(vid)
            if iv not in seen:
                seen.add(iv)
                ordered_pinned.append(iv)
        t0_ids = torch.cat(
            [torch.tensor(ordered_pinned, dtype=torch.long), t0_other], dim=0
        )

    t1_ids = torch.nonzero(tiers == 1, as_tuple=False).squeeze(-1)
    t2_ids = torch.nonzero(tiers == 2, as_tuple=False).squeeze(-1)

    perm = torch.cat([t0_ids, t1_ids, t2_ids], dim=0).to(torch.int64)
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(vocab_size, dtype=torch.int64)

    n0 = int(t0_ids.numel())
    n1 = int(t1_ids.numel())
    offsets = (0, n0, n0 + n1, vocab_size)
    est_bytes = n0 * b_t0 + n1 * b_t1 + (vocab_size - n0 - n1) * b_t2 + perm_overhead

    return ZipfMCKPAllocation(
        tier_assignments=tiers,
        perm=perm,
        inv_perm=inv_perm,
        tier_offsets=offsets,
        estimated_bytes=est_bytes,
        bf16_baseline_bytes=bf16_baseline,
    )


@dataclass
class ZipfMCKPVocab:
    """Quantized tiered lm_head / embed_tokens weight with UniSpec Tier-0 alignment."""

    shape: Tuple[int, int]  # (V, H)
    allocation: ZipfMCKPAllocation
    tier0_dtype: str
    tier0_weight: torch.Tensor              # [n0, H] uint8 (FP8) or bfloat16
    tier0_scales: Optional[torch.Tensor]    # [n0] float32 if FP8 else None
    tier1_weight: Optional[object]          # NVFP4Tensor or INT4Uint4b8Tensor (or None if n1==0)
    tier2_weight: Optional[ModeCSlabTensor] # ModeCSlabTensor (or None if n2==0)
    mode: FrankMode = FrankMode.ZIPF_MCKP_VOCAB

    @property
    def tier0_vocab_ids(self) -> torch.Tensor:
        """Original vocabulary IDs stored in lossless Tier 0 (FP8/BF16)."""
        return self.allocation.perm[: self.allocation.n_tier0]

    def cpu(self) -> "ZipfMCKPVocab":
        """Return a CPU-resident copy of all tier tensors (releases GPU VRAM cleanly)."""
        t0_w = self.tier0_weight.detach().to("cpu").contiguous()
        t0_s = self.tier0_scales.detach().to("cpu").contiguous() if self.tier0_scales is not None else None
        t1_w: Optional[object] = None
        if isinstance(self.tier1_weight, NVFP4Tensor):
            t1_w = NVFP4Tensor(
                w_packed=self.tier1_weight.w_packed.detach().to("cpu").contiguous(),
                w_scales=self.tier1_weight.w_scales.detach().to("cpu").contiguous(),
                s_global=self.tier1_weight.s_global,
                shape=self.tier1_weight.shape,
                fusion_group=self.tier1_weight.fusion_group,
                group_size=self.tier1_weight.group_size,
                superblock_size=self.tier1_weight.superblock_size,
            )
        elif isinstance(self.tier1_weight, INT4Uint4b8Tensor):
            t1_w = INT4Uint4b8Tensor(
                w_packed=self.tier1_weight.w_packed.detach().to("cpu").contiguous(),
                w_scales=self.tier1_weight.w_scales.detach().to("cpu").contiguous(),
                shape=self.tier1_weight.shape,
                group_size=self.tier1_weight.group_size,
                fusion_group=self.tier1_weight.fusion_group,
            )
        t2_w: Optional[ModeCSlabTensor] = None
        if self.tier2_weight is not None:
            t2_w = ModeCSlabTensor(
                slab_payload=self.tier2_weight.slab_payload.detach().to("cpu").contiguous(),
                row_scales=self.tier2_weight.row_scales.detach().to("cpu").contiguous(),
                shape=self.tier2_weight.shape,
                n16=self.tier2_weight.n16,
                magic=self.tier2_weight.magic,
                unpadded_expert_bytes=self.tier2_weight.unpadded_expert_bytes,
                slab_stride_bytes=self.tier2_weight.slab_stride_bytes,
            )
        return ZipfMCKPVocab(
            shape=self.shape,
            allocation=self.allocation,
            tier0_dtype=self.tier0_dtype,
            tier0_weight=t0_w,
            tier0_scales=t0_s,
            tier1_weight=t1_w,
            tier2_weight=t2_w,
            mode=self.mode,
        )

    @property
    def counted_bytes(self) -> int:
        total = self.tier0_weight.numel() * self.tier0_weight.element_size()
        if self.tier0_scales is not None:
            total += self.tier0_scales.numel() * self.tier0_scales.element_size()
        if self.tier1_weight is not None:
            total += self.tier1_weight.w_packed.numel() + (
                self.tier1_weight.w_scales.numel() * self.tier1_weight.w_scales.element_size()
            )
            if isinstance(self.tier1_weight, NVFP4Tensor):
                total += 4  # s_global
        if self.tier2_weight is not None:
            total += self.tier2_weight.slab_payload.numel() + self.tier2_weight.row_scales.numel() * 2
        # perm + inv_perm stored as int32
        total += self.allocation.perm.numel() * 4 * 2
        return int(total)

    @property
    def effective_bpw(self) -> float:
        v, h = self.shape
        return 8.0 * self.counted_bytes / float(v * h)

    def dequantize_tier0(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.allocation.n_tier0 == 0:
            return torch.empty((0, self.shape[1]), device=self.tier0_weight.device, dtype=dtype)
        if self.tier0_dtype == "bf16":
            return self.tier0_weight.to(dtype)
        assert self.tier0_scales is not None
        return _dequantize_signed_e4m3_rows(self.tier0_weight, self.tier0_scales).to(dtype)

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct full [V, H] weight matrix in original vocabulary order."""
        v, h = self.shape
        device = self.tier0_weight.device
        parts = []
        if self.allocation.n_tier0 > 0:
            parts.append(self.dequantize_tier0(dtype=dtype))
        if self.tier1_weight is not None:
            parts.append(self.tier1_weight.dequantize(dtype=dtype))
        if self.tier2_weight is not None:
            parts.append(dequantize_mode_c(self.tier2_weight, dtype=dtype))
        ordered = torch.cat(parts, dim=0)
        inv_perm = self.allocation.inv_perm.to(device=device)
        return ordered[inv_perm]

    def forward_hot_only(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """UniSpec HotVocabHead fast path: compute logits ONLY for Tier-0 hot rows."""
        w0 = self.dequantize_tier0(dtype=torch.float32).to(device=hidden.device)
        logits_hot = torch.matmul(hidden.to(torch.float32), w0.T)
        return logits_hot, self.tier0_vocab_ids.to(device=hidden.device)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        """Full tiered lm_head forward pass in original vocabulary order."""
        device = hidden.device
        hf = hidden.to(torch.float32)
        chunks = []
        if self.allocation.n_tier0 > 0:
            w0 = self.dequantize_tier0(dtype=torch.float32).to(device=device)
            chunks.append(torch.matmul(hf, w0.T))
        if self.tier1_weight is not None:
            w1 = self.tier1_weight.dequantize(dtype=torch.float32).to(device=device)
            chunks.append(torch.matmul(hf, w1.T))
        if self.tier2_weight is not None:
            w2 = dequantize_mode_c(self.tier2_weight, dtype=torch.float32).to(device=device)
            chunks.append(torch.matmul(hf, w2.T))
        ordered_logits = torch.cat(chunks, dim=-1)
        inv_perm = self.allocation.inv_perm.to(device=device)
        return ordered_logits[..., inv_perm]

    def to_frk1_record(self, name: str) -> FRK1TensorRecord:
        blobs = [
            FRK1BlobSpec("tier0_weight", self.tier0_weight, "weight", DEFAULT_ALIGNMENT),
            FRK1BlobSpec("perm", self.allocation.perm.to(torch.int32), "meta", DEFAULT_ALIGNMENT),
            FRK1BlobSpec("inv_perm", self.allocation.inv_perm.to(torch.int32), "meta", DEFAULT_ALIGNMENT),
        ]
        if self.tier0_scales is not None:
            blobs.append(FRK1BlobSpec("tier0_scales", self.tier0_scales, "scale", DEFAULT_ALIGNMENT))
        if self.tier1_weight is not None:
            blobs.append(FRK1BlobSpec("tier1_packed", self.tier1_weight.w_packed, "weight", DEFAULT_ALIGNMENT))
            blobs.append(FRK1BlobSpec("tier1_scales", self.tier1_weight.w_scales, "scale", DEFAULT_ALIGNMENT))
        if self.tier2_weight is not None:
            blobs.append(
                FRK1BlobSpec("tier2_slab", self.tier2_weight.slab_payload, "weight", SLAB_ALIGNMENT_BYTES)
            )
            blobs.append(FRK1BlobSpec("tier2_scales", self.tier2_weight.row_scales, "scale", DEFAULT_ALIGNMENT))
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.ZIPF_MCKP_VOCAB,
            logical_shape=self.shape,
            blobs=blobs,
            fusion_group=0,
            rot_seed=0,
            s_global=float(getattr(self.tier1_weight, "s_global", 1.0)),
            group_size=16,
            superblock_size=32,
            extra_meta={
                "tier0_dtype": self.tier0_dtype,
                "tier_offsets": list(self.allocation.tier_offsets),
                "tier1_mode": (
                    "nvfp4"
                    if isinstance(self.tier1_weight, NVFP4Tensor)
                    else ("int4" if isinstance(self.tier1_weight, INT4Uint4b8Tensor) else "none")
                ),
                "tier1_group_size": int(getattr(self.tier1_weight, "group_size", 16)),
                "tier2_n16": int(getattr(self.tier2_weight, "n16", 48)),
                "tier2_unpadded_bytes": int(getattr(self.tier2_weight, "unpadded_expert_bytes", 0)),
                "tier2_slab_stride": int(getattr(self.tier2_weight, "slab_stride_bytes", 0)),
            },
        )


def quantize_zipf_mckp_vocab(
    weight: torch.Tensor,
    importance: Optional[torch.Tensor] = None,
    row_fisher: Optional[torch.Tensor] = None,
    unispec_hot_vocab_ids: Optional[Sequence[int]] = None,
    max_bytes: Optional[int] = None,
    tier0_size: Optional[int] = None,
    tier1_size: Optional[int] = None,
    tier0_dtype: str = "fp8",
    tier1_mode: str = "nvfp4",
    tier2_n16: int = 48,
) -> ZipfMCKPVocab:
    """Quantize an lm_head / embed_tokens weight [V, H] into a Zipf-MCKP 3-tier structure."""
    if weight.ndim != 2:
        raise ValueError(f"lm_head weight must be 2D [V, H], got {tuple(weight.shape)}")
    v, h = weight.shape
    row_chunk = 16384
    for r0 in range(0, v, row_chunk):
        assert_finite_weight(weight[r0 : min(r0 + row_chunk, v)], "lm_head_weight")
    assert_nested_group_geometry(h, group_size=16, superblock_size=32)

    alloc = solve_zipf_mckp(
        vocab_size=v,
        hidden_size=h,
        importance=importance,
        row_fisher=row_fisher,
        unispec_hot_vocab_ids=unispec_hot_vocab_ids,
        max_bytes=max_bytes,
        tier0_size=tier0_size,
        tier1_size=tier1_size,
        tier0_dtype=tier0_dtype,
        tier1_mode=tier1_mode,
        tier2_n16=tier2_n16,
    )

    perm = alloc.perm.to(device=weight.device)
    o0, o1, o2, o3 = alloc.tier_offsets
    w_dev = weight.device
    if w_dev.type in ("cuda", "xpu"):
        compute_dev = w_dev
    elif torch.cuda.is_available():
        compute_dev = torch.device("cuda")
    elif hasattr(torch, "xpu") and torch.xpu.is_available():
        compute_dev = torch.device("xpu")
    else:
        compute_dev = torch.device("cpu")

    # Tier 0: FP8 or BF16 (keep native BF16/FP16 directly on GPU — Triton FP8 reads BF16 directly!)
    w0 = weight[perm[o0:o1]]
    if w0.device != compute_dev:
        w0 = w0.to(device=compute_dev)
    if tier0_dtype == "bf16":
        t0_w = w0.to(device=w_dev, dtype=torch.bfloat16).contiguous()
        t0_s = None
    else:
        t0_w, t0_s = _quantize_signed_e4m3_rows(w0)
        t0_w, t0_s = t0_w.to(w_dev), t0_s.to(w_dev)
    del w0

    # Tier 1: Mode-N NVFP4 or Mode-N-INT4 (chunked along rows for V > 16384 to bound peak VRAM)
    t1_w: Optional[object] = None
    if o2 > o1:
        p1 = perm[o1:o2]
        n1 = o2 - o1
        if tier1_mode == "nvfp4":
            if n1 <= row_chunk:
                t1_w = quantize_nvfp4(weight[p1].to(device=compute_dev))
                t1_w = NVFP4Tensor(
                    w_packed=t1_w.w_packed.to(w_dev),
                    w_scales=t1_w.w_scales.to(w_dev),
                    s_global=t1_w.s_global,
                    shape=t1_w.shape,
                )
            else:
                from .mode_n import compute_shared_s_global

                if weight.device == compute_dev:
                    max_abs = float(weight[p1].abs().amax().to(torch.float32).item())
                else:
                    max_abs = 0.0
                    for r0 in range(0, n1, row_chunk):
                        r1 = min(r0 + row_chunk, n1)
                        cm = float(weight[p1[r0:r1]].to(device=compute_dev).abs().amax().to(torch.float32).item())
                        if cm > max_abs:
                            max_abs = cm
                sg = compute_shared_s_global([torch.tensor([max_abs], dtype=torch.float32)], ct_divisor_snap=True)
                wp_out = torch.empty((n1, h // 2), device=w_dev, dtype=torch.uint8)
                ws_out = torch.empty((n1, h // 16), device=w_dev, dtype=torch.uint8)
                for r0 in range(0, n1, row_chunk):
                    r1 = min(r0 + row_chunk, n1)
                    q_c = quantize_nvfp4(weight[p1[r0:r1]].to(device=compute_dev), s_global=sg)
                    wp_out[r0:r1] = q_c.w_packed.to(w_dev)
                    ws_out[r0:r1] = q_c.w_scales.to(w_dev)
                t1_w = NVFP4Tensor(
                    w_packed=wp_out,
                    w_scales=ws_out,
                    s_global=sg,
                    shape=(n1, h),
                )
        else:
            gs = 128 if h % 128 == 0 else 32
            if n1 <= row_chunk:
                t1_w = quantize_int4_uint4b8(weight[p1].to(device=compute_dev), group_size=gs)
                t1_w = INT4Uint4b8Tensor(
                    w_packed=t1_w.w_packed.to(w_dev),
                    w_scales=t1_w.w_scales.to(w_dev),
                    shape=t1_w.shape,
                    group_size=gs,
                )
            else:
                wp_out = torch.empty((n1, h // 2), device=w_dev, dtype=torch.uint8)
                ws_out = torch.empty((n1, h // gs), device=w_dev, dtype=torch.float16)
                for r0 in range(0, n1, row_chunk):
                    r1 = min(r0 + row_chunk, n1)
                    q_c = quantize_int4_uint4b8(weight[p1[r0:r1]].to(device=compute_dev, dtype=torch.float32), group_size=gs)
                    wp_out[r0:r1] = q_c.w_packed.to(w_dev)
                    ws_out[r0:r1] = q_c.w_scales.to(w_dev)
                t1_w = INT4Uint4b8Tensor(
                    w_packed=wp_out,
                    w_scales=ws_out,
                    shape=(n1, h),
                    group_size=gs,
                )

    # Tier 2: Mode-C slab (quantize directly on compute_dev in native dtype via fused Triton Mode-C)
    t2_w: Optional[ModeCSlabTensor] = None
    if o3 > o2:
        p2 = perm[o2:o3]
        w2 = weight[p2]
        if w2.device != compute_dev:
            w2 = w2.to(device=compute_dev)
        qc = quantize_mode_c(w2, n16=tier2_n16)
        del w2
        if qc.slab_payload.device != w_dev:
            qc = ModeCSlabTensor(
                slab_payload=qc.slab_payload.to(w_dev),
                row_scales=qc.row_scales.to(w_dev),
                shape=qc.shape,
                n16=qc.n16,
                magic=qc.magic,
                unpadded_expert_bytes=qc.unpadded_expert_bytes,
                slab_stride_bytes=qc.slab_stride_bytes,
                mode=qc.mode,
            )
        t2_w = qc

    return ZipfMCKPVocab(
        shape=(v, h),
        allocation=alloc,
        tier0_dtype=tier0_dtype,
        tier0_weight=t0_w,
        tier0_scales=t0_s,
        tier1_weight=t1_w,
        tier2_weight=t2_w,
    )
