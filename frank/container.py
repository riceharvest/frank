"""Frank FRK1 Binary Container Format.

Implements the bit-exact FRK1 wire format:
  - 88-byte fixed preamble:
      magic (8B: b"FRK1\\x00\\x01\\x00\\x00")
      header_json_len (u64)
      manifest_sha256 (32B)
      payload_sha256 (32B)
      total_file_bytes (u64)
  - Canonical UTF-8 JSON header (sorted keys, compact separators) describing every
    tensor, its FrankMode, fusion_group, rot_seed, s_global, logical_shape, nested
    group geometry (G=16 inside G=32), alignment, and exact byte offsets/lengths.
  - Aligned binary payload region:
      * 128-byte alignment for standard tensors (TMA / Level-Zero block I/O).
      * 4096-byte (4 KiB) alignment for Mode-C slabs (zero-pad O_DIRECT NVMe).
  - Enforces Law 1 (Mode-N rot_seed == 0) and Law 4 (identical s_global across
    fusion_group > 0) on both write and read.
  - Provides strict counted-byte accounting with zero hidden/uncounted bytes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import queue
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union
import hashlib
import json
import math
import os
import shutil
import struct
import threading
import torch

from .laws import (
    LayerQuantSpec,
    NonCompositionLawError,
    FrankMode,
    assert_nested_group_geometry,
    validate_law_1_rotation,
    validate_law_4_fused_global_scales,
)
from .mode_c import MODE_C_MAGIC, SLAB_ALIGNMENT_BYTES, ModeCSlabTensor
from .mode_m import MXTensor
from .mode_n import INT4Uint4b8Tensor, NVFP4Tensor

FRK1_MAGIC = b"FRK1\x00\x01\x00\x00"
PREAMBLE_FMT = "<8sQ32s32sQ"
PREAMBLE_SIZE = struct.calcsize(PREAMBLE_FMT)  # 88 bytes
DEFAULT_ALIGNMENT = 128


class FRK1IntegrityError(ValueError):
    """Raised when a FRK1 container fails magic, length, alignment, or SHA-256 checks."""


_DTYPE_TO_STR: Dict[torch.dtype, str] = {
    torch.uint8: "uint8",
    torch.int8: "int8",
    torch.int16: "int16",
    torch.int32: "int32",
    torch.int64: "int64",
    torch.float16: "float16",
    torch.bfloat16: "bfloat16",
    torch.float32: "float32",
}
_STR_TO_DTYPE: Dict[str, torch.dtype] = {v: k for k, v in _DTYPE_TO_STR.items()}


def _tensor_to_memoryview(t: torch.Tensor) -> Tuple[memoryview, torch.Tensor]:
    """Zero-copy contiguous little-endian byte memoryview of a CPU tensor (including bfloat16).

    Returns `(mv, owner_tensor)` so the underlying tensor storage stays alive while `mv` is used.
    """
    tc = t.detach().to("cpu").contiguous()
    if tc.dtype == torch.bfloat16:
        arr = tc.view(torch.uint16).numpy()
    else:
        arr = tc.numpy()
    return memoryview(arr).cast("B"), tc


def _tensor_to_bytes(t: torch.Tensor) -> bytes:
    """Serialize any contiguous tensor to raw little-endian bytes safely (including bfloat16)."""
    mv, _owner = _tensor_to_memoryview(t)
    return mv.tobytes()


def _bytes_to_tensor(raw: memoryview, dtype_str: str, shape: Sequence[int]) -> torch.Tensor:
    import numpy as np

    dtype = _STR_TO_DTYPE[dtype_str]
    if dtype == torch.bfloat16:
        arr = np.frombuffer(raw, dtype=np.uint16).copy()
        return torch.from_numpy(arr).view(torch.bfloat16).reshape(tuple(shape))
    np_dtype_map = {
        torch.uint8: np.uint8,
        torch.int8: np.int8,
        torch.int16: np.int16,
        torch.int32: np.int32,
        torch.int64: np.int64,
        torch.float16: np.float16,
        torch.float32: np.float32,
    }
    arr = np.frombuffer(raw, dtype=np_dtype_map[dtype]).copy()
    return torch.from_numpy(arr).reshape(tuple(shape))


def _align_up(offset: int, alignment: int) -> int:
    return ((offset + alignment - 1) // alignment) * alignment


@dataclass
class FRK1BlobSpec:
    """Raw binary blob inside a FRK1 tensor entry."""

    name: str
    tensor: torch.Tensor
    kind: str  # "weight" | "scale" | "meta"
    alignment: int = DEFAULT_ALIGNMENT


@dataclass
class FRK1TensorRecord:
    """Generic FRK1 tensor descriptor holding mode metadata and binary blobs."""

    name: str
    mode: FrankMode
    logical_shape: Tuple[int, ...]
    blobs: List[FRK1BlobSpec]
    fusion_group: int = 0
    rot_seed: int = 0
    s_global: float = 1.0
    group_size: int = 16
    superblock_size: int = 32
    extra_meta: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class TensorByteBreakdown:
    name: str
    mode: str
    logical_params: int
    weight_bytes: int
    scale_bytes: int
    meta_blob_bytes: int
    padding_bytes: int
    effective_bpw: float


@dataclass(frozen=True)
class ByteAccountingReport:
    """Strict counted-byte breakdown for a FRK1 container (zero uncounted bytes)."""

    preamble_bytes: int
    header_json_bytes: int
    header_padding_bytes: int
    weight_payload_bytes: int
    scale_bytes: int
    meta_blob_bytes: int
    blob_alignment_padding_bytes: int
    total_counted_bytes: int
    logical_params: int
    effective_bpw: float
    payload_plus_scales_bpw: float
    per_tensor: Tuple[TensorByteBreakdown, ...]


def to_frk1_record(name: str, obj: Any) -> FRK1TensorRecord:
    """Convert any Frank quantized tensor (or FRK1TensorRecord) into a FRK1TensorRecord."""
    if isinstance(obj, FRK1TensorRecord):
        return obj
    if isinstance(obj, NVFP4Tensor):
        assert_nested_group_geometry(obj.shape[-1], group_size=16, superblock_size=32)
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.MODE_N_NVFP4,
            logical_shape=tuple(obj.shape),
            blobs=[
                FRK1BlobSpec("w_packed", obj.w_packed, "weight", DEFAULT_ALIGNMENT),
                FRK1BlobSpec("w_scales", obj.w_scales, "scale", DEFAULT_ALIGNMENT),
            ],
            fusion_group=obj.fusion_group,
            rot_seed=0,
            s_global=float(obj.s_global),
            group_size=16,
            superblock_size=32,
        )
    if isinstance(obj, INT4Uint4b8Tensor):
        assert_nested_group_geometry(obj.shape[-1], group_size=16, superblock_size=32)
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.MODE_N_INT4_G128,
            logical_shape=tuple(obj.shape),
            blobs=[
                FRK1BlobSpec("w_packed", obj.w_packed, "weight", DEFAULT_ALIGNMENT),
                FRK1BlobSpec("w_scales", obj.w_scales, "scale", DEFAULT_ALIGNMENT),
            ],
            fusion_group=obj.fusion_group,
            rot_seed=0,
            s_global=1.0,
            group_size=obj.group_size,
            superblock_size=32,
        )
    if isinstance(obj, MXTensor):
        assert_nested_group_geometry(obj.shape[-1], group_size=16, superblock_size=32)
        return FRK1TensorRecord(
            name=name,
            mode=obj.mode,
            logical_shape=tuple(obj.shape),
            blobs=[
                FRK1BlobSpec("w_packed", obj.w_packed, "weight", DEFAULT_ALIGNMENT),
                FRK1BlobSpec("w_scales", obj.w_scales, "scale", DEFAULT_ALIGNMENT),
            ],
            fusion_group=obj.fusion_group,
            rot_seed=int(obj.rot_seed),
            s_global=1.0,
            group_size=32,
            superblock_size=32,
            extra_meta={"bits": int(obj.bits)},
        )
    if isinstance(obj, ModeCSlabTensor):
        assert_nested_group_geometry(obj.shape[-1], group_size=16, superblock_size=32)
        return FRK1TensorRecord(
            name=name,
            mode=FrankMode.MODE_C_SLAB,
            logical_shape=tuple(obj.shape),
            blobs=[
                FRK1BlobSpec("slab_payload", obj.slab_payload, "weight", SLAB_ALIGNMENT_BYTES),
                FRK1BlobSpec("row_scales", obj.row_scales, "scale", DEFAULT_ALIGNMENT),
            ],
            fusion_group=0,
            rot_seed=0,
            s_global=1.0,
            group_size=16,
            superblock_size=32,
            extra_meta={
                "n16": int(obj.n16),
                "magic": int(obj.magic),
                "unpadded_expert_bytes": int(obj.unpadded_expert_bytes),
                "slab_stride_bytes": int(obj.slab_stride_bytes),
            },
        )
    # Handle ZipfMCKPVocab without circular import via duck typing
    if hasattr(obj, "to_frk1_record"):
        return obj.to_frk1_record(name)
    raise TypeError(f"Unsupported tensor type for FRK1 serialization: {type(obj).__name__}")


def from_frk1_record(rec: FRK1TensorRecord) -> Any:
    """Reconstruct typed Frank tensor object from a FRK1TensorRecord."""
    storage = rec.extra_meta.get("storage")
    if storage == "linear_compensator":
        from .compensator import FrankLinearCompensator

        return FrankLinearCompensator.from_frk1_record(rec)
    if storage == "moe_outer_compensator":
        from .compensator import FrankMoEOuterCompensator

        return FrankMoEOuterCompensator.from_frk1_record(rec)
    if storage == "nonlinear_compensator":
        from .compensator import FrankNonlinearCompensator

        return FrankNonlinearCompensator.from_frk1_record(rec)

    blob_map = {b.name: b.tensor for b in rec.blobs}
    rows_2d = 1
    for d in rec.logical_shape[:-1]:
        rows_2d *= int(d)
    cols_2d = int(rec.logical_shape[-1]) if rec.logical_shape else 0

    if rec.mode == FrankMode.MODE_N_NVFP4:
        return NVFP4Tensor(
            w_packed=blob_map["w_packed"],
            w_scales=blob_map["w_scales"],
            s_global=float(rec.s_global),
            shape=(rows_2d, cols_2d),
            fusion_group=int(rec.fusion_group),
            group_size=int(rec.group_size),
            superblock_size=int(rec.superblock_size),
        )
    if rec.mode == FrankMode.MODE_N_INT4_G128:
        return INT4Uint4b8Tensor(
            w_packed=blob_map["w_packed"],
            w_scales=blob_map["w_scales"],
            shape=(rows_2d, cols_2d),
            group_size=int(rec.group_size),
            fusion_group=int(rec.fusion_group),
        )
    if rec.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
        bits = int(rec.extra_meta.get("bits", 4 if rec.mode == FrankMode.MODE_M_MXFP4_H32 else 6))
        return MXTensor(
            w_packed=blob_map["w_packed"],
            w_scales=blob_map["w_scales"],
            shape=(rows_2d, cols_2d),
            rot_seed=int(rec.rot_seed),
            bits=bits,
            group_size=int(rec.group_size),
            fusion_group=int(rec.fusion_group),
            mode=rec.mode,
        )
    if rec.mode == FrankMode.MODE_C_SLAB:
        return ModeCSlabTensor(
            slab_payload=blob_map["slab_payload"],
            row_scales=blob_map["row_scales"],
            shape=tuple(int(d) for d in rec.logical_shape),
            n16=int(rec.extra_meta["n16"]),
            magic=int(rec.extra_meta.get("magic", MODE_C_MAGIC)),
            unpadded_expert_bytes=int(rec.extra_meta["unpadded_expert_bytes"]),
            slab_stride_bytes=int(rec.extra_meta["slab_stride_bytes"]),
        )
    if rec.mode == FrankMode.ZIPF_MCKP_VOCAB:
        from .zipf_mckp import ZipfMCKPAllocation, ZipfMCKPVocab

        v, h = int(rec.logical_shape[0]), int(rec.logical_shape[1])
        offsets = tuple(int(x) for x in rec.extra_meta["tier_offsets"])
        o0, o1, o2, o3 = offsets
        perm = blob_map["perm"].to(torch.int64)
        inv_perm = blob_map["inv_perm"].to(torch.int64)
        tiers = torch.full((v,), 2, dtype=torch.int8)
        tiers[perm[o0:o1]] = 0
        tiers[perm[o1:o2]] = 1
        alloc = ZipfMCKPAllocation(
            tier_assignments=tiers,
            perm=perm,
            inv_perm=inv_perm,
            tier_offsets=offsets,
            estimated_bytes=sum(b.tensor.numel() * b.tensor.element_size() for b in rec.blobs),
            bf16_baseline_bytes=v * h * 2,
        )
        t1_obj: Optional[Any] = None
        if o2 > o1:
            t1_mode = rec.extra_meta.get("tier1_mode", "nvfp4")
            if t1_mode == "nvfp4":
                t1_obj = NVFP4Tensor(
                    w_packed=blob_map["tier1_packed"],
                    w_scales=blob_map["tier1_scales"],
                    s_global=float(rec.s_global),
                    shape=(o2 - o1, h),
                )
            else:
                t1_obj = INT4Uint4b8Tensor(
                    w_packed=blob_map["tier1_packed"],
                    w_scales=blob_map["tier1_scales"],
                    shape=(o2 - o1, h),
                    group_size=int(rec.extra_meta.get("tier1_group_size", 128)),
                )
        t2_obj: Optional[ModeCSlabTensor] = None
        if o3 > o2:
            t2_obj = ModeCSlabTensor(
                slab_payload=blob_map["tier2_slab"],
                row_scales=blob_map["tier2_scales"],
                shape=(o3 - o2, h),
                n16=int(rec.extra_meta.get("tier2_n16", 48)),
                unpadded_expert_bytes=int(rec.extra_meta.get("tier2_unpadded_bytes", 0)),
                slab_stride_bytes=int(rec.extra_meta.get("tier2_slab_stride", 0)),
            )
        return ZipfMCKPVocab(
            shape=(v, h),
            allocation=alloc,
            tier0_dtype=str(rec.extra_meta.get("tier0_dtype", "fp8")),
            tier0_weight=blob_map["tier0_weight"],
            tier0_scales=blob_map.get("tier0_scales"),
            tier1_weight=t1_obj,
            tier2_weight=t2_obj,
        )
    return rec


def _validate_record_quant_geometry(
    rec: FRK1TensorRecord,
    blob_shapes: Optional[Mapping[str, Tuple[int, ...]]] = None,
) -> None:
    """Validate `(mode, group_size, superblock_size)` and scale tensor shape invariants per record."""
    gs = int(rec.group_size)
    sb = int(rec.superblock_size)
    if gs <= 0 or sb <= 0:
        raise NonCompositionLawError(
            1,
            "INVALID_QUANT_GROUP_GEOMETRY",
            f"Tensor {rec.name!r} has non-positive group_size={gs}, superblock_size={sb}.",
        )
    bmap = blob_shapes or (
        {b.name: tuple(int(d) for d in b.tensor.shape) for b in rec.blobs}
        if rec.blobs
        else {}
    )
    lshape = tuple(int(d) for d in rec.logical_shape)
    n_rows = 1
    for d in lshape[:-1]:
        n_rows *= d
    k_dim = int(lshape[-1]) if lshape else 0

    def _numel(shape: Sequence[int]) -> int:
        p = 1
        for d in shape:
            p *= int(d)
        return p

    if rec.mode == FrankMode.MODE_N_NVFP4:
        if gs != 16 or sb != 32:
            raise NonCompositionLawError(
                1,
                "NVFP4_GROUP_GEOMETRY",
                f"Tensor {rec.name!r} MODE_N_NVFP4 requires group_size=16, superblock_size=32; got ({gs}, {sb}).",
            )
        if len(lshape) < 2:
            raise ValueError(f"Tensor {rec.name!r} MODE_N_NVFP4 requires >=2D shape, got {lshape}")
        assert_nested_group_geometry(k_dim, group_size=16, superblock_size=32)
        if "w_scales" in bmap:
            exp_sc = n_rows * (k_dim // 16)
            act_sc = _numel(bmap["w_scales"])
            if act_sc != exp_sc:
                raise FRK1IntegrityError(
                    f"Tensor {rec.name!r} MODE_N_NVFP4 w_scales element count {act_sc} != expected {exp_sc}"
                )
        return

    if rec.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
        if gs != 32 or sb != 32:
            raise NonCompositionLawError(
                1,
                "MXFP_GROUP_GEOMETRY",
                f"Tensor {rec.name!r} {rec.mode.name} requires group_size=32, superblock_size=32; got ({gs}, {sb}).",
            )
        if len(lshape) < 2:
            raise ValueError(f"Tensor {rec.name!r} {rec.mode.name} requires >=2D shape, got {lshape}")
        assert_nested_group_geometry(k_dim, group_size=16, superblock_size=32)
        if "w_scales" in bmap:
            exp_sc = n_rows * (k_dim // 32)
            act_sc = _numel(bmap["w_scales"])
            if act_sc != exp_sc:
                raise FRK1IntegrityError(
                    f"Tensor {rec.name!r} {rec.mode.name} w_scales element count {act_sc} != expected {exp_sc}"
                )
        return

    if rec.mode == FrankMode.MODE_N_INT4_G128:
        if gs not in (32, 64, 128) or sb != 32:
            raise NonCompositionLawError(
                1,
                "INT4_GROUP_GEOMETRY",
                f"Tensor {rec.name!r} MODE_N_INT4_G128 requires group_size in (32,64,128), superblock_size=32; got ({gs}, {sb}).",
            )
        if len(lshape) < 2:
            raise ValueError(f"Tensor {rec.name!r} MODE_N_INT4_G128 requires >=2D shape, got {lshape}")
        assert_nested_group_geometry(k_dim, group_size=16, superblock_size=32)
        if k_dim % gs != 0:
            raise ValueError(f"Tensor {rec.name!r} K={k_dim} must be divisible by group_size={gs}")
        if "w_scales" in bmap:
            exp_sc = n_rows * (k_dim // gs)
            act_sc = _numel(bmap["w_scales"])
            if act_sc != exp_sc:
                raise FRK1IntegrityError(
                    f"Tensor {rec.name!r} MODE_N_INT4_G128 w_scales element count {act_sc} != expected {exp_sc}"
                )
        return

    if rec.mode == FrankMode.MODE_C_SLAB:
        if gs != 16 or sb != 32:
            raise NonCompositionLawError(
                2,
                "MODE_C_GROUP_GEOMETRY",
                f"Tensor {rec.name!r} MODE_C_SLAB requires group_size=16, superblock_size=32; got ({gs}, {sb}).",
            )
        if len(lshape) < 2:
            raise ValueError(f"Tensor {rec.name!r} MODE_C_SLAB requires >=2D shape, got {lshape}")
        assert_nested_group_geometry(k_dim, group_size=16, superblock_size=32)
        return

    if rec.mode == FrankMode.ZIPF_MCKP_VOCAB:
        if gs != 16 or sb != 32:
            raise NonCompositionLawError(
                1,
                "ZIPF_GROUP_GEOMETRY",
                f"Tensor {rec.name!r} ZIPF_MCKP_VOCAB requires group_size=16, superblock_size=32; got ({gs}, {sb}).",
            )
        return

    if rec.mode == FrankMode.FP8_BLK128:
        storage = str((rec.extra_meta or {}).get("storage", ""))
        if storage == "raw":
            if (gs, sb) != (1, 1):
                raise NonCompositionLawError(
                    5,
                    "RAW_GROUP_GEOMETRY",
                    f"Tensor {rec.name!r} raw storage requires group_size=1, superblock_size=1; got ({gs}, {sb}).",
                )
        elif storage == "fp8_row":
            if (gs, sb) not in ((128, 128), (16, 32), (1, 1)):
                raise NonCompositionLawError(
                    5,
                    "FP8_ROW_GROUP_GEOMETRY",
                    f"Tensor {rec.name!r} fp8_row requires group_size=128, superblock_size=128; got ({gs}, {sb}).",
                )
            if "w_scales" in bmap and len(lshape) >= 2:
                act_sc = _numel(bmap["w_scales"])
                if act_sc != n_rows:
                    raise FRK1IntegrityError(
                        f"Tensor {rec.name!r} fp8_row w_scales element count {act_sc} != expected {n_rows}"
                    )
        elif storage == "fp8_block":
            blk = (rec.extra_meta or {}).get("block_size", [128, 128])
            if not isinstance(blk, (list, tuple)) or len(blk) != 2:
                raise FRK1IntegrityError(f"Tensor {rec.name!r} invalid fp8_block block_size={blk!r}")
            b0, b1 = int(blk[0]), int(blk[1])
            if b0 <= 0 or b1 <= 0 or gs != b1 or sb != b1:
                raise NonCompositionLawError(
                    5,
                    "FP8_BLOCK_GEOMETRY",
                    f"Tensor {rec.name!r} fp8_block with block_size={blk} requires group_size=superblock_size={b1}; got ({gs}, {sb}).",
                )
            if "weight_scale_inv" in bmap and len(lshape) >= 2:
                exp_sc = ((n_rows + b0 - 1) // b0) * ((k_dim + b1 - 1) // b1)
                act_sc = _numel(bmap["weight_scale_inv"])
                if act_sc != exp_sc:
                    raise FRK1IntegrityError(
                        f"Tensor {rec.name!r} fp8_block weight_scale_inv element count {act_sc} != expected {exp_sc}"
                    )
        elif storage in ("linear_compensator", "nonlinear_compensator", "moe_outer_compensator"):
            return
        else:
            if (gs, sb) not in ((128, 128), (16, 32)):
                raise NonCompositionLawError(
                    5,
                    "FP8_GROUP_GEOMETRY",
                    f"Tensor {rec.name!r} FP8_BLK128 requires group_size=128, superblock_size=128; got ({gs}, {sb}).",
                )


def _validate_records_laws(
    records: Sequence[FRK1TensorRecord],
    blob_shapes_by_idx: Optional[Sequence[Mapping[str, Tuple[int, ...]]]] = None,
) -> None:
    """Enforce FRK1 container laws (Law 1 & Law 4) and geometry invariants."""
    layer_specs: List[LayerQuantSpec] = []
    for idx, rec in enumerate(records):
        if not math.isfinite(rec.s_global) or rec.s_global <= 0.0:
            raise NonCompositionLawError(
                4,
                "SHARED_S_GLOBAL_ACROSS_FUSED_GEMMS",
                f"Tensor {rec.name!r} has invalid s_global={rec.s_global}",
            )
        b_shapes = blob_shapes_by_idx[idx] if blob_shapes_by_idx is not None else None
        _validate_record_quant_geometry(rec, blob_shapes=b_shapes)

        rot_kind = "none"
        rot_blk = 1
        if rec.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32) and rec.rot_seed != 0:
            rot_kind = "block_local_h32"
            rot_blk = 32
        spec = LayerQuantSpec(
            name=rec.name,
            mode=rec.mode,
            fusion_group=int(rec.fusion_group),
            s_global=float(rec.s_global),
            rotation_kind=rot_kind,
            rotation_block_size=rot_blk,
            rot_seed=int(rec.rot_seed),
            is_cold_moe_expert=(rec.mode == FrankMode.MODE_C_SLAB),
            max_batch_m=1,
        )
        validate_law_1_rotation(spec)
        layer_specs.append(spec)
    validate_law_4_fused_global_scales(layer_specs)


def serialize_frk1(
    tensors: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple[bytes, ByteAccountingReport]:
    """Serialize a mapping of Frank tensors to a bit-exact FRK1 byte buffer + byte report."""
    records = [to_frk1_record(name, obj) for name, obj in tensors.items()]
    _validate_records_laws(records)

    # First pass: determine blob layout relative to payload region start
    # Note: payload region starts at a 4096-aligned offset if any blob needs 4096 alignment,
    # else 128-aligned, so every file-relative offset is guaranteed aligned!
    max_align = DEFAULT_ALIGNMENT
    for rec in records:
        for b in rec.blobs:
            if b.alignment > max_align:
                max_align = b.alignment

    # Build payload bytes & relative descriptors
    payload_chunks: List[bytes] = []
    rel_cursor = 0
    tensor_manifests: List[Dict[str, Any]] = []
    per_tensor_stats: List[Tuple[str, str, int, int, int, int, int]] = []

    total_w_bytes = 0
    total_s_bytes = 0
    total_m_bytes = 0
    total_blob_pad = 0
    total_logical_params = 0

    for rec in records:
        blob_descs = []
        t_w = 0
        t_s = 0
        t_m = 0
        t_pad = 0
        for b in rec.blobs:
            if b.alignment <= 0 or (b.alignment & (b.alignment - 1)) != 0:
                raise ValueError(f"Blob alignment must be power of 2, got {b.alignment}")
            raw = _tensor_to_bytes(b.tensor)
            aligned = _align_up(rel_cursor, b.alignment)
            pad = aligned - rel_cursor
            if pad > 0:
                payload_chunks.append(b"\x00" * pad)
                rel_cursor = aligned
                t_pad += pad
                total_blob_pad += pad

            blob_descs.append({
                "name": b.name,
                "kind": b.kind,
                "dtype": _DTYPE_TO_STR[b.tensor.dtype],
                "shape": [int(d) for d in b.tensor.shape],
                "alignment": int(b.alignment),
                "rel_offset": int(rel_cursor),
                "nbytes": int(len(raw)),
            })
            payload_chunks.append(raw)
            rel_cursor += len(raw)

            if b.kind == "weight":
                t_w += len(raw)
                total_w_bytes += len(raw)
            elif b.kind == "scale":
                t_s += len(raw)
                total_s_bytes += len(raw)
            else:
                t_m += len(raw)
                total_m_bytes += len(raw)

        l_params = 1
        for d in rec.logical_shape:
            l_params *= int(d)
        if not _is_compensator_extra_meta(rec.extra_meta):
            total_logical_params += l_params

        tensor_manifests.append({
            "name": rec.name,
            "mode": int(rec.mode),
            "mode_name": rec.mode.name,
            "fusion_group": int(rec.fusion_group),
            "rot_seed": int(rec.rot_seed),
            "s_global": float(rec.s_global),
            "logical_shape": [int(d) for d in rec.logical_shape],
            "group_size": int(rec.group_size),
            "superblock_size": int(rec.superblock_size),
            "extra_meta": rec.extra_meta,
            "blobs": blob_descs,
        })
        per_tensor_stats.append((rec.name, rec.mode.name, l_params, t_w, t_s, t_m, t_pad))

    payload_bytes = b"".join(payload_chunks)
    payload_sha256 = hashlib.sha256(payload_bytes).digest()

    header_obj = {
        "format": "FRK1",
        "version": 1,
        "payload_alignment": int(max_align),
        "metadata": dict(metadata) if metadata else {},
        "tensors": tensor_manifests,
    }
    header_json = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(header_json).digest()

    unaligned_payload_start = PREAMBLE_SIZE + len(header_json)
    payload_start = _align_up(unaligned_payload_start, max_align)
    header_pad_bytes = payload_start - unaligned_payload_start

    total_file_bytes = payload_start + len(payload_bytes)
    preamble = struct.pack(
        PREAMBLE_FMT,
        FRK1_MAGIC,
        len(header_json),
        manifest_sha256,
        payload_sha256,
        total_file_bytes,
    )

    out = preamble + header_json + (b"\x00" * header_pad_bytes) + payload_bytes
    assert len(out) == total_file_bytes

    per_tensor_reports = tuple(
        TensorByteBreakdown(
            name=n,
            mode=m,
            logical_params=lp,
            weight_bytes=wb,
            scale_bytes=sb,
            meta_blob_bytes=mb,
            padding_bytes=pb,
            effective_bpw=8.0 * (wb + sb + mb + pb) / float(lp) if lp > 0 else 0.0,
        )
        for (n, m, lp, wb, sb, mb, pb) in per_tensor_stats
    )

    counted_sum = (
        PREAMBLE_SIZE
        + len(header_json)
        + header_pad_bytes
        + total_w_bytes
        + total_s_bytes
        + total_m_bytes
        + total_blob_pad
    )
    assert counted_sum == total_file_bytes

    report = ByteAccountingReport(
        preamble_bytes=PREAMBLE_SIZE,
        header_json_bytes=len(header_json),
        header_padding_bytes=header_pad_bytes,
        weight_payload_bytes=total_w_bytes,
        scale_bytes=total_s_bytes,
        meta_blob_bytes=total_m_bytes,
        blob_alignment_padding_bytes=total_blob_pad,
        total_counted_bytes=counted_sum,
        logical_params=total_logical_params,
        effective_bpw=8.0 * counted_sum / float(total_logical_params) if total_logical_params > 0 else 0.0,
        payload_plus_scales_bpw=(
            8.0 * (total_w_bytes + total_s_bytes) / float(total_logical_params)
            if total_logical_params > 0
            else 0.0
        ),
        per_tensor=per_tensor_reports,
    )
    return out, report


def deserialize_frk1(
    data: Union[bytes, bytearray, memoryview],
    reconstruct_typed: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], ByteAccountingReport]:
    """Deserialize and verify a FRK1 byte stream (SHA-256, alignments, laws, counted bytes)."""
    mv = memoryview(data)
    if len(mv) < PREAMBLE_SIZE:
        raise FRK1IntegrityError(f"FRK1 buffer too short: {len(mv)} < {PREAMBLE_SIZE} bytes")

    magic, header_len, exp_manifest_sha, exp_payload_sha, exp_total = struct.unpack(
        PREAMBLE_FMT, mv[:PREAMBLE_SIZE]
    )
    if magic != FRK1_MAGIC:
        raise FRK1IntegrityError(f"Invalid FRK1 magic: {magic!r}")
    if exp_total != len(mv):
        raise FRK1IntegrityError(
            f"FRK1 total_file_bytes mismatch: header claims {exp_total}, actual {len(mv)}"
        )
    if PREAMBLE_SIZE + header_len > len(mv):
        raise FRK1IntegrityError("FRK1 header_json_len exceeds file size")

    header_raw = bytes(mv[PREAMBLE_SIZE : PREAMBLE_SIZE + header_len])
    if hashlib.sha256(header_raw).digest() != exp_manifest_sha:
        raise FRK1IntegrityError("FRK1 manifest SHA-256 verification failed (header tampered)")

    try:
        header_obj = json.loads(header_raw.decode("utf-8"))
    except Exception as exc:
        raise FRK1IntegrityError(f"FRK1 header JSON parse error: {exc}") from exc

    if not isinstance(header_obj, dict) or not isinstance(header_obj.get("tensors"), list):
        raise FRK1IntegrityError("FRK1 header JSON must be an object containing a 'tensors' list")

    raw_payload_align = header_obj.get("payload_alignment", DEFAULT_ALIGNMENT)
    if (
        isinstance(raw_payload_align, bool)
        or not isinstance(raw_payload_align, int)
        or raw_payload_align <= 0
        or (raw_payload_align & (raw_payload_align - 1)) != 0
    ):
        raise FRK1IntegrityError(
            f"FRK1 invalid payload_alignment={raw_payload_align!r}; must be a positive power of two"
        )
    payload_align = raw_payload_align
    payload_start = _align_up(PREAMBLE_SIZE + header_len, payload_align)
    if payload_start > len(mv):
        raise FRK1IntegrityError("FRK1 payload_start exceeds file size")
    header_pad_bytes = payload_start - (PREAMBLE_SIZE + header_len)

    payload_mv = mv[payload_start:]
    if hashlib.sha256(payload_mv).digest() != exp_payload_sha:
        raise FRK1IntegrityError("FRK1 payload SHA-256 verification failed (payload tampered)")

    _DTYPE_ITEMSIZE: Dict[str, int] = {
        "uint8": 1,
        "int8": 1,
        "int16": 2,
        "float16": 2,
        "bfloat16": 2,
        "int32": 4,
        "float32": 4,
        "int64": 8,
    }

    records: List[FRK1TensorRecord] = []
    per_tensor_reports: List[TensorByteBreakdown] = []
    total_w = 0
    total_s = 0
    total_m = 0
    total_pad = 0
    total_params = 0
    prev_end = 0

    for tm in header_obj["tensors"]:
        if not isinstance(tm, dict):
            raise FRK1IntegrityError("FRK1 tensor manifest entry must be a JSON object")
        try:
            mode = FrankMode(int(tm["mode"]))
            t_name = str(tm["name"])
            raw_blobs = tm["blobs"]
            if not isinstance(raw_blobs, list):
                raise FRK1IntegrityError(f"Tensor {t_name!r} blobs must be a list")
        except FRK1IntegrityError:
            raise
        except Exception as exc:
            raise FRK1IntegrityError(f"FRK1 malformed tensor manifest entry: {exc}") from exc

        blobs: List[FRK1BlobSpec] = []
        tw = ts = tmb = tpad = 0
        for bd in raw_blobs:
            if not isinstance(bd, dict):
                raise FRK1IntegrityError(f"Tensor {t_name!r} blob descriptor must be a JSON object")
            try:
                b_name = str(bd["name"])
                rel_off = bd["rel_offset"]
                nbytes = bd["nbytes"]
                align = bd["alignment"]
                dtype_str = bd["dtype"]
                b_shape = bd["shape"]
                kind = str(bd["kind"])
            except KeyError as exc:
                raise FRK1IntegrityError(f"FRK1 blob descriptor missing key: {exc}") from exc

            if (
                isinstance(align, bool)
                or not isinstance(align, int)
                or align <= 0
                or (align & (align - 1)) != 0
            ):
                raise FRK1IntegrityError(
                    f"Blob {t_name}.{b_name} invalid alignment={align!r}; must be a positive power of two"
                )
            if (
                isinstance(rel_off, bool)
                or not isinstance(rel_off, int)
                or isinstance(nbytes, bool)
                or not isinstance(nbytes, int)
                or rel_off < 0
                or nbytes < 0
            ):
                raise FRK1IntegrityError(
                    f"Blob {t_name}.{b_name} invalid rel_offset={rel_off!r} or nbytes={nbytes!r}"
                )
            if not isinstance(dtype_str, str) or dtype_str not in _STR_TO_DTYPE:
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} unknown dtype={dtype_str!r}")
            if not isinstance(b_shape, list) or any(
                isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in b_shape
            ):
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} invalid shape={b_shape!r}")

            expected_elems = 1
            for d in b_shape:
                expected_elems *= d
            expected_nbytes = expected_elems * _DTYPE_ITEMSIZE[dtype_str]
            if expected_nbytes != nbytes:
                raise FRK1IntegrityError(
                    f"Blob {t_name}.{b_name} shape/dtype byte mismatch: "
                    f"prod({b_shape}) * {_DTYPE_ITEMSIZE[dtype_str]} = {expected_nbytes} != nbytes={nbytes}"
                )

            abs_off = payload_start + rel_off
            if abs_off % align != 0:
                raise FRK1IntegrityError(
                    f"Blob {t_name}.{b_name} offset {abs_off} violates alignment {align}"
                )
            if rel_off < prev_end or rel_off + nbytes > len(payload_mv):
                raise FRK1IntegrityError(
                    f"Blob {t_name}.{b_name} out of bounds or overlapping"
                )
            pad = rel_off - prev_end
            tpad += pad
            total_pad += pad
            prev_end = rel_off + nbytes

            tensor = _bytes_to_tensor(payload_mv[rel_off : rel_off + nbytes], dtype_str, b_shape)
            blobs.append(FRK1BlobSpec(b_name, tensor, kind, align))
            if kind == "weight":
                tw += nbytes
                total_w += nbytes
            elif kind == "scale":
                ts += nbytes
                total_s += nbytes
            else:
                tmb += nbytes
                total_m += nbytes

        lshape = tuple(int(d) for d in tm["logical_shape"])
        rec = FRK1TensorRecord(
            name=str(tm["name"]),
            mode=mode,
            logical_shape=lshape,
            blobs=blobs,
            fusion_group=int(tm["fusion_group"]),
            rot_seed=int(tm["rot_seed"]),
            s_global=float(tm["s_global"]),
            group_size=int(tm["group_size"]),
            superblock_size=int(tm["superblock_size"]),
            extra_meta=dict(tm.get("extra_meta", {})),
        )
        records.append(rec)

        lp = 1
        for d in lshape:
            lp *= d
        if not _is_compensator_extra_meta(tm.get("extra_meta")):
            total_params += lp
        per_tensor_reports.append(
            TensorByteBreakdown(
                name=rec.name,
                mode=rec.mode.name,
                logical_params=lp,
                weight_bytes=tw,
                scale_bytes=ts,
                meta_blob_bytes=tmb,
                padding_bytes=tpad,
                effective_bpw=8.0 * (tw + ts + tmb + tpad) / float(lp) if lp > 0 else 0.0,
            )
        )

    # Trailing bytes beyond last blob count as padding if any
    trailing = len(payload_mv) - prev_end
    if trailing < 0:
        raise FRK1IntegrityError("Negative trailing payload length")
    total_pad += trailing

    _validate_records_laws(records)

    counted = PREAMBLE_SIZE + header_len + header_pad_bytes + total_w + total_s + total_m + total_pad
    if counted != len(mv):
        raise FRK1IntegrityError(f"Counted-byte accounting mismatch: {counted} != {len(mv)}")

    report = ByteAccountingReport(
        preamble_bytes=PREAMBLE_SIZE,
        header_json_bytes=header_len,
        header_padding_bytes=header_pad_bytes,
        weight_payload_bytes=total_w,
        scale_bytes=total_s,
        meta_blob_bytes=total_m,
        blob_alignment_padding_bytes=total_pad,
        total_counted_bytes=counted,
        logical_params=total_params,
        effective_bpw=8.0 * counted / float(total_params) if total_params > 0 else 0.0,
        payload_plus_scales_bpw=(
            8.0 * (total_w + total_s) / float(total_params) if total_params > 0 else 0.0
        ),
        per_tensor=tuple(per_tensor_reports),
    )

    out_tensors: Dict[str, Any] = {}
    for rec in records:
        out_tensors[rec.name] = from_frk1_record(rec) if reconstruct_typed else rec
    return out_tensors, dict(header_obj.get("metadata", {})), report


def _is_compensator_extra_meta(extra_meta: Optional[Mapping[str, Any]]) -> bool:
    return "compensator" in str((extra_meta or {}).get("storage", "")).lower()


def save_frk1(
    path: Union[str, Path],
    tensors: Mapping[str, Any],
    metadata: Optional[Mapping[str, Any]] = None,
) -> ByteAccountingReport:
    """Write a FRK1 container to disk (streaming, bit-exact) and return ByteAccountingReport."""
    records = [to_frk1_record(name, obj) for name, obj in tensors.items()]
    _validate_records_laws(records)

    max_align = DEFAULT_ALIGNMENT
    for rec in records:
        for b in rec.blobs:
            if b.alignment <= 0 or (b.alignment & (b.alignment - 1)) != 0:
                raise ValueError(f"Blob alignment must be power of 2, got {b.alignment}")
            if b.alignment > max_align:
                max_align = b.alignment

    # Pass 1: plan offsets & compute streaming payload SHA-256 without concatenating whole payload
    payload_hasher = hashlib.sha256()
    rel_cursor = 0
    tensor_manifests: List[Dict[str, Any]] = []
    per_tensor_stats: List[Tuple[str, str, int, int, int, int, int]] = []

    total_w_bytes = 0
    total_s_bytes = 0
    total_m_bytes = 0
    total_blob_pad = 0
    total_logical_params = 0

    for rec in records:
        blob_descs = []
        t_w = t_s = t_m = t_pad = 0
        for b in rec.blobs:
            aligned = _align_up(rel_cursor, b.alignment)
            pad = aligned - rel_cursor
            if pad > 0:
                payload_hasher.update(b"\x00" * pad)
                rel_cursor = aligned
                t_pad += pad
                total_blob_pad += pad

            mv, _owner = _tensor_to_memoryview(b.tensor)
            nbytes = len(mv)
            payload_hasher.update(mv)
            blob_descs.append({
                "name": b.name,
                "kind": b.kind,
                "dtype": _DTYPE_TO_STR[b.tensor.dtype],
                "shape": [int(d) for d in b.tensor.shape],
                "alignment": int(b.alignment),
                "rel_offset": int(rel_cursor),
                "nbytes": int(nbytes),
            })
            rel_cursor += nbytes
            if b.kind == "weight":
                t_w += nbytes
                total_w_bytes += nbytes
            elif b.kind == "scale":
                t_s += nbytes
                total_s_bytes += nbytes
            else:
                t_m += nbytes
                total_m_bytes += nbytes

        l_params = 1
        for d in rec.logical_shape:
            l_params *= int(d)
        if not _is_compensator_extra_meta(rec.extra_meta):
            total_logical_params += l_params

        tensor_manifests.append({
            "name": rec.name,
            "mode": int(rec.mode),
            "mode_name": rec.mode.name,
            "fusion_group": int(rec.fusion_group),
            "rot_seed": int(rec.rot_seed),
            "s_global": float(rec.s_global),
            "logical_shape": [int(d) for d in rec.logical_shape],
            "group_size": int(rec.group_size),
            "superblock_size": int(rec.superblock_size),
            "extra_meta": rec.extra_meta,
            "blobs": blob_descs,
        })
        per_tensor_stats.append((rec.name, rec.mode.name, l_params, t_w, t_s, t_m, t_pad))

    payload_len = rel_cursor
    payload_sha256 = payload_hasher.digest()

    header_obj = {
        "format": "FRK1",
        "version": 1,
        "payload_alignment": int(max_align),
        "metadata": dict(metadata) if metadata else {},
        "tensors": tensor_manifests,
    }
    header_json = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_sha256 = hashlib.sha256(header_json).digest()

    unaligned_payload_start = PREAMBLE_SIZE + len(header_json)
    payload_start = _align_up(unaligned_payload_start, max_align)
    header_pad_bytes = payload_start - unaligned_payload_start
    total_file_bytes = payload_start + payload_len

    preamble = struct.pack(
        PREAMBLE_FMT,
        FRK1_MAGIC,
        len(header_json),
        manifest_sha256,
        payload_sha256,
        total_file_bytes,
    )

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as fh:
        fh.write(preamble)
        fh.write(header_json)
        if header_pad_bytes > 0:
            fh.write(b"\x00" * header_pad_bytes)
        cur = 0
        for rec in records:
            for b in rec.blobs:
                aligned = _align_up(cur, b.alignment)
                pad = aligned - cur
                if pad > 0:
                    fh.write(b"\x00" * pad)
                    cur = aligned
                mv, _owner = _tensor_to_memoryview(b.tensor)
                fh.write(mv)
                cur += len(mv)
        assert cur == payload_len

    per_tensor_reports = tuple(
        TensorByteBreakdown(
            name=n,
            mode=m,
            logical_params=lp,
            weight_bytes=wb,
            scale_bytes=sb,
            meta_blob_bytes=mb,
            padding_bytes=pb,
            effective_bpw=8.0 * (wb + sb + mb + pb) / float(lp) if lp > 0 else 0.0,
        )
        for (n, m, lp, wb, sb, mb, pb) in per_tensor_stats
    )

    counted_sum = (
        PREAMBLE_SIZE
        + len(header_json)
        + header_pad_bytes
        + total_w_bytes
        + total_s_bytes
        + total_m_bytes
        + total_blob_pad
    )
    assert counted_sum == total_file_bytes

    return ByteAccountingReport(
        preamble_bytes=PREAMBLE_SIZE,
        header_json_bytes=len(header_json),
        header_padding_bytes=header_pad_bytes,
        weight_payload_bytes=total_w_bytes,
        scale_bytes=total_s_bytes,
        meta_blob_bytes=total_m_bytes,
        blob_alignment_padding_bytes=total_blob_pad,
        total_counted_bytes=counted_sum,
        logical_params=total_logical_params,
        effective_bpw=8.0 * counted_sum / float(total_logical_params) if total_logical_params > 0 else 0.0,
        payload_plus_scales_bpw=(
            8.0 * (total_w_bytes + total_s_bytes) / float(total_logical_params)
            if total_logical_params > 0
            else 0.0
        ),
        per_tensor=per_tensor_reports,
    )


class StreamingFRK1Writer:
    """True O(1 tensor) RAM streaming FRK1 container writer with zero-copy I/O & optional async overlap.

    Streams aligned tensor payloads directly into `path` (when `reserve_header_bytes > 0`)
    or a staging file while computing SHA-256 on the fly using zero-copy memoryviews.
    When `async_write=True` (default), a single bounded-queue background thread overlaps
    SHA-256 hashing and disk writes with GPU quantization while strictly capping in-flight
    RAM to at most `max_queue_items` tensors (default 4).
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        reserve_header_bytes: int = 0,
        async_write: bool = True,
        max_queue_items: int = 4,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._reserve_header = _align_up(int(reserve_header_bytes), 4096) if int(reserve_header_bytes) > 0 else 0
        self._tmp_path = self.path.with_name(self.path.name + ".payload.tmp")
        buf_sz = 4 * 1024 * 1024
        if self._reserve_header > 0:
            # Zero-copy streaming: reserve aligned header slot at offset 0 and write payload directly
            # into `self.path` (0 B duplicate temp disk usage, ~2 ms finalize on 30-70B models!).
            self._fh = self.path.open("w+b", buffering=buf_sz)
            self._fh.seek(self._reserve_header)
        else:
            self._fh = self._tmp_path.open("wb", buffering=buf_sz)
        self._payload_hasher = hashlib.sha256()
        self._rel_cursor = 0
        self._max_align = DEFAULT_ALIGNMENT
        self._tensor_manifests: List[Dict[str, Any]] = []
        self._records_meta: List[FRK1TensorRecord] = []
        self._per_tensor_stats: List[Tuple[str, str, int, int, int, int, int]] = []
        self._total_w_bytes = 0
        self._total_s_bytes = 0
        self._total_m_bytes = 0
        self._total_blob_pad = 0
        self._total_logical_params = 0
        self._closed = False
        self._finalized = False

        self._async_write = bool(async_write)
        self._write_q: Optional["queue.Queue[Optional[Tuple[int, torch.Tensor]]]"] = None
        self._hash_q: Optional["queue.Queue[Optional[Tuple[int, torch.Tensor]]]"] = None
        self._worker: Optional[threading.Thread] = None
        self._hash_worker: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._worker_exc: Optional[BaseException] = None
        if self._async_write:
            q_depth = max(1, int(max_queue_items))
            self._write_q = queue.Queue(maxsize=q_depth)
            self._hash_q = queue.Queue(maxsize=q_depth)
            self._worker = threading.Thread(
                target=self._writer_loop,
                name=f"frk1-writer-{self.path.name}",
                daemon=True,
            )
            self._hash_worker = threading.Thread(
                target=self._hasher_loop,
                name=f"frk1-hasher-{self.path.name}",
                daemon=True,
            )
            self._worker.start()
            self._hash_worker.start()

    @staticmethod
    def _drain_queue(q: Optional["queue.Queue[Any]"]) -> None:
        if q is None:
            return
        while True:
            try:
                q.get_nowait()
            except queue.Empty:
                break

    def _safe_put(
        self,
        q: "queue.Queue[Optional[Tuple[int, torch.Tensor]]]",
        worker: Optional[threading.Thread],
        item: Optional[Tuple[int, torch.Tensor]],
        *,
        raise_on_err: bool = True,
    ) -> bool:
        """Bounded-timeout put that never deadlocks if a worker crashes or stops early."""
        while True:
            if self._worker_exc is not None or self._stop_event.is_set():
                if raise_on_err:
                    self._join_worker(raise_exc=True)
                return False
            if worker is None or not worker.is_alive():
                if raise_on_err and self._worker_exc is not None:
                    self._join_worker(raise_exc=True)
                return False
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue

    def _writer_loop(self) -> None:
        assert self._write_q is not None
        _fadvise = getattr(os, "posix_fadvise", None)
        _dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        bytes_since_advise = 0
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._write_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                pad, tensor_cpu = item
                if pad > 0:
                    self._fh.write(b"\x00" * pad)
                mv, _owner = _tensor_to_memoryview(tensor_cpu)
                n_w = pad + len(mv)
                self._fh.write(mv)
                del mv, _owner, tensor_cpu, item
                bytes_since_advise += n_w
                if bytes_since_advise >= 64 * 1024 * 1024:
                    self._fh.flush()
                    if _fadvise is not None and _dontneed is not None:
                        try:
                            _fadvise(self._fh.fileno(), 0, self._fh.tell(), _dontneed)
                        except OSError:
                            pass
                    bytes_since_advise = 0
        except BaseException as exc:
            if self._worker_exc is None:
                self._worker_exc = exc
            self._stop_event.set()
            self._drain_queue(self._write_q)

    def _hasher_loop(self) -> None:
        assert self._hash_q is not None
        try:
            while not self._stop_event.is_set():
                try:
                    item = self._hash_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                pad, tensor_cpu = item
                if pad > 0:
                    self._payload_hasher.update(b"\x00" * pad)
                mv, _owner = _tensor_to_memoryview(tensor_cpu)
                self._payload_hasher.update(mv)
                del mv, _owner, tensor_cpu, item
        except BaseException as exc:
            if self._worker_exc is None:
                self._worker_exc = exc
            self._stop_event.set()
            self._drain_queue(self._hash_q)

    def _join_worker(self, *, raise_exc: bool = True) -> None:
        if not raise_exc or self._worker_exc is not None:
            self._stop_event.set()
            self._drain_queue(self._write_q)
            self._drain_queue(self._hash_q)
        else:
            if self._write_q is not None:
                self._safe_put(self._write_q, self._worker, None, raise_on_err=False)
            if self._hash_q is not None:
                self._safe_put(self._hash_q, self._hash_worker, None, raise_on_err=False)
        if self._worker is not None:
            self._worker.join()
            self._worker = None
        if self._hash_worker is not None:
            self._hash_worker.join()
            self._hash_worker = None
        if raise_exc and self._worker_exc is not None:
            exc = self._worker_exc
            self._worker_exc = None
            raise exc

    def __enter__(self) -> "StreamingFRK1Writer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            try:
                self._join_worker(raise_exc=False)
                self._fh.close()
            finally:
                self._closed = True
        if not self._finalized and self._tmp_path.exists():
            try:
                self._tmp_path.unlink()
            except OSError:
                pass

    def add_tensor(self, name: str, obj: Any) -> None:
        """Append one tensor/quantized object directly to the staged payload file."""
        if self._closed or self._finalized:
            raise RuntimeError("StreamingFRK1Writer is already closed or finalized")
        if self._worker_exc is not None:
            self._join_worker(raise_exc=True)
        rec = to_frk1_record(name, obj)
        blob_descs = []
        t_w = t_s = t_m = t_pad = 0
        for b in rec.blobs:
            if b.alignment <= 0 or (b.alignment & (b.alignment - 1)) != 0:
                raise ValueError(f"Blob alignment must be power of 2, got {b.alignment}")
            if b.alignment > self._max_align:
                self._max_align = b.alignment

            aligned = _align_up(self._rel_cursor, b.alignment)
            pad = aligned - self._rel_cursor
            if pad > 0:
                self._rel_cursor = aligned
                t_pad += pad
                self._total_blob_pad += pad

            t_cpu = b.tensor.detach().to("cpu").contiguous()
            nbytes = int(t_cpu.numel()) * int(t_cpu.element_size())
            if self._async_write and self._write_q is not None and self._hash_q is not None:
                self._safe_put(self._write_q, self._worker, (pad, t_cpu), raise_on_err=True)
                self._safe_put(self._hash_q, self._hash_worker, (pad, t_cpu), raise_on_err=True)
            else:
                if pad > 0:
                    zeros = b"\x00" * pad
                    self._fh.write(zeros)
                    self._payload_hasher.update(zeros)
                mv, _owner = _tensor_to_memoryview(t_cpu)
                self._fh.write(mv)
                self._payload_hasher.update(mv)

            blob_descs.append({
                "name": b.name,
                "kind": b.kind,
                "dtype": _DTYPE_TO_STR[t_cpu.dtype],
                "shape": [int(d) for d in t_cpu.shape],
                "alignment": int(b.alignment),
                "rel_offset": int(self._rel_cursor),
                "nbytes": int(nbytes),
            })
            self._rel_cursor += nbytes
            if b.kind == "weight":
                t_w += nbytes
                self._total_w_bytes += nbytes
            elif b.kind == "scale":
                t_s += nbytes
                self._total_s_bytes += nbytes
            else:
                t_m += nbytes
                self._total_m_bytes += nbytes

        l_params = 1
        for d in rec.logical_shape:
            l_params *= int(d)
        if not _is_compensator_extra_meta(rec.extra_meta):
            self._total_logical_params += l_params

        self._tensor_manifests.append({
            "name": rec.name,
            "mode": int(rec.mode),
            "mode_name": rec.mode.name,
            "fusion_group": int(rec.fusion_group),
            "rot_seed": int(rec.rot_seed),
            "s_global": float(rec.s_global),
            "logical_shape": [int(d) for d in rec.logical_shape],
            "group_size": int(rec.group_size),
            "superblock_size": int(rec.superblock_size),
            "extra_meta": rec.extra_meta,
            "blobs": blob_descs,
        })
        self._records_meta.append(
            FRK1TensorRecord(
                name=rec.name,
                mode=rec.mode,
                logical_shape=rec.logical_shape,
                blobs=[],
                fusion_group=rec.fusion_group,
                rot_seed=rec.rot_seed,
                s_global=rec.s_global,
                group_size=rec.group_size,
                superblock_size=rec.superblock_size,
                extra_meta=rec.extra_meta,
            )
        )
        self._per_tensor_stats.append((rec.name, rec.mode.name, l_params, t_w, t_s, t_m, t_pad))

    def finalize(self, metadata: Optional[Mapping[str, Any]] = None) -> ByteAccountingReport:
        """Validate laws, join async writer, write preamble + header to `self.path`, and clean up."""
        if self._finalized:
            raise RuntimeError("StreamingFRK1Writer.finalize() already called")
        try:
            self._join_worker(raise_exc=True)
            self._fh.flush()
            self._fh.close()
            self._closed = True

            _validate_records_laws(self._records_meta)

            payload_len = self._rel_cursor
            payload_sha256 = self._payload_hasher.digest()

            header_obj = {
                "format": "FRK1",
                "version": 1,
                "payload_alignment": int(self._max_align),
                "metadata": dict(metadata) if metadata else {},
                "tensors": self._tensor_manifests,
            }
            header_json = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")

            if (
                self._reserve_header > 0
                and self._reserve_header % self._max_align == 0
                and PREAMBLE_SIZE + len(header_json) <= self._reserve_header
            ):
                # Pad canonical JSON with trailing ASCII spaces (100% valid JSON, 100% backward-compatible
                # with every FRK1 reader!) so payload_start == self._reserve_header with ZERO file copy!
                pad_spaces = self._reserve_header - (PREAMBLE_SIZE + len(header_json))
                if pad_spaces > 0:
                    header_json = header_json + (b" " * pad_spaces)
                manifest_sha256 = hashlib.sha256(header_json).digest()
                payload_start = self._reserve_header
                header_pad_bytes = 0
                total_file_bytes = payload_start + payload_len
                preamble = struct.pack(
                    PREAMBLE_FMT,
                    FRK1_MAGIC,
                    len(header_json),
                    manifest_sha256,
                    payload_sha256,
                    total_file_bytes,
                )
                with self.path.open("r+b") as out_fh:
                    out_fh.seek(0)
                    out_fh.write(preamble)
                    out_fh.write(header_json)
            else:
                manifest_sha256 = hashlib.sha256(header_json).digest()
                unaligned_payload_start = PREAMBLE_SIZE + len(header_json)
                payload_start = _align_up(unaligned_payload_start, self._max_align)
                header_pad_bytes = payload_start - unaligned_payload_start
                total_file_bytes = payload_start + payload_len

                preamble = struct.pack(
                    PREAMBLE_FMT,
                    FRK1_MAGIC,
                    len(header_json),
                    manifest_sha256,
                    payload_sha256,
                    total_file_bytes,
                )

                src_path = self.path if self._reserve_header > 0 else self._tmp_path
                dst_path = self._tmp_path if self._reserve_header > 0 else self.path
                with dst_path.open("wb") as out_fh, src_path.open("rb") as src_fh:
                    if self._reserve_header > 0:
                        src_fh.seek(self._reserve_header)
                    out_fh.write(preamble)
                    out_fh.write(header_json)
                    if header_pad_bytes > 0:
                        out_fh.write(b"\x00" * header_pad_bytes)
                    shutil.copyfileobj(src_fh, out_fh, length=16 * 1024 * 1024)
                if self._reserve_header > 0:
                    dst_path.replace(self.path)

            self._finalized = True
        finally:
            if self._tmp_path.exists():
                try:
                    self._tmp_path.unlink()
                except OSError:
                    pass

        per_tensor_reports = tuple(
            TensorByteBreakdown(
                name=n,
                mode=m,
                logical_params=lp,
                weight_bytes=wb,
                scale_bytes=sb,
                meta_blob_bytes=mb,
                padding_bytes=pb,
                effective_bpw=8.0 * (wb + sb + mb + pb) / float(lp) if lp > 0 else 0.0,
            )
            for (n, m, lp, wb, sb, mb, pb) in self._per_tensor_stats
        )

        counted_sum = (
            PREAMBLE_SIZE
            + len(header_json)
            + header_pad_bytes
            + self._total_w_bytes
            + self._total_s_bytes
            + self._total_m_bytes
            + self._total_blob_pad
        )
        assert counted_sum == total_file_bytes

        return ByteAccountingReport(
            preamble_bytes=PREAMBLE_SIZE,
            header_json_bytes=len(header_json),
            header_padding_bytes=header_pad_bytes,
            weight_payload_bytes=self._total_w_bytes,
            scale_bytes=self._total_s_bytes,
            meta_blob_bytes=self._total_m_bytes,
            blob_alignment_padding_bytes=self._total_blob_pad,
            total_counted_bytes=counted_sum,
            logical_params=self._total_logical_params,
            effective_bpw=(
                8.0 * counted_sum / float(self._total_logical_params)
                if self._total_logical_params > 0
                else 0.0
            ),
            payload_plus_scales_bpw=(
                8.0 * (self._total_w_bytes + self._total_s_bytes) / float(self._total_logical_params)
                if self._total_logical_params > 0
                else 0.0
            ),
            per_tensor=per_tensor_reports,
        )


def load_frk1(
    path: Union[str, Path],
    reconstruct_typed: bool = True,
) -> Tuple[Dict[str, Any], Dict[str, Any], ByteAccountingReport]:
    """Load and SHA-256 verify a FRK1 container from disk."""
    raw = Path(path).read_bytes()
    return deserialize_frk1(raw, reconstruct_typed=reconstruct_typed)


def make_raw_frk1_record(
    name: str,
    tensor: torch.Tensor,
    role: str = "raw",
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> FRK1TensorRecord:
    """Wrap an unquantized protected tensor (norm, bias, FP32 router, GDN param) in FRK1."""
    t_cpu = tensor.detach().to("cpu").contiguous()
    if t_cpu.dtype not in _DTYPE_TO_STR:
        t_cpu = t_cpu.to(torch.float32)
    meta = {
        "storage": "raw",
        "role": str(role),
        "dtype": _DTYPE_TO_STR[t_cpu.dtype],
    }
    if extra_meta:
        meta.update(dict(extra_meta))
    return FRK1TensorRecord(
        name=name,
        mode=FrankMode.FP8_BLK128,
        logical_shape=tuple(int(d) for d in t_cpu.shape),
        blobs=[FRK1BlobSpec("data", t_cpu, "weight", DEFAULT_ALIGNMENT)],
        fusion_group=0,
        rot_seed=0,
        s_global=1.0,
        group_size=1,
        superblock_size=1,
        extra_meta=meta,
    )


def make_fp8_row_frk1_record(
    name: str,
    weight: torch.Tensor,
    role: str = "fp8_protected",
    extra_meta: Optional[Mapping[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> FRK1TensorRecord:
    """Store a 2D weight in portable signed E4M3FN FP8 + FP32 row scales (Law 5 >=FP8).

    Supports chunked BF16/FP16-direct GPU quantization when `device` is supplied so giant
    3D-reshaped MoE tensors (e.g. [256*1024, 2048]) transfer BF16 directly without a 2+ GiB FP32 cast.
    """
    from .zipf_mckp import _quantize_signed_e4m3_rows

    if weight.ndim != 2:
        return make_raw_frk1_record(name, weight, role=role, extra_meta=extra_meta)
    n, k = int(weight.shape[0]), int(weight.shape[1])
    w_src = weight.detach()
    if device is not None and device.type in ("cuda", "xpu") and w_src.device.type == "cpu":
        # Chunked BF16/FP16 transfer -> fused Triton FP8 -> pre-allocated CPU output (zero FP32 bloat!)
        elem_b = w_src.element_size()
        target_b = 512 * 1024 * 1024
        chunk_rows = max(1, min(n, target_b // max(1, k * elem_b)))
        if chunk_rows >= n:
            w_dev = w_src.to(device=device)
            p_d, s_d = _quantize_signed_e4m3_rows(w_dev)
            w_fp8 = p_d.to("cpu").contiguous()
            row_scales = s_d.to("cpu").contiguous()
            del w_dev, p_d, s_d
        else:
            w_fp8 = torch.empty((n, k), dtype=torch.uint8)
            row_scales = torch.empty((n,), dtype=torch.float32)
            for r0 in range(0, n, chunk_rows):
                r1 = min(n, r0 + chunk_rows)
                wc = w_src[r0:r1].to(device=device)
                p_c, s_c = _quantize_signed_e4m3_rows(wc)
                w_fp8[r0:r1].copy_(p_c.to("cpu"))
                row_scales[r0:r1].copy_(s_c.to("cpu"))
                del wc, p_c, s_c
    else:
        w_fp8, row_scales = _quantize_signed_e4m3_rows(w_src)
        w_fp8 = w_fp8.to("cpu").contiguous()
        row_scales = row_scales.to("cpu").contiguous()
    meta = {
        "storage": "fp8_row",
        "role": str(role),
    }
    if extra_meta:
        meta.update(dict(extra_meta))
    return FRK1TensorRecord(
        name=name,
        mode=FrankMode.FP8_BLK128,
        logical_shape=(n, k),
        blobs=[
            FRK1BlobSpec("w_fp8", w_fp8, "weight", DEFAULT_ALIGNMENT),
            FRK1BlobSpec("w_scales", row_scales, "scale", DEFAULT_ALIGNMENT),
        ],
        fusion_group=0,
        rot_seed=0,
        s_global=1.0,
        group_size=128,
        superblock_size=128,
        extra_meta=meta,
    )


def make_fp8_block_frk1_record(
    name: str,
    w_fp8: torch.Tensor,
    weight_scale_inv: torch.Tensor,
    block_size: Tuple[int, int] = (128, 128),
    role: str = "native_fp8_passthrough",
    fusion_group: int = 0,
    extra_meta: Optional[Mapping[str, Any]] = None,
) -> FRK1TensorRecord:
    """Bit-exact pass-through FRK1 record for native Block128 (or arbitrary block) FP8 E4M3FN weights.

    Stores raw FP8 E4M3FN bit patterns as uint8 plus exact FP32 `weight_scale_inv` so
    native FP8 weights are NEVER double-quantized.
    """
    w_cpu = w_fp8.detach().to("cpu").contiguous()
    if w_cpu.dtype == torch.float8_e4m3fn:
        w_u8 = w_cpu.view(torch.uint8).contiguous()
        fp8_fmt = "float8_e4m3fn"
    elif w_cpu.dtype == torch.uint8:
        w_u8 = w_cpu
        fp8_fmt = "float8_e4m3fn"
    else:
        w_u8 = w_cpu.to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
        fp8_fmt = "float8_e4m3fn"
    sc_cpu = weight_scale_inv.detach().to("cpu", dtype=torch.float32).contiguous()
    meta: Dict[str, Any] = {
        "storage": "fp8_block",
        "fp8_format": fp8_fmt,
        "block_size": [int(block_size[0]), int(block_size[1])],
        "role": str(role),
        "passthrough": True,
    }
    if extra_meta:
        meta.update(dict(extra_meta))
    return FRK1TensorRecord(
        name=name,
        mode=FrankMode.FP8_BLK128,
        logical_shape=tuple(int(d) for d in w_u8.shape),
        blobs=[
            FRK1BlobSpec("w_fp8", w_u8, "weight", DEFAULT_ALIGNMENT),
            FRK1BlobSpec("weight_scale_inv", sc_cpu, "scale", DEFAULT_ALIGNMENT),
        ],
        fusion_group=int(fusion_group),
        rot_seed=0,
        s_global=1.0,
        group_size=int(block_size[1]),
        superblock_size=int(block_size[1]),
        extra_meta=meta,
    )


def read_frk1_header(
    path: Union[str, Path],
    verify_sha256: bool = True,
) -> Tuple[Dict[str, Any], int, ByteAccountingReport]:
    """Read, validate, and SHA-256 verify a FRK1 file header (streaming payload hash, zero RAM spike)."""
    p = Path(path)
    file_size = p.stat().st_size
    if file_size < PREAMBLE_SIZE:
        raise FRK1IntegrityError(f"FRK1 file too short: {file_size} < {PREAMBLE_SIZE} bytes")

    with p.open("rb") as fh:
        preamble = fh.read(PREAMBLE_SIZE)
        magic, header_len, exp_manifest_sha, exp_payload_sha, exp_total = struct.unpack(
            PREAMBLE_FMT, preamble
        )
        if magic != FRK1_MAGIC:
            raise FRK1IntegrityError(f"Invalid FRK1 magic: {magic!r}")
        if exp_total != file_size:
            raise FRK1IntegrityError(
                f"FRK1 total_file_bytes mismatch: header claims {exp_total}, actual {file_size}"
            )
        if PREAMBLE_SIZE + header_len > file_size:
            raise FRK1IntegrityError("FRK1 header_json_len exceeds file size")

        header_raw = fh.read(header_len)
        if hashlib.sha256(header_raw).digest() != exp_manifest_sha:
            raise FRK1IntegrityError("FRK1 manifest SHA-256 verification failed (header tampered)")

        try:
            header_obj = json.loads(header_raw.decode("utf-8"))
        except Exception as exc:
            raise FRK1IntegrityError(f"FRK1 header JSON parse error: {exc}") from exc

        if not isinstance(header_obj, dict) or not isinstance(header_obj.get("tensors"), list):
            raise FRK1IntegrityError("FRK1 header JSON must be an object containing a 'tensors' list")

        raw_payload_align = header_obj.get("payload_alignment", DEFAULT_ALIGNMENT)
        if (
            isinstance(raw_payload_align, bool)
            or not isinstance(raw_payload_align, int)
            or raw_payload_align <= 0
            or (raw_payload_align & (raw_payload_align - 1)) != 0
        ):
            raise FRK1IntegrityError(
                f"FRK1 invalid payload_alignment={raw_payload_align!r}; must be a positive power of two"
            )
        payload_start = _align_up(PREAMBLE_SIZE + header_len, raw_payload_align)
        if payload_start > file_size:
            raise FRK1IntegrityError("FRK1 payload_start exceeds file size")
        header_pad_bytes = payload_start - (PREAMBLE_SIZE + header_len)
        payload_size = file_size - payload_start

        if verify_sha256:
            fh.seek(payload_start)
            h = hashlib.sha256()
            chunk_sz = 4 * 1024 * 1024
            remaining = payload_size
            while remaining > 0:
                chunk = fh.read(min(chunk_sz, remaining))
                if not chunk:
                    break
                h.update(chunk)
                remaining -= len(chunk)
            if h.digest() != exp_payload_sha:
                raise FRK1IntegrityError("FRK1 payload SHA-256 verification failed (payload tampered)")

    _DTYPE_ITEMSIZE: Dict[str, int] = {
        "uint8": 1,
        "int8": 1,
        "int16": 2,
        "float16": 2,
        "bfloat16": 2,
        "int32": 4,
        "float32": 4,
        "int64": 8,
    }

    records_meta: List[FRK1TensorRecord] = []
    records_blob_shapes: List[Dict[str, Tuple[int, ...]]] = []
    per_tensor_reports: List[TensorByteBreakdown] = []
    total_w = total_s = total_m = total_pad = total_params = 0
    prev_end = 0

    for tm in header_obj["tensors"]:
        if not isinstance(tm, dict):
            raise FRK1IntegrityError("FRK1 tensor manifest entry must be a JSON object")
        try:
            mode = FrankMode(int(tm["mode"]))
            t_name = str(tm["name"])
            raw_blobs = tm["blobs"]
            if not isinstance(raw_blobs, list):
                raise FRK1IntegrityError(f"Tensor {t_name!r} blobs must be a list")
            raw_gs = tm["group_size"]
            raw_sb = tm["superblock_size"]
            if (
                isinstance(raw_gs, bool)
                or not isinstance(raw_gs, int)
                or isinstance(raw_sb, bool)
                or not isinstance(raw_sb, int)
            ):
                raise FRK1IntegrityError(
                    f"Tensor {t_name!r} invalid group_size/superblock_size: ({raw_gs!r}, {raw_sb!r})"
                )
        except FRK1IntegrityError:
            raise
        except Exception as exc:
            raise FRK1IntegrityError(f"FRK1 malformed tensor manifest entry: {exc}") from exc

        tw = ts = tmb = tpad = 0
        blob_shapes_map: Dict[str, Tuple[int, ...]] = {}
        for bd in raw_blobs:
            b_name = str(bd["name"])
            rel_off = bd["rel_offset"]
            nbytes = bd["nbytes"]
            align = bd["alignment"]
            dtype_str = bd["dtype"]
            b_shape = bd["shape"]
            kind = str(bd["kind"])
            blob_shapes_map[b_name] = tuple(int(d) for d in b_shape)

            if (
                isinstance(align, bool)
                or not isinstance(align, int)
                or align <= 0
                or (align & (align - 1)) != 0
            ):
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} invalid alignment={align!r}")
            if (
                isinstance(rel_off, bool)
                or not isinstance(rel_off, int)
                or isinstance(nbytes, bool)
                or not isinstance(nbytes, int)
                or rel_off < 0
                or nbytes < 0
            ):
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} invalid rel_offset or nbytes")
            if dtype_str not in _STR_TO_DTYPE:
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} unknown dtype={dtype_str!r}")
            expected_elems = 1
            for d in b_shape:
                expected_elems *= int(d)
            if expected_elems * _DTYPE_ITEMSIZE[dtype_str] != nbytes:
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} byte size mismatch")
            abs_off = payload_start + rel_off
            if abs_off % align != 0:
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} violates alignment {align}")
            if rel_off < prev_end or rel_off + nbytes > payload_size:
                raise FRK1IntegrityError(f"Blob {t_name}.{b_name} out of bounds or overlapping")

            pad = rel_off - prev_end
            tpad += pad
            total_pad += pad
            prev_end = rel_off + nbytes

            if kind == "weight":
                tw += nbytes
                total_w += nbytes
            elif kind == "scale":
                ts += nbytes
                total_s += nbytes
            else:
                tmb += nbytes
                total_m += nbytes

        lshape = tuple(int(d) for d in tm["logical_shape"])
        records_meta.append(
            FRK1TensorRecord(
                name=t_name,
                mode=mode,
                logical_shape=lshape,
                blobs=[],
                fusion_group=int(tm["fusion_group"]),
                rot_seed=int(tm["rot_seed"]),
                s_global=float(tm["s_global"]),
                group_size=int(raw_gs),
                superblock_size=int(raw_sb),
                extra_meta=dict(tm.get("extra_meta", {})),
            )
        )
        records_blob_shapes.append(blob_shapes_map)
        lp = 1
        for d in lshape:
            lp *= d
        if not _is_compensator_extra_meta(tm.get("extra_meta")):
            total_params += lp
        per_tensor_reports.append(
            TensorByteBreakdown(
                name=t_name,
                mode=mode.name,
                logical_params=lp,
                weight_bytes=tw,
                scale_bytes=ts,
                meta_blob_bytes=tmb,
                padding_bytes=tpad,
                effective_bpw=8.0 * (tw + ts + tmb + tpad) / float(lp) if lp > 0 else 0.0,
            )
        )

    trailing = payload_size - prev_end
    if trailing < 0:
        raise FRK1IntegrityError("Negative trailing payload length")
    total_pad += trailing

    _validate_records_laws(records_meta, blob_shapes_by_idx=records_blob_shapes)

    counted = PREAMBLE_SIZE + header_len + header_pad_bytes + total_w + total_s + total_m + total_pad
    if counted != file_size:
        raise FRK1IntegrityError(f"Counted-byte accounting mismatch: {counted} != {file_size}")

    report = ByteAccountingReport(
        preamble_bytes=PREAMBLE_SIZE,
        header_json_bytes=header_len,
        header_padding_bytes=header_pad_bytes,
        weight_payload_bytes=total_w,
        scale_bytes=total_s,
        meta_blob_bytes=total_m,
        blob_alignment_padding_bytes=total_pad,
        total_counted_bytes=counted,
        logical_params=total_params,
        effective_bpw=8.0 * counted / float(total_params) if total_params > 0 else 0.0,
        payload_plus_scales_bpw=(
            8.0 * (total_w + total_s) / float(total_params) if total_params > 0 else 0.0
        ),
        per_tensor=tuple(per_tensor_reports),
    )
    return header_obj, payload_start, report


def iter_frk1_tensors(
    path: Union[str, Path],
    verify_sha256: bool = True,
    reconstruct_typed: bool = True,
    skip_names: Optional[Iterable[str]] = None,
):
    """Stream tensors one-by-one from a FRK1 file (zero full-file RAM buffer)."""
    header_obj, payload_start, _report = read_frk1_header(path, verify_sha256=verify_sha256)
    skip_set = set(skip_names) if skip_names else set()
    p = Path(path)
    with p.open("rb") as fh:
        for tm in header_obj["tensors"]:
            tname = str(tm["name"])
            if tname in skip_set:
                continue
            mode = FrankMode(int(tm["mode"]))
            blobs: List[FRK1BlobSpec] = []
            for bd in tm["blobs"]:
                abs_off = payload_start + int(bd["rel_offset"])
                nbytes = int(bd["nbytes"])
                fh.seek(abs_off)
                raw = fh.read(nbytes)
                if len(raw) != nbytes:
                    raise FRK1IntegrityError(f"Short read for {tm['name']}.{bd['name']}")
                t = _bytes_to_tensor(memoryview(raw), str(bd["dtype"]), bd["shape"])
                blobs.append(FRK1BlobSpec(str(bd["name"]), t, str(bd["kind"]), int(bd["alignment"])))
            rec = FRK1TensorRecord(
                name=str(tm["name"]),
                mode=mode,
                logical_shape=tuple(int(d) for d in tm["logical_shape"]),
                blobs=blobs,
                fusion_group=int(tm["fusion_group"]),
                rot_seed=int(tm["rot_seed"]),
                s_global=float(tm["s_global"]),
                group_size=int(tm["group_size"]),
                superblock_size=int(tm["superblock_size"]),
                extra_meta=dict(tm.get("extra_meta", {})),
            )
            yield rec.name, (from_frk1_record(rec) if reconstruct_typed else rec)
