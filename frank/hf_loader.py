"""Frank Drop-In PyTorch/Transformers Loader & Quantized Linear Modules.

Provides:
  - `FrankLinear(nn.Module)`: drop-in `nn.Linear` replacement executing Frank
    fused Triton GEMV / bit-consistent verify (`M=1..16`, Law 6) and fast
    dequant+GEMM (`M>16` prefill) across Mode-N (NVFP4 / uint4b8 INT4), Mode-M
    (MXFP4 / MXFP6 + block-local H_32), Mode-C (0x3600 4 KiB slabs), and FP8.
  - `ZipfMCKPLMHead(nn.Module)` & `FrankZipfEmbedding(nn.Module)`: tiered
    vocabulary modules with O(1) Tier-0 UniSpec HotVocabHead fast path and
    zero-duplicate tied embedding lookup.
  - `load_frank_model(model_dir, device=..., dtype=...)`: instantiates the HF
    model skeleton on `meta` device and streams quantized tensors one-by-one
    from `model.frk1` directly onto target `device` (zero BF16 full-weight peak
    spike!), exposing `k_proj_biases` and `absorbed_manifold_rv` for ManifoldKV.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union
import inspect
import json
import mmap
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .container import (
    ByteAccountingReport,
    FRK1TensorRecord,
    iter_frk1_tensors,
    read_frk1_header,
)
from .kernels import (
    _deterministic_rowwise_gemv_fp32,
    fast_block_u32_triton,
    fast_fp8_block_gemv,
    fast_fp8_row_embed_lookup,
    fast_fp8_row_gemm,
    fast_fp8_row_gemv,
    fast_int4_gemm,
    fast_int4_gemv,
    fast_mode_c_gemv,
    fast_mxfp4_gemm,
    fast_mxfp4_gemv,
    fast_mxfp6_gemm,
    fast_mxfp6_gemv,
    fast_nvfp4_gemm,
    fast_nvfp4_gemv,
    fast_zipf_embed_lookup,
    mode_m_linear,
    mode_n_linear,
    spec_verify_linear,
    triton_available,
)
from .laws import NonCompositionLawError, FrankMode, assert_finite_weight
from .mode_c import ModeCSlabTensor, dequantize_mode_c
from .mode_m import MXTensor, apply_block_u32, dequantize_mx
from .mode_n import (
    INT4Uint4b8Tensor,
    NVFP4Tensor,
    dequantize_int4_uint4b8,
    dequantize_nvfp4,
)
from .zipf_mckp import (
    ZipfMCKPAllocation,
    ZipfMCKPVocab,
    _dequantize_signed_e4m3_rows,
)


def _bit_exact_row_gemv(x2d: torch.Tensor, w_f: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Row-independent M=1..16 GEMV (Law 6: identical kernel per row, zero 3D [M, N, 32] spike)."""
    xf = x2d.to(torch.float32)
    m = int(xf.shape[0])
    if m == 1:
        y = F.linear(xf, w_f)
    else:
        y = torch.cat([F.linear(xf[i : i + 1], w_f) for i in range(m)], dim=0)
    if bias is not None:
        y = y + bias.to(device=y.device, dtype=torch.float32)
    return y


class FrankLinear(nn.Module):
    """Drop-in replacement for `nn.Linear` backed by compact Frank quantized buffers.

    Dispatch contract (Law 6):
      - `M <= 16` (decode + speculative verify): Frank fused Triton GEMV on CUDA
        or row-independent FP32-accumulated GEMV (`spec_verify_linear`), bit-exact
        between M=1 and M=2..16.
      - `M > 16` (prefill): dequantize + FP32/bf16 GEMM (`F.linear`).
    """

    def __init__(
        self,
        qtensor: Union[NVFP4Tensor, INT4Uint4b8Tensor, MXTensor, ModeCSlabTensor, FRK1TensorRecord],
        bias: Optional[torch.Tensor] = None,
        use_triton: Optional[bool] = None,
        compensator: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.use_triton = use_triton
        self.fusion_group: int = 0
        self.s_global: float = 1.0
        self.rot_seed: int = 0
        self.group_size: int = 16
        self.mx_bits: int = 4
        self.mode_c_n16: int = 48
        self.mode_c_unpadded_bytes: int = 0
        self.mode_c_slab_stride: int = 0
        self.fp8_storage: str = "fp8_row"
        self.fp8_block_size: Tuple[int, int] = (128, 128)

        if isinstance(qtensor, NVFP4Tensor):
            self.mode = FrankMode.MODE_N_NVFP4
            self.out_features, self.in_features = int(qtensor.shape[0]), int(qtensor.shape[1])
            self.s_global = float(qtensor.s_global)
            self.fusion_group = int(qtensor.fusion_group)
            self.group_size = int(qtensor.group_size)
            self.register_buffer("w_packed", qtensor.w_packed.contiguous())
            self.register_buffer("w_scales", qtensor.w_scales.contiguous())
        elif isinstance(qtensor, INT4Uint4b8Tensor):
            self.mode = FrankMode.MODE_N_INT4_G128
            self.out_features, self.in_features = int(qtensor.shape[0]), int(qtensor.shape[1])
            self.fusion_group = int(qtensor.fusion_group)
            self.group_size = int(qtensor.group_size)
            self.register_buffer("w_packed", qtensor.w_packed.contiguous())
            self.register_buffer("w_scales", qtensor.w_scales.contiguous())
        elif isinstance(qtensor, MXTensor):
            self.mode = qtensor.mode
            self.out_features, self.in_features = int(qtensor.shape[0]), int(qtensor.shape[1])
            self.fusion_group = int(qtensor.fusion_group)
            self.rot_seed = int(qtensor.rot_seed)
            self.group_size = int(qtensor.group_size)
            self.mx_bits = int(qtensor.bits)
            self.register_buffer("w_packed", qtensor.w_packed.contiguous())
            self.register_buffer("w_scales", qtensor.w_scales.contiguous())
        elif isinstance(qtensor, ModeCSlabTensor):
            self.mode = FrankMode.MODE_C_SLAB
            self.out_features, self.in_features = int(qtensor.shape[-2]), int(qtensor.shape[-1])
            self.mode_c_n16 = int(qtensor.n16)
            self.mode_c_unpadded_bytes = int(qtensor.unpadded_expert_bytes)
            self.mode_c_slab_stride = int(qtensor.slab_stride_bytes)
            self.register_buffer("w_packed", qtensor.slab_payload.contiguous())
            self.register_buffer("w_scales", qtensor.row_scales.contiguous())
        elif isinstance(qtensor, FRK1TensorRecord) and qtensor.extra_meta.get("storage") == "fp8_row":
            self.mode = FrankMode.FP8_BLK128
            self.fp8_storage = "fp8_row"
            self.out_features, self.in_features = int(qtensor.logical_shape[0]), int(qtensor.logical_shape[1])
            self.fusion_group = int(qtensor.fusion_group)
            bmap = {b.name: b.tensor for b in qtensor.blobs}
            self.register_buffer("w_packed", bmap["w_fp8"].contiguous())
            self.register_buffer("w_scales", bmap["w_scales"].contiguous())
        elif isinstance(qtensor, FRK1TensorRecord) and qtensor.extra_meta.get("storage") == "fp8_block":
            self.mode = FrankMode.FP8_BLK128
            self.fp8_storage = "fp8_block"
            blk = qtensor.extra_meta.get("block_size", [128, 128])
            self.fp8_block_size = (int(blk[0]), int(blk[1]))
            self.out_features, self.in_features = int(qtensor.logical_shape[0]), int(qtensor.logical_shape[1])
            self.fusion_group = int(qtensor.fusion_group)
            bmap = {b.name: b.tensor for b in qtensor.blobs}
            self.register_buffer("w_packed", bmap["w_fp8"].contiguous())
            self.register_buffer("w_scales", bmap["weight_scale_inv"].contiguous())
        else:
            raise TypeError(f"Unsupported qtensor for FrankLinear: {type(qtensor).__name__}")

        if bias is not None:
            b_clean = bias.detach().contiguous()
            assert_finite_weight(b_clean, "bias")
            self.register_buffer("bias", b_clean)
        else:
            self.register_buffer("bias", None)
        self.compensator: Optional[nn.Module] = compensator

        # Load-time finite validation for floating-point scale buffers (never on hot forward!)
        if self.w_scales.is_floating_point():
            assert_finite_weight(self.w_scales, "w_scales")

        self._mode_int: int = int(self.mode)
        self._is_cuda_triton: bool = False
        self._fp8_block_triton_ok: bool = (
            self.mode == FrankMode.FP8_BLK128
            and self.fp8_storage == "fp8_block"
            and (self.fp8_block_size[1] % 16 == 0)
        )
        self._refresh_dispatch_flags()

    def _refresh_dispatch_flags(self) -> None:
        w = self._buffers.get("w_packed", None)
        if w is None or not w.is_cuda:
            self._is_cuda_triton = False
            return
        want = triton_available(w.device) if self.use_triton is None else (bool(self.use_triton) and triton_available(w.device))
        self._is_cuda_triton = want

    def _apply(self, fn):
        res = super()._apply(fn)
        self._refresh_dispatch_flags()
        return res

    def _as_typed_weight(self) -> Any:
        if self.mode == FrankMode.MODE_N_NVFP4:
            return NVFP4Tensor(
                w_packed=self.w_packed,
                w_scales=self.w_scales,
                s_global=self.s_global,
                shape=(self.out_features, self.in_features),
                fusion_group=self.fusion_group,
                group_size=self.group_size,
            )
        if self.mode == FrankMode.MODE_N_INT4_G128:
            return INT4Uint4b8Tensor(
                w_packed=self.w_packed,
                w_scales=self.w_scales,
                shape=(self.out_features, self.in_features),
                group_size=self.group_size,
                fusion_group=self.fusion_group,
            )
        if self.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
            return MXTensor(
                w_packed=self.w_packed,
                w_scales=self.w_scales,
                shape=(self.out_features, self.in_features),
                rot_seed=self.rot_seed,
                bits=self.mx_bits,
                group_size=self.group_size,
                fusion_group=self.fusion_group,
                mode=self.mode,
            )
        if self.mode == FrankMode.MODE_C_SLAB:
            return ModeCSlabTensor(
                slab_payload=self.w_packed,
                row_scales=self.w_scales,
                shape=(self.out_features, self.in_features),
                n16=self.mode_c_n16,
                unpadded_expert_bytes=self.mode_c_unpadded_bytes,
                slab_stride_bytes=self.mode_c_slab_stride,
            )
        return None

    def set_bias(self, bias: Optional[torch.Tensor]) -> None:
        if bias is None:
            self.bias = None
        else:
            dev = self.w_packed.device
            b_clean = bias.detach().to(device=dev).contiguous()
            assert_finite_weight(b_clean, "bias")
            self.bias = b_clean

    def counted_bytes(self) -> int:
        total = self.w_packed.numel() * self.w_packed.element_size()
        total += self.w_scales.numel() * self.w_scales.element_size()
        if self.mode == FrankMode.MODE_N_NVFP4:
            total += 4
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        if self.compensator is not None and hasattr(self.compensator, "counted_bytes"):
            total += int(self.compensator.counted_bytes())
        return int(total)

    def effective_bpw(self) -> float:
        return 8.0 * self.counted_bytes() / float(self.out_features * self.in_features)

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.mode == FrankMode.MODE_N_NVFP4:
            return dequantize_nvfp4(self._as_typed_weight(), dtype=dtype)
        if self.mode == FrankMode.MODE_N_INT4_G128:
            return dequantize_int4_uint4b8(self._as_typed_weight(), dtype=dtype)
        if self.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
            return dequantize_mx(self._as_typed_weight(), dtype=dtype, undo_rotation=True)
        if self.mode == FrankMode.MODE_C_SLAB:
            return dequantize_mode_c(self._as_typed_weight(), dtype=dtype)
        if self.mode == FrankMode.FP8_BLK128:
            if self.fp8_storage == "fp8_block":
                from .hf_quantize import dequantize_native_fp8_block

                w_e4m3 = self.w_packed.view(torch.float8_e4m3fn)
                return dequantize_native_fp8_block(
                    w_e4m3, self.w_scales, block_size=self.fp8_block_size, dtype=dtype
                )
            return _dequantize_signed_e4m3_rows(self.w_packed, self.w_scales).to(dtype)
        raise RuntimeError(f"Unexpected FrankLinear mode: {self.mode}")

    def _forward_base(self, x: torch.Tensor, validate_inputs: bool = False) -> torch.Tensor:
        if validate_inputs:
            assert_finite_weight(x, "x")
        is_2d = x.ndim == 2
        x2d = x if is_2d else x.reshape(-1, self.in_features)
        m = x2d.shape[0]
        bias = self.bias

        # Ultra-fast CUDA-graph-safe Triton path:
        # - For FP16/BF16 activations: unified Tensor-Core tiled GEMM across M=1..16 (BLOCK_M=16 ->
        #   Law 6 exact 0.0 diff + up to 10x faster at B=8/16!) and M>16 (BLOCK_M=32/64 -> zero HBM dequant!).
        # - For FP32 activations (M<=16 unit tests) or Mode-C / FP8-block: FP32-accumulated GEMV.
        if self._is_cuda_triton:
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            mi = self._mode_int
            use_tc = (m > 16) or (x2d.dtype in (torch.bfloat16, torch.float16))
            if mi == 1:  # MODE_N_NVFP4
                y = (
                    fast_nvfp4_gemm(x2d, self.w_packed, self.w_scales, self.s_global, self.out_features, self.in_features, bias=bias)
                    if use_tc
                    else fast_nvfp4_gemv(x2d, self.w_packed, self.w_scales, self.s_global, self.out_features, self.in_features, bias=bias)
                )
                return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)
            if mi == 2:  # MODE_N_INT4_G128
                y = (
                    fast_int4_gemm(x2d, self.w_packed, self.w_scales, self.group_size, self.out_features, self.in_features, bias=bias)
                    if use_tc
                    else fast_int4_gemv(x2d, self.w_packed, self.w_scales, self.group_size, self.out_features, self.in_features, bias=bias)
                )
                return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)
            if mi == 3:  # MODE_M_MXFP4_H32
                y = (
                    fast_mxfp4_gemm(x2d, self.w_packed, self.w_scales, self.rot_seed, self.out_features, self.in_features, bias=bias)
                    if use_tc
                    else fast_mxfp4_gemv(x2d, self.w_packed, self.w_scales, self.rot_seed, self.out_features, self.in_features, bias=bias)
                )
                return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)
            if mi == 4:  # MODE_M_MXFP6_H32
                y = (
                    fast_mxfp6_gemm(x2d, self.w_packed, self.w_scales, self.rot_seed, self.out_features, self.in_features, bias=bias)
                    if use_tc
                    else fast_mxfp6_gemv(x2d, self.w_packed, self.w_scales, self.rot_seed, self.out_features, self.in_features, bias=bias)
                )
                return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)
            if mi == 0:  # FP8_BLK128 (fp8_row or fp8_block)
                if self.fp8_storage == "fp8_row":
                    y = (
                        fast_fp8_row_gemm(x2d, self.w_packed, self.w_scales, self.out_features, self.in_features, bias=bias)
                        if use_tc
                        else fast_fp8_row_gemv(x2d, self.w_packed, self.w_scales, self.out_features, self.in_features, bias=bias)
                    )
                    return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)
                if m <= 16 and self._fp8_block_triton_ok:
                    y = fast_fp8_block_gemv(
                        x2d,
                        self.w_packed,
                        self.w_scales,
                        self.fp8_block_size[0],
                        self.fp8_block_size[1],
                        self.out_features,
                        self.in_features,
                        bias=bias,
                    )
                    return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)
            if m <= 16 and mi == 5:  # MODE_C_SLAB
                y = fast_mode_c_gemv(
                    x2d, self.w_packed, self.w_scales, self.mode_c_n16, self.out_features, self.in_features, bias=bias
                )
                return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)

        orig_shape = x.shape

        # Mode-N and Mode-M: CPU / non-Triton M=1..16 bit-consistent verify, or prefill M > 16 GEMM
        if self.mode in (
            FrankMode.MODE_N_NVFP4,
            FrankMode.MODE_N_INT4_G128,
            FrankMode.MODE_M_MXFP4_H32,
            FrankMode.MODE_M_MXFP6_H32,
        ):
            tw = self._as_typed_weight()
            if m <= 16:
                return spec_verify_linear(
                    x, tw, bias=bias, use_triton=self.use_triton, validate_inputs=validate_inputs
                )
            if self.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
                if self._is_cuda_triton:
                    x_rot = fast_block_u32_triton(x2d if x2d.is_contiguous() else x2d.contiguous(), self.rot_seed)
                else:
                    x_rot = apply_block_u32(x2d.to(torch.float32), rot_seed=self.rot_seed)
                w_rot = dequantize_mx(tw, dtype=torch.float32, undo_rotation=False, validate=False)
                y = F.linear(x_rot, w_rot, bias.to(torch.float32) if bias is not None else None)
            else:
                w_f = (
                    dequantize_nvfp4(tw, dtype=x.dtype, validate=False)
                    if self.mode == FrankMode.MODE_N_NVFP4
                    else dequantize_int4_uint4b8(tw, dtype=x.dtype)
                )
                b_cast = bias.to(x.dtype) if bias is not None else None
                y = F.linear(x2d, w_f, b_cast)
            return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)

        if self.mode == FrankMode.MODE_C_SLAB:
            w_f = dequantize_mode_c(self._as_typed_weight(), dtype=torch.float32).to(device=x.device)
            if m <= 16:
                y = _bit_exact_row_gemv(x2d, w_f, bias=bias)
            else:
                y = F.linear(x2d.to(torch.float32), w_f, bias.to(torch.float32) if bias is not None else None)
            return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)

        if self.mode == FrankMode.FP8_BLK128:
            w_f = self.dequantize_weight(dtype=torch.float32).to(device=x.device)
            if m <= 16:
                y = _bit_exact_row_gemv(x2d, w_f, bias=bias)
            else:
                y = F.linear(x2d.to(torch.float32), w_f, bias.to(torch.float32) if bias is not None else None)
            return y.reshape(*orig_shape[:-1], self.out_features).to(x.dtype)

        raise RuntimeError(f"Unsupported FrankLinear mode: {self.mode}")

    def forward(self, x: torch.Tensor, validate_inputs: bool = False) -> torch.Tensor:
        y = self._forward_base(x, validate_inputs=validate_inputs)
        if self.compensator is not None:
            y = y + self.compensator(x)
        return y

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"mode={self.mode.name}, fusion_group={self.fusion_group}, "
            f"bpw={self.effective_bpw():.3f}, bias={self.bias is not None}"
        )


class ZipfMCKPLMHead(nn.Module):
    """Drop-in tiered `lm_head` backed by `ZipfMCKPVocab` with UniSpec Tier-0 fast path."""

    def __init__(
        self,
        vocab: ZipfMCKPVocab,
        bias: Optional[torch.Tensor] = None,
        use_triton: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.vocab_size, self.hidden_size = int(vocab.shape[0]), int(vocab.shape[1])
        self.out_features = self.vocab_size
        self.in_features = self.hidden_size
        self.tier0_dtype = str(vocab.tier0_dtype)
        self.tier_offsets = tuple(int(x) for x in vocab.allocation.tier_offsets)
        self.use_triton = use_triton

        self.register_buffer("perm", vocab.allocation.perm.to(torch.int64).contiguous())
        self.register_buffer("inv_perm", vocab.allocation.inv_perm.to(torch.int64).contiguous())
        self.register_buffer("tier0_weight", vocab.tier0_weight.contiguous())
        if vocab.tier0_scales is not None:
            self.register_buffer("tier0_scales", vocab.tier0_scales.contiguous())
        else:
            self.register_buffer("tier0_scales", None)

        if vocab.tier1_weight is not None:
            self.tier1_linear: Optional[FrankLinear] = FrankLinear(vocab.tier1_weight, use_triton=use_triton)
        else:
            self.tier1_linear = None

        if vocab.tier2_weight is not None:
            self.tier2_linear: Optional[FrankLinear] = FrankLinear(vocab.tier2_weight, use_triton=use_triton)
        else:
            self.tier2_linear = None

        if bias is not None:
            b_clean = bias.detach().contiguous()
            assert_finite_weight(b_clean, "bias")
            self.register_buffer("bias", b_clean)
        else:
            self.register_buffer("bias", None)

        if self.tier0_weight.is_floating_point() and self.tier0_weight.numel() > 0:
            assert_finite_weight(self.tier0_weight, "tier0_weight")
        if self.tier0_scales is not None and self.tier0_scales.numel() > 0:
            assert_finite_weight(self.tier0_scales, "tier0_scales")

        # Pre-sliced contiguous permutation index views per tier (zero per-token slicing/cat/index_select!)
        o0, o1, o2, o3 = self.tier_offsets
        self._o1 = o1
        self._o2 = o2
        self._n0 = o1 - o0
        self._n1 = o2 - o1
        self._n2 = o3 - o2
        self.register_buffer("_perm_t0", self.perm[o0:o1].contiguous(), persistent=False)
        self.register_buffer("_perm_t1", self.perm[o1:o2].contiguous(), persistent=False)
        self.register_buffer("_perm_t2", self.perm[o2:o3].contiguous(), persistent=False)

        # Pre-cached tier metadata for zero-lookup hot decode & embed_lookup
        if self.tier1_linear is not None:
            if self.tier1_linear.mode == FrankMode.MODE_N_NVFP4:
                self._t1_kind = 1
            elif self.tier1_linear.mode == FrankMode.MODE_N_INT4_G128:
                self._t1_kind = 2
            else:
                self._t1_kind = 0
        else:
            self._t1_kind = 0
        self._t2_n8 = (self.tier2_linear.mode_c_n16 // 2) if self.tier2_linear is not None else 0
        self._is_cuda_triton: bool = False
        self._refresh_dispatch_flags()

    def _refresh_dispatch_flags(self) -> None:
        p = self._buffers.get("inv_perm", None)
        if p is None or not p.is_cuda:
            self._is_cuda_triton = False
            return
        want = triton_available(p.device) if self.use_triton is None else (bool(self.use_triton) and triton_available(p.device))
        self._is_cuda_triton = want

    def _apply(self, fn):
        res = super()._apply(fn)
        self._refresh_dispatch_flags()
        return res

    @property
    def n_tier0(self) -> int:
        return self._n0

    @property
    def n_tier1(self) -> int:
        return self._n1

    @property
    def n_tier2(self) -> int:
        return self._n2

    @property
    def tier0_vocab_ids(self) -> torch.Tensor:
        return self._perm_t0

    def set_bias(self, bias: Optional[torch.Tensor]) -> None:
        if bias is None:
            self.bias = None
        else:
            b_clean = bias.detach().to(device=self.tier0_weight.device).contiguous()
            assert_finite_weight(b_clean, "bias")
            self.bias = b_clean

    def counted_bytes(self) -> int:
        total = self.tier0_weight.numel() * self.tier0_weight.element_size()
        if self.tier0_scales is not None:
            total += self.tier0_scales.numel() * self.tier0_scales.element_size()
        if self.tier1_linear is not None:
            total += self.tier1_linear.counted_bytes()
        if self.tier2_linear is not None:
            total += self.tier2_linear.counted_bytes()
        total += self.perm.numel() * 4 * 2
        if self.bias is not None:
            total += self.bias.numel() * self.bias.element_size()
        return int(total)

    def _dequant_tier0(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self._n0 == 0:
            return torch.empty((0, self.hidden_size), device=self.tier0_weight.device, dtype=dtype)
        if self.tier0_dtype == "bf16":
            return self.tier0_weight.to(dtype)
        assert self.tier0_scales is not None
        return _dequantize_signed_e4m3_rows(self.tier0_weight, self.tier0_scales).to(dtype)

    def forward_hot_only(self, hidden: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """UniSpec HotVocabHead fast path: compute logits ONLY for lossless Tier-0 rows."""
        is_2d = hidden.ndim == 2
        x2d = hidden if is_2d else hidden.reshape(-1, self.hidden_size)
        if self._is_cuda_triton and x2d.shape[0] <= 16 and self._n0 > 0 and self.tier0_dtype == "fp8":
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            logits = fast_fp8_row_gemv(
                x2d, self.tier0_weight, self.tier0_scales, self._n0, self.hidden_size
            )
            return (logits if is_2d else logits.reshape(*hidden.shape[:-1], self._n0)), self._perm_t0
        orig_shape = hidden.shape
        w0 = self._dequant_tier0(dtype=torch.float32)
        if x2d.shape[0] <= 16:
            logits = _bit_exact_row_gemv(x2d, w0)
        else:
            logits = F.linear(x2d.to(torch.float32), w0)
        return logits.reshape(*orig_shape[:-1], self._n0).to(hidden.dtype), self._perm_t0

    def embed_lookup(self, input_ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        """Row-sparse embedding lookup for tied `embed_tokens` (O(seq_len), CUDA-graph safe on GPU)."""
        orig_shape = input_ids.shape
        # Fast GPU-branched Triton path: ZERO host syncs (.any()), 100% CUDA-graph capture safe!
        if self._is_cuda_triton and input_ids.is_cuda and (self.tier1_linear is None or self._t1_kind in (1, 2)):
            flat_ids = input_ids.reshape(-1)
            if flat_ids.dtype != torch.int64:
                flat_ids = flat_ids.to(torch.int64)
            if not flat_ids.is_contiguous():
                flat_ids = flat_ids.contiguous()
            t1 = self.tier1_linear
            t2 = self.tier2_linear
            out = fast_zipf_embed_lookup(
                flat_ids=flat_ids,
                inv_perm=self.inv_perm,
                hidden_size=self.hidden_size,
                o1=self._o1,
                o2=self._o2,
                tier0_dtype=self.tier0_dtype,
                tier0_weight=self.tier0_weight,
                tier0_scales=self.tier0_scales,
                t1_kind=self._t1_kind,
                t1_packed=t1.w_packed if t1 is not None else None,
                t1_scales=t1.w_scales if t1 is not None else None,
                t1_s_global=t1.s_global if t1 is not None else 1.0,
                t1_group_size=t1.group_size if t1 is not None else 16,
                t2_n8=self._t2_n8,
                t2_slab=t2.w_packed if t2 is not None else None,
                t2_scales=t2.w_scales if t2 is not None else None,
                out_dtype=dtype,
            )
            return out.reshape(*orig_shape, self.hidden_size)

        flat_ids = input_ids.reshape(-1).to(device=self.inv_perm.device, dtype=torch.long)
        pos = self.inv_perm[flat_ids]  # contiguous position in [0, V)
        o0, o1, o2, _o3 = self.tier_offsets

        out = torch.empty((flat_ids.numel(), self.hidden_size), device=self.tier0_weight.device, dtype=torch.float32)

        m0 = pos < o1
        if m0.any():
            idx0 = pos[m0]
            if self.tier0_dtype == "bf16":
                out[m0] = self.tier0_weight[idx0].to(torch.float32)
            else:
                assert self.tier0_scales is not None
                out[m0] = _dequantize_signed_e4m3_rows(self.tier0_weight[idx0], self.tier0_scales[idx0])

        m1 = (pos >= o1) & (pos < o2)
        if m1.any() and self.tier1_linear is not None:
            idx1 = pos[m1] - o1
            t1 = self.tier1_linear
            if t1.mode == FrankMode.MODE_N_NVFP4:
                sub = NVFP4Tensor(
                    w_packed=t1.w_packed[idx1],
                    w_scales=t1.w_scales[idx1],
                    s_global=t1.s_global,
                    shape=(int(idx1.numel()), self.hidden_size),
                    group_size=t1.group_size,
                )
                out[m1] = dequantize_nvfp4(sub, dtype=torch.float32)
            elif t1.mode == FrankMode.MODE_N_INT4_G128:
                sub = INT4Uint4b8Tensor(
                    w_packed=t1.w_packed[idx1],
                    w_scales=t1.w_scales[idx1],
                    shape=(int(idx1.numel()), self.hidden_size),
                    group_size=t1.group_size,
                )
                out[m1] = dequantize_int4_uint4b8(sub, dtype=torch.float32)
            else:
                out[m1] = t1.dequantize_weight(dtype=torch.float32)[idx1]

        m2 = pos >= o2
        if m2.any() and self.tier2_linear is not None:
            idx2 = pos[m2] - o2
            t2 = self.tier2_linear
            from .mode_c import MODE_C_V2_SPECS, is_mode_c_v2, pad_to_4kib

            if is_mode_c_v2(t2.mode_c_n16):
                spec2 = MODE_C_V2_SPECS[int(t2.mode_c_n16)]
                row_bytes = (self.hidden_size // int(spec2["group_size"])) * int(spec2["block_bytes"])
                row_bits_aligned = True
            else:
                n8 = t2.mode_c_n16 // 2
                row_bits = (self.hidden_size // 8) * n8
                row_bits_aligned = (row_bits % 8 == 0)
                row_bytes = row_bits // 8
            if row_bits_aligned:
                raw_2d = t2.w_packed[0, : t2.out_features * row_bytes].reshape(t2.out_features, row_bytes)
                sub_bytes = raw_2d[idx2].reshape(-1)
                sub_unpadded = int(sub_bytes.numel())
                sub_stride = pad_to_4kib(sub_unpadded)
                sub_slab = torch.zeros((1, sub_stride), device=t2.w_packed.device, dtype=torch.uint8)
                sub_slab[0, :sub_unpadded] = sub_bytes
                sub_scales = t2.w_scales[:, idx2]
                sub_mc = ModeCSlabTensor(
                    slab_payload=sub_slab,
                    row_scales=sub_scales,
                    shape=(int(idx2.numel()), self.hidden_size),
                    n16=t2.mode_c_n16,
                    unpadded_expert_bytes=sub_unpadded,
                    slab_stride_bytes=sub_stride,
                )
                out[m2] = dequantize_mode_c(sub_mc, dtype=torch.float32)
            else:
                out[m2] = t2.dequantize_weight(dtype=torch.float32)[idx2]

        return out.reshape(*orig_shape, self.hidden_size).to(dtype)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        is_2d = hidden.ndim == 2
        x2d = hidden if is_2d else hidden.reshape(-1, self.hidden_size)
        m = x2d.shape[0]

        # Fast CUDA-graph-safe fused direct-scatter decode path (M=1..16):
        # Zero torch.cat, zero index_select, zero Mode-C dense dequant, zero host syncs!
        if self._is_cuda_triton and m <= 16:
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            out = torch.empty((m, self.vocab_size), device=x2d.device, dtype=x2d.dtype)
            bias = self.bias

            if self._n0 > 0:
                if self.tier0_dtype == "fp8":
                    fast_fp8_row_gemv(
                        x2d,
                        self.tier0_weight,
                        self.tier0_scales,
                        self._n0,
                        self.hidden_size,
                        bias=bias,
                        out=out,
                        dest_idx=self._perm_t0,
                    )
                else:
                    w0 = self.tier0_weight
                    y0 = _bit_exact_row_gemv(x2d, w0.to(torch.float32)).to(x2d.dtype)
                    if bias is not None:
                        y0 = y0 + bias.index_select(0, self._perm_t0).to(x2d.dtype)
                    out.index_copy_(1, self._perm_t0, y0)

            t1 = self.tier1_linear
            if t1 is not None:
                if self._t1_kind == 1:
                    fast_nvfp4_gemv(
                        x2d,
                        t1.w_packed,
                        t1.w_scales,
                        t1.s_global,
                        self._n1,
                        self.hidden_size,
                        bias=bias,
                        out=out,
                        dest_idx=self._perm_t1,
                    )
                elif self._t1_kind == 2:
                    fast_int4_gemv(
                        x2d,
                        t1.w_packed,
                        t1.w_scales,
                        t1.group_size,
                        self._n1,
                        self.hidden_size,
                        bias=bias,
                        out=out,
                        dest_idx=self._perm_t1,
                    )
                else:
                    y1 = t1(x2d).to(x2d.dtype)
                    if bias is not None:
                        y1 = y1 + bias.index_select(0, self._perm_t1).to(x2d.dtype)
                    out.index_copy_(1, self._perm_t1, y1)

            t2 = self.tier2_linear
            if t2 is not None:
                fast_mode_c_gemv(
                    x2d,
                    t2.w_packed,
                    t2.w_scales,
                    t2.mode_c_n16,
                    self._n2,
                    self.hidden_size,
                    bias=bias,
                    out=out,
                    dest_idx=self._perm_t2,
                )

            return out if is_2d else out.reshape(*hidden.shape[:-1], self.vocab_size)

        orig_shape = hidden.shape
        chunks = []
        if self._n0 > 0:
            w0 = self._dequant_tier0(dtype=torch.float32)
            if m <= 16:
                chunks.append(_bit_exact_row_gemv(x2d, w0))
            else:
                chunks.append(F.linear(x2d.to(torch.float32), w0))
        if self.tier1_linear is not None:
            chunks.append(self.tier1_linear(x2d).to(torch.float32))
        if self.tier2_linear is not None:
            chunks.append(self.tier2_linear(x2d).to(torch.float32))

        ordered = torch.cat(chunks, dim=-1)
        logits = ordered.index_select(-1, self.inv_perm)
        if self.bias is not None:
            logits = logits + self.bias.to(device=logits.device, dtype=torch.float32)
        return logits.reshape(*orig_shape[:-1], self.vocab_size).to(hidden.dtype)

    def extra_repr(self) -> str:
        return (
            f"vocab_size={self.vocab_size}, hidden_size={self.hidden_size}, "
            f"tiers=({self.n_tier0}, {self.n_tier1}, {self.n_tier2})"
        )


def _apply_embedding_post_ops(mod: nn.Module, rows: torch.Tensor) -> torch.Tensor:
    """Apply preserved HF embedding subclass transforms (`embed_scale`, `embed_norm`)."""
    embed_scale = getattr(mod, "embed_scale", None)
    if embed_scale is not None:
        if isinstance(embed_scale, torch.Tensor):
            rows = rows * embed_scale.to(device=rows.device, dtype=rows.dtype)
        else:
            rows = rows * float(embed_scale)
    embed_norm = getattr(mod, "embed_norm", None)
    if isinstance(embed_norm, nn.Module):
        rows = embed_norm(rows)
    return rows


def _preserve_embedding_post_ops(
    existing_mod: Optional[nn.Module],
    new_emb: nn.Module,
    target_device: torch.device,
) -> nn.Module:
    """Copy `padding_idx`, `embed_scale`, and `embed_norm` (e.g. `MuseGlimmerTextNormedEmbedding`) onto `new_emb`."""
    if existing_mod is None:
        return new_emb
    if hasattr(existing_mod, "padding_idx"):
        new_emb.padding_idx = getattr(existing_mod, "padding_idx")
    embed_scale = getattr(existing_mod, "embed_scale", None)
    if embed_scale is not None:
        if isinstance(embed_scale, torch.Tensor):
            if embed_scale.is_meta:
                scalar_val = getattr(existing_mod, "scalar_embed_scale", None)
                if scalar_val is None and "ScaledWordEmbedding" in type(existing_mod).__name__:
                    scalar_val = float(getattr(new_emb, "embedding_dim", 1)) ** 0.5
                if scalar_val is not None:
                    new_emb.register_buffer(
                        "embed_scale",
                        torch.tensor(float(scalar_val), device=target_device, dtype=embed_scale.dtype),
                        persistent=False,
                    )
            else:
                new_emb.register_buffer(
                    "embed_scale",
                    embed_scale.detach().to(device=target_device).clone(),
                    persistent=False,
                )
        else:
            new_emb.embed_scale = float(embed_scale)
    embed_norm = getattr(existing_mod, "embed_norm", None)
    if isinstance(embed_norm, nn.Module):
        has_meta = any(
            t.is_meta
            for t in list(embed_norm.parameters()) + list(embed_norm.buffers())
            if t is not None
        )
        if not has_meta:
            embed_norm = embed_norm.to(target_device)
        new_emb.add_module("embed_norm", embed_norm)
    return new_emb


class FrankZipfEmbedding(nn.Module):
    """Tied `nn.Embedding` sharing weights directly with `ZipfMCKPLMHead` (zero extra VRAM)."""

    def __init__(self, lm_head: ZipfMCKPLMHead, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self._lm_head_ref = [lm_head]  # avoid double-registering buffers in state_dict
        self.num_embeddings = lm_head.vocab_size
        self.embedding_dim = lm_head.hidden_size
        self.out_dtype = dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        rows = self._lm_head_ref[0].embed_lookup(input_ids, dtype=self.out_dtype)
        return _apply_embedding_post_ops(self, rows)

    def extra_repr(self) -> str:
        return f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, tied_to=ZipfMCKPLMHead"


class FrankLinearEmbedding(nn.Module):
    """Tied `nn.Embedding` sharing weights with a `FrankLinear` `lm_head` (e.g. FP8 `--no-zipf-mckp`)."""

    def __init__(self, lm_head: FrankLinear, dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self._lm_head_ref = [lm_head]  # avoid double-registering buffers
        self.num_embeddings = lm_head.out_features
        self.embedding_dim = lm_head.in_features
        self.out_dtype = dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        lm = self._lm_head_ref[0]
        orig_shape = input_ids.shape
        if (
            lm._is_cuda_triton
            and input_ids.is_cuda
            and lm.mode == FrankMode.FP8_BLK128
            and lm.fp8_storage == "fp8_row"
        ):
            flat_ids = input_ids.reshape(-1)
            if flat_ids.dtype != torch.int64:
                flat_ids = flat_ids.to(torch.int64)
            if not flat_ids.is_contiguous():
                flat_ids = flat_ids.contiguous()
            rows = fast_fp8_row_embed_lookup(
                flat_ids, lm.w_packed, lm.w_scales, self.embedding_dim, self.out_dtype
            )
            return _apply_embedding_post_ops(self, rows.reshape(*orig_shape, self.embedding_dim))
        flat_ids = input_ids.reshape(-1).to(device=lm.w_packed.device, dtype=torch.long)
        if lm.mode == FrankMode.FP8_BLK128:
            rows = _dequantize_signed_e4m3_rows(lm.w_packed[flat_ids], lm.w_scales[flat_ids])
        else:
            rows = lm.dequantize_weight(dtype=torch.float32)[flat_ids]
        rows = rows.reshape(*orig_shape, self.embedding_dim).to(device=input_ids.device, dtype=self.out_dtype)
        return _apply_embedding_post_ops(self, rows)

    def extra_repr(self) -> str:
        return f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, tied_to=FrankLinear"


class FrankQuantizedEmbedding(nn.Module):
    """Untied quantized `nn.Embedding` (e.g. `q2`/`q2-xs` NVFP4 `embed_tokens`, zero BF16 expansion).

    Performs O(seq_len) row-sparse dequantization on lookup with zero host syncs
    and zero full-vocab BF16 materialization.
    """

    def __init__(
        self,
        qtensor: Union[NVFP4Tensor, INT4Uint4b8Tensor, MXTensor, ModeCSlabTensor, FRK1TensorRecord],
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.out_dtype = dtype
        self.s_global: float = 1.0
        self.group_size: int = 16
        self.rot_seed: int = 0
        self.mx_bits: int = 4
        self.mode_c_n16: int = 48
        self.mode_c_unpadded_bytes: int = 0
        self.mode_c_slab_stride: int = 0
        self.fp8_storage: str = "fp8_row"
        self.fp8_block_size: Tuple[int, int] = (128, 128)

        if isinstance(qtensor, NVFP4Tensor):
            self.mode = FrankMode.MODE_N_NVFP4
            self.num_embeddings, self.embedding_dim = int(qtensor.shape[0]), int(qtensor.shape[1])
            self.s_global = float(qtensor.s_global)
            self.group_size = int(qtensor.group_size)
            self.register_buffer("w_packed", qtensor.w_packed.contiguous())
            self.register_buffer("w_scales", qtensor.w_scales.contiguous())
        elif isinstance(qtensor, INT4Uint4b8Tensor):
            self.mode = FrankMode.MODE_N_INT4_G128
            self.num_embeddings, self.embedding_dim = int(qtensor.shape[0]), int(qtensor.shape[1])
            self.group_size = int(qtensor.group_size)
            self.register_buffer("w_packed", qtensor.w_packed.contiguous())
            self.register_buffer("w_scales", qtensor.w_scales.contiguous())
        elif isinstance(qtensor, MXTensor):
            self.mode = qtensor.mode
            self.num_embeddings, self.embedding_dim = int(qtensor.shape[0]), int(qtensor.shape[1])
            self.rot_seed = int(qtensor.rot_seed)
            self.group_size = int(qtensor.group_size)
            self.mx_bits = int(qtensor.bits)
            self.register_buffer("w_packed", qtensor.w_packed.contiguous())
            self.register_buffer("w_scales", qtensor.w_scales.contiguous())
        elif isinstance(qtensor, ModeCSlabTensor):
            self.mode = FrankMode.MODE_C_SLAB
            self.num_embeddings, self.embedding_dim = int(qtensor.shape[-2]), int(qtensor.shape[-1])
            self.mode_c_n16 = int(qtensor.n16)
            self.mode_c_unpadded_bytes = int(qtensor.unpadded_expert_bytes)
            self.mode_c_slab_stride = int(qtensor.slab_stride_bytes)
            self.register_buffer("w_packed", qtensor.slab_payload.contiguous())
            self.register_buffer("w_scales", qtensor.row_scales.contiguous())
        elif isinstance(qtensor, FRK1TensorRecord) and qtensor.extra_meta.get("storage") == "fp8_row":
            self.mode = FrankMode.FP8_BLK128
            self.fp8_storage = "fp8_row"
            self.num_embeddings, self.embedding_dim = int(qtensor.logical_shape[0]), int(qtensor.logical_shape[1])
            bmap = {b.name: b.tensor for b in qtensor.blobs}
            self.register_buffer("w_packed", bmap["w_fp8"].contiguous())
            self.register_buffer("w_scales", bmap["w_scales"].contiguous())
        elif isinstance(qtensor, FRK1TensorRecord) and qtensor.extra_meta.get("storage") == "fp8_block":
            self.mode = FrankMode.FP8_BLK128
            self.fp8_storage = "fp8_block"
            blk = qtensor.extra_meta.get("block_size", [128, 128])
            self.fp8_block_size = (int(blk[0]), int(blk[1]))
            self.num_embeddings, self.embedding_dim = int(qtensor.logical_shape[0]), int(qtensor.logical_shape[1])
            bmap = {b.name: b.tensor for b in qtensor.blobs}
            self.register_buffer("w_packed", bmap["w_fp8"].contiguous())
            self.register_buffer("w_scales", bmap["weight_scale_inv"].contiguous())
        else:
            raise TypeError(f"Unsupported qtensor for FrankQuantizedEmbedding: {type(qtensor).__name__}")

        if self.w_scales.is_floating_point():
            assert_finite_weight(self.w_scales, "w_scales")
        self.org_vocab_size = self.num_embeddings
        self.tp_size = 1

    def counted_bytes(self) -> int:
        total = self.w_packed.numel() * self.w_packed.element_size()
        total += self.w_scales.numel() * self.w_scales.element_size()
        if self.mode == FrankMode.MODE_N_NVFP4:
            total += 4
        return int(total)

    def dequantize_weight(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        if self.mode == FrankMode.MODE_N_NVFP4:
            qt = NVFP4Tensor(
                w_packed=self.w_packed,
                w_scales=self.w_scales,
                s_global=self.s_global,
                shape=(self.num_embeddings, self.embedding_dim),
                group_size=self.group_size,
            )
            return dequantize_nvfp4(qt, dtype=dtype, validate=False)
        if self.mode == FrankMode.MODE_N_INT4_G128:
            qt_i = INT4Uint4b8Tensor(
                w_packed=self.w_packed,
                w_scales=self.w_scales,
                shape=(self.num_embeddings, self.embedding_dim),
                group_size=self.group_size,
            )
            return dequantize_int4_uint4b8(qt_i, dtype=dtype)
        if self.mode in (FrankMode.MODE_M_MXFP4_H32, FrankMode.MODE_M_MXFP6_H32):
            qt_m = MXTensor(
                w_packed=self.w_packed,
                w_scales=self.w_scales,
                shape=(self.num_embeddings, self.embedding_dim),
                rot_seed=self.rot_seed,
                bits=self.mx_bits,
                group_size=self.group_size,
                mode=self.mode,
            )
            return dequantize_mx(qt_m, dtype=dtype, undo_rotation=True, validate=False)
        if self.mode == FrankMode.MODE_C_SLAB:
            qt_c = ModeCSlabTensor(
                slab_payload=self.w_packed,
                row_scales=self.w_scales,
                shape=(self.num_embeddings, self.embedding_dim),
                n16=self.mode_c_n16,
                unpadded_expert_bytes=self.mode_c_unpadded_bytes,
                slab_stride_bytes=self.mode_c_slab_stride,
            )
            return dequantize_mode_c(qt_c, dtype=dtype)
        if self.fp8_storage == "fp8_block":
            from .hf_quantize import dequantize_native_fp8_block

            return dequantize_native_fp8_block(
                self.w_packed.view(torch.float8_e4m3fn),
                self.w_scales,
                block_size=self.fp8_block_size,
                dtype=dtype,
            )
        return _dequantize_signed_e4m3_rows(self.w_packed, self.w_scales).to(dtype)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        out_dev = input_ids.device
        if input_ids.numel() == 0:
            return torch.empty((*orig_shape, self.embedding_dim), device=out_dev, dtype=self.out_dtype)

        flat_w = input_ids.reshape(-1).to(device=self.w_packed.device, dtype=torch.long)
        valid = (flat_w >= 0) & (flat_w < self.num_embeddings)
        safe_idx = flat_w.clamp(0, max(0, self.num_embeddings - 1))

        if self.mode == FrankMode.MODE_N_NVFP4:
            sub = NVFP4Tensor(
                w_packed=self.w_packed[safe_idx],
                w_scales=self.w_scales[safe_idx],
                s_global=self.s_global,
                shape=(int(safe_idx.numel()), self.embedding_dim),
                group_size=self.group_size,
            )
            rows = dequantize_nvfp4(sub, dtype=self.out_dtype, validate=False)
        elif self.mode == FrankMode.MODE_N_INT4_G128:
            sub_i = INT4Uint4b8Tensor(
                w_packed=self.w_packed[safe_idx],
                w_scales=self.w_scales[safe_idx],
                shape=(int(safe_idx.numel()), self.embedding_dim),
                group_size=self.group_size,
            )
            rows = dequantize_int4_uint4b8(sub_i, dtype=self.out_dtype)
        elif self.mode == FrankMode.FP8_BLK128 and self.fp8_storage == "fp8_row":
            if self.w_packed.is_cuda and triton_available(self.w_packed.device):
                rows = fast_fp8_row_embed_lookup(
                    safe_idx, self.w_packed, self.w_scales, self.embedding_dim, self.out_dtype
                )
            else:
                rows = _dequantize_signed_e4m3_rows(self.w_packed[safe_idx], self.w_scales[safe_idx]).to(self.out_dtype)
        else:
            rows = self.dequantize_weight(dtype=self.out_dtype)[safe_idx]

        rows = torch.where(valid.unsqueeze(-1), rows, torch.zeros_like(rows))
        rows = rows.reshape(*orig_shape, self.embedding_dim).to(device=out_dev, dtype=self.out_dtype)
        return _apply_embedding_post_ops(self, rows)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"mode={self.mode.name}"
        )


_Q3D_HOST_CLASS_CACHE: Dict[type, type] = {}


def _get_q3d_host_class(orig_cls: type) -> type:
    """Return a cached subclass of `orig_cls` delegating quantized 3D MoE attrs to `_frank_q3d_map`."""
    if getattr(orig_cls, "_frank_q3d_host", False):
        return orig_cls
    cached = _Q3D_HOST_CLASS_CACHE.get(orig_cls)
    if cached is not None:
        return cached

    def __getattr__(self: nn.Module, name: str) -> Any:
        q3d_map = self._modules.get("_frank_q3d_map")
        if q3d_map is not None and name in q3d_map:
            return q3d_map[name]
        return super(cls_ref, self).__getattr__(name)  # type: ignore[name-defined]

    cls_name = f"FrankQ3DHost_{orig_cls.__name__}"
    new_cls = type(
        cls_name,
        (orig_cls,),
        {
            "__getattr__": __getattr__,
            "_frank_q3d_host": True,
        },
    )
    cls_ref = new_cls
    _Q3D_HOST_CLASS_CACHE[orig_cls] = new_cls
    return new_cls


_FP32_ROUTER_CLASS_CACHE: Dict[type, type] = {}


def _get_fp32_router_class(orig_cls: type) -> type:
    """Wrap an FP32 router module so BF16/FP16 hidden states auto-upcast to `weight.dtype`."""
    if getattr(orig_cls, "_frank_fp32_router", False):
        return orig_cls
    cached = _FP32_ROUTER_CLASS_CACHE.get(orig_cls)
    if cached is not None:
        return cached

    def forward(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        w = self._parameters.get("weight")
        w_dt = w.dtype if w is not None else torch.float32
        if args and isinstance(args[0], torch.Tensor) and args[0].is_floating_point() and args[0].dtype != w_dt:
            args = (args[0].to(w_dt), *args[1:])
        elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            hs = kwargs["hidden_states"]
            if hs.is_floating_point() and hs.dtype != w_dt:
                kwargs = dict(kwargs)
                kwargs["hidden_states"] = hs.to(w_dt)
        elif "input" in kwargs and isinstance(kwargs["input"], torch.Tensor):
            inp = kwargs["input"]
            if inp.is_floating_point() and inp.dtype != w_dt:
                kwargs = dict(kwargs)
                kwargs["input"] = inp.to(w_dt)
        return super(cls_ref, self).forward(*args, **kwargs)  # type: ignore[name-defined]

    new_cls = type(
        f"FrankFP32Router_{orig_cls.__name__}",
        (orig_cls,),
        {
            "forward": forward,
            "_frank_fp32_router": True,
        },
    )
    cls_ref = new_cls
    _FP32_ROUTER_CLASS_CACHE[orig_cls] = new_cls
    return new_cls


class FrankQuantizedMoE3D(nn.Module):
    """VRAM-resident quantized 3D stacked MoE expert weight proxy (`[E, N, K]`).

    Stores packed quantized buffers (`MODE_C_SLAB`, `MODE_N_NVFP4`, `MODE_N_INT4_G128`,
    `MODE_M_MXFP4_H32`, `MODE_M_MXFP6_H32`, `FP8_BLK128`, `fp8_row`) directly on `device`
    without expanding all `E` experts into dense BF16, and dequantizes ONLY the active
    expert slice(s) on demand when indexed (`w[expert_idx]`) inside MoE `forward`.
    """

    def __init__(
        self,
        obj: Any,
        shape_3d: Tuple[int, int, int],
        *,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        e_cnt, n_out, k_in = int(shape_3d[0]), int(shape_3d[1]), int(shape_3d[2])
        self.num_experts = e_cnt
        self.out_features = n_out
        self.in_features = k_in
        self._shape = (e_cnt, n_out, k_in)
        self.out_dtype = dtype

        if isinstance(obj, NVFP4Tensor):
            self.storage_kind = "nvfp4"
            self.group_size = int(obj.group_size)
            self.superblock_size = int(obj.superblock_size)
            self.s_global = float(obj.s_global)
            self.register_buffer("w_packed", obj.w_packed.view(e_cnt, n_out, -1).contiguous())
            self.register_buffer("w_scales", obj.w_scales.view(e_cnt, n_out, -1).contiguous())
        elif isinstance(obj, INT4Uint4b8Tensor):
            self.storage_kind = "int4"
            self.group_size = int(obj.group_size)
            self.register_buffer("w_packed", obj.w_packed.view(e_cnt, n_out, -1).contiguous())
            self.register_buffer("w_scales", obj.w_scales.view(e_cnt, n_out, -1).contiguous())
        elif isinstance(obj, MXTensor):
            self.storage_kind = "mx"
            self.rot_seed = obj.rot_seed
            self.bits = int(obj.bits)
            self.group_size = int(obj.group_size)
            self.mx_mode = obj.mode
            self.register_buffer("w_packed", obj.w_packed.view(e_cnt, n_out, -1).contiguous())
            self.register_buffer("w_scales", obj.w_scales.view(e_cnt, n_out, -1).contiguous())
        elif isinstance(obj, ModeCSlabTensor):
            self.storage_kind = "mode_c"
            self.n16 = int(obj.n16)
            self.magic = int(obj.magic)
            self.unpadded_expert_bytes = int(obj.unpadded_expert_bytes)
            self.slab_stride_bytes = int(obj.slab_stride_bytes)
            self.mc_mode = obj.mode
            self.register_buffer("slab_payload", obj.slab_payload.contiguous())
            self.register_buffer("row_scales", obj.row_scales.contiguous())
        elif isinstance(obj, FRK1TensorRecord):
            storage = obj.extra_meta.get("storage", "raw")
            bmap = {b.name: b.tensor for b in obj.blobs}
            if storage == "fp8_row":
                self.storage_kind = "fp8_row"
                self.register_buffer("w_fp8", bmap["w_fp8"].view(e_cnt, n_out, k_in).contiguous())
                self.register_buffer("w_scales", bmap["w_scales"].view(e_cnt, n_out).contiguous())
            elif storage == "fp8_block":
                self.storage_kind = "fp8_block"
                blk = obj.extra_meta.get("block_size", [128, 128])
                self.block_size = (int(blk[0]), int(blk[1]))
                wf8 = bmap["w_fp8"].contiguous()
                ws = bmap["weight_scale_inv"].contiguous()
                self._fp8_per_expert = bool(
                    wf8.ndim == 3 and wf8.shape[0] == e_cnt and ws.ndim == 3 and ws.shape[0] == e_cnt
                )
                self.register_buffer("w_fp8", wf8)
                self.register_buffer("weight_scale_inv", ws)
            else:
                raise TypeError(f"Unsupported FRK1TensorRecord 3D MoE storage: {storage!r}")
        else:
            raise TypeError(f"Unsupported 3D MoE FRK1 object type: {type(obj).__name__}")

    @property
    def shape(self) -> torch.Size:
        return torch.Size(self._shape)

    @property
    def ndim(self) -> int:
        return 3

    @property
    def dtype(self) -> torch.dtype:
        return self.out_dtype

    @property
    def is_meta(self) -> bool:
        return any(b.is_meta for b in self.buffers())

    @property
    def device(self) -> torch.device:
        buf = next(self.buffers(), None)
        return buf.device if buf is not None else torch.device("cpu")

    def size(self, dim: Optional[int] = None) -> Union[torch.Size, int]:
        sz = torch.Size(self._shape)
        return sz if dim is None else sz[dim]

    def numel(self) -> int:
        return self.num_experts * self.out_features * self.in_features

    def counted_bytes(self) -> int:
        return sum(int(b.numel()) * int(b.element_size()) for b in self.buffers())

    def dequantize_expert(
        self, expert_idx: int, *, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        out_dt = self.out_dtype if dtype is None else dtype
        e = int(expert_idx)
        if e < 0:
            e += self.num_experts
        if e < 0 or e >= self.num_experts:
            raise IndexError(f"Expert index {expert_idx} out of range for num_experts={self.num_experts}")

        if self.storage_kind == "nvfp4":
            sub = NVFP4Tensor(
                w_packed=self.w_packed[e].contiguous(),
                w_scales=self.w_scales[e].contiguous(),
                s_global=self.s_global,
                shape=(self.out_features, self.in_features),
                group_size=self.group_size,
                superblock_size=self.superblock_size,
            )
            return dequantize_nvfp4(sub, dtype=out_dt, validate=False)
        if self.storage_kind == "int4":
            sub = INT4Uint4b8Tensor(
                w_packed=self.w_packed[e].contiguous(),
                w_scales=self.w_scales[e].contiguous(),
                shape=(self.out_features, self.in_features),
                group_size=self.group_size,
            )
            return dequantize_int4_uint4b8(sub, dtype=out_dt)
        if self.storage_kind == "mx":
            sub = MXTensor(
                w_packed=self.w_packed[e].contiguous(),
                w_scales=self.w_scales[e].contiguous(),
                shape=(self.out_features, self.in_features),
                rot_seed=self.rot_seed,
                bits=self.bits,
                group_size=self.group_size,
                mode=self.mx_mode,
            )
            return dequantize_mx(sub, dtype=out_dt, undo_rotation=True, validate=False)
        if self.storage_kind == "mode_c":
            sub = ModeCSlabTensor(
                slab_payload=self.slab_payload[e : e + 1],
                row_scales=self.row_scales[e : e + 1],
                shape=(1, self.out_features, self.in_features),
                n16=self.n16,
                magic=self.magic,
                unpadded_expert_bytes=self.unpadded_expert_bytes,
                slab_stride_bytes=self.slab_stride_bytes,
                mode=self.mc_mode,
            )
            return dequantize_mode_c(sub, dtype=out_dt).squeeze(0)
        if self.storage_kind == "fp8_row":
            return _dequantize_signed_e4m3_rows(self.w_fp8[e], self.w_scales[e]).to(dtype=out_dt)
        if self.storage_kind == "fp8_block":
            from .hf_quantize import dequantize_native_fp8_block

            if self._fp8_per_expert:
                return dequantize_native_fp8_block(
                    self.w_fp8[e].view(torch.float8_e4m3fn),
                    self.weight_scale_inv[e],
                    block_size=self.block_size,
                    dtype=out_dt,
                )
            deq = dequantize_native_fp8_block(
                self.w_fp8.view(torch.float8_e4m3fn),
                self.weight_scale_inv,
                block_size=self.block_size,
                dtype=out_dt,
            )
            return deq.reshape(self.num_experts, self.out_features, self.in_features)[e]
        raise RuntimeError(f"Unknown 3D MoE storage_kind={self.storage_kind!r}")

    def dequantize_experts(
        self, indices: Union[torch.Tensor, Sequence[int]], *, dtype: Optional[torch.dtype] = None
    ) -> torch.Tensor:
        out_dt = self.out_dtype if dtype is None else dtype
        if isinstance(indices, torch.Tensor):
            idx_t = indices.to(device=self.device, dtype=torch.long).reshape(-1)
        else:
            idx_t = torch.tensor(list(indices), device=self.device, dtype=torch.long)
        m = int(idx_t.numel())
        if m == 0:
            return torch.empty((0, self.out_features, self.in_features), device=self.device, dtype=out_dt)
        if self.storage_kind == "mode_c":
            sub = ModeCSlabTensor(
                slab_payload=self.slab_payload.index_select(0, idx_t),
                row_scales=self.row_scales.index_select(0, idx_t),
                shape=(m, self.out_features, self.in_features),
                n16=self.n16,
                magic=self.magic,
                unpadded_expert_bytes=self.unpadded_expert_bytes,
                slab_stride_bytes=self.slab_stride_bytes,
                mode=self.mc_mode,
            )
            return dequantize_mode_c(sub, dtype=out_dt)
        if self.storage_kind == "nvfp4":
            sub = NVFP4Tensor(
                w_packed=self.w_packed.index_select(0, idx_t).reshape(m * self.out_features, -1),
                w_scales=self.w_scales.index_select(0, idx_t).reshape(m * self.out_features, -1),
                s_global=self.s_global,
                shape=(m * self.out_features, self.in_features),
                group_size=self.group_size,
                superblock_size=self.superblock_size,
            )
            return dequantize_nvfp4(sub, dtype=out_dt, validate=False).reshape(m, self.out_features, self.in_features)
        if self.storage_kind == "int4":
            sub = INT4Uint4b8Tensor(
                w_packed=self.w_packed.index_select(0, idx_t).reshape(m * self.out_features, -1),
                w_scales=self.w_scales.index_select(0, idx_t).reshape(m * self.out_features, -1),
                shape=(m * self.out_features, self.in_features),
                group_size=self.group_size,
            )
            return dequantize_int4_uint4b8(sub, dtype=out_dt).reshape(m, self.out_features, self.in_features)
        if self.storage_kind == "mx":
            sub = MXTensor(
                w_packed=self.w_packed.index_select(0, idx_t).reshape(m * self.out_features, -1),
                w_scales=self.w_scales.index_select(0, idx_t).reshape(m * self.out_features, -1),
                shape=(m * self.out_features, self.in_features),
                rot_seed=self.rot_seed,
                bits=self.bits,
                group_size=self.group_size,
                mode=self.mx_mode,
            )
            return dequantize_mx(sub, dtype=out_dt, undo_rotation=True, validate=False).reshape(
                m, self.out_features, self.in_features
            )
        if self.storage_kind == "fp8_row":
            wf8 = self.w_fp8.index_select(0, idx_t).reshape(m * self.out_features, self.in_features)
            wsc = self.w_scales.index_select(0, idx_t).reshape(m * self.out_features)
            return _dequantize_signed_e4m3_rows(wf8, wsc).to(dtype=out_dt).reshape(
                m, self.out_features, self.in_features
            )
        return torch.stack([self.dequantize_expert(int(e), dtype=out_dt) for e in idx_t.tolist()], dim=0)

    def dequantize_weight(
        self, *, dtype: Optional[torch.dtype] = None, chunk_experts: int = 32
    ) -> torch.Tensor:
        out_dt = self.out_dtype if dtype is None else dtype
        out = torch.empty(self._shape, device=self.device, dtype=out_dt)
        step = max(1, int(chunk_experts))
        for e0 in range(0, self.num_experts, step):
            e1 = min(self.num_experts, e0 + step)
            out[e0:e1].copy_(self.dequantize_experts(range(e0, e1), dtype=out_dt))
        return out

    def __getitem__(self, idx: Any) -> torch.Tensor:
        if isinstance(idx, tuple):
            if not idx:
                return self.dequantize_weight()
            head = self[idx[0]]
            return head[idx[1:]] if len(idx) > 1 else head
        if isinstance(idx, (int, np.integer)) or (isinstance(idx, torch.Tensor) and idx.ndim == 0):
            return self.dequantize_expert(int(idx))
        if isinstance(idx, slice):
            return self.dequantize_experts(range(*idx.indices(self.num_experts)))
        if isinstance(idx, (list, torch.Tensor)):
            return self.dequantize_experts(idx)
        return self.dequantize_weight()[idx]

    def extra_repr(self) -> str:
        return (
            f"shape={self._shape}, storage_kind={self.storage_kind!r}, "
            f"bytes={self.counted_bytes()}, out_dtype={self.out_dtype}"
        )


def _attach_q3d_to_module(
    root: nn.Module,
    mod: nn.Module,
    attr_name: str,
    q3d: FrankQuantizedMoE3D,
) -> None:
    """Attach `q3d` onto `mod.<attr_name>` without retaining meta `nn.Parameter`s."""
    old_param = mod._parameters.pop(attr_name, None)
    if old_param is not None:
        for m in root.modules():
            for pname, pval in list(m._parameters.items()):
                if pval is old_param:
                    m._parameters.pop(pname, None)
    if attr_name in mod.__dict__:
        del mod.__dict__[attr_name]
    q3d_map = mod._modules.get("_frank_q3d_map")
    if not isinstance(q3d_map, nn.ModuleDict):
        q3d_map = nn.ModuleDict()
        mod.add_module("_frank_q3d_map", q3d_map)
    q3d_map[attr_name] = q3d
    mod.__class__ = _get_q3d_host_class(type(mod))
    cfg = getattr(mod, "config", None)
    if cfg is not None and hasattr(cfg, "_experts_implementation"):
        cfg._experts_implementation = "eager"


class FrankHostMmapEmbedding(nn.Module):
    """4-bit row-quantized Engram / PLE lookup table backed by host-OS `mmap` (0 B GPU VRAM).

    Reads only the O(seq_len) queried rows directly from the 4 KiB-aligned FRK1
    file via `mmap.mmap`, dequantizes on host, and transfers only the tiny active
    embeddings to `input_ids.device` (cutting 20B Engram tables ~3.5x on disk
    with 0 bytes resident on GPU VRAM).
    """

    def __init__(
        self,
        frk1_path: Union[str, Path],
        w_packed_abs_offset: int,
        w_packed_nbytes: int,
        w_scales_abs_offset: int,
        w_scales_nbytes: int,
        num_embeddings: int,
        embedding_dim: int,
        group_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.frk1_path = str(frk1_path)
        self.num_embeddings = int(num_embeddings)
        self.embedding_dim = int(embedding_dim)
        self.group_size = int(group_size)
        self.out_dtype = dtype
        self._packed_off = int(w_packed_abs_offset)
        self._packed_nbytes = int(w_packed_nbytes)
        self._scales_off = int(w_scales_abs_offset)
        self._scales_nbytes = int(w_scales_nbytes)

        self._fh = open(self.frk1_path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._packed_view = np.frombuffer(
            self._mm, dtype=np.uint8, count=self._packed_nbytes, offset=self._packed_off
        ).reshape(self.num_embeddings, self.embedding_dim // 2)
        self._scales_view = np.frombuffer(
            self._mm,
            dtype=np.float16,
            count=self._scales_nbytes // 2,
            offset=self._scales_off,
        ).reshape(self.num_embeddings, self.embedding_dim // self.group_size)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._packed_view = None
            self._scales_view = None
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        out_dev = input_ids.device
        if input_ids.numel() == 0:
            return torch.empty((*orig_shape, self.embedding_dim), device=out_dev, dtype=self.out_dtype)
        idx_np = input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).numpy()
        valid = (idx_np >= 0) & (idx_np < self.num_embeddings)
        if not bool(valid.all()):
            out = torch.zeros((int(idx_np.shape[0]), self.embedding_dim), dtype=self.out_dtype)
            if bool(valid.any()):
                v_idx = idx_np[valid]
                p_rows = torch.from_numpy(self._packed_view[v_idx].copy())
                s_rows = torch.from_numpy(self._scales_view[v_idx].copy())
                sub = INT4Uint4b8Tensor(
                    w_packed=p_rows,
                    w_scales=s_rows,
                    shape=(int(v_idx.shape[0]), self.embedding_dim),
                    group_size=self.group_size,
                )
                out[torch.from_numpy(valid)] = dequantize_int4_uint4b8(sub, dtype=self.out_dtype)
            return out.reshape(*orig_shape, self.embedding_dim).to(device=out_dev)
        p_rows = torch.from_numpy(self._packed_view[idx_np].copy())
        s_rows = torch.from_numpy(self._scales_view[idx_np].copy())
        sub = INT4Uint4b8Tensor(
            w_packed=p_rows,
            w_scales=s_rows,
            shape=(int(idx_np.shape[0]), self.embedding_dim),
            group_size=self.group_size,
        )
        emb = dequantize_int4_uint4b8(sub, dtype=self.out_dtype)
        return emb.reshape(*orig_shape, self.embedding_dim).to(device=out_dev)

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"group_size={self.group_size}, host_mmap=True, gpu_vram_bytes=0"
        )


class FrankShardedHostMmapEmbedding(nn.Module):
    """Sharded 4-bit GateRQ Engram/PLE table backed by a single shared host-OS `mmap` (0 B GPU VRAM).

    Drops directly into vLLM's `Qwen4ExpNGramEmbedding.ngram_embedding` (exposing
    `supports_prefetch = False`, `org_vocab_size`, and `num_embeddings`), mapping
    arbitrary `[..., num_heads]` global n-gram IDs across all `shard_0..shard_{S-1}`
    4-bit INT4 records in `model.frk1` with 1 shared file descriptor and 0 bytes of GPU VRAM.
    """

    supports_prefetch: bool = False

    def __init__(
        self,
        frk1_path: Union[str, Path],
        shards: Sequence[Tuple[int, int, int, int, int]],
        embedding_dim: int,
        group_size: int = 128,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if not shards:
            raise ValueError("FrankShardedHostMmapEmbedding requires at least one shard")
        self.frk1_path = str(frk1_path)
        self.embedding_dim = int(embedding_dim)
        self.group_size = int(group_size)
        self.out_dtype = dtype
        self.num_shards = len(shards)

        self._fh = open(self.frk1_path, "rb")
        self._mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self._shard_views: list[Tuple[np.ndarray, np.ndarray]] = []
        starts: list[int] = []
        ends: list[int] = []
        cursor = 0
        for wp_off, wp_nb, ws_off, ws_nb, n_rows in shards:
            n_r = int(n_rows)
            pv = np.frombuffer(
                self._mm, dtype=np.uint8, count=int(wp_nb), offset=int(wp_off)
            ).reshape(n_r, self.embedding_dim // 2)
            sv = np.frombuffer(
                self._mm, dtype=np.float16, count=int(ws_nb) // 2, offset=int(ws_off)
            ).reshape(n_r, self.embedding_dim // self.group_size)
            self._shard_views.append((pv, sv))
            starts.append(cursor)
            cursor += n_r
            ends.append(cursor)
        self.org_vocab_size = int(cursor)
        self.num_embeddings = int(cursor)
        self._shard_starts = np.asarray(starts, dtype=np.int64)
        self._shard_ends = np.asarray(ends, dtype=np.int64)

    def close(self) -> None:
        if getattr(self, "_mm", None) is not None:
            self._shard_views = []
            self._mm.close()
            self._mm = None
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        orig_shape = input_ids.shape
        out_dev = input_ids.device
        n_total = int(input_ids.numel())
        if n_total == 0:
            return torch.empty((*orig_shape, self.embedding_dim), device=out_dev, dtype=self.out_dtype)

        idx_np = input_ids.detach().to("cpu", dtype=torch.int64).reshape(-1).numpy()
        out_cpu = torch.zeros((n_total, self.embedding_dim), dtype=self.out_dtype)
        valid_mask = (idx_np >= 0) & (idx_np < self.org_vocab_size)
        if not bool(valid_mask.any()):
            return out_cpu.reshape(*orig_shape, self.embedding_dim).to(device=out_dev)

        valid_pos = np.flatnonzero(valid_mask)
        valid_ids = idx_np[valid_pos]
        shard_ids = np.searchsorted(self._shard_ends, valid_ids, side="right")
        local_rows = valid_ids - self._shard_starts[shard_ids]

        # Group queried rows by touched shard (typically <= 16 unique shards per token!)
        for s_idx in np.unique(shard_ids):
            s_i = int(s_idx)
            sel = shard_ids == s_i
            pos_s = valid_pos[sel]
            rows_s = local_rows[sel]
            pv, sv = self._shard_views[s_i]
            p_rows = torch.from_numpy(pv[rows_s].copy())
            s_rows = torch.from_numpy(sv[rows_s].copy())
            sub = INT4Uint4b8Tensor(
                w_packed=p_rows,
                w_scales=s_rows,
                shape=(int(rows_s.shape[0]), self.embedding_dim),
                group_size=self.group_size,
            )
            out_cpu[torch.from_numpy(pos_s)] = dequantize_int4_uint4b8(sub, dtype=self.out_dtype)

        return out_cpu.reshape(*orig_shape, self.embedding_dim).to(
            device=out_dev, non_blocking=(out_dev.type == "cuda")
        )

    def dequantize(self, embeddings: torch.Tensor, output_dtype: torch.dtype) -> torch.Tensor:
        """vLLM `Qwen4ExpPLEEmbedding` contract: rows are already dequantized to float on lookup."""
        return embeddings if embeddings.dtype == output_dtype else embeddings.to(output_dtype)

    def bind_file_shards(self, *args: Any, **kwargs: Any) -> None:
        """vLLM disk-offload hook (no-op: shards are already mmap-bound directly to `model.frk1`)."""
        return None

    def extra_repr(self) -> str:
        return (
            f"num_embeddings={self.num_embeddings}, embedding_dim={self.embedding_dim}, "
            f"shards={self.num_shards}, group_size={self.group_size}, host_mmap=True, gpu_vram_bytes=0"
        )


def _set_module_by_name(root: nn.Module, qualname: str, new_mod: nn.Module) -> None:
    parts = qualname.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    old_mod = getattr(parent, parts[-1], None)
    setattr(parent, parts[-1], new_mod)
    if old_mod is not None and old_mod is not new_mod:
        for m in root.modules():
            for k, v in list(m._modules.items()):
                if v is old_mod:
                    m._modules[k] = new_mod


def _assign_param_with_aliases(root: nn.Module, mod: nn.Module, attr_name: str, new_param: nn.Parameter) -> None:
    old_param = mod._parameters.get(attr_name)
    mod._parameters[attr_name] = new_param
    if old_param is not None and old_param is not new_param:
        for m in root.modules():
            for k, p in list(m._parameters.items()):
                if p is old_param:
                    m._parameters[k] = new_param


def _get_module_by_name(root: nn.Module, qualname: str) -> nn.Module:
    cur = root
    for p in qualname.split("."):
        cur = getattr(cur, p)
    return cur


def _reinit_nonpersistent_meta_buffers(model: nn.Module, device: torch.device) -> None:
    """Re-initialize rotary `inv_freq` and any non-persistent meta buffers on `device`.

    Supports both `transformers 4.x` (`rope_init_fn`, `config.rope_theta`) and
    `transformers 5.x` (`config.rope_parameters`, `compute_default_rope_parameters`,
    `inv_freq` + `original_inv_freq` `nn.Buffer`s) without ever falling back to a
    wrong default `rope_theta=10000.0`.
    """
    for mod in model.modules():
        meta_buf_names = [bname for bname, b in mod._buffers.items() if b is not None and b.is_meta]
        if not meta_buf_names:
            continue

        # 1. Exact reconstruction via module's own `__init__(config)` (handles all HF 4.x & 5.x
        #    RotaryEmbedding variants: default, yarn, llama3, dynamic, mrope, sliding/full, etc.)
        cfg = getattr(mod, "config", None)
        if cfg is not None:
            fresh = None
            for ctor in (
                lambda: type(mod)(config=cfg, device=device),
                lambda: type(mod)(cfg, device=device),
                lambda: type(mod)(config=cfg),
                lambda: type(mod)(cfg),
            ):
                try:
                    fresh = ctor()
                    break
                except Exception:
                    continue
            if fresh is not None:
                for bname in meta_buf_names:
                    fb = fresh._buffers.get(bname, None)
                    if fb is not None and not fb.is_meta:
                        orig_buf = mod._buffers[bname]
                        mod.register_buffer(
                            bname,
                            fb.detach().to(device=device, dtype=orig_buf.dtype).clone(),
                            persistent=(bname not in mod._non_persistent_buffers_set),
                        )
                if hasattr(fresh, "attention_scaling") and hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = fresh.attention_scaling
                if hasattr(fresh, "original_inv_freq") and not isinstance(
                    getattr(mod, "original_inv_freq", None), torch.Tensor
                ):
                    oif = getattr(fresh, "original_inv_freq", None)
                    if isinstance(oif, torch.Tensor) and not oif.is_meta:
                        mod.original_inv_freq = oif.detach().to(device=device).clone()
                del fresh
                # Check if all meta buffers on this module are now resolved
                if not any(b is not None and b.is_meta for b in mod._buffers.values()):
                    continue

        # 2. Explicit HF RotaryEmbedding helper methods (`rope_init_fn` / `compute_default_rope_parameters`)
        rope_fn = getattr(mod, "rope_init_fn", None) or getattr(mod, "compute_default_rope_parameters", None)
        if callable(rope_fn):
            inv_freq = None
            attn_scaling = None
            for call in (
                lambda: rope_fn(cfg, device=device),
                lambda: rope_fn(cfg),
            ):
                try:
                    inv_freq, attn_scaling = call()
                    break
                except Exception:
                    continue
            if isinstance(inv_freq, torch.Tensor) and not inv_freq.is_meta:
                inv_dev = inv_freq.detach().to(device=device)
                if "inv_freq" in mod._buffers:
                    mod.register_buffer("inv_freq", inv_dev.clone(), persistent=False)
                if "original_inv_freq" in mod._buffers:
                    mod.register_buffer("original_inv_freq", inv_dev.clone(), persistent=False)
                elif hasattr(mod, "original_inv_freq"):
                    mod.original_inv_freq = inv_dev.clone()
                if attn_scaling is not None and hasattr(mod, "attention_scaling"):
                    mod.attention_scaling = attn_scaling
                if not any(b is not None and b.is_meta for b in mod._buffers.values()):
                    continue

        # 3. Last-resort fallback: extract exact `rope_theta` from `config.rope_parameters` or `config.rope_theta`
        base_theta = None
        if cfg is not None:
            rp = getattr(cfg, "rope_parameters", None)
            if isinstance(rp, dict):
                if "rope_theta" in rp and rp["rope_theta"] is not None:
                    base_theta = float(rp["rope_theta"])
                else:
                    # Per-layer-type rope_parameters dict (e.g. {"full_attention": {"rope_theta": ...}})
                    for v in rp.values():
                        if isinstance(v, dict) and v.get("rope_theta") is not None:
                            base_theta = float(v["rope_theta"])
                            break
            if base_theta is None and getattr(cfg, "rope_theta", None) is not None:
                base_theta = float(cfg.rope_theta)
        if base_theta is None:
            base_theta = float(getattr(mod, "base", getattr(mod, "rope_theta", 10000.0)))

        for bname, buf in list(mod._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            if bname in ("inv_freq", "original_inv_freq"):
                dim = int(buf.numel()) * 2
                inv_freq = 1.0 / (
                    base_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float32) / float(dim))
                )
                mod.register_buffer(bname, inv_freq.to(dtype=buf.dtype), persistent=False)
            else:
                mod._buffers[bname] = torch.zeros(buf.shape, dtype=buf.dtype, device=device)


def _validate_relative_subfolder(subfolder: Optional[str]) -> Optional[str]:
    if subfolder is None:
        return None
    s = str(subfolder).strip().strip("/")
    if not s:
        return None
    p = Path(s)
    if p.is_absolute() or "\\" in s or "\x00" in s or ".." in p.parts:
        raise ValueError(f"Invalid subfolder {subfolder!r}: must be a clean relative path")
    return s


def _resolve_frank_source_paths(
    model_id_or_dir: Union[str, Path],
    *,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
) -> Tuple[Path, Optional[Path], Optional[Path], Optional[Path], Path]:
    """Resolve `(frk1_path, config_path, params_path, mtp_path, resolved_dir)` from local path or HF Hub repo ID."""
    clean_sub = _validate_relative_subfolder(subfolder)
    mdir = Path(model_id_or_dir)

    if mdir.is_file() and mdir.suffix == ".frk1":
        parent = mdir.parent
        cfg_p = parent / "config.json"
        par_p = parent / "params.json"
        mtp_p = parent / "mtp.safetensors"
        return (
            mdir,
            cfg_p if cfg_p.is_file() else None,
            par_p if par_p.is_file() else None,
            mtp_p if mtp_p.is_file() else None,
            parent,
        )

    if mdir.is_dir():
        mdir_res = mdir.resolve()
        if clean_sub is not None:
            cand_dirs = [mdir / clean_sub]
            if mdir.name == clean_sub:
                cand_dirs.append(mdir)
        else:
            cand_dirs = [mdir, mdir / "nl"]
        chosen_dir: Optional[Path] = None
        for cd in cand_dirs:
            if not cd.resolve().is_relative_to(mdir_res):
                raise ValueError(f"Subfolder {subfolder!r} escapes {mdir}")
            if (cd / "model.frk1").is_file():
                chosen_dir = cd
                break
        if chosen_dir is None:
            raise FileNotFoundError(
                f"FRK1 container not found in {mdir}"
                + (f" (subfolder={clean_sub!r})" if clean_sub else "")
            )
        cfg_p = chosen_dir / "config.json"
        par_p = chosen_dir / "params.json"
        mtp_p = chosen_dir / "mtp.safetensors"
        if not cfg_p.is_file() and not par_p.is_file():
            raise FileNotFoundError(
                f"Neither config.json nor params.json found in {chosen_dir}"
            )
        return (
            chosen_dir / "model.frk1",
            cfg_p if cfg_p.is_file() else None,
            par_p if par_p.is_file() else None,
            mtp_p if mtp_p.is_file() else None,
            chosen_dir,
        )

    # HuggingFace Hub repo ID resolution
    repo_id = str(model_id_or_dir)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise FileNotFoundError(
            f"Local directory {mdir} not found and huggingface_hub is unavailable to fetch {repo_id!r}"
        ) from exc

    cache_str = str(cache_dir) if cache_dir is not None else None
    prefixes = [clean_sub] if clean_sub is not None else ["", "nl"]
    frk1_local: Optional[Path] = None
    resolved_prefix = ""
    last_exc: Optional[Exception] = None
    for pref in prefixes:
        fname = f"{pref}/model.frk1" if pref else "model.frk1"
        try:
            dl = hf_hub_download(
                repo_id=repo_id,
                filename=fname,
                revision=revision or None,
                cache_dir=cache_str,
            )
            frk1_local = Path(dl)
            resolved_prefix = pref
            break
        except Exception as exc:
            last_exc = exc

    if frk1_local is None:
        raise FileNotFoundError(
            f"FRK1 container not found locally at {mdir} or on HF Hub repo {repo_id!r} "
            f"(prefixes={prefixes}, revision={revision or 'main'}): {last_exc}"
        ) from last_exc

    def _try_hub_file(name: str) -> Optional[Path]:
        fname = f"{resolved_prefix}/{name}" if resolved_prefix else name
        try:
            return Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    revision=revision or None,
                    cache_dir=cache_str,
                )
            )
        except Exception:
            return None

    cfg_p = _try_hub_file("config.json")
    par_p = _try_hub_file("params.json")
    _ = _try_hub_file("tekken.json")
    _ = _try_hub_file("frank_manifest.json")
    mtp_p = _try_hub_file("mtp.safetensors")
    if cfg_p is None and par_p is None:
        # Check root config.json / params.json if tier subfolder omitted them
        if resolved_prefix:
            try:
                cfg_p = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename="config.json",
                        revision=revision or None,
                        cache_dir=cache_str,
                    )
                )
            except Exception:
                pass
    if cfg_p is None and par_p is None:
        raise FileNotFoundError(
            f"Neither config.json nor params.json found for HF Hub repo {repo_id!r} "
            f"(subfolder={resolved_prefix or '.'})"
        )
    return (frk1_local, cfg_p, par_p, mtp_p, frk1_local.parent)


def _dequantize_3d_moe_object(
    obj: Any,
    shape_3d: Tuple[int, int, int],
    *,
    dtype: torch.dtype,
    device: torch.device,
    chunk_experts: int = 32,
) -> torch.Tensor:
    """Chunked dequantization of stacked 3D MoE expert weights `[E, N, K]` onto `device`."""
    e_cnt, n_out, k_in = int(shape_3d[0]), int(shape_3d[1]), int(shape_3d[2])
    out = torch.empty((e_cnt, n_out, k_in), device=device, dtype=dtype)
    step = max(1, int(chunk_experts))

    if isinstance(obj, NVFP4Tensor):
        wp = obj.w_packed.view(e_cnt, n_out, obj.w_packed.shape[-1])
        ws = obj.w_scales.view(e_cnt, n_out, obj.w_scales.shape[-1])
        for e0 in range(0, e_cnt, step):
            e1 = min(e_cnt, e0 + step)
            sub = NVFP4Tensor(
                w_packed=wp[e0:e1].reshape((e1 - e0) * n_out, -1),
                w_scales=ws[e0:e1].reshape((e1 - e0) * n_out, -1),
                s_global=obj.s_global,
                shape=((e1 - e0) * n_out, k_in),
                group_size=obj.group_size,
                superblock_size=obj.superblock_size,
            )
            out[e0:e1].copy_(dequantize_nvfp4(sub, dtype=dtype, validate=False).reshape(e1 - e0, n_out, k_in).to(device))
        return out

    if isinstance(obj, MXTensor):
        wp = obj.w_packed.view(e_cnt, n_out, obj.w_packed.shape[-1])
        ws = obj.w_scales.view(e_cnt, n_out, obj.w_scales.shape[-1])
        for e0 in range(0, e_cnt, step):
            e1 = min(e_cnt, e0 + step)
            sub = MXTensor(
                w_packed=wp[e0:e1].reshape((e1 - e0) * n_out, -1),
                w_scales=ws[e0:e1].reshape((e1 - e0) * n_out, -1),
                shape=((e1 - e0) * n_out, k_in),
                rot_seed=obj.rot_seed,
                bits=obj.bits,
                group_size=obj.group_size,
                mode=obj.mode,
            )
            out[e0:e1].copy_(dequantize_mx(sub, dtype=dtype, undo_rotation=True, validate=False).reshape(e1 - e0, n_out, k_in).to(device))
        return out

    if isinstance(obj, ModeCSlabTensor):
        for e0 in range(0, e_cnt, step):
            e1 = min(e_cnt, e0 + step)
            sub = ModeCSlabTensor(
                slab_payload=obj.slab_payload[e0:e1],
                row_scales=obj.row_scales[e0:e1],
                shape=(e1 - e0, n_out, k_in),
                n16=obj.n16,
                magic=obj.magic,
                unpadded_expert_bytes=obj.unpadded_expert_bytes,
                slab_stride_bytes=obj.slab_stride_bytes,
                mode=obj.mode,
            )
            out[e0:e1].copy_(dequantize_mode_c(sub, dtype=dtype).to(device))
        return out

    if isinstance(obj, FRK1TensorRecord):
        storage = obj.extra_meta.get("storage", "raw")
        bmap = {b.name: b.tensor for b in obj.blobs}
        if storage == "fp8_row":
            wf8 = bmap["w_fp8"].view(e_cnt, n_out, k_in)
            wsc = bmap["w_scales"].view(e_cnt, n_out)
            for e0 in range(0, e_cnt, step):
                e1 = min(e_cnt, e0 + step)
                deq = _dequantize_signed_e4m3_rows(
                    wf8[e0:e1].reshape((e1 - e0) * n_out, k_in),
                    wsc[e0:e1].reshape((e1 - e0) * n_out),
                ).to(dtype)
                out[e0:e1].copy_(deq.reshape(e1 - e0, n_out, k_in).to(device))
            return out
        if storage == "fp8_block":
            from .hf_quantize import dequantize_native_fp8_block

            blk = obj.extra_meta.get("block_size", [128, 128])
            deq = dequantize_native_fp8_block(
                bmap["w_fp8"].view(torch.float8_e4m3fn),
                bmap["weight_scale_inv"],
                block_size=(int(blk[0]), int(blk[1])),
                dtype=dtype,
            )
            out.copy_(deq.reshape(e_cnt, n_out, k_in).to(device))
            return out

    raise TypeError(f"Unsupported 3D MoE FRK1 object type: {type(obj).__name__}")


def load_frank_model(
    model_dir: Union[str, Path],
    device: Union[str, torch.device] = "auto",
    dtype: torch.dtype = torch.bfloat16,
    verify_sha256: bool = True,
    use_triton: Optional[bool] = None,
    enable_cuda_graph: bool = False,
    cuda_graph_max_cache_len: int = 2048,
    *,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[Union[str, Path]] = None,
    trust_remote_code: bool = False,
    load_mtp: bool = False,
) -> nn.Module:
    """Stream-load a Frank `.frk1` directory or HF Hub repo into a live CausalLM.

    Zero BF16 full-weight peak spike:
      1. Resolves local directory or HuggingFace Hub repo (`subfolder="nl"`, etc.),
         `config.json` or Mistral-native `params.json` + `model.frk1` + `mtp.safetensors`.
      2. Instantiates the HF or `arch_adapters` skeleton on `meta` device.
      3. Streams tensors one-by-one from `model.frk1` (with streaming SHA-256).
      4. Replaces quantized linears with `FrankLinear` and `lm_head` with `ZipfMCKPLMHead`
         directly on `device`.
      5. Exposes `model.k_proj_biases` and `model.absorbed_manifold_rv` for ManifoldKV.
    """
    from transformers import AutoConfig, AutoModelForCausalLM, PretrainedConfig
    from .arch_adapters import (
        MistralParamsAdapter,
        build_inkling2_loop_skeleton,
        build_mistral5_nano_skeleton,
        is_mistral_params_json,
    )

    frk1_path, cfg_path, params_path, mtp_path, resolved_dir = _resolve_frank_source_paths(
        model_dir,
        subfolder=subfolder,
        revision=revision,
        cache_dir=cache_dir,
    )

    target_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )

    # Read & SHA-256 verify header (streaming payload hash, zero full-file RAM buffer)
    header_obj, payload_start, byte_report = read_frk1_header(frk1_path, verify_sha256=verify_sha256)
    metadata = dict(header_obj.get("metadata", {}))
    tm_meta_by_name: Dict[str, Dict[str, Any]] = {
        str(tm["name"]): dict(tm.get("extra_meta", {})) for tm in header_obj["tensors"]
    }
    engram_mmap_entries: Dict[str, Dict[str, Any]] = {}
    for tm in header_obj["tensors"]:
        em = tm.get("extra_meta", {})
        if em.get("role") == "engram_ple_4bit_mmap" and em.get("host_mmap_eligible"):
            engram_mmap_entries[str(tm["name"])] = tm

    mistral_spec = None
    if params_path is not None:
        raw_params = json.loads(params_path.read_text(encoding="utf-8"))
        if is_mistral_params_json(raw_params):
            mistral_spec = MistralParamsAdapter.parse(raw_params)

    raw_cfg: Dict[str, Any] = {}
    if cfg_path is not None:
        raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        raw_cfg.pop("quantization_config", None)

    model_type = str(raw_cfg.get("model_type") or metadata.get("model_type") or "").lower()
    arch_names = [str(a) for a in (raw_cfg.get("architectures") or [])]

    if mistral_spec is not None or model_type == "nemochonk" or "NemoChonkForConditionalGeneration" in arch_names:
        if mistral_spec is not None:
            hf_config = MistralParamsAdapter.to_pretrained_config(mistral_spec)
            skel_arg: Any = mistral_spec
        else:
            hf_config = PretrainedConfig.from_dict(raw_cfg)
            if "text_config" in raw_cfg and isinstance(raw_cfg["text_config"], dict):
                hf_config.text_config = PretrainedConfig.from_dict(raw_cfg["text_config"])
            skel_arg = raw_cfg
        orig_tie = bool(getattr(hf_config, "tie_word_embeddings", False))
        hf_config.tie_word_embeddings = False
        if hasattr(hf_config, "text_config") and getattr(hf_config, "text_config", None) is not None:
            hf_config.text_config.tie_word_embeddings = False
        with torch.device("meta"):
            model = build_mistral5_nano_skeleton(skel_arg)
    elif model_type == "inkling2_loop" or "Inkling2LoopForConditionalGeneration" in arch_names:
        hf_config = PretrainedConfig.from_dict(raw_cfg)
        if "text_config" in raw_cfg and isinstance(raw_cfg["text_config"], dict):
            hf_config.text_config = PretrainedConfig.from_dict(raw_cfg["text_config"])
        orig_tie = bool(getattr(hf_config, "tie_word_embeddings", False))
        hf_config.tie_word_embeddings = False
        if hasattr(hf_config, "text_config") and getattr(hf_config, "text_config", None) is not None:
            orig_tie = bool(getattr(hf_config.text_config, "tie_word_embeddings", orig_tie))
            hf_config.text_config.tie_word_embeddings = False
        with torch.device("meta"):
            model = build_inkling2_loop_skeleton(hf_config)
    else:
        # Load HF config cleanly without triggering HF's built-in unknown quantization_config error
        if raw_cfg.get("model_type") is not None:
            try:
                hf_config = AutoConfig.for_model(**raw_cfg)
            except Exception:
                hf_config = AutoConfig.from_pretrained(str(resolved_dir), trust_remote_code=trust_remote_code)
        else:
            hf_config = AutoConfig.from_pretrained(str(resolved_dir), trust_remote_code=trust_remote_code)
        # Prevent transformers from trying to tie meta weights before streaming
        orig_tie = bool(getattr(hf_config, "tie_word_embeddings", False))
        hf_config.tie_word_embeddings = False
        if hasattr(hf_config, "text_config") and getattr(hf_config, "text_config", None) is not None:
            orig_tie = bool(getattr(hf_config.text_config, "tie_word_embeddings", orig_tie))
            hf_config.text_config.tie_word_embeddings = False

        with torch.device("meta"):
            try:
                model = AutoModelForCausalLM.from_config(hf_config, torch_dtype=dtype)
            except ValueError:
                from transformers import AutoModel, AutoModelForImageTextToText

                try:
                    model = AutoModelForImageTextToText.from_config(hf_config, torch_dtype=dtype)
                except ValueError:
                    model = AutoModel.from_config(hf_config, torch_dtype=dtype)

    from .compensator import FrankLinearCompensator, FrankNonlinearCompensator

    pending_biases: Dict[str, torch.Tensor] = {}
    pending_compensators: Dict[str, nn.Module] = {}
    k_proj_biases_live: Dict[str, Dict[str, Any]] = {}
    k_bias_meta = dict(metadata.get("k_proj_biases", {}))
    arch_meta = dict(metadata.get("architecture", {}))

    # Mount host-mmap 4-bit Engram / PLE tables directly (0 B RAM read, 0 B GPU VRAM!)
    for tname, tm in engram_mmap_entries.items():
        if not tname.endswith(".weight"):
            continue
        b_by_name = {b["name"]: b for b in tm["blobs"]}
        wp = b_by_name["w_packed"]
        ws = b_by_name["w_scales"]
        mod_name = tname[: -len(".weight")]
        mmap_emb = FrankHostMmapEmbedding(
            frk1_path=frk1_path,
            w_packed_abs_offset=payload_start + int(wp["rel_offset"]),
            w_packed_nbytes=int(wp["nbytes"]),
            w_scales_abs_offset=payload_start + int(ws["rel_offset"]),
            w_scales_nbytes=int(ws["nbytes"]),
            num_embeddings=int(tm["logical_shape"][0]),
            embedding_dim=int(tm["logical_shape"][1]),
            group_size=int(tm["group_size"]),
            dtype=dtype,
        )
        _set_module_by_name(model, mod_name, mmap_emb)

    # Stream remaining tensors one-by-one from model.frk1 directly onto target_device
    for tname, obj in iter_frk1_tensors(
        frk1_path,
        verify_sha256=False,
        reconstruct_typed=True,
        skip_names=engram_mmap_entries.keys(),
    ):
        extra_meta_hdr = tm_meta_by_name.get(tname, {})
        packed_3d = extra_meta_hdr.get("packed_3d_shape")
        is_3d_moe = (
            (isinstance(packed_3d, (list, tuple)) and len(packed_3d) == 3)
            or (isinstance(obj, ModeCSlabTensor) and len(obj.shape) == 3)
        )

        # Stacked 3D MoE experts (e.g. Inkling-2-Mini `*.experts.w13_weight` or Mistral 5 Nano `*.feed_forward.experts.w1.weight`)
        if is_3d_moe and isinstance(
            obj, (NVFP4Tensor, INT4Uint4b8Tensor, MXTensor, ModeCSlabTensor, FRK1TensorRecord)
        ):
            if isinstance(packed_3d, (list, tuple)) and len(packed_3d) == 3:
                shape_3d = (int(packed_3d[0]), int(packed_3d[1]), int(packed_3d[2]))
            else:
                shape_3d = (int(obj.shape[0]), int(obj.shape[1]), int(obj.shape[2]))
            mod_name, _, attr_name = tname.rpartition(".")
            if not mod_name:
                continue
            try:
                mod = _get_module_by_name(model, mod_name)
            except AttributeError:
                continue
            q_3d = FrankQuantizedMoE3D(obj, shape_3d, dtype=dtype).to(target_device)
            _attach_q3d_to_module(model, mod, attr_name, q_3d)
            continue

        # Low-rank residual compensator (`{mod_name}.frank_comp`) -> attach onto FrankLinear
        if isinstance(obj, (FrankLinearCompensator, FrankNonlinearCompensator)):
            mod_name = tname[: -len(".frank_comp")] if tname.endswith(".frank_comp") else tname
            comp_dev = obj.to(device=target_device, dtype=dtype)
            try:
                existing = _get_module_by_name(model, mod_name)
            except AttributeError:
                existing = None
            if isinstance(existing, FrankLinear):
                existing.compensator = comp_dev
            else:
                pending_compensators[mod_name] = comp_dev
            continue

        # Quantized linear or untied embedding weights -> replace nn.Embedding with FrankQuantizedEmbedding
        # or nn.Linear with FrankLinear directly on target_device.
        if isinstance(obj, (NVFP4Tensor, INT4Uint4b8Tensor, MXTensor, ModeCSlabTensor)):
            if not tname.endswith(".weight"):
                continue
            mod_name = tname[: -len(".weight")]
            try:
                existing_mod = _get_module_by_name(model, mod_name)
            except AttributeError:
                continue
            leaf_mod = mod_name.rsplit(".", 1)[-1]
            if isinstance(existing_mod, nn.Embedding) or leaf_mod in (
                "embed_tokens",
                "wte",
                "tok_embeddings",
                "word_embeddings",
                "embed",
            ):
                q_emb = _preserve_embedding_post_ops(
                    existing_mod, FrankQuantizedEmbedding(obj, dtype=dtype).to(target_device), target_device
                )
                _set_module_by_name(model, mod_name, q_emb)
                continue
            bias_t = pending_biases.pop(mod_name, None)
            comp_m = pending_compensators.pop(mod_name, None)
            q_mod = FrankLinear(obj, bias=bias_t, use_triton=use_triton, compensator=comp_m).to(target_device)
            _set_module_by_name(model, mod_name, q_mod)
            continue

        # Zipf-MCKP lm_head -> replace with ZipfMCKPLMHead on target_device
        if isinstance(obj, ZipfMCKPVocab):
            mod_name = tname[: -len(".weight")] if tname.endswith(".weight") else tname
            bias_t = pending_biases.pop(mod_name, None)
            lm_mod = ZipfMCKPLMHead(obj, bias=bias_t, use_triton=use_triton).to(target_device)
            _set_module_by_name(model, mod_name, lm_mod)
            continue

        # FRK1TensorRecord (FP8_row linear OR raw protected norm/bias/router/embed)
        if isinstance(obj, FRK1TensorRecord):
            storage = obj.extra_meta.get("storage", "raw")
            role = obj.extra_meta.get("role", "raw")

            if storage in ("fp8_row", "fp8_block") and tname.endswith(".weight"):
                mod_name = tname[: -len(".weight")]
                try:
                    existing_mod = _get_module_by_name(model, mod_name)
                except AttributeError:
                    continue
                leaf_mod = mod_name.rsplit(".", 1)[-1]
                if isinstance(existing_mod, nn.Embedding) or leaf_mod in (
                    "embed_tokens",
                    "wte",
                    "tok_embeddings",
                    "word_embeddings",
                    "embed",
                ):
                    q_emb = _preserve_embedding_post_ops(
                        existing_mod, FrankQuantizedEmbedding(obj, dtype=dtype).to(target_device), target_device
                    )
                    _set_module_by_name(model, mod_name, q_emb)
                    continue
                bias_t = pending_biases.pop(mod_name, None)
                comp_m = pending_compensators.pop(mod_name, None)
                q_mod = FrankLinear(obj, bias=bias_t, use_triton=use_triton, compensator=comp_m).to(target_device)
                _set_module_by_name(model, mod_name, q_mod)
                continue

            raw_t = obj.blobs[0].tensor
            # Preserve exact FP32 for routers, router biases, attn_res, & k_proj.bias (Law 5), else cast floats to target dtype
            if role in ("fp32_router", "fp32_k_bias", "fp32_spine") or str(role).startswith("fp32_"):
                t_dev = raw_t.to(device=target_device, dtype=torch.float32)
            elif raw_t.is_floating_point():
                t_dev = raw_t.to(device=target_device, dtype=dtype)
            else:
                t_dev = raw_t.to(device=target_device)

            if tname in k_bias_meta:
                entry = dict(k_bias_meta[tname])
                entry["bias_fp32"] = raw_t.to(device=target_device, dtype=torch.float32)
                k_proj_biases_live[tname] = entry

            mod_name, _, attr_name = tname.rpartition(".")
            if not mod_name:
                continue
            try:
                mod = _get_module_by_name(model, mod_name)
            except AttributeError:
                continue

            if attr_name == "bias":
                if isinstance(mod, (FrankLinear, ZipfMCKPLMHead)):
                    mod.set_bias(t_dev)
                elif isinstance(mod, nn.Linear) and mod.weight.is_meta:
                    # Bias arrived before quantized weight — hold until FrankLinear is constructed
                    pending_biases[mod_name] = t_dev
                else:
                    _assign_param_with_aliases(model, mod, "bias", nn.Parameter(t_dev, requires_grad=False))
            elif attr_name == "weight":
                _assign_param_with_aliases(model, mod, "weight", nn.Parameter(t_dev, requires_grad=False))
                leaf_mod = mod_name.rsplit(".", 1)[-1]
                if t_dev.dtype == torch.float32 and dtype != torch.float32 and (
                    "router" in str(role)
                    or type(mod).__name__.endswith(("Router", "Gate"))
                    or leaf_mod in ("gate", "router")
                ):
                    mod.__class__ = _get_fp32_router_class(type(mod))
            else:
                if attr_name in mod._parameters:
                    _assign_param_with_aliases(model, mod, attr_name, nn.Parameter(t_dev, requires_grad=False))
                else:
                    existing_buf = mod._buffers.get(attr_name)
                    # Retroactive guard: older FRK1 files saved integer PLE hash buffers as BF16.
                    # Never overwrite an integer buffer (or known PLE hash buffer) with a float tensor;
                    # _reinit_nonpersistent_meta_buffers reconstructs exact int64 values from config.
                    if t_dev.is_floating_point() and (
                        (existing_buf is not None and not existing_buf.is_floating_point())
                        or attr_name in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")
                    ):
                        continue
                    mod.register_buffer(attr_name, t_dev)

    # Flush any remaining pending biases for unquantized linears (e.g. FP32 routers)
    for mod_name, bias_t in pending_biases.items():
        mod = _get_module_by_name(model, mod_name)
        if isinstance(mod, (FrankLinear, ZipfMCKPLMHead)):
            mod.set_bias(bias_t)
        elif hasattr(mod, "bias"):
            mod.bias = nn.Parameter(bias_t.to(target_device), requires_grad=False)

    # Wire tied embed_tokens directly to lm_head (ZipfMCKPLMHead, FrankLinear FP8, or nn.Linear)
    tied_src = arch_meta.get("tied_embed_tokens_source")
    embed_name = arch_meta.get("embed_tokens_name")
    lm_head_name = arch_meta.get("lm_head_name")
    if tied_src and embed_name and lm_head_name:
        lm_mod = _get_module_by_name(model, lm_head_name)
        existing_emb = None
        try:
            existing_emb = _get_module_by_name(model, embed_name)
        except AttributeError:
            pass
        if isinstance(lm_mod, ZipfMCKPLMHead):
            _set_module_by_name(
                model, embed_name, _preserve_embedding_post_ops(existing_emb, FrankZipfEmbedding(lm_mod, dtype=dtype), target_device)
            )
        elif isinstance(lm_mod, FrankLinear):
            _set_module_by_name(
                model, embed_name, _preserve_embedding_post_ops(existing_emb, FrankLinearEmbedding(lm_mod, dtype=dtype), target_device)
            )
        elif hasattr(lm_mod, "weight") and lm_mod.weight is not None and not lm_mod.weight.is_meta:
            emb_mod = _get_module_by_name(model, embed_name)
            emb_mod.weight = nn.Parameter(lm_mod.weight.detach().to(device=target_device, dtype=dtype), requires_grad=False)

    # Materialize any non-persistent meta buffers (e.g., rotary_emb.inv_freq)
    _reinit_nonpersistent_meta_buffers(model, target_device)

    # Ensure zero remaining meta parameters
    leftover_meta = [n for n, p in model.named_parameters() if p.is_meta]
    if leftover_meta:
        raise RuntimeError(f"Unmaterialized meta parameters after loading {frk1_path}: {leftover_meta[:10]}")

    hf_config.tie_word_embeddings = orig_tie
    model.eval()

    # Expose ManifoldKV & UniSpec co-design contracts on the live model instance
    model.frank_metadata = metadata
    model.frank_byte_report = byte_report
    model.k_proj_biases = k_proj_biases_live
    model.absorbed_manifold_rv = dict(metadata.get("absorbed_manifold_rv", {"enabled": False}))
    model.frank_hot_vocab_ids = list(metadata.get("unispec_hot_vocab_ids", []))
    model.frank_mtp_path = str(mtp_path) if (mtp_path is not None and mtp_path.is_file()) else None
    if load_mtp and mtp_path is not None and mtp_path.is_file():
        from safetensors.torch import load_file as _st_load_file

        model.mtp_state_dict = _st_load_file(str(mtp_path), device=str(target_device))
    if enable_cuda_graph and target_device.type == "cuda":
        enable_cuda_graph_decode(model, max_cache_len=cuda_graph_max_cache_len, dtype=dtype)
    return model


class FrankModel:
    """`AutoModel.from_pretrained`-compatible entry point for local & HF Hub Frank `.frk1` checkpoints."""

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: Union[str, Path],
        *,
        subfolder: Optional[str] = None,
        device: Union[str, torch.device] = "auto",
        device_map: Optional[Union[str, Mapping[str, Any]]] = None,
        dtype: Optional[torch.dtype] = None,
        torch_dtype: Optional[torch.dtype] = None,
        verify_sha256: bool = True,
        use_triton: Optional[bool] = None,
        enable_cuda_graph: bool = False,
        cuda_graph_max_cache_len: int = 2048,
        revision: Optional[str] = None,
        cache_dir: Optional[Union[str, Path]] = None,
        trust_remote_code: bool = False,
        load_mtp: bool = False,
        **kwargs: Any,
    ) -> nn.Module:
        eff_dtype = dtype if dtype is not None else (torch_dtype if torch_dtype is not None else torch.bfloat16)
        if isinstance(eff_dtype, str):
            eff_dtype = getattr(torch, eff_dtype, torch.bfloat16)
        eff_device: Union[str, torch.device] = device
        if eff_device == "auto" and isinstance(device_map, str) and device_map not in ("auto", "balanced", "sequential"):
            eff_device = device_map
        return load_frank_model(
            pretrained_model_name_or_path,
            device=eff_device,
            dtype=eff_dtype,
            verify_sha256=verify_sha256,
            use_triton=use_triton,
            enable_cuda_graph=enable_cuda_graph,
            cuda_graph_max_cache_len=cuda_graph_max_cache_len,
            subfolder=subfolder,
            revision=revision,
            cache_dir=cache_dir,
            trust_remote_code=trust_remote_code,
            load_mtp=load_mtp,
        )


class CUDAGraphDecodeRunner:
    """Zero-overhead CUDA-graph 1-token decode runner backed by HF `StaticCache`.

    Captures the full single-token forward pass (tied/untied embedding -> all
    `FrankLinear` Triton GEMVs + in-place `StaticCache` KV update -> `ZipfMCKPLMHead`)
    into one `torch.cuda.CUDAGraph` with zero host syncs and exact replay parity
    against eager `StaticCache` decode.
    """

    def __init__(
        self,
        model: nn.Module,
        max_cache_len: int = 2048,
        batch_size: int = 1,
        device: Optional[Union[str, torch.device]] = None,
        dtype: Optional[torch.dtype] = None,
        warmup_steps: int = 3,
    ) -> None:
        self.model = model
        self.max_cache_len = int(max_cache_len)
        self.batch_size = int(batch_size)
        self.warmup_steps = max(1, int(warmup_steps))

        if device is None:
            p = next((t for t in list(model.parameters()) + list(model.buffers()) if t is not None and not t.is_meta), None)
            self.device = p.device if p is not None else torch.device("cuda")
        else:
            self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError(f"CUDAGraphDecodeRunner requires a CUDA device, got {self.device}")

        if dtype is None:
            fp = next(
                (t.dtype for t in list(model.parameters()) + list(model.buffers()) if t is not None and t.is_floating_point()),
                torch.bfloat16,
            )
            self.dtype = fp
        else:
            self.dtype = dtype

        # Detect whether model.forward uses HF 5.x `cache=` or legacy `past_key_values=`
        sig_params = inspect.signature(model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in sig_params else "past_key_values"

        self.cache: Any = None
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._static_input_ids: Optional[torch.Tensor] = None
        self._static_position_ids: Optional[torch.Tensor] = None
        self._static_attn_mask: Optional[torch.Tensor] = None
        self._static_logits: Optional[torch.Tensor] = None
        self._cur_pos: int = 0
        self._captured: bool = False

    @property
    def is_captured(self) -> bool:
        return self._captured

    @property
    def cur_pos(self) -> int:
        return self._cur_pos

    def _reset_static_cache_counters(self, zero_kv: bool = False) -> None:
        if self.cache is None:
            return
        for lyr in getattr(self.cache, "layers", ()):
            cl = getattr(lyr, "cumulative_length", None)
            if isinstance(cl, torch.Tensor):
                cl.zero_()
            if zero_kv:
                ks = getattr(lyr, "keys", None)
                vs = getattr(lyr, "values", None)
                if isinstance(ks, torch.Tensor):
                    ks.zero_()
                if isinstance(vs, torch.Tensor):
                    vs.zero_()

    def capture(self) -> "CUDAGraphDecodeRunner":
        """Warmup on a side CUDA stream and capture the 1-token decode CUDA graph."""
        from transformers import StaticCache

        self.model.eval()
        self.cache = StaticCache(config=self.model.config, max_cache_len=self.max_cache_len)
        b = self.batch_size
        dev = self.device

        self._static_input_ids = torch.zeros((b, 1), device=dev, dtype=torch.long)
        self._static_position_ids = torch.zeros((b, 1), device=dev, dtype=torch.long)
        self._static_attn_mask = torch.full((b, 1, 1, self.max_cache_len), float("-inf"), device=dev, dtype=self.dtype)
        self._static_attn_mask[..., 0] = 0.0

        fwd_kwargs = {
            "input_ids": self._static_input_ids,
            "position_ids": self._static_position_ids,
            "attention_mask": self._static_attn_mask,
            self._cache_kwarg: self.cache,
            "use_cache": True,
        }

        with torch.no_grad():
            side_stream = torch.cuda.Stream(device=dev)
            side_stream.wait_stream(torch.cuda.current_stream(dev))
            with torch.cuda.stream(side_stream):
                for _ in range(self.warmup_steps):
                    self._reset_static_cache_counters(zero_kv=False)
                    _ = self.model(**fwd_kwargs)
            torch.cuda.current_stream(dev).wait_stream(side_stream)

            self._reset_static_cache_counters(zero_kv=False)
            self._graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self._graph):
                out = self.model(**fwd_kwargs)
                self._static_logits = out.logits

        self._captured = True
        self.reset()
        return self

    def reset(self) -> None:
        """Reset KV cache tensors, positions, and static attention mask for a fresh sequence."""
        self._reset_static_cache_counters(zero_kv=True)
        self._cur_pos = 0
        if self._static_attn_mask is not None:
            self._static_attn_mask.fill_(float("-inf"))

    def close(self) -> None:
        """Deterministically release the CUDA graph, its private memory pool, and StaticCache."""
        if self._graph is not None:
            try:
                self._graph.reset()
            except Exception:
                pass
            self._graph = None
        self._static_logits = None
        self._static_input_ids = None
        self._static_position_ids = None
        self._static_attn_mask = None
        self.cache = None
        self._captured = False
        self._cur_pos = 0
        if getattr(self.model, "cuda_graph_runner", None) is self:
            self.model.cuda_graph_runner = None

    def __enter__(self) -> "CUDAGraphDecodeRunner":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def prefill(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Prefill (or append a multi-token chunk) into the runner's `StaticCache`."""
        if not self._captured:
            self.capture()
        inp = input_ids if input_ids.device == self.device else input_ids.to(self.device)
        seq_len = int(inp.shape[1])
        if self._cur_pos + seq_len >= self.max_cache_len:
            self.reset()
        pos_ids = torch.arange(
            self._cur_pos, self._cur_pos + seq_len, device=self.device, dtype=torch.long
        ).unsqueeze(0).expand(int(inp.shape[0]), -1)
        kwargs: Dict[str, Any] = {
            "input_ids": inp,
            "position_ids": pos_ids,
            self._cache_kwarg: self.cache,
            "use_cache": True,
        }
        with torch.no_grad():
            out = self.model(**kwargs)
        self._cur_pos += seq_len
        assert self._static_attn_mask is not None
        self._static_attn_mask[..., : self._cur_pos] = 0.0
        return out.logits

    def step(self, token_id: torch.Tensor) -> torch.Tensor:
        """Execute ONE CUDA-graphed 1-token decode step (zero host syncs!) and return [B, 1, V] logits."""
        if not self._captured or self._graph is None:
            self.capture()
        pos = self._cur_pos
        if pos >= self.max_cache_len:
            raise ValueError(
                f"CUDAGraphDecodeRunner cache full: cur_pos={pos} >= max_cache_len={self.max_cache_len}"
            )
        assert self._static_input_ids is not None
        assert self._static_position_ids is not None
        assert self._static_attn_mask is not None
        assert self._static_logits is not None

        self._static_input_ids.copy_(token_id)
        self._static_position_ids.fill_(pos)
        self._static_attn_mask[..., pos] = 0.0
        self._graph.replay()
        self._cur_pos = pos + 1
        return self._static_logits

    def decode_tokens(
        self,
        start_token: torch.Tensor,
        num_steps: int,
    ) -> Tuple[torch.Tensor, float]:
        """Run `num_steps` greedy autoregressive CUDA-graphed decode steps; return (tokens, tok_s)."""
        if not self._captured:
            self.capture()
        next_tok = start_token if start_token.device == self.device else start_token.to(self.device)
        if next_tok.ndim == 1:
            next_tok = next_tok.unsqueeze(-1)
        generated = torch.empty((self.batch_size, int(num_steps)), device=self.device, dtype=torch.long)

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            for i in range(int(num_steps)):
                logits = self.step(next_tok)
                next_tok = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                generated[:, i] = next_tok.squeeze(-1)
        torch.cuda.synchronize(self.device)
        dt = max(1e-6, time.perf_counter() - t0)
        return generated, float(num_steps) / dt


def enable_cuda_graph_decode(
    model: nn.Module,
    max_cache_len: int = 2048,
    batch_size: int = 1,
    dtype: Optional[torch.dtype] = None,
    warmup_steps: int = 3,
) -> CUDAGraphDecodeRunner:
    """Capture and attach a `CUDAGraphDecodeRunner` onto `model.cuda_graph_runner`."""
    runner = CUDAGraphDecodeRunner(
        model,
        max_cache_len=max_cache_len,
        batch_size=batch_size,
        dtype=dtype,
        warmup_steps=warmup_steps,
    ).capture()
    model.cuda_graph_runner = runner
    return runner
