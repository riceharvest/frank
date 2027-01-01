"""vLLM Out-of-Tree Quantization Plugin for Frank (`--quantization frank`).

Registers `FrankQuantizationConfig` with stock vLLM via the `vllm.general_plugins`
entry point (no vLLM fork or source patch required):

    frank-serve ./my-model-frk1 --profile agent-parallel-longctx
    # -> vllm serve ./my-model-frk1 --quantization frank --load-format frank --kv-cache-dtype manifold_4b_s4d2b ...

Design matches `manifold_kv/plugin.py`:
  - Graceful no-op when `vllm` is not installed (importing or calling `register()`
    never raises `ModuleNotFoundError`).
  - Enforces Law 5 (routers / GDN / k_proj.bias / lm_head protection) and Law 6
    (bit-consistent M=1..16 speculative verify via `spec_verify_linear`).
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
import importlib.util
import logging
import os
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .calibrate import classify_layer_protection
from .kernels import (
    _deterministic_rowwise_gemv_fp32,
    fast_block_u32_triton,
    fast_fp8_row_gemm,
    fast_fp8_row_gemv,
    fast_int4_gemm,
    fast_int4_gemv,
    fast_mode_c_gemv,
    fast_mode_c_moe,
    fast_mxfp4_gemm,
    fast_mxfp4_gemv,
    fast_mxfp6_gemm,
    fast_mxfp6_gemv,
    fast_nvfp4_gemm,
    fast_nvfp4_gemv,
    fast_pinned_embed_lookup,
    fast_zipf_embed_lookup,
    spec_verify_linear,
    triton_available,
)
from .laws import FrankMode, assert_finite_weight
from .mode_c import ModeCSlabTensor, dequantize_mode_c, pad_to_4kib, quantize_mode_c
from .mode_m import MXTensor, apply_block_u32, dequantize_mx, quantize_mxfp4, quantize_mxfp6
from .mode_n import (
    INT4Uint4b8Tensor,
    NVFP4Tensor,
    decode_ue4m3,
    dequantize_int4_uint4b8,
    dequantize_nvfp4,
    quantize_int4_uint4b8,
    quantize_nvfp4,
)
from .zipf_mckp import ZipfMCKPVocab, _dequantize_signed_e4m3_rows, _quantize_signed_e4m3_rows

_LOG = logging.getLogger("frank.vllm")

INSTALL_HINT = (
    "vLLM is not installed, so '--quantization frank' was not registered. "
    "Install vLLM to serve Frank models with `frank-serve`."
)


def have_vllm() -> bool:
    """True if vLLM is importable in the current environment (without importing it)."""
    try:
        return importlib.util.find_spec("vllm") is not None
    except (ImportError, ValueError):
        return False


# Resolve real vLLM base classes when available, else lightweight stubs so this module
# remains importable and unit-testable without vLLM installed.
_VLLM_QUANT_BASE: Any = object
_VLLM_LINEAR_METHOD_BASE: Any = object
_VLLM_UNQUANTIZED_LINEAR_METHOD: Any = None
_VLLM_LINEAR_BASE: Any = nn.Linear
_VLLM_SET_WEIGHT_ATTRS: Any = None
_VLLM_BASE_MODEL_LOADER: Any = object
_VLLM_REGISTER_MODEL_LOADER: Any = None
_VLLM_ROUTED_EXPERTS: Any = ()
_VLLM_FUSED_MOE_METHOD_BASE: Any = object
_VLLM_UNQUANTIZED_FUSED_MOE_METHOD: Any = None
_VLLM_PARALLEL_LM_HEAD: Any = ()
_VLLM_QUANTIZE_METHOD_BASE: Any = object
_VLLM_UNQUANTIZED_EMBEDDING_METHOD: Any = None
_HAVE_VLLM_RUNTIME = False

if have_vllm():
    try:
        from vllm.model_executor.layers.linear import (
            LinearBase as _RealLinearBase,
            LinearMethodBase as _RealLinearMethodBase,
            UnquantizedLinearMethod as _RealUnquantizedLinearMethod,
        )
        from vllm.model_executor.layers.quantization.base_config import (
            QuantizationConfig as _RealQuantConfig,
        )
        from vllm.model_executor.utils import set_weight_attrs as _real_set_weight_attrs

        _VLLM_QUANT_BASE = _RealQuantConfig
        _VLLM_LINEAR_METHOD_BASE = _RealLinearMethodBase
        _VLLM_UNQUANTIZED_LINEAR_METHOD = _RealUnquantizedLinearMethod
        _VLLM_LINEAR_BASE = _RealLinearBase
        _VLLM_SET_WEIGHT_ATTRS = _real_set_weight_attrs
        _HAVE_VLLM_RUNTIME = True
        try:
            from vllm.model_executor.layers.fused_moe import (
                FusedMoEMethodBase as _RealFusedMoEMethodBase,
                UnquantizedFusedMoEMethod as _RealUnquantizedFusedMoEMethod,
            )
            from vllm.model_executor.layers.fused_moe.routed_experts import (
                RoutedExperts as _RealRoutedExperts,
            )

            _VLLM_ROUTED_EXPERTS = _RealRoutedExperts
            _VLLM_FUSED_MOE_METHOD_BASE = _RealFusedMoEMethodBase
            _VLLM_UNQUANTIZED_FUSED_MOE_METHOD = _RealUnquantizedFusedMoEMethod
        except Exception:  # pragma: no cover
            pass
        try:
            from vllm.model_executor.layers.quantization.base_config import (
                QuantizeMethodBase as _RealQuantizeMethodBase,
            )
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                ParallelLMHead as _RealParallelLMHead,
                UnquantizedEmbeddingMethod as _RealUnquantizedEmbeddingMethod,
            )

            _VLLM_QUANTIZE_METHOD_BASE = _RealQuantizeMethodBase
            _VLLM_PARALLEL_LM_HEAD = _RealParallelLMHead
            _VLLM_UNQUANTIZED_EMBEDDING_METHOD = _RealUnquantizedEmbeddingMethod
        except Exception:  # pragma: no cover
            pass
        try:
            from vllm.model_executor.model_loader import (
                register_model_loader as _real_register_model_loader,
            )
            from vllm.model_executor.model_loader.base_loader import (
                BaseModelLoader as _RealBaseModelLoader,
            )

            _VLLM_BASE_MODEL_LOADER = _RealBaseModelLoader
            _VLLM_REGISTER_MODEL_LOADER = _real_register_model_loader
        except Exception:  # pragma: no cover
            pass
    except Exception as exc:  # pragma: no cover
        _LOG.debug("Frank: vLLM runtime import deferred/unavailable (%s)", exc)


def _parse_mode(mode_val: Any) -> FrankMode:
    if isinstance(mode_val, FrankMode):
        return mode_val
    s = str(mode_val or "MODE_N_NVFP4").strip().upper()
    aliases = {
        "FP8": FrankMode.FP8_BLK128,
        "FP8_ROW": FrankMode.FP8_BLK128,
        "FP8_BLK128": FrankMode.FP8_BLK128,
        "NVFP4": FrankMode.MODE_N_NVFP4,
        "MODE_N_NVFP4": FrankMode.MODE_N_NVFP4,
        "INT4": FrankMode.MODE_N_INT4_G128,
        "INT4_UINT4B8": FrankMode.MODE_N_INT4_G128,
        "MODE_N_INT4_G128": FrankMode.MODE_N_INT4_G128,
        "MXFP4": FrankMode.MODE_M_MXFP4_H32,
        "MODE_M_MXFP4_H32": FrankMode.MODE_M_MXFP4_H32,
        "MXFP6": FrankMode.MODE_M_MXFP6_H32,
        "MODE_M_MXFP6_H32": FrankMode.MODE_M_MXFP6_H32,
        "MODE_C": FrankMode.MODE_C_SLAB,
        "MODE_C_SLAB": FrankMode.MODE_C_SLAB,
        "TRELLIS": FrankMode.MODE_C_SLAB,
    }
    return aliases.get(s, FrankMode.MODE_N_NVFP4)


_VLLM_ATTN_LEAVES = frozenset({
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "qkv_proj",
    "output_gate_proj",
    "c_attn",
    "query",
    "key",
    "value",
    "wq",
    "wk",
    "wv",
    "wo",
    "wq_du",
    "wk_dv",
    "wv_dv",
    "wo_ud",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
    "rel_logits_proj",
    "qkvr",
})


def _is_vllm_attention_prefix(prefix: str) -> bool:
    leaf = prefix.lower().rsplit(".", 1)[-1]
    return leaf in _VLLM_ATTN_LEAVES


def _get_vllm_version_str() -> str:
    if not _HAVE_VLLM_RUNTIME:
        return "not installed"
    try:
        import vllm

        return str(getattr(vllm, "__version__", "unknown"))
    except Exception:
        return "unknown"


def validate_vllm_arch_support(
    model_ref_or_config: Any,
    *,
    supported_archs: Optional[Sequence[str]] = None,
    header_metadata: Optional[Mapping[str, Any]] = None,
) -> None:
    """Validate whether installed stock vLLM supports serving `model_ref_or_config`.

    Raises an actionable `NotImplementedError` pointing directly to `xe-serve` and
    `transformers` (`FrankModel.from_pretrained` / `load_frank_model`) when the
    checkpoint's architecture or special operators (e.g. `nemochonk` GDP/DSA/3-stream
    `wide_residual`, or `inkling2_loop` 3x looped core / `attn_res` on stock vLLM
    without native support) are unsupported by the installed vLLM runtime.
    """
    from pathlib import Path
    import json

    model_type = ""
    architectures: List[str] = []
    model_hint = "<model_dir_or_repo>"

    if isinstance(model_ref_or_config, (str, Path)):
        p = Path(model_ref_or_config)
        model_hint = str(model_ref_or_config)
        if p.is_file() and p.suffix == ".frk1":
            p = p.parent
        if p.is_dir():
            for cand_dir in (p, p / "nl"):
                if (cand_dir / "params.json").is_file():
                    from .arch_adapters import is_mistral_params_dir

                    if is_mistral_params_dir(cand_dir):
                        model_type = "nemochonk"
                        architectures = ["NemoChonkForConditionalGeneration"]
                        break
                if (cand_dir / "config.json").is_file():
                    try:
                        cfg_d = json.loads((cand_dir / "config.json").read_text(encoding="utf-8"))
                        model_type = str(cfg_d.get("model_type", "")).lower()
                        architectures = [str(a) for a in (cfg_d.get("architectures") or [])]
                        break
                    except Exception:
                        pass
    elif isinstance(model_ref_or_config, Mapping):
        model_type = str(model_ref_or_config.get("model_type", "")).lower()
        architectures = [str(a) for a in (model_ref_or_config.get("architectures") or [])]
    else:
        model_hint = str(getattr(model_ref_or_config, "model", model_hint))
        hf_cfg = getattr(model_ref_or_config, "hf_config", None) or model_ref_or_config
        model_type = str(getattr(hf_cfg, "model_type", "") or "").lower()
        archs_attr = getattr(hf_cfg, "architectures", None)
        if isinstance(archs_attr, (list, tuple)):
            architectures = [str(a) for a in archs_attr]
        if not model_type and not architectures and isinstance(model_hint, str):
            hp = Path(model_hint)
            if hp.is_dir():
                return validate_vllm_arch_support(
                    hp, supported_archs=supported_archs, header_metadata=header_metadata
                )

    if not model_type and header_metadata:
        model_type = str(header_metadata.get("model_type", "") or "").lower()
    if not architectures:
        if model_type in ("nemochonk", "nemochonk_text"):
            architectures = ["NemoChonkForConditionalGeneration"]
        elif model_type in ("inkling2_loop", "inkling2"):
            architectures = ["Inkling2LoopForConditionalGeneration"]

    if supported_archs is None:
        if not _HAVE_VLLM_RUNTIME:
            return
        try:
            from vllm.model_executor.models import ModelRegistry

            reg_archs = set(ModelRegistry.get_supported_archs())
        except Exception:
            return
    else:
        reg_archs = set(str(a) for a in supported_archs)

    if architectures and not any(a in reg_archs for a in architectures):
        vllm_ver = _get_vllm_version_str()
        arch_str = ", ".join(architectures)
        raise NotImplementedError(
            f"Architecture [{arch_str}] (model_type={model_type or 'unknown'!r}) is not supported by "
            f"your installed stock vLLM ({vllm_ver}). "
            f"Use `xe-serve` (`frank serve {model_hint} --backend xe-serve`) or the `transformers` "
            f"PyTorch fallback (`from frank import FrankModel; model = FrankModel.from_pretrained({model_hint!r})`)."
        )

    if model_type in ("nemochonk", "nemochonk_text") and "NemoChonkForConditionalGeneration" not in reg_archs:
        vllm_ver = _get_vllm_version_str()
        raise NotImplementedError(
            f"Mistral 5 Nano / NemoChonk (`nemochonk`, GDP + DSA + 3-stream wide_residual + squared_relu MoE) "
            f"is not supported by installed stock vLLM ({vllm_ver}). "
            f"Serve via `xe-serve` (`frank serve {model_hint} --backend xe-serve`) or load with "
            f"`transformers` (`from frank import FrankModel; FrankModel.from_pretrained({model_hint!r})`)."
        )


def _dequant_fp8_row_nosync(w_fp8: torch.Tensor, w_scales: torch.Tensor) -> torch.Tensor:
    sign = torch.where((w_fp8 & 0x80) != 0, -1.0, 1.0)
    mag = decode_ue4m3(w_fp8 & 0x7F, validate=False)
    return sign * mag * w_scales.to(torch.float32).unsqueeze(-1)


def _frank_linear_impl(
    x: torch.Tensor,
    w_packed: torch.Tensor,
    w_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    mode_int: int,
    out_features: int,
    in_features: int,
    s_global: float,
    group_size: int,
    rot_seed: int,
    mx_bits: int,
    use_triton: bool,
) -> torch.Tensor:
    """Opaque eager implementation for `frank::linear` (zero host syncs, Law 6 exact M=1..16)."""
    is_2d = x.ndim == 2
    x2d = x if is_2d else x.reshape(-1, in_features)
    m = x2d.shape[0]

    # Fast CUDA Triton path for ALL M >= 1:
    # - For FP16/BF16 activations: unified Tensor-Core tiled GEMM across M=1..16 (BLOCK_M=16 ->
    #   Law 6 exact 0.0 max_abs_diff between M=1 and M=2..16 + up to 10x faster at B=8/16!) and
    #   M=17..64+ (BLOCK_M=32/64 -> zero HBM dequant materialization, full CUDA-graph safety!).
    # - For FP32 activations (unit tests): M<=16 uses FP32-accumulated GEMV (exact <1e-4 vs CPU
    #   FP32 + Law 6 0.0), M>16 uses tiled GEMM.
    if use_triton and w_packed.is_cuda:
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        use_tc = (m > 16) or (x2d.dtype in (torch.bfloat16, torch.float16))
        if use_tc:
            if mode_int == 0:  # FP8_BLK128 (fp8_row)
                y = fast_fp8_row_gemm(x2d, w_packed, w_scales, out_features, in_features, bias=bias)
            elif mode_int == 1:  # MODE_N_NVFP4
                y = fast_nvfp4_gemm(x2d, w_packed, w_scales, s_global, out_features, in_features, bias=bias)
            elif mode_int == 2:  # MODE_N_INT4_G128
                y = fast_int4_gemm(x2d, w_packed, w_scales, group_size, out_features, in_features, bias=bias)
            elif mode_int == 3:  # MODE_M_MXFP4_H32
                y = fast_mxfp4_gemm(x2d, w_packed, w_scales, rot_seed, out_features, in_features, bias=bias)
            else:  # MODE_M_MXFP6_H32
                y = fast_mxfp6_gemm(x2d, w_packed, w_scales, rot_seed, out_features, in_features, bias=bias)
        else:
            if mode_int == 0:  # FP8_BLK128 (fp8_row)
                y = fast_fp8_row_gemv(x2d, w_packed, w_scales, out_features, in_features, bias=bias)
            elif mode_int == 1:  # MODE_N_NVFP4
                y = fast_nvfp4_gemv(x2d, w_packed, w_scales, s_global, out_features, in_features, bias=bias)
            elif mode_int == 2:  # MODE_N_INT4_G128
                y = fast_int4_gemv(x2d, w_packed, w_scales, group_size, out_features, in_features, bias=bias)
            elif mode_int == 3:  # MODE_M_MXFP4_H32
                y = fast_mxfp4_gemv(x2d, w_packed, w_scales, rot_seed, out_features, in_features, bias=bias)
            else:  # MODE_M_MXFP6_H32
                y = fast_mxfp6_gemv(x2d, w_packed, w_scales, rot_seed, out_features, in_features, bias=bias)
        return y if is_2d else y.reshape(*x.shape[:-1], out_features)

    # Law 6 CPU / non-Triton verify path for M=1..16
    if m <= 16:
        if mode_int == 0:  # FP8_BLK128 (fp8_row) CPU / fallback
            w_f = _dequant_fp8_row_nosync(w_packed, w_scales).to(device=x2d.device)
            y = _deterministic_rowwise_gemv_fp32(x2d, w_f)
            if bias is not None:
                y = y + bias.to(device=x2d.device, dtype=torch.float32)
            return (y if is_2d else y.reshape(*x.shape[:-1], out_features)).to(x.dtype)

        shape = (out_features, in_features)
        if mode_int == 1:
            qt: Any = NVFP4Tensor(w_packed=w_packed, w_scales=w_scales, s_global=s_global, shape=shape, group_size=group_size)
        elif mode_int == 2:
            qt = INT4Uint4b8Tensor(w_packed=w_packed, w_scales=w_scales, shape=shape, group_size=group_size)
        else:
            qt = MXTensor(
                w_packed=w_packed,
                w_scales=w_scales,
                shape=shape,
                rot_seed=rot_seed,
                bits=mx_bits,
                group_size=group_size,
                mode=FrankMode(mode_int),
            )
        return spec_verify_linear(x, qt, bias=bias, validate_inputs=False)

    # CPU / non-Triton M > 16 fallback
    shape = (out_features, in_features)
    if mode_int == 0:
        w_f = _dequant_fp8_row_nosync(w_packed, w_scales).to(device=x2d.device, dtype=x.dtype)
        y = F.linear(x2d, w_f, bias.to(x.dtype) if bias is not None else None)
    elif mode_int in (3, 4):
        qt_mx = MXTensor(
            w_packed=w_packed,
            w_scales=w_scales,
            shape=shape,
            rot_seed=rot_seed,
            bits=mx_bits,
            group_size=group_size,
            mode=FrankMode(mode_int),
        )
        x_rot = apply_block_u32(x2d.to(torch.float32), rot_seed=rot_seed).to(x.dtype)
        w_rot = dequantize_mx(qt_mx, dtype=x.dtype, undo_rotation=False, validate=False)
        y = F.linear(x_rot, w_rot, bias.to(x.dtype) if bias is not None else None)
    elif mode_int == 1:
        qt_nv = NVFP4Tensor(w_packed=w_packed, w_scales=w_scales, s_global=s_global, shape=shape, group_size=group_size)
        w_f = dequantize_nvfp4(qt_nv, dtype=x.dtype, validate=False)
        y = F.linear(x2d, w_f, bias.to(x.dtype) if bias is not None else None)
    else:
        qt_i4 = INT4Uint4b8Tensor(w_packed=w_packed, w_scales=w_scales, shape=shape, group_size=group_size)
        w_f = dequantize_int4_uint4b8(qt_i4, dtype=x.dtype)
        y = F.linear(x2d, w_f, bias.to(x.dtype) if bias is not None else None)
    return (y if is_2d else y.reshape(*x.shape[:-1], out_features)).to(x.dtype)


if hasattr(torch.library, "custom_op") and not hasattr(getattr(torch.ops, "frank", None), "linear"):

    @torch.library.custom_op("frank::linear", mutates_args=())
    def _frank_linear_custom_op(
        x: torch.Tensor,
        w_packed: torch.Tensor,
        w_scales: torch.Tensor,
        bias: Optional[torch.Tensor],
        mode_int: int,
        out_features: int,
        in_features: int,
        s_global: float,
        group_size: int,
        rot_seed: int,
        mx_bits: int,
        use_triton: bool,
    ) -> torch.Tensor:
        return _frank_linear_impl(
            x,
            w_packed,
            w_scales,
            bias,
            mode_int,
            out_features,
            in_features,
            s_global,
            group_size,
            rot_seed,
            mx_bits,
            use_triton,
        )

    @_frank_linear_custom_op.register_fake
    def _frank_linear_custom_op_fake(
        x: torch.Tensor,
        w_packed: torch.Tensor,
        w_scales: torch.Tensor,
        bias: Optional[torch.Tensor],
        mode_int: int,
        out_features: int,
        in_features: int,
        s_global: float,
        group_size: int,
        rot_seed: int,
        mx_bits: int,
        use_triton: bool,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], out_features))


_MARLIN_WORKSPACE_CACHE: Dict[int, torch.Tensor] = {}
_MARLIN_IMPORTS_CACHE: Optional[Tuple[Any, Any, Any, Any, Any]] = None
_MARLIN_IMPORTS_CHECKED: bool = False


def _get_vllm_marlin_modules() -> Optional[Tuple[Any, Any, Any, Any, Any]]:
    """Lazily import stock vLLM Marlin PTX helpers if available."""
    global _MARLIN_IMPORTS_CACHE, _MARLIN_IMPORTS_CHECKED
    if _MARLIN_IMPORTS_CHECKED:
        return _MARLIN_IMPORTS_CACHE
    _MARLIN_IMPORTS_CHECKED = True
    if not _HAVE_VLLM_RUNTIME:
        return None
    try:
        from vllm.model_executor.layers.quantization.utils import (
            marlin_utils as _mu,
            marlin_utils_fp4 as _mfp4,
            marlin_utils_fp8 as _mfp8,
        )
        from vllm.scalar_type import scalar_types as _st
        import vllm._custom_ops as _ops

        if hasattr(_ops, "gptq_marlin_repack") and hasattr(torch.ops.vllm, "marlin_gemm"):
            _MARLIN_IMPORTS_CACHE = (_mu, _mfp4, _mfp8, _st, _ops)
    except Exception as exc:  # pragma: no cover
        _LOG.debug("Frank: vLLM Marlin PTX helpers unavailable (%s)", exc)
        _MARLIN_IMPORTS_CACHE = None
    return _MARLIN_IMPORTS_CACHE


def _get_marlin_workspace(device: torch.device) -> torch.Tensor:
    idx = int(device.index or 0)
    ws = _MARLIN_WORKSPACE_CACHE.get(idx)
    if ws is None or ws.device != device:
        mods = _get_vllm_marlin_modules()
        assert mods is not None
        mu = mods[0]
        ws = mu.marlin_make_workspace_new(device)
        _MARLIN_WORKSPACE_CACHE[idx] = ws
    return ws


def _marlin_enabled_for_device(device: torch.device) -> bool:
    if os.environ.get("VLLM_FRANK_MARLIN", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if _get_vllm_marlin_modules() is None:
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


def _maybe_repack_layer_for_marlin(layer: nn.Module, dev: torch.device, act_dtype: torch.dtype) -> bool:
    """Repack Frank packed weights into vLLM CUDA Marlin PTX layout at load time (0 B extra VRAM).

    Supports:
      - MODE_N_NVFP4 (G=16, float4_e2m1f): 2.3-2.6x faster than Triton on sm_80..sm_90
      - MODE_N_INT4_G128 (G in {32,64,128}, uint4b8): 1.3-1.5x faster (~100% HBM BW)
      - MODE_M_MXFP4_H32 (G=32, float4_e2m1f + UE8M0): 1.9-2.0x faster (+ Triton H32)
      - FP8_BLK128 (fp8_row, float8_e4m3fn): 1.03-1.10x faster
    """
    if act_dtype not in (torch.bfloat16, torch.float16):
        return False
    if not _marlin_enabled_for_device(dev):
        return False
    mods = _get_vllm_marlin_modules()
    if mods is None:
        return False
    mu, mfp4, mfp8, _st, ops = mods

    mode_int = int(getattr(layer, "_frank_mode_int", -1))
    if mode_int not in (0, 1, 2, 3):  # FP8_row, NVFP4, INT4, MXFP4
        return False
    n = int(layer._frank_out_features)
    k = int(layer._frank_in_features)
    gs = int(layer._frank_group_size)
    if k < 64 or n < 64:
        return False
    if mode_int == 2 and gs not in (32, 64, 128):
        return False

    w_packed = layer.frank_w_packed
    w_scales = layer.frank_w_scales
    try:
        if mode_int == 1:  # MODE_N_NVFP4 (G=16)
            pn, pk = mu.marlin_padded_nk(n, k, 16)
            qw = mu.marlin_pad_qweight(w_packed.view(torch.int32).T.contiguous(), n, k, pn, pk)
            mq = ops.gptq_marlin_repack(b_q_weight=qw, size_k=pk, size_n=pn, num_bits=4)
            sc = w_scales.view(torch.float8_e4m3fn).T.contiguous().to(act_dtype)
            sc = mu.marlin_pad_scales(sc, n, k, pn, pk, 16)
            sc = mu.marlin_permute_scales(s=sc, size_k=pk, size_n=pn, group_size=16)
            sc, sf = mfp4.nvfp4_marlin_process_scales(sc, a_dtype=act_dtype)
            gs_t = mfp4.nvfp4_marlin_process_global_scale(
                torch.tensor([float(layer._frank_s_global)], device=dev, dtype=torch.float32),
                act_dtype,
            ) / sf
            global_scale_buf: Optional[torch.Tensor] = gs_t.contiguous()
        elif mode_int == 2:  # MODE_N_INT4_G128 (uint4b8, G in {32,64,128})
            pn, pk = mu.marlin_padded_nk(n, k, gs)
            qw = mu.marlin_pad_qweight(w_packed.view(torch.int32).T.contiguous(), n, k, pn, pk)
            mq = ops.gptq_marlin_repack(b_q_weight=qw, size_k=pk, size_n=pn, num_bits=4)
            sc = w_scales.T.contiguous().to(act_dtype)
            sc = mu.marlin_pad_scales(sc, n, k, pn, pk, gs)
            sc = mu.marlin_permute_scales(s=sc, size_k=pk, size_n=pn, group_size=gs)
            global_scale_buf = None
        elif mode_int == 3:  # MODE_M_MXFP4_H32 (G=32, UE8M0)
            pn, pk = mu.marlin_padded_nk(n, k, 32)
            qw = mu.marlin_pad_qweight(w_packed.view(torch.int32).T.contiguous(), n, k, pn, pk)
            mq = ops.gptq_marlin_repack(b_q_weight=qw, size_k=pk, size_n=pn, num_bits=4)
            sc = w_scales.T.contiguous().view(torch.float8_e8m0fnu).to(act_dtype)
            sc = mu.marlin_pad_scales(sc, n, k, pn, pk, 32)
            sc = mu.marlin_permute_scales(s=sc, size_k=pk, size_n=pn, group_size=32)
            sc = mfp4.mxfp4_marlin_process_scales(sc)
            global_scale_buf = None
        else:  # mode_int == 0: FP8_BLK128 (fp8_row)
            pn, pk = mu.marlin_padded_nk(n, k, -1)
            q8 = mfp8.pack_fp8_to_int32(w_packed.view(torch.float8_e4m3fn).T.contiguous(), size_k_first=True)
            q8 = mu.marlin_pad_qweight(q8, n, k, pn, pk)
            mq = ops.gptq_marlin_repack(b_q_weight=q8, size_k=pk, size_n=pn, num_bits=8)
            sc = w_scales.view(1, n).to(act_dtype)
            sc = mu.marlin_pad_scales(sc, n, k, pn, pk, -1)
            sc = mu.marlin_permute_scales(s=sc, size_k=pk, size_n=pn, group_size=-1)
            sc = mfp8.fp8_fused_exponent_bias_into_scales(sc)
            global_scale_buf = None

        # Pre-allocate shared device workspace outside CUDA graph capture
        _get_marlin_workspace(dev)

        layer.register_buffer("frank_marlin_qweight", mq.contiguous())
        layer.register_buffer("frank_marlin_scales", sc.contiguous())
        if global_scale_buf is not None:
            layer.register_buffer("frank_marlin_global_scale", global_scale_buf)
        else:
            layer.register_buffer("frank_marlin_global_scale", None)
        layer._frank_marlin_padded_n = int(pn)
        layer._frank_marlin_padded_k = int(pk)
        layer._frank_marlin_dtype = act_dtype
        layer._frank_use_marlin = True

        # Immediately release raw Frank buffers so total VRAM stays identical (0 B overhead)
        if "frank_w_packed" in layer._buffers:
            del layer._buffers["frank_w_packed"]
        if "frank_w_scales" in layer._buffers:
            del layer._buffers["frank_w_scales"]
        return True
    except Exception as exc:  # pragma: no cover
        _LOG.debug("Frank: Marlin repack fallback to Triton for %s (%s)", getattr(layer, "_frank_shape", None), exc)
        return False


def _frank_marlin_linear_impl(
    x: torch.Tensor,
    marlin_qweight: torch.Tensor,
    marlin_scales: torch.Tensor,
    marlin_global_scale: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    comp_a: Optional[torch.Tensor],
    comp_b: Optional[torch.Tensor],
    mode_int: int,
    out_features: int,
    in_features: int,
    padded_n: int,
    padded_k: int,
    rot_seed: int,
) -> torch.Tensor:
    """Opaque eager implementation for `frank::marlin_linear` (vLLM Marlin PTX + optional SVD comp)."""
    mods = _get_vllm_marlin_modules()
    assert mods is not None
    mu, mfp4, mfp8, st, _ = mods

    orig_dtype = x.dtype
    is_2d = x.ndim == 2
    x2d = x if is_2d else x.reshape(-1, in_features)
    target_dtype = marlin_scales.dtype if marlin_scales.dtype in (torch.bfloat16, torch.float16) else (
        orig_dtype if orig_dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    )
    x_act = x2d if x2d.dtype == target_dtype else x2d.to(target_dtype)
    if not x_act.is_contiguous():
        x_act = x_act.contiguous()

    m = int(x_act.shape[0])
    ws = _get_marlin_workspace(marlin_qweight.device)
    # Enforce Law 6 bit-consistent M=1..16 verify (use_atomic_add=False, use_fp32_reduce=True)
    use_atomic = False if m <= 16 else mu.should_use_atomic_add_reduce(
        m=m, n=padded_n, k=padded_k, device=x_act.device, dtype=x_act.dtype
    )

    if mode_int == 1:  # MODE_N_NVFP4
        x_in = mu.marlin_pad_dim(x_act, in_features, padded_k) if in_features != padded_k else x_act
        y = torch.ops.vllm.marlin_gemm(
            a=x_in,
            b_q_weight=marlin_qweight,
            b_bias=None,
            b_scales=marlin_scales,
            global_scale=marlin_global_scale,
            b_zeros=None,
            workspace=ws,
            b_q_type_id=st.float4_e2m1f.id,
            size_m=m,
            size_n=padded_n,
            size_k=padded_k,
            use_atomic_add=use_atomic,
            use_fp32_reduce=True,
        )
        if out_features != padded_n:
            y = mu.marlin_unpad_output(y, out_features, padded_n)
    elif mode_int == 2:  # MODE_N_INT4_G128 (uint4b8)
        x_in = mu.marlin_pad_dim(x_act, in_features, padded_k) if in_features != padded_k else x_act
        y = torch.ops.vllm.marlin_gemm(
            a=x_in,
            b_q_weight=marlin_qweight,
            b_bias=None,
            b_scales=marlin_scales,
            global_scale=None,
            b_zeros=None,
            workspace=ws,
            b_q_type_id=st.uint4b8.id,
            size_m=m,
            size_n=padded_n,
            size_k=padded_k,
            use_atomic_add=use_atomic,
            use_fp32_reduce=True,
        )
        if out_features != padded_n:
            y = mu.marlin_unpad_output(y, out_features, padded_n)
    elif mode_int == 3:  # MODE_M_MXFP4_H32
        x_rot = fast_block_u32_triton(x_act, rot_seed).to(target_dtype) if rot_seed != 0 else x_act
        x_in = mu.marlin_pad_dim(x_rot, in_features, padded_k) if in_features != padded_k else x_rot
        y = torch.ops.vllm.marlin_gemm(
            a=x_in,
            b_q_weight=marlin_qweight,
            b_bias=None,
            b_scales=marlin_scales,
            global_scale=None,
            b_zeros=None,
            workspace=ws,
            b_q_type_id=st.float4_e2m1f.id,
            size_m=m,
            size_n=padded_n,
            size_k=padded_k,
            use_atomic_add=use_atomic,
            use_fp32_reduce=True,
        )
        if out_features != padded_n:
            y = mu.marlin_unpad_output(y, out_features, padded_n)
    else:  # mode_int == 0: FP8_BLK128 (fp8_row)
        x_in = mu.marlin_pad_dim(x_act, in_features, padded_k) if in_features != padded_k else x_act
        y = torch.ops.vllm.marlin_gemm(
            a=x_in,
            b_q_weight=marlin_qweight,
            b_bias=None,
            b_scales=marlin_scales,
            global_scale=None,
            b_zeros=None,
            workspace=ws,
            b_q_type_id=st.float8_e4m3fn.id,
            size_m=m,
            size_n=padded_n,
            size_k=padded_k,
            use_atomic_add=use_atomic,
            use_fp32_reduce=True,
        )
        if out_features != padded_n:
            y = mu.marlin_unpad_output(y, out_features, padded_n)

    if comp_a is not None and comp_b is not None:
        x_c = x_act if x_act.dtype == comp_a.dtype else x_act.to(comp_a.dtype)
        y_c = F.linear(F.linear(x_c, comp_a), comp_b)
        y = y + (y_c if y_c.dtype == y.dtype else y_c.to(y.dtype))

    if bias is not None:
        y = y + (bias if bias.dtype == y.dtype else bias.to(y.dtype))

    if y.dtype != orig_dtype:
        y = y.to(orig_dtype)
    return y if is_2d else y.reshape(*x.shape[:-1], out_features)


if hasattr(torch.library, "custom_op") and not hasattr(getattr(torch.ops, "frank", None), "marlin_linear"):

    @torch.library.custom_op("frank::marlin_linear", mutates_args=())
    def _frank_marlin_linear_custom_op(
        x: torch.Tensor,
        marlin_qweight: torch.Tensor,
        marlin_scales: torch.Tensor,
        marlin_global_scale: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        comp_a: Optional[torch.Tensor],
        comp_b: Optional[torch.Tensor],
        mode_int: int,
        out_features: int,
        in_features: int,
        padded_n: int,
        padded_k: int,
        rot_seed: int,
    ) -> torch.Tensor:
        return _frank_marlin_linear_impl(
            x,
            marlin_qweight,
            marlin_scales,
            marlin_global_scale,
            bias,
            comp_a,
            comp_b,
            mode_int,
            out_features,
            in_features,
            padded_n,
            padded_k,
            rot_seed,
        )

    @_frank_marlin_linear_custom_op.register_fake
    def _frank_marlin_linear_custom_op_fake(
        x: torch.Tensor,
        marlin_qweight: torch.Tensor,
        marlin_scales: torch.Tensor,
        marlin_global_scale: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        comp_a: Optional[torch.Tensor],
        comp_b: Optional[torch.Tensor],
        mode_int: int,
        out_features: int,
        in_features: int,
        padded_n: int,
        padded_k: int,
        rot_seed: int,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], out_features))


# =============================================================================
# Stage 2: Shared Reusable GPU Scratch Pool & Pinned-Host Offload Primitives
# =============================================================================


class _FrankScratchPool:
    """Single reusable flat GPU uint8 scratch buffer per CUDA device (256-byte aligned views).

    Used by `FRANK_CPU_OFFLOAD_LAYERS` and `FrankMoECache` so offloaded layers and
    cold MoE experts consume 0 bytes of permanent per-layer VRAM and trigger zero
    per-step `cudaMalloc` allocations.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._buf: Optional[torch.Tensor] = None

    @property
    def capacity_bytes(self) -> int:
        return 0 if self._buf is None else int(self._buf.numel())

    def _ensure(self, nbytes: int) -> torch.Tensor:
        if self._buf is None or self._buf.numel() < nbytes:
            alloc = max(256, ((int(nbytes) + 4095) // 4096) * 4096)
            self._buf = torch.empty((alloc,), device=self.device, dtype=torch.uint8)
        return self._buf

    def stage_tensors(self, cpu_tensors: Sequence[Optional[torch.Tensor]]) -> List[Optional[torch.Tensor]]:
        """Copy a group of pinned CPU tensors into aligned non-overlapping views of the shared GPU buffer."""
        offsets: List[Tuple[int, int]] = []
        cursor = 0
        for t in cpu_tensors:
            if t is None:
                offsets.append((0, 0))
                continue
            nb = int(t.numel() * t.element_size())
            aligned_off = ((cursor + 255) // 256) * 256
            offsets.append((aligned_off, nb))
            cursor = aligned_off + nb
        buf = self._ensure(cursor) if cursor > 0 else None
        staged: List[Optional[torch.Tensor]] = []
        for t, (off, nb) in zip(cpu_tensors, offsets):
            if t is None:
                staged.append(None)
                continue
            if nb == 0:
                staged.append(torch.empty(t.shape, device=self.device, dtype=t.dtype))
                continue
            assert buf is not None
            view = buf[off : off + nb].view(t.dtype).view(t.shape)
            view.copy_(t, non_blocking=(t.device.type == "cpu" and t.is_pinned()))
            staged.append(view)
        return staged

    def allocate_views(self, specs: Sequence[Tuple[Tuple[int, ...], torch.dtype]]) -> List[torch.Tensor]:
        """Allocate aligned non-overlapping uninitialized GPU views in the shared scratch buffer."""
        offsets: List[Tuple[int, int]] = []
        cursor = 0
        for shape, dt in specs:
            numel = 1
            for d in shape:
                numel *= int(d)
            elem_sz = torch.empty((), dtype=dt).element_size()
            nb = numel * elem_sz
            aligned_off = ((cursor + 255) // 256) * 256
            offsets.append((aligned_off, nb))
            cursor = aligned_off + nb
        buf = self._ensure(cursor) if cursor > 0 else None
        views: List[torch.Tensor] = []
        for (shape, dt), (off, nb) in zip(specs, offsets):
            if nb == 0:
                views.append(torch.empty(shape, device=self.device, dtype=dt))
            else:
                assert buf is not None
                views.append(buf[off : off + nb].view(dt).view(shape))
        return views

    def release(self) -> None:
        self._buf = None


_SCRATCH_POOLS: Dict[int, _FrankScratchPool] = {}


def _get_scratch_pool(device: torch.device) -> _FrankScratchPool:
    idx = int(device.index or 0)
    pool = _SCRATCH_POOLS.get(idx)
    if pool is None or pool.device != device:
        pool = _FrankScratchPool(device)
        _SCRATCH_POOLS[idx] = pool
    return pool


def release_frank_scratch_buffers() -> None:
    """Free all reusable GPU staging scratch buffers (useful in tests / memory accounting)."""
    for pool in _SCRATCH_POOLS.values():
        pool.release()
    _SCRATCH_POOLS.clear()


def _to_pinned_cpu(t: torch.Tensor) -> torch.Tensor:
    cpu_t = t.detach().to(device="cpu").contiguous()
    if torch.cuda.is_available() and cpu_t.numel() > 0:
        try:
            cpu_t = cpu_t.pin_memory()
        except Exception:
            pass
    return cpu_t


class _PinnedCPUStore(nn.Module):
    """`nn.Module` container whose registered buffers stay pinned in host RAM across `.to("cuda")` and `.to_empty()`."""

    def __init__(self, tensors: Mapping[str, Optional[torch.Tensor]] = ()) -> None:  # type: ignore[assignment]
        super().__init__()
        self._keys: List[str] = []
        if isinstance(tensors, Mapping):
            for name, val in tensors.items():
                if val is None:
                    self.register_buffer(name, None)
                else:
                    self.register_buffer(name, _to_pinned_cpu(val))
                self._keys.append(name)

    def _apply(self, fn, recurse: bool = True):
        # Strictly refuse device moves (`.to("cuda")`, `.to_empty(device="cuda")`) so pinned
        # host-RAM weights NEVER leak into GPU VRAM!
        return self

    def cpu_bytes(self) -> int:
        total = 0
        for b in self._buffers.values():
            if b is not None:
                total += int(b.numel() * b.element_size())
        return total

    def gpu_bytes(self) -> int:
        total = 0
        for b in self._buffers.values():
            if b is not None and b.is_cuda:
                total += int(b.numel() * b.element_size())
        return total


class FrankCPUOffloadState(_PinnedCPUStore):
    """Pinned-host-RAM storage for an offloaded `FrankLinearMethod` layer (0 B permanent GPU VRAM)."""

    def __init__(self, buffers: Dict[str, Optional[torch.Tensor]], use_marlin: bool) -> None:
        super().__init__(buffers)
        self.use_marlin = bool(use_marlin)


_LAYER_IDX_RE = re.compile(r"(?:^|\.)(?:layers|h|blocks)\.(\d+)(?:\.|$)")


def extract_layer_index(prefix: str) -> Optional[int]:
    """Extract transformer layer index from a module prefix (e.g. `model.layers.39.mlp.down_proj` -> 39)."""
    m = _LAYER_IDX_RE.search(prefix or "")
    return int(m.group(1)) if m is not None else None


def parse_cpu_offload_layers(
    spec: Optional[str],
    num_layers: Optional[int] = None,
) -> Tuple[bool, Set[int]]:
    """Parse `FRANK_CPU_OFFLOAD_LAYERS` into `(offload_all, layer_indices_set)`.

    Supported formats:
      - `""`, `"0"`, `"false"`, `"none"`, `"off"` -> `(False, set())`
      - `"all"`, `"true"` -> `(True, set())`
      - Integer `N > 0` -> last `N` layers `[max(0, num_layers - N), num_layers)` when `num_layers` known
      - Float `0 < f < 1` -> last `round(f * num_layers)` layers when `num_layers` known
      - Explicit list / ranges: `"0,2,10-15"`, `"20:52"` -> exact layer index set
    """
    if spec is None:
        return False, set()
    s = str(spec).strip().lower()
    if not s or s in ("0", "false", "no", "none", "off"):
        return False, set()
    if s in ("all", "true"):
        return True, set()

    # Check explicit comma-separated indices / ranges (e.g. "0,2,10-15" or "20:52")
    if "," in s or "-" in s or ":" in s:
        indices: Set[int] = set()
        for part in s.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                a_s, b_s = part.split("-", 1)
                a, b = int(a_s.strip()), int(b_s.strip())
                indices.update(range(min(a, b), max(a, b) + 1))
            elif ":" in part:
                a_s, b_s = part.split(":", 1)
                a = int(a_s.strip()) if a_s.strip() else 0
                b = int(b_s.strip()) if b_s.strip() else (int(num_layers) if num_layers is not None else a)
                indices.update(range(a, b))
            else:
                indices.add(int(part))
        return False, indices

    # Pure integer count `N` (last N layers) or fractional float `0 < f < 1`
    try:
        if "." in s:
            frac = float(s)
            if frac <= 0.0:
                return False, set()
            if frac >= 1.0:
                return True, set()
            if num_layers is not None and num_layers > 0:
                cnt = max(1, min(int(num_layers), int(round(frac * num_layers))))
                return False, set(range(int(num_layers) - cnt, int(num_layers)))
            return False, set()
        cnt_i = int(s)
        if cnt_i <= 0:
            return False, set()
        if num_layers is not None and num_layers > 0:
            cnt_i = min(int(num_layers), cnt_i)
            return False, set(range(int(num_layers) - cnt_i, int(num_layers)))
        return False, set()
    except ValueError:
        return False, set()


def _should_offload_layer_prefix(
    prefix: str,
    spec: Optional[str],
    num_layers: Optional[int] = None,
) -> bool:
    offload_all, idx_set = parse_cpu_offload_layers(spec, num_layers=num_layers)
    if offload_all:
        return True
    if not idx_set:
        return False
    li = extract_layer_index(prefix)
    return li is not None and li in idx_set


def offload_frank_linear_to_cpu(layer: nn.Module) -> bool:
    """Move a FrankLinearMethod layer's packed buffers + compensators into pinned host RAM (0 B permanent GPU VRAM).

    Safe against subsequent `.to("cuda")` and `.to_empty(device="cuda")` calls!
    """
    if not getattr(layer, "_frank_qtensor", None):
        return False
    use_marlin = bool(getattr(layer, "_frank_use_marlin", False))
    buf_names = (
        ("frank_marlin_qweight", "frank_marlin_scales", "frank_marlin_global_scale", "frank_comp_a", "frank_comp_b")
        if use_marlin
        else ("frank_w_packed", "frank_w_scales", "frank_comp_a", "frank_comp_b")
    )
    existing_state = getattr(layer, "_frank_cpu_offload", None)
    collected: Dict[str, Optional[torch.Tensor]] = {}
    for bn in buf_names:
        val = layer._buffers.get(bn, None)
        if val is None and isinstance(existing_state, FrankCPUOffloadState):
            val = existing_state._buffers.get(bn, None)
        collected[bn] = val
        if bn in layer._buffers:
            del layer._buffers[bn]
    layer._frank_cpu_offload = FrankCPUOffloadState(collected, use_marlin=use_marlin)
    layer._frank_cpu_offloaded = True
    return True


# =============================================================================
# Stage 2: CUDA-Graph-Safe Mode-C 0x3600 Dense & 3D MoE Custom Ops
# =============================================================================


def _frank_mode_c_linear_impl(
    x: torch.Tensor,
    slab_payload: torch.Tensor,
    row_scales: torch.Tensor,
    bias: Optional[torch.Tensor],
    n16: int,
    out_features: int,
    in_features: int,
    unpadded_bytes: int,
    use_triton: bool,
) -> torch.Tensor:
    """Opaque eager implementation for `frank::mode_c_linear` (zero host syncs, CUDA-graph safe)."""
    is_2d = x.ndim == 2
    x2d = x if is_2d else x.reshape(-1, in_features)
    m = int(x2d.shape[0])
    if m == 0:
        return x.new_empty((*x.shape[:-1], out_features))

    if use_triton and slab_payload.is_cuda and x2d.is_cuda:
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        y = fast_mode_c_gemv(
            x2d,
            slab_payload,
            row_scales,
            int(n16),
            int(out_features),
            int(in_features),
            bias=bias,
        )
        return y if is_2d else y.reshape(*x.shape[:-1], out_features)

    # Exact CPU / non-Triton fallback
    stride_b = int(slab_payload.shape[-1])
    slab_2d = slab_payload if slab_payload.ndim == 2 else slab_payload.unsqueeze(0)
    scales_2d = row_scales if row_scales.ndim == 2 else row_scales.unsqueeze(0)
    mc = ModeCSlabTensor(
        slab_payload=slab_2d,
        row_scales=scales_2d,
        shape=(int(out_features), int(in_features)),
        n16=int(n16),
        unpadded_expert_bytes=int(unpadded_bytes),
        slab_stride_bytes=stride_b,
    )
    w_f = dequantize_mode_c(mc, dtype=torch.float32).to(device=x2d.device)
    if m <= 16:
        y = _deterministic_rowwise_gemv_fp32(x2d, w_f)
        if bias is not None:
            y = y + bias.to(device=x2d.device, dtype=torch.float32)
    else:
        y = F.linear(
            x2d.to(torch.float32),
            w_f,
            bias.to(device=x2d.device, dtype=torch.float32) if bias is not None else None,
        )
    return (y if is_2d else y.reshape(*x.shape[:-1], out_features)).to(x.dtype)


if hasattr(torch.library, "custom_op") and not hasattr(getattr(torch.ops, "frank", None), "mode_c_linear"):

    @torch.library.custom_op("frank::mode_c_linear", mutates_args=())
    def _frank_mode_c_linear_custom_op(
        x: torch.Tensor,
        slab_payload: torch.Tensor,
        row_scales: torch.Tensor,
        bias: Optional[torch.Tensor],
        n16: int,
        out_features: int,
        in_features: int,
        unpadded_bytes: int,
        use_triton: bool,
    ) -> torch.Tensor:
        return _frank_mode_c_linear_impl(
            x,
            slab_payload,
            row_scales,
            bias,
            n16,
            out_features,
            in_features,
            unpadded_bytes,
            use_triton,
        )

    @_frank_mode_c_linear_custom_op.register_fake
    def _frank_mode_c_linear_custom_op_fake(
        x: torch.Tensor,
        slab_payload: torch.Tensor,
        row_scales: torch.Tensor,
        bias: Optional[torch.Tensor],
        n16: int,
        out_features: int,
        in_features: int,
        unpadded_bytes: int,
        use_triton: bool,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], out_features))


def _apply_expert_map_safe(
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
) -> torch.Tensor:
    """Bounds-checked `expert_map` lookup: negative or `>= len(expert_map)` IDs map to `-1` (never wrap/OOB)."""
    ids_l = topk_ids.to(torch.long)
    if expert_map is None:
        return ids_l
    emap_len = int(expert_map.numel())
    if emap_len == 0:
        return torch.full_like(ids_l, -1)
    in_b = (ids_l >= 0) & (ids_l < emap_len)
    mapped = expert_map[ids_l.clamp(0, emap_len - 1)].to(torch.long)
    return torch.where(in_b, mapped, torch.full_like(mapped, -1))


def _resolve_num_layers_hint(quant_config: Optional["FrankQuantizationConfig"]) -> Optional[int]:
    """Resolve model `num_layers` from `FrankQuantizationConfig` or active vLLM `VllmConfig`."""
    if quant_config is not None:
        nl = getattr(quant_config, "num_layers", None)
        if nl is not None and int(nl) > 0:
            return int(nl)
    if _HAVE_VLLM_RUNTIME:
        try:
            from vllm.config import get_current_vllm_config

            vcfg = get_current_vllm_config()
            mcfg = getattr(vcfg, "model_config", None)
            if mcfg is not None:
                for attr in ("hf_text_config", "hf_config"):
                    hfc = getattr(mcfg, attr, None)
                    if hfc is not None:
                        nl = getattr(hfc, "num_hidden_layers", None) or getattr(hfc, "num_layers", None)
                        if nl is not None and int(nl) > 0:
                            return int(nl)
        except Exception:
            pass
    return None


def _frank_mode_c_moe_impl(
    x: torch.Tensor,
    w13_slab: torch.Tensor,
    w13_scales: torch.Tensor,
    w2_slab: torch.Tensor,
    w2_scales: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: Optional[torch.Tensor],
    n16_13: int,
    n16_2: int,
    unpad_13: int,
    unpad_2: int,
    inter_size: int,
    hidden_size: int,
    apply_router_weight_on_input: bool,
    use_triton: bool,
) -> torch.Tensor:
    """Opaque eager implementation for `frank::mode_c_moe` (CUDA-graph-safe Triton on GPU, exact CPU fallback)."""
    m = int(x.shape[0])
    if m == 0:
        return torch.empty_like(x)

    if use_triton and x.is_cuda and w13_slab.is_cuda and w2_slab.is_cuda:
        return fast_mode_c_moe(
            x,
            w13_slab,
            w13_scales,
            w2_slab,
            w2_scales,
            topk_weights,
            topk_ids,
            int(n16_13),
            int(n16_2),
            int(inter_size),
            int(hidden_size),
            apply_router_weight_on_input=bool(apply_router_weight_on_input),
            expert_map=expert_map,
        )

    # Exact CPU / non-Triton fallback (only runs when CUDA/Triton unavailable)
    e_cnt = int(w13_slab.shape[0])
    top_k = int(topk_ids.shape[1])
    mapped_ids = _apply_expert_map_safe(topk_ids, expert_map)
    valid_mask = (mapped_ids >= 0) & (mapped_ids < e_cnt)
    valid_ids = mapped_ids[valid_mask]
    if valid_ids.numel() == 0:
        return torch.zeros_like(x)
    unique_e = torch.unique(valid_ids)
    u_cnt = int(unique_e.numel())
    sub13 = ModeCSlabTensor(
        slab_payload=w13_slab.index_select(0, unique_e),
        row_scales=w13_scales.index_select(0, unique_e),
        shape=(u_cnt, 2 * int(inter_size), int(hidden_size)),
        n16=int(n16_13),
        unpadded_expert_bytes=int(unpad_13),
        slab_stride_bytes=int(w13_slab.shape[1]),
    )
    sub2 = ModeCSlabTensor(
        slab_payload=w2_slab.index_select(0, unique_e),
        row_scales=w2_scales.index_select(0, unique_e),
        shape=(u_cnt, int(hidden_size), int(inter_size)),
        n16=int(n16_2),
        unpadded_expert_bytes=int(unpad_2),
        slab_stride_bytes=int(w2_slab.shape[1]),
    )
    w13_u = dequantize_mode_c(sub13, dtype=torch.float32).to(device=x.device)
    w2_u = dequantize_mode_c(sub2, dtype=torch.float32).to(device=x.device)
    uid_to_pos = {int(e.item()): idx for idx, e in enumerate(unique_e)}
    out = torch.zeros((m, int(hidden_size)), device=x.device, dtype=torch.float32)
    xf = x.to(torch.float32)
    tw_f = topk_weights.to(torch.float32)
    for t in range(m):
        for s in range(top_k):
            eid = int(mapped_ids[t, s].item())
            pos = uid_to_pos.get(eid)
            if pos is None:
                continue
            xt = xf[t : t + 1]
            rw = tw_f[t, s]
            if apply_router_weight_on_input:
                xt = xt * rw
            gu = F.linear(xt, w13_u[pos])
            g_p, u_p = gu.chunk(2, dim=-1)
            act = F.silu(g_p) * u_p
            ye = F.linear(act, w2_u[pos])
            out[t : t + 1] += ye if apply_router_weight_on_input else (ye * rw)
    return out.to(x.dtype)


if hasattr(torch.library, "custom_op") and not hasattr(getattr(torch.ops, "frank", None), "mode_c_moe"):

    @torch.library.custom_op("frank::mode_c_moe", mutates_args=())
    def _frank_mode_c_moe_custom_op(
        x: torch.Tensor,
        w13_slab: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_slab: torch.Tensor,
        w2_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: Optional[torch.Tensor],
        n16_13: int,
        n16_2: int,
        unpad_13: int,
        unpad_2: int,
        inter_size: int,
        hidden_size: int,
        apply_router_weight_on_input: bool,
        use_triton: bool,
    ) -> torch.Tensor:
        return _frank_mode_c_moe_impl(
            x,
            w13_slab,
            w13_scales,
            w2_slab,
            w2_scales,
            topk_weights,
            topk_ids,
            expert_map,
            n16_13,
            n16_2,
            unpad_13,
            unpad_2,
            inter_size,
            hidden_size,
            apply_router_weight_on_input,
            use_triton,
        )

    @_frank_mode_c_moe_custom_op.register_fake
    def _frank_mode_c_moe_custom_op_fake(
        x: torch.Tensor,
        w13_slab: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_slab: torch.Tensor,
        w2_scales: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: Optional[torch.Tensor],
        n16_13: int,
        n16_2: int,
        unpad_13: int,
        unpad_2: int,
        inter_size: int,
        hidden_size: int,
        apply_router_weight_on_input: bool,
        use_triton: bool,
    ) -> torch.Tensor:
        return x.new_empty(x.shape)


# =============================================================================
# Stage 2: Native Compressed Zipf-MCKP `lm_head` (Zero BF16 Vocab Dequant!)
# =============================================================================


def _frank_zipf_lm_head_impl(
    x: torch.Tensor,
    perm: torch.Tensor,
    tier0_weight: Optional[torch.Tensor],
    tier0_scales: Optional[torch.Tensor],
    tier1_packed: Optional[torch.Tensor],
    tier1_scales: Optional[torch.Tensor],
    tier2_slab: Optional[torch.Tensor],
    tier2_scales: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    vocab_size: int,
    out_vocab_size: int,
    hidden_size: int,
    n0: int,
    n1: int,
    n2: int,
    tier0_is_bf16: bool,
    tier1_kind: int,
    tier1_s_global: float,
    tier1_group_size: int,
    tier2_n16: int,
    tier2_unpadded_bytes: int,
    use_triton: bool,
) -> torch.Tensor:
    """Native compressed multi-tier Zipf-MCKP `lm_head` matmul + fused `perm` scatter (CUDA-graph safe)."""
    is_2d = x.ndim == 2
    x2d = x if is_2d else x.reshape(-1, hidden_size)
    m = int(x2d.shape[0])
    if m == 0:
        return x.new_empty((*x.shape[:-1], out_vocab_size))

    perm_t0 = perm[:n0]
    perm_t1 = perm[n0 : n0 + n1]
    perm_t2 = perm[n0 + n1 : n0 + n1 + n2]

    if use_triton and x2d.is_cuda and perm.is_cuda:
        if not x2d.is_contiguous():
            x2d = x2d.contiguous()
        out = torch.empty((m, out_vocab_size), device=x2d.device, dtype=x2d.dtype)
        if out_vocab_size > vocab_size:
            out[:, vocab_size:].zero_()
        use_tc = x2d.dtype in (torch.bfloat16, torch.float16)

        if n0 > 0 and tier0_weight is not None:
            if tier0_is_bf16:
                y0 = F.linear(x2d.to(tier0_weight.dtype), tier0_weight).to(x2d.dtype)
                if bias is not None:
                    y0 = y0 + bias.index_select(0, perm_t0.to(torch.long)).to(x2d.dtype)
                out.index_copy_(1, perm_t0.to(torch.long), y0)
            else:
                assert tier0_scales is not None
                if use_tc:
                    fast_fp8_row_gemm(
                        x2d, tier0_weight, tier0_scales, n0, hidden_size,
                        bias=bias, out=out, dest_idx=perm_t0,
                    )
                else:
                    fast_fp8_row_gemv(
                        x2d, tier0_weight, tier0_scales, n0, hidden_size,
                        bias=bias, out=out, dest_idx=perm_t0,
                    )

        if n1 > 0 and tier1_packed is not None and tier1_scales is not None:
            if tier1_kind == 1:  # NVFP4
                if use_tc:
                    fast_nvfp4_gemm(
                        x2d, tier1_packed, tier1_scales, float(tier1_s_global), n1, hidden_size,
                        bias=bias, out=out, dest_idx=perm_t1,
                    )
                else:
                    fast_nvfp4_gemv(
                        x2d, tier1_packed, tier1_scales, float(tier1_s_global), n1, hidden_size,
                        bias=bias, out=out, dest_idx=perm_t1,
                    )
            elif tier1_kind == 2:  # INT4 uint4b8
                if use_tc:
                    fast_int4_gemm(
                        x2d, tier1_packed, tier1_scales, int(tier1_group_size), n1, hidden_size,
                        bias=bias, out=out, dest_idx=perm_t1,
                    )
                else:
                    fast_int4_gemv(
                        x2d, tier1_packed, tier1_scales, int(tier1_group_size), n1, hidden_size,
                        bias=bias, out=out, dest_idx=perm_t1,
                    )

        if n2 > 0 and tier2_slab is not None and tier2_scales is not None:
            fast_mode_c_gemv(
                x2d, tier2_slab, tier2_scales, int(tier2_n16), n2, hidden_size,
                bias=bias, out=out, dest_idx=perm_t2,
            )

        return out if is_2d else out.reshape(*x.shape[:-1], out_vocab_size)

    # Exact CPU / non-Triton fallback
    out_f = torch.zeros((m, out_vocab_size), device=x2d.device, dtype=torch.float32)
    xf = x2d.to(torch.float32)
    if n0 > 0 and tier0_weight is not None:
        if tier0_is_bf16:
            w0 = tier0_weight.to(device=x2d.device, dtype=torch.float32)
        else:
            assert tier0_scales is not None
            w0 = _dequant_fp8_row_nosync(tier0_weight, tier0_scales).to(device=x2d.device)
        y0 = F.linear(xf, w0)
        out_f.index_copy_(1, perm_t0.to(device=x2d.device, dtype=torch.long), y0)
    if n1 > 0 and tier1_packed is not None and tier1_scales is not None:
        if tier1_kind == 1:
            qt1: Any = NVFP4Tensor(
                w_packed=tier1_packed, w_scales=tier1_scales, s_global=float(tier1_s_global),
                shape=(n1, hidden_size), group_size=int(tier1_group_size),
            )
            w1 = dequantize_nvfp4(qt1, dtype=torch.float32, validate=False).to(device=x2d.device)
        else:
            qt1 = INT4Uint4b8Tensor(
                w_packed=tier1_packed, w_scales=tier1_scales,
                shape=(n1, hidden_size), group_size=int(tier1_group_size),
            )
            w1 = dequantize_int4_uint4b8(qt1, dtype=torch.float32).to(device=x2d.device)
        y1 = F.linear(xf, w1)
        out_f.index_copy_(1, perm_t1.to(device=x2d.device, dtype=torch.long), y1)
    if n2 > 0 and tier2_slab is not None and tier2_scales is not None:
        mc2 = ModeCSlabTensor(
            slab_payload=tier2_slab if tier2_slab.ndim == 2 else tier2_slab.unsqueeze(0),
            row_scales=tier2_scales if tier2_scales.ndim == 2 else tier2_scales.unsqueeze(0),
            shape=(n2, hidden_size),
            n16=int(tier2_n16),
            unpadded_expert_bytes=int(tier2_unpadded_bytes),
            slab_stride_bytes=int(tier2_slab.shape[-1]),
        )
        w2 = dequantize_mode_c(mc2, dtype=torch.float32).to(device=x2d.device)
        y2 = F.linear(xf, w2)
        out_f.index_copy_(1, perm_t2.to(device=x2d.device, dtype=torch.long), y2)
    if bias is not None:
        b_f = bias.to(device=x2d.device, dtype=torch.float32)
        out_f[:, : int(b_f.shape[0])] += b_f
    out = out_f.to(x2d.dtype)
    return out if is_2d else out.reshape(*x.shape[:-1], out_vocab_size)


if hasattr(torch.library, "custom_op") and not hasattr(getattr(torch.ops, "frank", None), "zipf_lm_head"):

    @torch.library.custom_op("frank::zipf_lm_head", mutates_args=())
    def _frank_zipf_lm_head_custom_op(
        x: torch.Tensor,
        perm: torch.Tensor,
        tier0_weight: Optional[torch.Tensor],
        tier0_scales: Optional[torch.Tensor],
        tier1_packed: Optional[torch.Tensor],
        tier1_scales: Optional[torch.Tensor],
        tier2_slab: Optional[torch.Tensor],
        tier2_scales: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        vocab_size: int,
        out_vocab_size: int,
        hidden_size: int,
        n0: int,
        n1: int,
        n2: int,
        tier0_is_bf16: bool,
        tier1_kind: int,
        tier1_s_global: float,
        tier1_group_size: int,
        tier2_n16: int,
        tier2_unpadded_bytes: int,
        use_triton: bool,
    ) -> torch.Tensor:
        return _frank_zipf_lm_head_impl(
            x,
            perm,
            tier0_weight,
            tier0_scales,
            tier1_packed,
            tier1_scales,
            tier2_slab,
            tier2_scales,
            bias,
            vocab_size,
            out_vocab_size,
            hidden_size,
            n0,
            n1,
            n2,
            tier0_is_bf16,
            tier1_kind,
            tier1_s_global,
            tier1_group_size,
            tier2_n16,
            tier2_unpadded_bytes,
            use_triton,
        )

    @_frank_zipf_lm_head_custom_op.register_fake
    def _frank_zipf_lm_head_custom_op_fake(
        x: torch.Tensor,
        perm: torch.Tensor,
        tier0_weight: Optional[torch.Tensor],
        tier0_scales: Optional[torch.Tensor],
        tier1_packed: Optional[torch.Tensor],
        tier1_scales: Optional[torch.Tensor],
        tier2_slab: Optional[torch.Tensor],
        tier2_scales: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        vocab_size: int,
        out_vocab_size: int,
        hidden_size: int,
        n0: int,
        n1: int,
        n2: int,
        tier0_is_bf16: bool,
        tier1_kind: int,
        tier1_s_global: float,
        tier1_group_size: int,
        tier2_n16: int,
        tier2_unpadded_bytes: int,
        use_triton: bool,
    ) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], out_vocab_size))


def _attach_zipf_buffers_to_module(
    mod: nn.Module,
    vocab: ZipfMCKPVocab,
    dev: torch.device,
    out_vocab_size: Optional[int] = None,
) -> None:
    """Attach compressed Zipf-MCKP tier tensors onto `mod` on `dev` with ZERO BF16 vocab dequant."""
    v, h = int(vocab.shape[0]), int(vocab.shape[1])
    o0, o1, o2, o3 = (int(t) for t in vocab.allocation.tier_offsets)
    n0, n1, n2 = o1 - o0, o2 - o1, o3 - o2

    mod.register_buffer("frank_zipf_perm", vocab.allocation.perm.to(device=dev, dtype=torch.int32).contiguous())
    mod.register_buffer("frank_zipf_inv_perm", vocab.allocation.inv_perm.to(device=dev, dtype=torch.int32).contiguous())

    if n0 > 0:
        mod.register_buffer("frank_zipf_t0_weight", vocab.tier0_weight.to(device=dev).contiguous())
        mod.register_buffer(
            "frank_zipf_t0_scales",
            vocab.tier0_scales.to(device=dev).contiguous() if vocab.tier0_scales is not None else None,
        )
    else:
        mod.register_buffer("frank_zipf_t0_weight", None)
        mod.register_buffer("frank_zipf_t0_scales", None)

    t1 = vocab.tier1_weight
    if n1 > 0 and t1 is not None:
        if isinstance(t1, NVFP4Tensor):
            t1_kind = 1
            t1_sg = float(t1.s_global)
            t1_gs = int(t1.group_size)
        elif isinstance(t1, INT4Uint4b8Tensor):
            t1_kind = 2
            t1_sg = 1.0
            t1_gs = int(t1.group_size)
        else:
            raise TypeError(f"Unsupported Zipf tier1 weight type: {type(t1).__name__}")
        mod.register_buffer("frank_zipf_t1_packed", t1.w_packed.to(device=dev).contiguous())
        mod.register_buffer("frank_zipf_t1_scales", t1.w_scales.to(device=dev).contiguous())
    else:
        t1_kind = 0
        t1_sg = 1.0
        t1_gs = 16
        mod.register_buffer("frank_zipf_t1_packed", None)
        mod.register_buffer("frank_zipf_t1_scales", None)

    t2 = vocab.tier2_weight
    if n2 > 0 and t2 is not None:
        t2_n16 = int(t2.n16)
        t2_unpad = int(t2.unpadded_expert_bytes)
        mod.register_buffer("frank_zipf_t2_slab", t2.slab_payload.to(device=dev).contiguous())
        mod.register_buffer("frank_zipf_t2_scales", t2.row_scales.to(device=dev).contiguous())
    else:
        t2_n16 = 48
        t2_unpad = 0
        mod.register_buffer("frank_zipf_t2_slab", None)
        mod.register_buffer("frank_zipf_t2_scales", None)

    mod._frank_zipf_vocab_size = v
    mod._frank_zipf_out_vocab_size = max(v, int(out_vocab_size)) if out_vocab_size is not None else v
    mod._frank_zipf_hidden_size = h
    mod._frank_zipf_n0 = n0
    mod._frank_zipf_n1 = n1
    mod._frank_zipf_n2 = n2
    mod._frank_zipf_t0_is_bf16 = str(vocab.tier0_dtype) == "bf16"
    mod._frank_zipf_t1_kind = t1_kind
    mod._frank_zipf_t1_s_global = t1_sg
    mod._frank_zipf_t1_group_size = t1_gs
    mod._frank_zipf_t2_n16 = t2_n16
    mod._frank_zipf_t2_unpadded_bytes = t2_unpad
    mod._frank_zipf_use_triton = bool(triton_available(dev))
    mod._frank_zipf_preloaded = True


def _apply_zipf_buffers(mod: nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
    use_triton = bool(mod._frank_zipf_use_triton and x.is_cuda and mod.frank_zipf_perm.is_cuda)
    if hasattr(getattr(torch.ops, "frank", None), "zipf_lm_head"):
        return torch.ops.frank.zipf_lm_head(
            x,
            mod.frank_zipf_perm,
            mod.frank_zipf_t0_weight,
            mod.frank_zipf_t0_scales,
            mod.frank_zipf_t1_packed,
            mod.frank_zipf_t1_scales,
            mod.frank_zipf_t2_slab,
            mod.frank_zipf_t2_scales,
            bias,
            mod._frank_zipf_vocab_size,
            mod._frank_zipf_out_vocab_size,
            mod._frank_zipf_hidden_size,
            mod._frank_zipf_n0,
            mod._frank_zipf_n1,
            mod._frank_zipf_n2,
            mod._frank_zipf_t0_is_bf16,
            mod._frank_zipf_t1_kind,
            mod._frank_zipf_t1_s_global,
            mod._frank_zipf_t1_group_size,
            mod._frank_zipf_t2_n16,
            mod._frank_zipf_t2_unpadded_bytes,
            use_triton,
        )
    return _frank_zipf_lm_head_impl(
        x,
        mod.frank_zipf_perm,
        mod.frank_zipf_t0_weight,
        mod.frank_zipf_t0_scales,
        mod.frank_zipf_t1_packed,
        mod.frank_zipf_t1_scales,
        mod.frank_zipf_t2_slab,
        mod.frank_zipf_t2_scales,
        bias,
        mod._frank_zipf_vocab_size,
        mod._frank_zipf_out_vocab_size,
        mod._frank_zipf_hidden_size,
        mod._frank_zipf_n0,
        mod._frank_zipf_n1,
        mod._frank_zipf_n2,
        mod._frank_zipf_t0_is_bf16,
        mod._frank_zipf_t1_kind,
        mod._frank_zipf_t1_s_global,
        mod._frank_zipf_t1_group_size,
        mod._frank_zipf_t2_n16,
        mod._frank_zipf_t2_unpadded_bytes,
        use_triton,
    )


def _embed_lookup_zipf_buffers(
    mod: nn.Module,
    input_ids: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    orig_shape = input_ids.shape
    h = int(mod._frank_zipf_hidden_size)
    if input_ids.numel() == 0:
        return torch.empty((*orig_shape, h), device=input_ids.device, dtype=dtype)
    if mod._frank_zipf_use_triton and input_ids.is_cuda and mod.frank_zipf_inv_perm.is_cuda:
        flat = input_ids.reshape(-1)
        if flat.dtype != torch.int64:
            flat = flat.to(torch.int64)
        if not flat.is_contiguous():
            flat = flat.contiguous()
        o1 = int(mod._frank_zipf_n0)
        o2 = o1 + int(mod._frank_zipf_n1)
        out = fast_zipf_embed_lookup(
            flat_ids=flat,
            inv_perm=mod.frank_zipf_inv_perm.to(torch.int64),
            hidden_size=h,
            o1=o1,
            o2=o2,
            tier0_dtype="bf16" if mod._frank_zipf_t0_is_bf16 else "fp8",
            tier0_weight=mod.frank_zipf_t0_weight,
            tier0_scales=mod.frank_zipf_t0_scales,
            t1_kind=int(mod._frank_zipf_t1_kind),
            t1_packed=mod.frank_zipf_t1_packed,
            t1_scales=mod.frank_zipf_t1_scales,
            t1_s_global=float(mod._frank_zipf_t1_s_global),
            t1_group_size=int(mod._frank_zipf_t1_group_size),
            t2_n8=(int(mod._frank_zipf_t2_n16) // 2) if int(mod._frank_zipf_n2) > 0 else 0,
            t2_slab=mod.frank_zipf_t2_slab,
            t2_scales=mod.frank_zipf_t2_scales,
            out_dtype=dtype,
        )
        return out.reshape(*orig_shape, h)

    # Exact CPU fallback
    flat_ids = input_ids.reshape(-1).to(device=mod.frank_zipf_inv_perm.device, dtype=torch.long)
    pos = mod.frank_zipf_inv_perm.to(torch.long)[flat_ids]
    o1 = int(mod._frank_zipf_n0)
    o2 = o1 + int(mod._frank_zipf_n1)
    out = torch.empty((flat_ids.numel(), h), device=mod.frank_zipf_inv_perm.device, dtype=torch.float32)
    m0 = pos < o1
    if m0.any() and mod.frank_zipf_t0_weight is not None:
        idx0 = pos[m0]
        if mod._frank_zipf_t0_is_bf16:
            out[m0] = mod.frank_zipf_t0_weight[idx0].to(torch.float32)
        else:
            out[m0] = _dequant_fp8_row_nosync(mod.frank_zipf_t0_weight[idx0], mod.frank_zipf_t0_scales[idx0])
    m1 = (pos >= o1) & (pos < o2)
    if m1.any() and mod.frank_zipf_t1_packed is not None:
        idx1 = pos[m1] - o1
        if mod._frank_zipf_t1_kind == 1:
            sub = NVFP4Tensor(
                w_packed=mod.frank_zipf_t1_packed[idx1],
                w_scales=mod.frank_zipf_t1_scales[idx1],
                s_global=float(mod._frank_zipf_t1_s_global),
                shape=(int(idx1.numel()), h),
                group_size=int(mod._frank_zipf_t1_group_size),
            )
            out[m1] = dequantize_nvfp4(sub, dtype=torch.float32, validate=False)
        else:
            sub = INT4Uint4b8Tensor(
                w_packed=mod.frank_zipf_t1_packed[idx1],
                w_scales=mod.frank_zipf_t1_scales[idx1],
                shape=(int(idx1.numel()), h),
                group_size=int(mod._frank_zipf_t1_group_size),
            )
            out[m1] = dequantize_int4_uint4b8(sub, dtype=torch.float32)
    m2 = pos >= o2
    if m2.any() and mod.frank_zipf_t2_slab is not None:
        idx2 = pos[m2] - o2
        mc2 = ModeCSlabTensor(
            slab_payload=mod.frank_zipf_t2_slab,
            row_scales=mod.frank_zipf_t2_scales,
            shape=(int(mod._frank_zipf_n2), h),
            n16=int(mod._frank_zipf_t2_n16),
            unpadded_expert_bytes=int(mod._frank_zipf_t2_unpadded_bytes),
            slab_stride_bytes=int(mod.frank_zipf_t2_slab.shape[-1]),
        )
        out[m2] = dequantize_mode_c(mc2, dtype=torch.float32)[idx2]
    return out.reshape(*orig_shape, h).to(device=input_ids.device, dtype=dtype)


class FrankZipfLMHeadMethod(_VLLM_QUANTIZE_METHOD_BASE):
    """vLLM `ParallelLMHead` quantization method keeping `ZipfMCKPVocab` compressed on GPU (0 BF16 dequant!)."""

    def __init__(self, quant_config: "FrankQuantizationConfig", prefix: str = "lm_head") -> None:
        self.quant_config = quant_config
        self.prefix = prefix

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        total_out = sum(int(x) for x in output_partition_sizes)
        tp_size = int(getattr(layer, "tp_size", 1))
        if getattr(self.quant_config, "is_prequantized", False) and tp_size == 1:
            # 0-byte device-bearing placeholder so vLLM NEVER allocates 0.95-2.51 GiB BF16 lm_head!
            weight = nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
        else:
            weight = nn.Parameter(
                torch.empty(total_out, int(input_size_per_partition), dtype=params_dtype),
                requires_grad=False,
            )
        if _VLLM_SET_WEIGHT_ATTRS is not None:
            _VLLM_SET_WEIGHT_ATTRS(weight, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs})
        layer.register_parameter("weight", weight)
        layer._frank_zipf_input_size = int(input_size_per_partition)
        layer._frank_zipf_output_size = total_out
        layer._frank_zipf_params_dtype = params_dtype
        layer._frank_zipf_extra_weight_attrs = dict(extra_weight_attrs)
        layer._frank_zipf_preloaded = False

    def _materialize_fallback_weight(self, layer: nn.Module) -> None:
        """Lazily allocate BF16 weight only if the checkpoint's lm_head is NOT a ZipfMCKPVocab."""
        if getattr(layer, "_frank_zipf_preloaded", False):
            return
        w = getattr(layer, "weight", None)
        if w is None or w.numel() > 0:
            return
        weight = nn.Parameter(
            torch.empty(
                int(layer._frank_zipf_output_size),
                int(layer._frank_zipf_input_size),
                device=w.device,
                dtype=getattr(layer, "_frank_zipf_params_dtype", torch.bfloat16),
            ),
            requires_grad=False,
        )
        if _VLLM_SET_WEIGHT_ATTRS is not None:
            extra = getattr(layer, "_frank_zipf_extra_weight_attrs", {})
            _VLLM_SET_WEIGHT_ATTRS(weight, {"input_dim": 1, "output_dim": 0, **extra})
        layer.register_parameter("weight", weight)

    def attach_zipf_vocab(
        self,
        layer: nn.Module,
        vocab: ZipfMCKPVocab,
        target_dtype: torch.dtype = torch.bfloat16,
    ) -> bool:
        if int(getattr(layer, "tp_size", 1)) != 1:
            return False
        v, h = int(vocab.shape[0]), int(vocab.shape[1])
        exp_in = int(getattr(layer, "_frank_zipf_input_size", getattr(layer, "embedding_dim", h)))
        exp_out = int(getattr(layer, "_frank_zipf_output_size", getattr(layer, "num_embeddings_per_partition", v)))
        if h != exp_in or v > exp_out:
            return False
        w_dummy = getattr(layer, "weight", None)
        dev = w_dummy.device if w_dummy is not None else vocab.tier0_weight.device
        if dev.type == "meta":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _attach_zipf_buffers_to_module(layer, vocab, dev=dev, out_vocab_size=exp_out)
        layer._frank_zipf_params_dtype = target_dtype
        if "weight" in layer._parameters:
            del layer._parameters["weight"]
        return True

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_frank_zipf_preloaded", False):
            layer._frank_zipf_use_triton = bool(triton_available(layer.frank_zipf_perm.device))
            return

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(layer, "_frank_zipf_preloaded", False):
            eff_bias = bias if bias is not None else getattr(layer, "bias", None)
            return _apply_zipf_buffers(layer, x, bias=eff_bias)
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        if getattr(layer, "_frank_zipf_preloaded", False):
            dt = getattr(layer, "_frank_zipf_params_dtype", torch.bfloat16)
            return _embed_lookup_zipf_buffers(layer, input_, dtype=dt)
        return F.embedding(input_, layer.weight)

    def tie_weights(self, layer: nn.Module, embed_tokens: nn.Module) -> nn.Module:
        if getattr(layer, "_frank_zipf_preloaded", False):
            return layer
        layer.weight = embed_tokens.weight
        return layer


class FrankZipfLMHead(nn.Module):
    """Standalone GPU-native compressed `Zipf-MCKP` `lm_head` (zero BF16 vocab dequant, CUDAGraph & torch.compile safe)."""

    def __init__(
        self,
        vocab: ZipfMCKPVocab,
        device: Optional[Union[str, torch.device]] = None,
        out_vocab_size: Optional[int] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        dev = torch.device(device) if device is not None else vocab.tier0_weight.device
        _attach_zipf_buffers_to_module(self, vocab, dev=dev, out_vocab_size=out_vocab_size)
        if bias is not None:
            self.register_buffer("bias", bias.detach().to(device=dev).contiguous())
        else:
            self.register_buffer("bias", None)
        self.vocab_size = self._frank_zipf_vocab_size
        self.org_vocab_size = self._frank_zipf_vocab_size
        self.out_vocab_size = self._frank_zipf_out_vocab_size
        self.hidden_size = self._frank_zipf_hidden_size
        self.tp_size = 1
        # Provide vLLM LogitsProcessor-compatible `.quant_method` adapter
        self.quant_method = _FrankZipfSelfMethod()

    @classmethod
    def from_frk1(
        cls,
        frk1_path: Union[str, Any],
        tensor_name: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        out_vocab_size: Optional[int] = None,
    ) -> "FrankZipfLMHead":
        """Stream-load ONLY the `ZipfMCKPVocab` `lm_head` directly from a `model.frk1` file (zero full-file read)."""
        from pathlib import Path
        from .container import FRK1BlobSpec, FRK1TensorRecord, _bytes_to_tensor, from_frk1_record, read_frk1_header

        p = Path(frk1_path)
        hdr, payload_start, _ = read_frk1_header(p, verify_sha256=False)
        tm_target = None
        for tm in hdr["tensors"]:
            if tensor_name is not None and tm["name"] == tensor_name:
                tm_target = tm
                break
            if tensor_name is None and int(tm["mode"]) == int(FrankMode.ZIPF_MCKP_VOCAB):
                tm_target = tm
                break
        if tm_target is None:
            raise KeyError(f"ZipfMCKPVocab tensor {tensor_name!r} not found in {p}")
        with p.open("rb") as fh:
            blobs = []
            for bd in tm_target["blobs"]:
                fh.seek(payload_start + int(bd["rel_offset"]))
                raw = fh.read(int(bd["nbytes"]))
                t = _bytes_to_tensor(memoryview(raw), str(bd["dtype"]), bd["shape"])
                blobs.append(FRK1BlobSpec(str(bd["name"]), t, str(bd["kind"]), int(bd["alignment"])))
        rec = FRK1TensorRecord(
            name=str(tm_target["name"]),
            mode=FrankMode(int(tm_target["mode"])),
            logical_shape=tuple(int(d) for d in tm_target["logical_shape"]),
            blobs=blobs,
            fusion_group=int(tm_target["fusion_group"]),
            rot_seed=int(tm_target["rot_seed"]),
            s_global=float(tm_target["s_global"]),
            group_size=int(tm_target["group_size"]),
            superblock_size=int(tm_target["superblock_size"]),
            extra_meta=dict(tm_target.get("extra_meta", {})),
        )
        vocab = from_frk1_record(rec)
        if not isinstance(vocab, ZipfMCKPVocab):
            raise TypeError(f"Tensor {tm_target['name']!r} is {type(vocab).__name__}, expected ZipfMCKPVocab")
        return cls(vocab, device=device, out_vocab_size=out_vocab_size)

    def _apply(self, fn, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        p = self._buffers.get("frank_zipf_perm", None)
        if p is not None:
            self._frank_zipf_use_triton = bool(triton_available(p.device))
        return res

    def vram_bytes(self) -> int:
        total = 0
        for b in self._buffers.values():
            if b is not None and b.is_cuda:
                total += int(b.numel() * b.element_size())
        return total

    def counted_bytes(self) -> int:
        total = 0
        for b in self._buffers.values():
            if b is not None:
                total += int(b.numel() * b.element_size())
        return total

    def embed_lookup(self, input_ids: torch.Tensor, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
        return _embed_lookup_zipf_buffers(self, input_ids, dtype=dtype)

    def forward(self, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        eff_bias = bias if bias is not None else self.bias
        return _apply_zipf_buffers(self, x, bias=eff_bias)


class _FrankZipfSelfMethod:
    """Thin adapter so `FrankZipfLMHead` works directly inside vLLM `LogitsProcessor._apply_head`."""

    def apply(self, layer: FrankZipfLMHead, x: torch.Tensor, bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        return layer.forward(x, bias=bias)

    def embedding(self, layer: FrankZipfLMHead, input_: torch.Tensor) -> torch.Tensor:
        return layer.embed_lookup(input_)


class FrankZipfTiedEmbedding(nn.Module):
    """Zero-extra-VRAM tied `embed_tokens` sharing compressed Zipf buffers with `lm_head`."""

    def __init__(self, lm_head: nn.Module, out_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        self._lm_head_ref = [lm_head]
        self.num_embeddings = int(getattr(lm_head, "_frank_zipf_vocab_size", 0))
        self.embedding_dim = int(getattr(lm_head, "_frank_zipf_hidden_size", 0))
        self.out_dtype = out_dtype

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        from .hf_loader import _apply_embedding_post_ops

        return _apply_embedding_post_ops(
            self, _embed_lookup_zipf_buffers(self._lm_head_ref[0], input_ids, dtype=self.out_dtype)
        )


# =============================================================================
# Stage 2: `FrankMoECache` (Pinned-Host-RAM Cold Experts + GPU Hot Experts)
# =============================================================================


def resolve_moe_cache_num_gpu_experts(
    num_experts: int,
    *,
    gpu_experts: Optional[int] = None,
    cache_frac: Optional[float] = None,
) -> Optional[int]:
    """Resolve how many hot experts `K` to keep in GPU VRAM (`None` means all-GPU, no cache)."""
    e = int(num_experts)
    if e <= 0:
        return None
    if gpu_experts is None:
        env_k = os.environ.get("FRANK_MOE_GPU_EXPERTS", "").strip()
        if env_k:
            gpu_experts = int(env_k)
    if gpu_experts is not None:
        k = max(0, min(e, int(gpu_experts)))
        return None if k >= e else k

    if cache_frac is None:
        env_f = os.environ.get("FRANK_MOE_CACHE_FRAC", "").strip()
        if env_f:
            cache_frac = float(env_f)
    if cache_frac is not None:
        f = float(cache_frac)
        if f >= 1.0:
            return None
        k = max(0, min(e, int(round(max(0.0, f) * e))))
        return None if k >= e else k
    return None


def _select_hot_cold_expert_order(
    num_experts: int,
    num_gpu_experts: int,
    expert_hotness: Optional[Sequence[float]] = None,
) -> Tuple[List[int], List[int]]:
    """Return `(hot_ids, cold_ids)` selecting the top `num_gpu_experts` experts by hotness (or first K)."""
    e = int(num_experts)
    k = max(0, min(e, int(num_gpu_experts)))
    if expert_hotness is not None and len(expert_hotness) == e:
        scores: List[Tuple[float, int]] = []
        for idx, val in enumerate(expert_hotness):
            fv = float(val)
            if fv != fv or fv == float("inf") or fv == float("-inf"):
                fv = float("-inf")
            scores.append((-fv, idx))
        scores.sort()
        ordered = [idx for _, idx in scores]
    else:
        ordered = list(range(e))
    return ordered[:k], ordered[k:]


class FrankMoECache(nn.Module):
    """Hot-GPU / Cold-Pinned-Host-RAM MoE Expert Cache (zero BF16 spike, exact 0.0 diff vs all-GPU).

    Keeps the top `K` hottest experts (by `expert_hotness` metadata or first `K`) in GPU VRAM
    in their native packed format (`nvfp4`, `fp8`, `mxfp4`, or `mode_c`) and stores the remaining
    `E - K` cold experts in pinned host RAM (protected against `.to("cuda")` / `.to_empty()`).
    Active cold experts are staged into the shared global GPU scratch pool (`_FrankScratchPool`)
    and executed via the exact same kernel as all-GPU, guaranteeing bit-exact `0.0` diff!
    """

    def __init__(
        self,
        *,
        kind: str,
        num_experts: int,
        num_gpu_experts: int,
        hot_tensors: Dict[str, Optional[torch.Tensor]],
        cold_tensors: Dict[str, Optional[torch.Tensor]],
        hot_ids: Sequence[int],
        cold_ids: Sequence[int],
        device: torch.device,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__()
        self.kind = str(kind)
        self.num_experts = int(num_experts)
        self.num_gpu_experts = int(num_gpu_experts)
        self.hot_expert_ids: Tuple[int, ...] = tuple(int(i) for i in hot_ids)
        self.cold_expert_ids: Tuple[int, ...] = tuple(int(i) for i in cold_ids)
        self.meta: Dict[str, Any] = dict(meta or {})
        self.hits: int = 0
        self.misses: int = 0
        self._tensor_keys: Tuple[str, ...] = tuple(hot_tensors.keys())

        # Register GPU-resident hot expert buffers
        for key, val in hot_tensors.items():
            if val is None:
                self.register_buffer(f"hot_{key}", None)
            else:
                self.register_buffer(f"hot_{key}", val.detach().to(device=device).contiguous())

        # Register pinned host-RAM cold expert buffers inside `_PinnedCPUStore` (immune to .to("cuda")!)
        self.cold_store = _PinnedCPUStore(cold_tensors)

        # Build O(1) expert -> slot maps on GPU (and CPU mirror for cold indexing)
        gpu_slot = torch.full((self.num_experts,), -1, dtype=torch.int32)
        cpu_slot = torch.full((self.num_experts,), -1, dtype=torch.int32)
        for slot, eid in enumerate(self.hot_expert_ids):
            gpu_slot[eid] = slot
        for slot, eid in enumerate(self.cold_expert_ids):
            cpu_slot[eid] = slot
        self.register_buffer("gpu_slot_map", gpu_slot.to(device=device))
        self.register_buffer("cpu_slot_map", cpu_slot.to(device=device))
        self._cpu_slot_map_host = cpu_slot  # host-side int32 table for cold gather without extra D2H

    def gpu_bytes(self) -> int:
        total = 0
        for name, b in self._buffers.items():
            if b is not None and b.is_cuda:
                total += int(b.numel() * b.element_size())
        return total + self.cold_store.gpu_bytes()

    def cpu_bytes(self) -> int:
        return self.cold_store.cpu_bytes()

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return (self.hits / float(tot)) if tot > 0 else 1.0

    def _run_kernel(
        self,
        tensors: Dict[str, Optional[torch.Tensor]],
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        active_num_experts: int,
    ) -> torch.Tensor:
        if self.kind == "mode_c":
            w13_slab = tensors["w13_slab"]
            w13_scales = tensors["w13_scales"]
            w2_slab = tensors["w2_slab"]
            w2_scales = tensors["w2_scales"]
            assert w13_slab is not None and w13_scales is not None and w2_slab is not None and w2_scales is not None
            n16_13 = int(self.meta["n16_13"])
            n16_2 = int(self.meta["n16_2"])
            unpad_13 = int(self.meta["unpad_13"])
            unpad_2 = int(self.meta["unpad_2"])
            inter_size = int(self.meta["inter_size"])
            hidden_size = int(self.meta["hidden_size"])
            apply_on_in = bool(getattr(layer, "apply_router_weight_on_input", False))
            use_triton = bool(triton_available(x.device) and x.is_cuda and w13_slab.is_cuda)
            if hasattr(getattr(torch.ops, "frank", None), "mode_c_moe"):
                return torch.ops.frank.mode_c_moe(
                    x, w13_slab, w13_scales, w2_slab, w2_scales,
                    topk_weights, topk_ids, None,
                    n16_13, n16_2, unpad_13, unpad_2,
                    inter_size, hidden_size, apply_on_in, use_triton,
                )
            return _frank_mode_c_moe_impl(
                x, w13_slab, w13_scales, w2_slab, w2_scales,
                topk_weights, topk_ids, None,
                n16_13, n16_2, unpad_13, unpad_2,
                inter_size, hidden_size, apply_on_in, use_triton,
            )

        # Marlin MoE backends (`nvfp4`, `fp8`, `mxfp4`)
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
        from vllm.scalar_type import scalar_types

        target_dtype = getattr(layer, "params_dtype", x.dtype)
        if target_dtype not in (torch.bfloat16, torch.float16):
            target_dtype = torch.bfloat16
        x_in = x if x.dtype == target_dtype else x.to(target_dtype)
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()

        rot13 = int(self.meta.get("rot_seed_13", 0))
        rot2 = int(self.meta.get("rot_seed_2", 0))
        act_fn = None
        if self.kind == "mxfp4":
            if rot13 != 0:
                x_in = fast_block_u32_triton(x_in, rot13).to(target_dtype).contiguous()
            if rot2 != 0:
                from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation

                def _act_and_rotate(activation, output_buf, input_buf, topk_ids=None, expert_map=None):
                    apply_moe_activation(
                        activation, output_buf, input_buf, topk_ids=topk_ids, expert_map=expert_map
                    )
                    rot_act = fast_block_u32_triton(output_buf, rot2)
                    output_buf.copy_(rot_act if rot_act.dtype == output_buf.dtype else rot_act.to(output_buf.dtype))

                act_fn = _act_and_rotate

        mods = _get_vllm_marlin_modules()
        ws = (
            mods[0].get_marlin_workspace(x_in.device)
            if mods is not None and hasattr(mods[0], "get_marlin_workspace")
            else None
        )
        qtype_id = (
            scalar_types.float8_e4m3fn.id if self.kind == "fp8" else scalar_types.float4_e2m1f.id
        )
        tw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
        out = fused_marlin_moe(
            hidden_states=x_in,
            w1=tensors["w13_weight"],
            w2=tensors["w2_weight"],
            bias1=None,
            bias2=None,
            w1_scale=tensors["w13_weight_scale"],
            w2_scale=tensors["w2_weight_scale"],
            global_scale1=tensors.get("w13_weight_scale_2"),
            global_scale2=tensors.get("w2_weight_scale_2"),
            topk_weights=tw,
            topk_ids=topk_ids,
            quant_type_id=qtype_id,
            apply_router_weight_on_input=bool(getattr(layer, "apply_router_weight_on_input", False)),
            global_num_experts=int(active_num_experts),
            activation=getattr(layer, "activation", "silu"),
            activation_func=act_fn,
            expert_map=None,
            workspace=ws,
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if int(x.shape[0]) == 0:
            return torch.empty_like(x)

        emap = getattr(layer, "expert_map", None)
        eff_ids_l = _apply_expert_map_safe(topk_ids, emap)
        valid_mask = (eff_ids_l >= 0) & (eff_ids_l < self.num_experts)
        if not bool(valid_mask.any().item()):
            return torch.zeros_like(x)
        safe_ids = torch.where(valid_mask, eff_ids_l, torch.zeros_like(eff_ids_l))
        mapped_gpu = self.gpu_slot_map[safe_ids]
        all_hot = (self.num_gpu_experts > 0) and bool((mapped_gpu >= 0).all().item()) and bool(valid_mask.all().item())

        if all_hot:
            self.hits += 1
            hot_map = {k: getattr(self, f"hot_{k}") for k in self._tensor_keys}
            return self._run_kernel(
                hot_map,
                layer,
                x,
                topk_weights,
                mapped_gpu.to(topk_ids.dtype),
                active_num_experts=self.num_gpu_experts,
            )

        # Cache miss: stage ONLY the U unique active experts (hot D2D + cold pinned H2D) into shared scratch!
        self.misses += 1
        uniq, inv = torch.unique(safe_ids, return_inverse=True)
        u_cnt = int(uniq.numel())
        u_gpu_slots = self.gpu_slot_map[uniq]
        hot_pos = torch.nonzero(u_gpu_slots >= 0, as_tuple=False).squeeze(-1)
        cold_pos = torch.nonzero(u_gpu_slots < 0, as_tuple=False).squeeze(-1)

        hot_src_slots = u_gpu_slots[hot_pos].to(torch.long) if hot_pos.numel() > 0 else None
        cold_src_slots_cpu = (
            self._cpu_slot_map_host[uniq[cold_pos].to("cpu", dtype=torch.long)].to(torch.long)
            if cold_pos.numel() > 0
            else None
        )

        # Allocate aligned views for ONLY the U active experts in the shared global GPU scratch pool
        dev = x.device
        active_keys: List[str] = []
        specs: List[Tuple[Tuple[int, ...], torch.dtype]] = []
        for key in self._tensor_keys:
            ht = getattr(self, f"hot_{key}")
            ct = self.cold_store._buffers.get(key, None)
            ref_t = ht if ht is not None else ct
            if ref_t is None:
                continue
            active_keys.append(key)
            specs.append(((u_cnt, *ref_t.shape[1:]), ref_t.dtype))

        if dev.type == "cuda":
            views = _get_scratch_pool(dev).allocate_views(specs)
        else:
            views = [torch.empty(sh, device=dev, dtype=dt) for sh, dt in specs]

        staged: Dict[str, Optional[torch.Tensor]] = {k: None for k in self._tensor_keys}
        for key, dst in zip(active_keys, views):
            ht = getattr(self, f"hot_{key}")
            ct = self.cold_store._buffers.get(key, None)
            dst_u8 = dst.reshape(u_cnt, -1).view(torch.uint8)
            if hot_src_slots is not None and ht is not None and ht.shape[0] > 0:
                ht_u8 = ht.reshape(ht.shape[0], -1).view(torch.uint8)
                dst_u8.index_copy_(0, hot_pos, ht_u8.index_select(0, hot_src_slots))
            if cold_src_slots_cpu is not None and ct is not None and ct.shape[0] > 0:
                ct_u8 = ct.reshape(ct.shape[0], -1).view(torch.uint8)
                cold_sub = ct_u8.index_select(0, cold_src_slots_cpu)
                if dev.type == "cuda":
                    cold_sub = cold_sub.to(device=dev, non_blocking=ct.is_pinned())
                dst_u8.index_copy_(0, cold_pos, cold_sub)
            staged[key] = dst

        eff_weights = (
            topk_weights
            if bool(valid_mask.all().item())
            else torch.where(valid_mask, topk_weights, torch.zeros_like(topk_weights))
        )
        if self.kind == "mode_c":
            remapped_ids = torch.where(valid_mask, inv.to(topk_ids.dtype), torch.full_like(topk_ids, -1))
        else:
            remapped_ids = torch.where(valid_mask, inv.to(topk_ids.dtype), torch.zeros_like(topk_ids))
        return self._run_kernel(
            staged,
            layer,
            x,
            eff_weights,
            remapped_ids,
            active_num_experts=u_cnt,
        )


class FrankLinearMethod(_VLLM_LINEAR_METHOD_BASE):
    """vLLM LinearMethod executing Frank Mode-N / Mode-M / Mode-C / FP8 with Law 6 bit-consistent verify."""

    def __init__(
        self,
        quant_config: "FrankQuantizationConfig",
        prefix: str = "",
        layer_mode: Optional[FrankMode] = None,
        cpu_offload: Optional[bool] = None,
    ) -> None:
        self.quant_config = quant_config
        self.prefix = prefix
        self.layer_mode: FrankMode = quant_config.mode if layer_mode is None else layer_mode
        self.cpu_offload: Optional[bool] = cpu_offload

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        total_out = sum(int(x) for x in output_partition_sizes)
        # When loading a pre-quantized FRK1 checkpoint (--load-format frank), NEVER allocate
        # full BF16 [total_out, in_features] dummy weights on GPU (a 30B model would OOM a
        # 24GB L4 / 40GB A100 with 50+ GB before FrankModelLoader attaches packed FRK1 bytes!).
        # Keep a 0-byte device-bearing parameter so _attach_preloaded_frk1_to_layer knows `dev`.
        if getattr(self.quant_config, "is_prequantized", False):
            weight = nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
        else:
            weight = nn.Parameter(
                torch.empty(total_out, int(input_size_per_partition), dtype=params_dtype),
                requires_grad=False,
            )
            if _VLLM_SET_WEIGHT_ATTRS is not None:
                _VLLM_SET_WEIGHT_ATTRS(weight, {"input_dim": 1, "output_dim": 0, **extra_weight_attrs})
        layer.register_parameter("weight", weight)
        layer._frank_input_size = int(input_size_per_partition)
        layer._frank_output_size = total_out
        layer._frank_params_dtype = params_dtype
        layer._frank_extra_weight_attrs = dict(extra_weight_attrs)
        layer._frank_qtensor = None
        layer._frank_preloaded_frk1 = False
        layer._frank_use_marlin = False
        layer.register_buffer("frank_comp_a", None)
        layer.register_buffer("frank_comp_b", None)

    def _materialize_fallback_weight(self, layer: nn.Module) -> None:
        """Lazily allocate BF16 weight only if a pre-quantized linear could not direct-attach."""
        w = getattr(layer, "weight", None)
        if w is None or w.numel() > 0 or getattr(layer, "_frank_preloaded_frk1", False):
            return
        weight = nn.Parameter(
            torch.empty(
                int(layer._frank_output_size),
                int(layer._frank_input_size),
                device=w.device,
                dtype=getattr(layer, "_frank_params_dtype", torch.bfloat16),
            ),
            requires_grad=False,
        )
        if _VLLM_SET_WEIGHT_ATTRS is not None:
            extra = getattr(layer, "_frank_extra_weight_attrs", {})
            _VLLM_SET_WEIGHT_ATTRS(weight, {"input_dim": 1, "output_dim": 0, **extra})
        layer.register_parameter("weight", weight)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        """Finalize pre-loaded FRK1 payloads (zero double-quant!) or Path-A quantize BF16 weights."""
        if getattr(layer, "_frank_cpu_offloaded", False):
            return
        act_dtype = getattr(layer, "_frank_params_dtype", torch.bfloat16)
        want_offload = (
            bool(self.cpu_offload)
            if self.cpu_offload is not None
            else _should_offload_layer_prefix(
                self.prefix,
                os.environ.get("FRANK_CPU_OFFLOAD_LAYERS"),
                num_layers=_resolve_num_layers_hint(self.quant_config),
            )
        )
        # Fast exact path: FrankModelLoader already attached bit-exact FRK1 buffers!
        if getattr(layer, "_frank_preloaded_frk1", False):
            if getattr(layer, "_frank_use_marlin", False):
                dev = layer.frank_marlin_qweight.device
                if getattr(layer, "frank_comp_a", None) is not None and layer.frank_comp_a.device != dev:
                    layer.frank_comp_a = layer.frank_comp_a.to(dev).contiguous()
                    layer.frank_comp_b = layer.frank_comp_b.to(dev).contiguous()
                if want_offload:
                    offload_frank_linear_to_cpu(layer)
                return
            w_dummy = getattr(layer, "weight", None)
            dev = w_dummy.device if w_dummy is not None else layer.frank_w_packed.device
            if layer.frank_w_packed.device != dev:
                layer.frank_w_packed = layer.frank_w_packed.to(dev).contiguous()
                layer.frank_w_scales = layer.frank_w_scales.to(dev).contiguous()
            if getattr(layer, "frank_comp_a", None) is not None and layer.frank_comp_a.device != dev:
                layer.frank_comp_a = layer.frank_comp_a.to(dev).contiguous()
                layer.frank_comp_b = layer.frank_comp_b.to(dev).contiguous()
            layer._frank_use_triton = bool(triton_available(dev))
            layer._frank_qtensor = True
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            if getattr(layer, "_frank_mode", None) != FrankMode.MODE_C_SLAB:
                _maybe_repack_layer_for_marlin(layer, dev, act_dtype)
            if want_offload:
                offload_frank_linear_to_cpu(layer)
            return

        w = getattr(layer, "weight", None)
        if w is None or w.ndim != 2 or w.numel() == 0 or getattr(layer, "_frank_qtensor", None) is not None:
            return
        k_dim = int(w.shape[1])
        if k_dim % 32 != 0:
            # Keep non-32-aligned edge projections unquantized rather than violating nested geometry
            return

        dev = w.device
        act_dtype = w.dtype if w.dtype in (torch.bfloat16, torch.float16) else act_dtype
        wf = w.detach().to(torch.float32)
        assert_finite_weight(wf, f"{self.prefix or 'layer'}.weight")
        mode = self.layer_mode
        if mode == FrankMode.FP8_BLK128:
            packed, scales = _quantize_signed_e4m3_rows(wf)
            layer.register_buffer("frank_w_packed", packed.to(dev).contiguous())
            layer.register_buffer("frank_w_scales", scales.to(dev).contiguous())
            layer._frank_mode = mode
            layer._frank_mode_int = int(mode)
            layer._frank_shape = (int(w.shape[0]), k_dim)
            layer._frank_out_features = int(w.shape[0])
            layer._frank_in_features = k_dim
            layer._frank_s_global = 1.0
            layer._frank_group_size = k_dim
            layer._frank_rot_seed = 0
            layer._frank_mx_bits = 8
            layer._frank_use_triton = bool(triton_available(dev))
            layer._frank_qtensor = True
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            _maybe_repack_layer_for_marlin(layer, dev, act_dtype)
            if want_offload:
                offload_frank_linear_to_cpu(layer)
            return

        if mode == FrankMode.MODE_C_SLAB:
            mc = quantize_mode_c(wf, n16=48)
            layer.register_buffer("frank_w_packed", mc.slab_payload.to(dev).contiguous())
            layer.register_buffer("frank_w_scales", mc.row_scales.to(dev).contiguous())
            layer._frank_mode = mode
            layer._frank_mode_int = int(mode)
            layer._frank_shape = (int(w.shape[0]), k_dim)
            layer._frank_out_features = int(w.shape[0])
            layer._frank_in_features = k_dim
            layer._frank_s_global = 1.0
            layer._frank_group_size = 16
            layer._frank_rot_seed = 0
            layer._frank_mx_bits = 3
            layer._frank_mode_c_n16 = int(mc.n16)
            layer._frank_mode_c_unpadded_bytes = int(mc.unpadded_expert_bytes)
            layer._frank_use_triton = bool(triton_available(dev))
            layer._frank_qtensor = True
            if "weight" in layer._parameters:
                del layer._parameters["weight"]
            if want_offload:
                offload_frank_linear_to_cpu(layer)
            return

        if mode == FrankMode.MODE_N_NVFP4:
            qt: Any = quantize_nvfp4(wf)
        elif mode == FrankMode.MODE_N_INT4_G128:
            gs = 128 if k_dim % 128 == 0 else 32
            qt = quantize_int4_uint4b8(wf, group_size=gs)
        elif mode == FrankMode.MODE_M_MXFP4_H32:
            qt = quantize_mxfp4(wf, rot_seed=self.quant_config.rot_seed)
        elif mode == FrankMode.MODE_M_MXFP6_H32:
            qt = quantize_mxfp6(wf, rot_seed=self.quant_config.rot_seed)
        else:
            qt = quantize_nvfp4(wf)

        layer.register_buffer("frank_w_packed", qt.w_packed.to(dev).contiguous())
        layer.register_buffer("frank_w_scales", qt.w_scales.to(dev).contiguous())
        layer._frank_mode = mode
        layer._frank_mode_int = int(mode)
        layer._frank_shape = (int(w.shape[0]), k_dim)
        layer._frank_out_features = int(w.shape[0])
        layer._frank_in_features = k_dim
        layer._frank_s_global = float(getattr(qt, "s_global", 1.0))
        layer._frank_group_size = int(getattr(qt, "group_size", 16))
        layer._frank_rot_seed = int(getattr(qt, "rot_seed", 0))
        layer._frank_mx_bits = int(getattr(qt, "bits", 4))
        layer._frank_use_triton = bool(triton_available(dev))
        layer._frank_qtensor = True

        # Release BF16 weight parameter to reclaim VRAM immediately
        if "weight" in layer._parameters:
            del layer._parameters["weight"]
        _maybe_repack_layer_for_marlin(layer, dev, act_dtype)
        if want_offload:
            offload_frank_linear_to_cpu(layer)

    def _reconstruct_typed(self, layer: nn.Module) -> Any:
        mode = layer._frank_mode
        shape = layer._frank_shape
        if mode == FrankMode.MODE_N_NVFP4:
            return NVFP4Tensor(
                w_packed=layer.frank_w_packed,
                w_scales=layer.frank_w_scales,
                s_global=layer._frank_s_global,
                shape=shape,
                group_size=layer._frank_group_size,
            )
        if mode == FrankMode.MODE_N_INT4_G128:
            return INT4Uint4b8Tensor(
                w_packed=layer.frank_w_packed,
                w_scales=layer.frank_w_scales,
                shape=shape,
                group_size=layer._frank_group_size,
            )
        return MXTensor(
            w_packed=layer.frank_w_packed,
            w_scales=layer.frank_w_scales,
            shape=shape,
            rot_seed=layer._frank_rot_seed,
            bits=layer._frank_mx_bits,
            group_size=layer._frank_group_size,
            mode=mode,
        )

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if not getattr(layer, "_frank_qtensor", None):
            return F.linear(x, layer.weight, bias)

        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], int(layer._frank_out_features)))

        # Pinned-host-RAM layer streaming (`FRANK_CPU_OFFLOAD_LAYERS`):
        # Stage this single layer's packed buffers into ONE reusable GPU scratch buffer (0 B permanent VRAM!)
        if getattr(layer, "_frank_cpu_offloaded", False):
            state: FrankCPUOffloadState = layer._frank_cpu_offload
            if state.use_marlin:
                cpu_list = [
                    state._buffers.get("frank_marlin_qweight"),
                    state._buffers.get("frank_marlin_scales"),
                    state._buffers.get("frank_marlin_global_scale"),
                    state._buffers.get("frank_comp_a"),
                    state._buffers.get("frank_comp_b"),
                ]
                mq, ms, mgs, comp_a, comp_b = (
                    _get_scratch_pool(x.device).stage_tensors(cpu_list)
                    if x.is_cuda
                    else cpu_list
                )
                assert mq is not None and ms is not None
                if hasattr(getattr(torch.ops, "frank", None), "marlin_linear"):
                    return torch.ops.frank.marlin_linear(
                        x, mq, ms, mgs, bias, comp_a, comp_b,
                        layer._frank_mode_int,
                        layer._frank_out_features,
                        layer._frank_in_features,
                        layer._frank_marlin_padded_n,
                        layer._frank_marlin_padded_k,
                        layer._frank_rot_seed,
                    )
                return _frank_marlin_linear_impl(
                    x, mq, ms, mgs, bias, comp_a, comp_b,
                    layer._frank_mode_int,
                    layer._frank_out_features,
                    layer._frank_in_features,
                    layer._frank_marlin_padded_n,
                    layer._frank_marlin_padded_k,
                    layer._frank_rot_seed,
                )

            cpu_list = [
                state._buffers.get("frank_w_packed"),
                state._buffers.get("frank_w_scales"),
                state._buffers.get("frank_comp_a"),
                state._buffers.get("frank_comp_b"),
            ]
            wp, ws, comp_a, comp_b = (
                _get_scratch_pool(x.device).stage_tensors(cpu_list)
                if x.is_cuda
                else cpu_list
            )
            assert wp is not None and ws is not None
            use_tri = bool(triton_available(x.device) and x.is_cuda)
            if layer._frank_mode == FrankMode.MODE_C_SLAB:
                n16 = int(getattr(layer, "_frank_mode_c_n16", 48))
                unpad = int(getattr(layer, "_frank_mode_c_unpadded_bytes", 0))
                if hasattr(getattr(torch.ops, "frank", None), "mode_c_linear"):
                    y = torch.ops.frank.mode_c_linear(
                        x, wp, ws, bias, n16,
                        layer._frank_out_features, layer._frank_in_features, unpad, use_tri,
                    )
                else:
                    y = _frank_mode_c_linear_impl(
                        x, wp, ws, bias, n16,
                        layer._frank_out_features, layer._frank_in_features, unpad, use_tri,
                    )
            elif hasattr(getattr(torch.ops, "frank", None), "linear"):
                y = torch.ops.frank.linear(
                    x, wp, ws, bias,
                    layer._frank_mode_int,
                    layer._frank_out_features,
                    layer._frank_in_features,
                    layer._frank_s_global,
                    layer._frank_group_size,
                    layer._frank_rot_seed,
                    layer._frank_mx_bits,
                    use_tri,
                )
            else:
                y = _frank_linear_impl(
                    x, wp, ws, bias,
                    layer._frank_mode_int,
                    layer._frank_out_features,
                    layer._frank_in_features,
                    layer._frank_s_global,
                    layer._frank_group_size,
                    layer._frank_rot_seed,
                    layer._frank_mx_bits,
                    use_tri,
                )
            if comp_a is not None and comp_b is not None:
                x_c = x if x.dtype == comp_a.dtype else x.to(comp_a.dtype)
                y_c = F.linear(F.linear(x_c, comp_a), comp_b)
                y = y + (y_c if y_c.dtype == y.dtype else y_c.to(y.dtype))
            return y

        comp_a = getattr(layer, "frank_comp_a", None)
        comp_b = getattr(layer, "frank_comp_b", None)

        if getattr(layer, "_frank_use_marlin", False):
            if hasattr(getattr(torch.ops, "frank", None), "marlin_linear"):
                return torch.ops.frank.marlin_linear(
                    x,
                    layer.frank_marlin_qweight,
                    layer.frank_marlin_scales,
                    layer.frank_marlin_global_scale,
                    bias,
                    comp_a,
                    comp_b,
                    layer._frank_mode_int,
                    layer._frank_out_features,
                    layer._frank_in_features,
                    layer._frank_marlin_padded_n,
                    layer._frank_marlin_padded_k,
                    layer._frank_rot_seed,
                )
            return _frank_marlin_linear_impl(
                x,
                layer.frank_marlin_qweight,
                layer.frank_marlin_scales,
                layer.frank_marlin_global_scale,
                bias,
                comp_a,
                comp_b,
                layer._frank_mode_int,
                layer._frank_out_features,
                layer._frank_in_features,
                layer._frank_marlin_padded_n,
                layer._frank_marlin_padded_k,
                layer._frank_rot_seed,
            )

        if layer._frank_mode == FrankMode.MODE_C_SLAB:
            n16 = int(getattr(layer, "_frank_mode_c_n16", 48))
            unpad = int(getattr(layer, "_frank_mode_c_unpadded_bytes", 0))
            if hasattr(getattr(torch.ops, "frank", None), "mode_c_linear"):
                y = torch.ops.frank.mode_c_linear(
                    x,
                    layer.frank_w_packed,
                    layer.frank_w_scales,
                    bias,
                    n16,
                    layer._frank_out_features,
                    layer._frank_in_features,
                    unpad,
                    layer._frank_use_triton,
                )
            else:
                y = _frank_mode_c_linear_impl(
                    x,
                    layer.frank_w_packed,
                    layer.frank_w_scales,
                    bias,
                    n16,
                    layer._frank_out_features,
                    layer._frank_in_features,
                    unpad,
                    layer._frank_use_triton,
                )
            if comp_a is not None and comp_b is not None:
                x_c = x if x.dtype == comp_a.dtype else x.to(comp_a.dtype)
                y_c = F.linear(F.linear(x_c, comp_a), comp_b)
                y = y + (y_c if y_c.dtype == y.dtype else y_c.to(y.dtype))
            return y

        # Single opaque custom_op node so torch.compile(fullgraph=True) / vLLM aot_compile_fullgraph
        # captures zero graph breaks and preserves dynamic M<=16 (Triton GEMV) vs M>16 (prefill) dispatch!
        if hasattr(getattr(torch.ops, "frank", None), "linear"):
            y = torch.ops.frank.linear(
                x,
                layer.frank_w_packed,
                layer.frank_w_scales,
                bias,
                layer._frank_mode_int,
                layer._frank_out_features,
                layer._frank_in_features,
                layer._frank_s_global,
                layer._frank_group_size,
                layer._frank_rot_seed,
                layer._frank_mx_bits,
                layer._frank_use_triton,
            )
        else:
            y = _frank_linear_impl(
                x,
                layer.frank_w_packed,
                layer.frank_w_scales,
                bias,
                layer._frank_mode_int,
                layer._frank_out_features,
                layer._frank_in_features,
                layer._frank_s_global,
                layer._frank_group_size,
                layer._frank_rot_seed,
                layer._frank_mx_bits,
                layer._frank_use_triton,
            )
        if comp_a is not None and comp_b is not None:
            x_c = x if x.dtype == comp_a.dtype else x.to(comp_a.dtype)
            y_c = F.linear(F.linear(x_c, comp_a), comp_b)
            y = y + (y_c if y_c.dtype == y.dtype else y_c.to(y.dtype))
        return y


class FrankFusedMoEMethod(_VLLM_FUSED_MOE_METHOD_BASE):
    """vLLM FusedMoE method executing Frank 3D packed NVFP4 or FP8-row experts via stock vLLM Marlin/FP4/FP8 MoE."""

    def __init__(
        self,
        quant_config: "FrankQuantizationConfig",
        moe_config: Any,
        prefix: str = "",
    ) -> None:
        if _VLLM_FUSED_MOE_METHOD_BASE is not object:
            super().__init__(moe_config)
        self.quant_config = quant_config
        self.moe = moe_config
        self.prefix = prefix
        self.use_a16 = True
        self.uses_input_scales = False
        self.per_token_activation = False
        self.moe_kernel: Any = None
        self.nvfp4_backend: Any = None
        self.experts_cls: Any = None
        self.fp8_backend: Any = None
        self.fp8_experts_cls: Any = None
        self._active_kind: str = "nvfp4"
        if _HAVE_VLLM_RUNTIME:
            from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
                select_nvfp4_moe_backend,
            )
            from vllm.model_executor.layers.quantization.utils.quant_utils import (
                kNvfp4Static,
            )

            self.nvfp4_backend, self.experts_cls = select_nvfp4_moe_backend(
                config=self.moe,
                weight_key=kNvfp4Static,
                activation_key=None,
            )

    def create_weights(
        self,
        layer: nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        layer.num_experts = int(num_experts)
        layer.hidden_size = int(hidden_size)
        layer.intermediate_size_per_partition = int(intermediate_size_per_partition)
        layer.params_dtype = params_dtype
        layer.quant_config = self.quant_config
        layer._frank_moe_preloaded = False
        w13_num_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        layer._frank_moe_extra_weight_attrs = dict(extra_weight_attrs)

        if getattr(self.quant_config, "is_prequantized", False):
            # 0-byte device-bearing placeholders so 256-expert MoEs never OOM before FRK1 attach!
            w13 = nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
            w2 = nn.Parameter(torch.empty((0,), dtype=params_dtype), requires_grad=False)
        else:
            w13 = nn.Parameter(
                torch.empty(num_experts, w13_num_shards * intermediate_size_per_partition, hidden_size, dtype=params_dtype),
                requires_grad=False,
            )
            w2 = nn.Parameter(
                torch.empty(num_experts, hidden_size, intermediate_size_per_partition, dtype=params_dtype),
                requires_grad=False,
            )
            if _VLLM_SET_WEIGHT_ATTRS is not None:
                _VLLM_SET_WEIGHT_ATTRS(w13, extra_weight_attrs)
                _VLLM_SET_WEIGHT_ATTRS(w2, extra_weight_attrs)
        layer.register_parameter("w13_weight", w13)
        layer.register_parameter("w2_weight", w2)
        layer.register_buffer("frank_moe_comp_a", None)
        layer.register_buffer("frank_moe_comp_b", None)

    def _materialize_fallback_weights(self, layer: nn.Module) -> None:
        """Lazily allocate BF16 expert weights only if a layer could not direct-attach from FRK1."""
        if layer.w13_weight.numel() > 0:
            return
        dev = layer.w13_weight.device
        dt = getattr(layer, "params_dtype", torch.bfloat16)
        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        extra = getattr(layer, "_frank_moe_extra_weight_attrs", {})
        w13 = nn.Parameter(
            torch.empty(layer.num_experts, w13_shards * layer.intermediate_size_per_partition, layer.hidden_size, device=dev, dtype=dt),
            requires_grad=False,
        )
        w2 = nn.Parameter(
            torch.empty(layer.num_experts, layer.hidden_size, layer.intermediate_size_per_partition, device=dev, dtype=dt),
            requires_grad=False,
        )
        if _VLLM_SET_WEIGHT_ATTRS is not None and extra:
            _VLLM_SET_WEIGHT_ATTRS(w13, extra)
            _VLLM_SET_WEIGHT_ATTRS(w2, extra)
        layer.register_parameter("w13_weight", w13)
        layer.register_parameter("w2_weight", w2)
        layer.register_buffer("frank_moe_comp_a", None)
        layer.register_buffer("frank_moe_comp_b", None)

    def get_fused_moe_quant_config(self, layer: nn.Module) -> Any:
        if self._active_kind in ("mode_c", "mxfp4", "moe_cache"):
            from vllm.model_executor.layers.fused_moe.config import FUSED_MOE_UNQUANTIZED_CONFIG

            return FUSED_MOE_UNQUANTIZED_CONFIG
        if self._active_kind == "fp8":
            from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
                make_fp8_moe_quant_config,
            )

            return make_fp8_moe_quant_config(
                fp8_backend=self.fp8_backend,
                w1_scale=layer.w13_weight_scale,
                w2_scale=layer.w2_weight_scale,
                a1_scale=None,
                a2_scale=None,
                per_out_ch_quant=True,
                swiglu_limit=getattr(layer, "swiglu_limit", None),
                gemm1_alpha=getattr(layer, "swiglu_alpha", None),
                gemm1_beta=getattr(layer, "swiglu_beta", None),
                layer=layer,
            )
        from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
            make_nvfp4_moe_quant_config,
        )

        return make_nvfp4_moe_quant_config(
            backend=self.nvfp4_backend,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            w13_scale_2=layer.w13_weight_scale_2,
            w2_scale_2=layer.w2_weight_scale_2,
            a13_scale=None,
            a2_scale=None,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            swiglu_alpha=getattr(layer, "swiglu_alpha", None),
            swiglu_beta=getattr(layer, "swiglu_beta", None),
            layer=layer,
            use_a16=True,
        )

    def _build_moe_kernel(self, layer: nn.Module) -> None:
        from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
            make_nvfp4_moe_kernel,
        )

        self.moe_quant_config = self.get_fused_moe_quant_config(layer)
        assert self.experts_cls is not None
        self.moe_kernel = make_nvfp4_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.experts_cls,
            backend=self.nvfp4_backend,
            routing_tables=layer._expert_routing_tables(),
            per_token_activation=False,
        )
        self.moe_kernel.fused_experts.keep_constants(layer)
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def _build_fp8_moe_kernel(self, layer: nn.Module) -> None:
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
            make_fp8_moe_kernel,
            make_fp8_moe_quant_config,
        )

        self.moe_quant_config = make_fp8_moe_quant_config(
            fp8_backend=self.fp8_backend,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a1_scale=None,
            a2_scale=None,
            per_out_ch_quant=True,
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            layer=layer,
        )
        assert self.fp8_experts_cls is not None
        self.moe_kernel = make_fp8_moe_kernel(
            moe_quant_config=self.moe_quant_config,
            moe_config=self.moe,
            experts_cls=self.fp8_experts_cls,
            fp8_backend=self.fp8_backend,
            routing_tables=layer._expert_routing_tables(),
        )
        self.moe_kernel.fused_experts.keep_constants(layer)
        self.moe_kernel.fused_experts.process_weights_after_loading(layer)

    def _install_moe_cache(
        self,
        layer: nn.Module,
        kind: str,
        tensors: Dict[str, Optional[torch.Tensor]],
        e_cnt: int,
        k_gpu: int,
        dev: torch.device,
        expert_hotness: Optional[Sequence[float]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        hot_ids, cold_ids = _select_hot_cold_expert_order(e_cnt, k_gpu, expert_hotness)
        hot_idx = torch.tensor(hot_ids, dtype=torch.long)
        cold_idx = torch.tensor(cold_ids, dtype=torch.long)
        hot_t: Dict[str, Optional[torch.Tensor]] = {}
        cold_t: Dict[str, Optional[torch.Tensor]] = {}
        for name, t in tensors.items():
            if t is None:
                hot_t[name] = None
                cold_t[name] = None
            else:
                h_slice = (
                    t.index_select(0, hot_idx.to(t.device))
                    if k_gpu > 0
                    else t.new_empty((0, *t.shape[1:]))
                )
                c_slice = (
                    t.index_select(0, cold_idx.to(t.device))
                    if len(cold_ids) > 0
                    else t.new_empty((0, *t.shape[1:]))
                )
                hot_t[name] = h_slice.to(dev).contiguous()
                cold_t[name] = c_slice.to("cpu").contiguous()
        if kind != "mode_c" and dev.type == "cuda":
            mods = _get_vllm_marlin_modules()
            if mods is not None and hasattr(mods[0], "get_marlin_workspace"):
                mods[0].get_marlin_workspace(dev)
        layer.frank_moe_cache = FrankMoECache(
            kind=kind,
            num_experts=e_cnt,
            num_gpu_experts=k_gpu,
            hot_tensors=hot_t,
            cold_tensors=cold_t,
            hot_ids=hot_ids,
            cold_ids=cold_ids,
            device=dev,
            meta=meta,
        )
        # Release full-E parameter/buffer allocations so ONLY K hot experts occupy permanent GPU VRAM!
        for pname in (
            "w13_weight",
            "w2_weight",
            "w13_weight_scale",
            "w2_weight_scale",
            "w13_weight_scale_2",
            "w2_weight_scale_2",
        ):
            if pname in layer._parameters:
                layer.register_parameter(
                    pname,
                    nn.Parameter(torch.empty((0,), device=dev, dtype=torch.bfloat16), requires_grad=False),
                )
        for bname in ("frank_mc_w13_slab", "frank_mc_w13_scales", "frank_mc_w2_slab", "frank_mc_w2_scales"):
            if bname in layer._buffers:
                del layer._buffers[bname]
        self._active_kind = "moe_cache"
        layer._frank_moe_preloaded = True

    def attach_frk1_fp8_experts(
        self,
        layer: nn.Module,
        w13_fp8: torch.Tensor,
        w13_scales: torch.Tensor,
        w2_fp8: torch.Tensor,
        w2_scales: torch.Tensor,
        *,
        expert_hotness: Optional[Sequence[float]] = None,
        gpu_experts: Optional[int] = None,
        cache_frac: Optional[float] = None,
    ) -> bool:
        """Directly attach pre-quantized 3D FP8-row MoE experts via stock vLLM Marlin W8A16 FP8 MoE (1 B/param!)."""
        from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
            convert_to_fp8_moe_kernel_format,
            create_fp8_quant_key,
            select_fp8_moe_backend,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
        from vllm.model_executor.utils import replace_parameter

        e_cnt = int(layer.num_experts)
        h_dim = int(layer.hidden_size)
        n_inter = int(layer.intermediate_size_per_partition)
        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        if (
            w13_fp8.numel() != e_cnt * w13_shards * n_inter * h_dim
            or w2_fp8.numel() != e_cnt * h_dim * n_inter
            or w13_scales.numel() != e_cnt * w13_shards * n_inter
            or w2_scales.numel() != e_cnt * h_dim
        ):
            return False

        if self.fp8_backend is None:
            w_key = create_fp8_quant_key(static=True, group_shape=GroupShape.PER_CHANNEL)
            self.fp8_backend, self.fp8_experts_cls = select_fp8_moe_backend(
                config=self.moe,
                weight_key=w_key,
                activation_key=None,
            )
        if self.fp8_experts_cls is None:
            return False

        dev = layer.w13_weight.device
        if dev.type == "meta":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        layer.orig_dtype = getattr(layer, "params_dtype", torch.bfloat16)

        w13_t = w13_fp8.view(torch.float8_e4m3fn).view(e_cnt, w13_shards * n_inter, h_dim).to(dev).contiguous()
        w2_t = w2_fp8.view(torch.float8_e4m3fn).view(e_cnt, h_dim, n_inter).to(dev).contiguous()
        w13_s = w13_scales.to(device=dev, dtype=torch.float32).view(e_cnt, w13_shards * n_inter).contiguous()
        w2_s = w2_scales.to(device=dev, dtype=torch.float32).view(e_cnt, h_dim).contiguous()

        import inspect

        conv_params = inspect.signature(convert_to_fp8_moe_kernel_format).parameters
        conv_first = (
            {"experts_cls": self.fp8_experts_cls}
            if "experts_cls" in conv_params
            else {"fp8_backend": self.fp8_backend}
        )
        w13_k, w2_k, w13_sk, w2_sk = convert_to_fp8_moe_kernel_format(
            **conv_first,
            layer=layer,
            w13=w13_t,
            w2=w2_t,
            w13_scale=w13_s,
            w2_scale=w2_s,
            w13_input_scale=None,
            w2_input_scale=None,
        )
        del w13_t, w2_t, w13_s, w2_s
        k_gpu = resolve_moe_cache_num_gpu_experts(e_cnt, gpu_experts=gpu_experts, cache_frac=cache_frac)
        if k_gpu is not None:
            self._install_moe_cache(
                layer,
                kind="fp8",
                tensors={
                    "w13_weight": w13_k,
                    "w2_weight": w2_k,
                    "w13_weight_scale": w13_sk,
                    "w2_weight_scale": w2_sk,
                },
                e_cnt=e_cnt,
                k_gpu=k_gpu,
                dev=dev,
                expert_hotness=expert_hotness,
            )
            return True

        replace_parameter(layer, "w13_weight", w13_k)
        layer.register_parameter("w13_weight_scale", nn.Parameter(w13_sk, requires_grad=False))
        replace_parameter(layer, "w2_weight", w2_k)
        layer.register_parameter("w2_weight_scale", nn.Parameter(w2_sk, requires_grad=False))
        self._active_kind = "fp8"
        layer._frank_moe_preloaded = True
        self._build_fp8_moe_kernel(layer)
        return True

    def attach_frk1_mode_c_experts(
        self,
        layer: nn.Module,
        w13_mc: Any,
        w2_mc: Any,
        *,
        expert_hotness: Optional[Sequence[float]] = None,
        gpu_experts: Optional[int] = None,
        cache_frac: Optional[float] = None,
    ) -> bool:
        """Keep 3D Mode-C (2.75-3.00 bpw) MoE slabs natively on GPU (or hot/cold `FrankMoECache`), 0 BF16 expansion!"""
        if not (isinstance(w13_mc, ModeCSlabTensor) and isinstance(w2_mc, ModeCSlabTensor)):
            return False
        e_cnt = int(layer.num_experts)
        h_dim = int(layer.hidden_size)
        n_inter = int(layer.intermediate_size_per_partition)
        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        if (
            tuple(w13_mc.shape) != (e_cnt, w13_shards * n_inter, h_dim)
            or tuple(w2_mc.shape) != (e_cnt, h_dim, n_inter)
        ):
            return False
        dev = layer.w13_weight.device
        if dev.type == "meta":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        k_gpu = resolve_moe_cache_num_gpu_experts(e_cnt, gpu_experts=gpu_experts, cache_frac=cache_frac)
        if k_gpu is not None:
            # Split directly on source device (typically CPU) so cold experts NEVER touch GPU VRAM!
            self._install_moe_cache(
                layer,
                kind="mode_c",
                tensors={
                    "w13_slab": w13_mc.slab_payload,
                    "w13_scales": w13_mc.row_scales,
                    "w2_slab": w2_mc.slab_payload,
                    "w2_scales": w2_mc.row_scales,
                },
                e_cnt=e_cnt,
                k_gpu=k_gpu,
                dev=dev,
                expert_hotness=expert_hotness,
                meta={
                    "n16_13": int(w13_mc.n16),
                    "n16_2": int(w2_mc.n16),
                    "unpad_13": int(w13_mc.unpadded_expert_bytes),
                    "unpad_2": int(w2_mc.unpadded_expert_bytes),
                    "inter_size": n_inter,
                    "hidden_size": h_dim,
                },
            )
            return True

        layer.register_buffer("frank_mc_w13_slab", w13_mc.slab_payload.to(dev).contiguous())
        layer.register_buffer("frank_mc_w13_scales", w13_mc.row_scales.to(dev).contiguous())
        layer.register_buffer("frank_mc_w2_slab", w2_mc.slab_payload.to(dev).contiguous())
        layer.register_buffer("frank_mc_w2_scales", w2_mc.row_scales.to(dev).contiguous())
        layer._frank_mc_w13_meta = (int(w13_mc.n16), int(w13_mc.unpadded_expert_bytes), w13_shards * n_inter, h_dim)
        layer._frank_mc_w2_meta = (int(w2_mc.n16), int(w2_mc.unpadded_expert_bytes), h_dim, n_inter)
        layer._frank_mc_use_triton = bool(triton_available(dev))
        self._active_kind = "mode_c"
        layer._frank_moe_preloaded = True
        return True

    def attach_frk1_mxfp4_experts(
        self,
        layer: nn.Module,
        w13_mx: MXTensor,
        w2_mx: MXTensor,
        *,
        expert_hotness: Optional[Sequence[float]] = None,
        gpu_experts: Optional[int] = None,
        cache_frac: Optional[float] = None,
    ) -> bool:
        """Directly attach pre-quantized 3D MXFP4 (+ optional H_32) experts via Marlin MXFP4 MoE (0 BF16 spike, 0 double-quant!)."""
        if not (isinstance(w13_mx, MXTensor) and isinstance(w2_mx, MXTensor)):
            return False
        if w13_mx.mode != FrankMode.MODE_M_MXFP4_H32 or w2_mx.mode != FrankMode.MODE_M_MXFP4_H32:
            return False
        e_cnt = int(layer.num_experts)
        h_dim = int(layer.hidden_size)
        n_inter = int(layer.intermediate_size_per_partition)
        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        if w13_mx.shape != (e_cnt * w13_shards * n_inter, h_dim) or w2_mx.shape != (e_cnt * h_dim, n_inter):
            return False
        if h_dim % 32 != 0 or n_inter % 32 != 0:
            return False
        dev = layer.w13_weight.device
        if dev.type == "meta":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not _marlin_enabled_for_device(dev):
            return False
        try:
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
                prepare_moe_mxfp4_layer_for_marlin,
            )
            from vllm.model_executor.utils import replace_parameter
        except Exception:
            return False

        w13_p = w13_mx.w_packed.view(e_cnt, w13_shards * n_inter, h_dim // 2).to(dev).contiguous()
        w13_s = w13_mx.w_scales.view(e_cnt, w13_shards * n_inter, h_dim // 32).to(dev).contiguous()
        w2_p = w2_mx.w_packed.view(e_cnt, h_dim, n_inter // 2).to(dev).contiguous()
        w2_s = w2_mx.w_scales.view(e_cnt, h_dim, n_inter // 32).to(dev).contiguous()

        w13_k, w2_k, w13_sk, w2_sk, _, _ = prepare_moe_mxfp4_layer_for_marlin(
            layer, w13_p, w2_p, w13_s, w2_s, None, None
        )
        del w13_p, w13_s, w2_p, w2_s
        k_gpu = resolve_moe_cache_num_gpu_experts(e_cnt, gpu_experts=gpu_experts, cache_frac=cache_frac)
        if k_gpu is not None:
            self._install_moe_cache(
                layer,
                kind="mxfp4",
                tensors={
                    "w13_weight": w13_k,
                    "w2_weight": w2_k,
                    "w13_weight_scale": w13_sk,
                    "w2_weight_scale": w2_sk,
                },
                e_cnt=e_cnt,
                k_gpu=k_gpu,
                dev=dev,
                expert_hotness=expert_hotness,
                meta={"rot_seed_13": int(w13_mx.rot_seed), "rot_seed_2": int(w2_mx.rot_seed)},
            )
            return True

        # Pre-warm vLLM's shared MoE Marlin workspace outside CUDA graph capture
        mods = _get_vllm_marlin_modules()
        if mods is not None and hasattr(mods[0], "get_marlin_workspace"):
            mods[0].get_marlin_workspace(dev)
        replace_parameter(layer, "w13_weight", w13_k.contiguous())
        layer.register_parameter("w13_weight_scale", nn.Parameter(w13_sk.contiguous(), requires_grad=False))
        replace_parameter(layer, "w2_weight", w2_k.contiguous())
        layer.register_parameter("w2_weight_scale", nn.Parameter(w2_sk.contiguous(), requires_grad=False))
        layer._frank_mxfp4_rot_seed_13 = int(w13_mx.rot_seed)
        layer._frank_mxfp4_rot_seed_2 = int(w2_mx.rot_seed)
        self._active_kind = "mxfp4"
        layer._frank_moe_preloaded = True
        return True

    def _apply_mxfp4_marlin(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Execute 3D MXFP4 (+ optional block-local H_32) MoE directly via vLLM Marlin PTX MoE."""
        if int(x.shape[0]) == 0:
            return torch.empty_like(x)
        from vllm.model_executor.layers.fused_moe.activation import apply_moe_activation
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
        from vllm.scalar_type import scalar_types

        rot13 = int(getattr(layer, "_frank_mxfp4_rot_seed_13", 0))
        rot2 = int(getattr(layer, "_frank_mxfp4_rot_seed_2", 0))
        target_dtype = getattr(layer, "params_dtype", x.dtype)
        if target_dtype not in (torch.bfloat16, torch.float16):
            target_dtype = torch.bfloat16
        x_in = x if x.dtype == target_dtype else x.to(target_dtype)
        if not x_in.is_contiguous():
            x_in = x_in.contiguous()
        if rot13 != 0:
            x_in = fast_block_u32_triton(x_in, rot13).to(target_dtype).contiguous()

        act_fn = None
        if rot2 != 0:
            def _act_and_rotate(activation, output_buf, input_buf, topk_ids=None, expert_map=None):
                apply_moe_activation(
                    activation,
                    output_buf,
                    input_buf,
                    topk_ids=topk_ids,
                    expert_map=expert_map,
                )
                rot_act = fast_block_u32_triton(output_buf, rot2)
                output_buf.copy_(rot_act if rot_act.dtype == output_buf.dtype else rot_act.to(output_buf.dtype))
            act_fn = _act_and_rotate

        mods = _get_vllm_marlin_modules()
        ws = (
            mods[0].get_marlin_workspace(x_in.device)
            if mods is not None and hasattr(mods[0], "get_marlin_workspace")
            else None
        )
        tw = topk_weights if topk_weights.dtype == torch.float32 else topk_weights.to(torch.float32)
        out = fused_marlin_moe(
            hidden_states=x_in,
            w1=layer.w13_weight,
            w2=layer.w2_weight,
            bias1=None,
            bias2=None,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            topk_weights=tw,
            topk_ids=topk_ids,
            quant_type_id=scalar_types.float4_e2m1f.id,
            apply_router_weight_on_input=bool(getattr(layer, "apply_router_weight_on_input", False)),
            global_num_experts=int(getattr(layer, "global_num_experts", -1)),
            activation=layer.activation,
            activation_func=act_fn,
            expert_map=getattr(layer, "expert_map", None),
            workspace=ws,
        )
        return out if out.dtype == x.dtype else out.to(x.dtype)

    def attach_frk1_moe_compensator(self, layer: nn.Module, comp: Any) -> bool:
        """Attach per-expert BF16 outer residual compensator (`[E, r, H]`, `[E, H, r]`) onto MoE layer."""
        if not (hasattr(comp, "a_weight") and hasattr(comp, "b_weight")):
            return False
        if int(comp.a_weight.shape[0]) != int(layer.num_experts) or int(comp.a_weight.shape[2]) != int(layer.hidden_size):
            return False
        buf = getattr(layer, "frank_mc_w13_slab", None)
        if buf is None and getattr(layer, "frank_moe_cache", None) is not None:
            buf = layer.frank_moe_cache.gpu_slot_map
        if buf is None:
            buf = layer.w13_weight
        dev = buf.device
        dt = getattr(layer, "params_dtype", torch.bfloat16)
        layer.register_buffer("frank_moe_comp_a", comp.a_weight.to(device=dev, dtype=dt).contiguous())
        layer.register_buffer("frank_moe_comp_b", comp.b_weight.to(device=dev, dtype=dt).contiguous())
        return True

    def _apply_mode_c_active(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        """CUDA-graph-safe fused 3D Mode-C 0x3600 MoE execution (zero CPU-GPU syncs, zero BF16 expansion)."""
        n16_13, unpad_13, _n13, h_dim = layer._frank_mc_w13_meta
        n16_2, unpad_2, _n2, n_inter = layer._frank_mc_w2_meta
        emap = getattr(layer, "expert_map", None)
        apply_on_in = bool(getattr(layer, "apply_router_weight_on_input", False))
        use_triton = bool(
            getattr(layer, "_frank_mc_use_triton", triton_available(x.device))
            and x.is_cuda
            and layer.frank_mc_w13_slab.is_cuda
        )
        if hasattr(getattr(torch.ops, "frank", None), "mode_c_moe"):
            return torch.ops.frank.mode_c_moe(
                x,
                layer.frank_mc_w13_slab,
                layer.frank_mc_w13_scales,
                layer.frank_mc_w2_slab,
                layer.frank_mc_w2_scales,
                topk_weights,
                topk_ids,
                emap,
                int(n16_13),
                int(n16_2),
                int(unpad_13),
                int(unpad_2),
                int(n_inter),
                int(h_dim),
                apply_on_in,
                use_triton,
            )
        return _frank_mode_c_moe_impl(
            x,
            layer.frank_mc_w13_slab,
            layer.frank_mc_w13_scales,
            layer.frank_mc_w2_slab,
            layer.frank_mc_w2_scales,
            topk_weights,
            topk_ids,
            emap,
            int(n16_13),
            int(n16_2),
            int(unpad_13),
            int(unpad_2),
            int(n_inter),
            int(h_dim),
            apply_on_in,
            use_triton,
        )

    def attach_frk1_experts(
        self,
        layer: nn.Module,
        w13_nv: NVFP4Tensor,
        w2_nv: NVFP4Tensor,
        *,
        expert_hotness: Optional[Sequence[float]] = None,
        gpu_experts: Optional[int] = None,
        cache_frac: Optional[float] = None,
    ) -> bool:
        """Directly attach pre-quantized 3D NVFP4 MoE tensors and repack to Marlin/FP4 MoE (or `FrankMoECache`)."""
        from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import (
            convert_to_nvfp4_moe_kernel_format,
        )
        from vllm.model_executor.utils import replace_parameter

        e_cnt = int(layer.num_experts)
        h_dim = int(layer.hidden_size)
        n_inter = int(layer.intermediate_size_per_partition)
        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        if w13_nv.shape != (e_cnt * w13_shards * n_inter, h_dim) or w2_nv.shape != (e_cnt * h_dim, n_inter):
            return False

        dev = layer.w13_weight.device
        if dev.type == "meta":
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        w13_p = w13_nv.w_packed.view(e_cnt, w13_shards * n_inter, h_dim // 2).to(dev).contiguous()
        w13_s = w13_nv.w_scales.view(torch.float8_e4m3fn).view(e_cnt, w13_shards * n_inter, h_dim // 16).to(dev).contiguous()
        w13_s2 = torch.full((e_cnt,), float(w13_nv.s_global), device=dev, dtype=torch.float32)

        w2_p = w2_nv.w_packed.view(e_cnt, h_dim, n_inter // 2).to(dev).contiguous()
        w2_s = w2_nv.w_scales.view(torch.float8_e4m3fn).view(e_cnt, h_dim, n_inter // 16).to(dev).contiguous()
        w2_s2 = torch.full((e_cnt,), float(w2_nv.s_global), device=dev, dtype=torch.float32)

        (
            w13_k,
            w13_sk,
            w13_s2k,
            _a13,
            w2_k,
            w2_sk,
            w2_s2k,
            _a2,
        ) = convert_to_nvfp4_moe_kernel_format(
            nvfp4_backend=self.nvfp4_backend,
            layer=layer,
            w13=w13_p,
            w13_scale=w13_s,
            w13_scale_2=w13_s2,
            a13_scale=None,
            w2=w2_p,
            w2_scale=w2_s,
            w2_scale_2=w2_s2,
            a2_scale=None,
            is_act_and_mul=getattr(self.moe, "is_act_and_mul", True),
            use_a16=True,
        )
        del w13_p, w13_s, w13_s2, w2_p, w2_s, w2_s2
        k_gpu = resolve_moe_cache_num_gpu_experts(e_cnt, gpu_experts=gpu_experts, cache_frac=cache_frac)
        if k_gpu is not None:
            self._install_moe_cache(
                layer,
                kind="nvfp4",
                tensors={
                    "w13_weight": w13_k,
                    "w2_weight": w2_k,
                    "w13_weight_scale": w13_sk,
                    "w2_weight_scale": w2_sk,
                    "w13_weight_scale_2": w13_s2k,
                    "w2_weight_scale_2": w2_s2k,
                },
                e_cnt=e_cnt,
                k_gpu=k_gpu,
                dev=dev,
                expert_hotness=expert_hotness,
            )
            return True

        replace_parameter(layer, "w13_weight", w13_k)
        layer.register_parameter("w13_weight_scale", nn.Parameter(w13_sk, requires_grad=False))
        layer.register_parameter("w13_weight_scale_2", nn.Parameter(w13_s2k, requires_grad=False))
        replace_parameter(layer, "w2_weight", w2_k)
        layer.register_parameter("w2_weight_scale", nn.Parameter(w2_sk, requires_grad=False))
        layer.register_parameter("w2_weight_scale_2", nn.Parameter(w2_s2k, requires_grad=False))
        layer._frank_moe_preloaded = True
        self._build_moe_kernel(layer)
        return True

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_frank_moe_preloaded", False):
            if self._active_kind in ("mode_c", "mxfp4", "moe_cache"):
                return
            if self.moe_kernel is None:
                if self._active_kind == "fp8":
                    self._build_fp8_moe_kernel(layer)
                else:
                    self._build_moe_kernel(layer)
            return
        # Online quantization path from BF16 w13_weight / w2_weight
        e_cnt = int(layer.num_experts)
        h_dim = int(layer.hidden_size)
        n_inter = int(layer.intermediate_size_per_partition)
        w13_shards = 2 if getattr(self.moe, "is_act_and_mul", True) else 1
        w13_f = layer.w13_weight.detach().reshape(e_cnt * w13_shards * n_inter, h_dim).to(torch.float32)
        w2_f = layer.w2_weight.detach().reshape(e_cnt * h_dim, n_inter).to(torch.float32)
        q13 = quantize_nvfp4(w13_f)
        q2 = quantize_nvfp4(w2_f)
        del w13_f, w2_f
        self.attach_frk1_experts(layer, q13, q2)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: Any = None,
        shared_experts_input: Any = None,
    ) -> Any:
        act_name = str(getattr(layer, "activation", "silu") or "silu").lower()
        if act_name in ("squared_relu", "relu2_clamped", "softcap_swiglu"):
            raise NotImplementedError(
                f"MoE activation {act_name!r} on layer {self.prefix or '<moe>'} is unsupported by stock vLLM "
                f"({ _get_vllm_version_str() }) FusedMoE kernels. "
                "Serve this model with `xe-serve` (`frank serve <model_dir> --backend xe-serve`) "
                "or load via `transformers` (`from frank import FrankModel; FrankModel.from_pretrained(<model_dir>)`)."
            )
        if self._active_kind == "moe_cache" or getattr(layer, "frank_moe_cache", None) is not None:
            routed_out = layer.frank_moe_cache.apply(layer, x, topk_weights, topk_ids)
            if shared_experts is not None:
                s_in = shared_experts_input if shared_experts_input is not None else x
                out: Any = (shared_experts(s_in), routed_out)
            else:
                out = routed_out
        elif self._active_kind == "mode_c":
            routed_out = self._apply_mode_c_active(layer, x, topk_weights, topk_ids)
            if shared_experts is not None:
                s_in = shared_experts_input if shared_experts_input is not None else x
                out = (shared_experts(s_in), routed_out)
            else:
                out = routed_out
        elif self._active_kind == "mxfp4":
            routed_out = self._apply_mxfp4_marlin(layer, x, topk_weights, topk_ids)
            if shared_experts is not None:
                s_in = shared_experts_input if shared_experts_input is not None else x
                out = (shared_experts(s_in), routed_out)
            else:
                out = routed_out
        else:
            assert self.moe_kernel is not None
            out = self.moe_kernel.apply(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                activation=layer.activation,
                global_num_experts=layer.global_num_experts,
                expert_map=layer.expert_map,
                apply_router_weight_on_input=layer.apply_router_weight_on_input,
                shared_experts=shared_experts,
                shared_experts_input=shared_experts_input,
            )

        comp_a = getattr(layer, "frank_moe_comp_a", None)
        comp_b = getattr(layer, "frank_moe_comp_b", None)
        if comp_a is not None and comp_b is not None and int(x.shape[0]) > 0:
            m_tok, h_dim = int(x.shape[0]), int(x.shape[1])
            top_k = int(topk_ids.shape[1])
            dt = comp_a.dtype
            flat_ids = topk_ids.reshape(-1).to(dtype=torch.long)
            x_rep = x.to(dt).repeat_interleave(top_k, dim=0).unsqueeze(1)
            a_sel = comp_a.index_select(0, flat_ids)
            b_sel = comp_b.index_select(0, flat_ids)
            mid = torch.bmm(x_rep, a_sel.transpose(1, 2))
            res = torch.bmm(mid, b_sel.transpose(1, 2)).squeeze(1)
            res = (res.view(m_tok, top_k, h_dim) * topk_weights.to(dt).unsqueeze(-1)).sum(dim=1)
            if isinstance(out, tuple):
                out = (out[0], out[1] + res.to(out[1].dtype))
            else:
                out = out + res.to(out.dtype)
        return out


class FrankQuantizationConfig(_VLLM_QUANT_BASE):
    """vLLM `QuantizationConfig` for `--quantization frank` (FRK1)."""

    def __init__(
        self,
        mode: Union[FrankMode, str] = FrankMode.MODE_N_NVFP4,
        rot_seed: int = 1337,
        frk1_file: str = "model.frk1",
        absorbed_manifold_rv: bool = False,
        modules_to_not_convert: Optional[Sequence[str]] = None,
        preset: Optional[str] = None,
        attn_precision: Optional[str] = None,
        cold_moe_mode: Optional[str] = None,
        is_prequantized: bool = False,
        num_layers: Optional[int] = None,
    ) -> None:
        if _VLLM_QUANT_BASE is not object:
            super().__init__()
        self.preset = str(preset).strip().lower() if preset else None
        self.mode = _parse_mode(mode)
        # Preserve explicit rot_seed for any MXFP4/MXFP6 elevated layers (e.g. near-lossless attn/L0)
        self.rot_seed = int(rot_seed) if int(rot_seed) != 0 else 1337
        self.frk1_file = str(frk1_file)
        self.is_prequantized = bool(is_prequantized)
        self.num_layers: Optional[int] = int(num_layers) if (num_layers is not None and int(num_layers) > 0) else None
        self.absorbed_manifold_rv = bool(absorbed_manifold_rv)
        self.modules_to_not_convert = list(modules_to_not_convert or ("lm_head", "router"))
        if attn_precision is not None:
            self.attn_precision = str(attn_precision).strip().lower()
        elif self.preset == "lossless-max":
            self.attn_precision = "bf16"
        elif self.preset == "near-lossless":
            self.attn_precision = "fp8"
        elif self.preset == "balanced":
            self.attn_precision = "elevated"
        elif self.preset in ("q2", "ultra-compact", "q2-xs"):
            self.attn_precision = "nvfp4"
        else:
            self.attn_precision = "same"
        self.cold_moe_mode = str(cold_moe_mode).strip().lower() if cold_moe_mode else "mode_c"

    def __repr__(self) -> str:
        return (
            f"FrankQuantizationConfig(preset={self.preset!r}, mode={self.mode.name}, "
            f"attn_precision={self.attn_precision!r}, rot_seed={self.rot_seed}, "
            f"absorbed_manifold_rv={self.absorbed_manifold_rv})"
        )

    @classmethod
    def get_name(cls) -> str:
        return "frank"

    @classmethod
    def get_supported_act_dtypes(cls) -> List[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        # Mode-N-INT4 / Mode-M run cleanly from Turing/Ampere (SM75+) up through Blackwell (SM100+)
        return 75

    @classmethod
    def get_config_filenames(cls) -> List[str]:
        return ["frank_manifest.json", "config.json"]

    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "FrankQuantizationConfig":
        qcfg = config.get("quantization_config", config)
        preset = qcfg.get("preset") or config.get("preset")
        if preset == "custom":
            preset = None
        mode = qcfg.get("mode") or config.get("mode") or "MODE_N_NVFP4"
        attn_precision = qcfg.get("attn_precision") or config.get("attn_precision")
        cold_moe_mode = qcfg.get("cold_moe_mode") or config.get("cold_moe_mode")
        rot_seed = int(qcfg.get("rot_seed", config.get("rot_seed", 1337)))
        has_frk1 = ("frk1_file" in qcfg) or ("frk1_file" in config) or (str(qcfg.get("format", config.get("format", ""))).upper() == "FRK1")
        frk1_file = str(qcfg.get("frk1_file", config.get("frk1_file", "model.frk1")))
        abs_rv = qcfg.get("absorbed_manifold_rv", config.get("absorbed_manifold_rv", False))
        if isinstance(abs_rv, dict):
            abs_rv = bool(abs_rv.get("enabled", False))
        skip = qcfg.get("modules_to_not_convert") or config.get("modules_to_not_convert")
        nl_raw = (
            qcfg.get("num_layers")
            or config.get("num_hidden_layers")
            or (config.get("text_config", {}) if isinstance(config.get("text_config"), dict) else {}).get("num_hidden_layers")
            or (config.get("architecture", {}) if isinstance(config.get("architecture"), dict) else {}).get("num_layers")
        )
        return cls(
            mode=mode,
            rot_seed=rot_seed,
            frk1_file=frk1_file,
            absorbed_manifold_rv=bool(abs_rv),
            modules_to_not_convert=skip,
            preset=preset,
            attn_precision=attn_precision,
            cold_moe_mode=cold_moe_mode,
            is_prequantized=has_frk1,
            num_layers=int(nl_raw) if nl_raw is not None else None,
        )

    def _is_layer_protected(self, prefix: str) -> bool:
        from .hf_quantize import (
            _is_bf16_strict_spine,
            _is_gdn_or_recurrent,
            _is_hyper_conn_or_residual_mixer,
            _is_vision_tensor,
        )

        role = classify_layer_protection(prefix)
        if role in ("fp32_router", "fp16_k_bias", "fp8_or_bf16_protected"):
            return True
        if role == "zipf_mckp_vocab" and not _is_vllm_attention_prefix(prefix):
            return True
        if _is_gdn_or_recurrent(prefix) or _is_hyper_conn_or_residual_mixer(prefix) or _is_bf16_strict_spine(prefix):
            return True
        if _is_vision_tensor(prefix):
            if self.preset in ("q2", "ultra-compact", "q2-xs"):
                lname_v = prefix.lower()
                if "norm" in lname_v or "patch_embed" in lname_v or "pos_embed" in lname_v:
                    return True
                return False
            return True
        if _is_vllm_attention_prefix(prefix) and self.attn_precision == "bf16":
            return True
        lname = prefix.lower()
        leaf = lname.rsplit(".", 1)[-1]
        if leaf in ("lm_head", "unembed", "output", "embed", "embed_tokens", "tok_embeddings", "embed_norm"):
            return True
        return any(skip.lower() in lname for skip in self.modules_to_not_convert)

    def validate_arch_support(
        self,
        model_ref_or_config: Any,
        *,
        supported_archs: Optional[Sequence[str]] = None,
        header_metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        validate_vllm_arch_support(
            model_ref_or_config,
            supported_archs=supported_archs,
            header_metadata=header_metadata,
        )

    def _resolve_layer_mode(self, prefix: str) -> FrankMode:
        from .hf_quantize import _is_layer0_moe_gate_or_up, _is_shared_expert

        protect_spine = self.preset in ("lossless-max", "near-lossless", "compact", "q2", "ultra-compact", "q2-xs")
        if _is_shared_expert(prefix):
            return FrankMode.FP8_BLK128 if protect_spine else FrankMode.MODE_M_MXFP6_H32
        if _is_vllm_attention_prefix(prefix):
            if self.attn_precision == "fp8":
                return FrankMode.FP8_BLK128
            if self.attn_precision in ("elevated", "mxfp6"):
                return FrankMode.MODE_M_MXFP6_H32
            if self.attn_precision == "nvfp4":
                return FrankMode.MODE_N_NVFP4
            return self.mode
        if protect_spine and _is_layer0_moe_gate_or_up(prefix):
            return FrankMode.MODE_M_MXFP6_H32
        return self.mode

    def get_quant_method(self, layer: nn.Module, prefix: str) -> Optional[Any]:
        if _VLLM_PARALLEL_LM_HEAD and isinstance(layer, _VLLM_PARALLEL_LM_HEAD):
            if self.is_prequantized and int(getattr(layer, "tp_size", 1)) == 1:
                return FrankZipfLMHeadMethod(self, prefix=prefix)
            return None
        if _VLLM_ROUTED_EXPERTS and isinstance(layer, _VLLM_ROUTED_EXPERTS):
            # Route ALL non-protected RoutedExperts (including Layer 0 and Fisher-promoted FP8 MoE layers!)
            # to FrankFusedMoEMethod, which dispatches NVFP4 -> Marlin NVFP4 MoE and FP8-row -> Marlin W8A16 FP8 MoE (1 B/param!).
            if self._is_layer_protected(prefix):
                if _VLLM_UNQUANTIZED_FUSED_MOE_METHOD is not None:
                    return _VLLM_UNQUANTIZED_FUSED_MOE_METHOD(layer.moe_config)
                return None
            return FrankFusedMoEMethod(self, moe_config=layer.moe_config, prefix=prefix)
        is_linear = isinstance(layer, _VLLM_LINEAR_BASE) or isinstance(layer, nn.Linear)
        if not is_linear:
            return None
        if self._is_layer_protected(prefix):
            if _VLLM_UNQUANTIZED_LINEAR_METHOD is not None:
                return _VLLM_UNQUANTIZED_LINEAR_METHOD()
            return None
        return FrankLinearMethod(self, prefix=prefix, layer_mode=self._resolve_layer_mode(prefix))


def _extract_frk1_packed_tuple(obj: Any) -> Optional[Tuple[FrankMode, torch.Tensor, torch.Tensor, float, int, int, int, Tuple[int, int]]]:
    """Extract (mode, w_packed, w_scales, s_global, group_size, rot_seed, mx_bits, shape) from a FRK1 object."""
    from .container import FRK1TensorRecord

    if isinstance(obj, NVFP4Tensor):
        return (FrankMode.MODE_N_NVFP4, obj.w_packed, obj.w_scales, float(obj.s_global), int(obj.group_size), 0, 4, (int(obj.shape[0]), int(obj.shape[1])))
    if isinstance(obj, INT4Uint4b8Tensor):
        return (FrankMode.MODE_N_INT4_G128, obj.w_packed, obj.w_scales, 1.0, int(obj.group_size), 0, 4, (int(obj.shape[0]), int(obj.shape[1])))
    if isinstance(obj, MXTensor):
        return (obj.mode, obj.w_packed, obj.w_scales, 1.0, int(obj.group_size), int(obj.rot_seed), int(obj.bits), (int(obj.shape[0]), int(obj.shape[1])))
    if isinstance(obj, ModeCSlabTensor) and len(obj.shape) == 2:
        # Encode Mode-C metadata cleanly into (group_size=n16, rot_seed=unpadded_expert_bytes, mx_bits=3)
        return (FrankMode.MODE_C_SLAB, obj.slab_payload, obj.row_scales, 1.0, int(obj.n16), int(obj.unpadded_expert_bytes), 3, (int(obj.shape[0]), int(obj.shape[1])))
    if isinstance(obj, FRK1TensorRecord) and obj.extra_meta.get("storage") == "fp8_row":
        bmap = {b.name: b.tensor for b in obj.blobs}
        n, k = int(obj.logical_shape[0]), int(obj.logical_shape[1])
        return (FrankMode.FP8_BLK128, bmap["w_fp8"], bmap["w_scales"], 1.0, k, 0, 8, (n, k))
    return None


def _attach_preloaded_frk1_to_layer(
    layer: nn.Module,
    items: Sequence[Tuple[FrankMode, torch.Tensor, torch.Tensor, float, int, int, int, Tuple[int, int]]],
) -> bool:
    """Directly attach one or more fused FRK1 payloads onto a vLLM linear layer with ZERO double-quant."""
    if not items:
        return False
    mode0, _, _, sg0, gs0, rs0, bits0, (_, k0) = items[0]
    for mode_i, _, _, sg_i, gs_i, rs_i, bits_i, (_, k_i) in items[1:]:
        if mode_i != mode0 or gs_i != gs0 or bits_i != bits0 or k_i != k0:
            return False
        if mode0 != FrankMode.MODE_C_SLAB and rs_i != rs0:
            return False
        if mode0 == FrankMode.MODE_N_NVFP4 and abs(sg_i - sg0) > 1e-12:
            return False

    total_out = sum(it[7][0] for it in items)
    expected_out = getattr(layer, "_frank_output_size", total_out)
    expected_in = getattr(layer, "_frank_input_size", k0)
    if total_out != expected_out or k0 != expected_in:
        return False

    w_dummy = getattr(layer, "weight", None)
    dev = w_dummy.device if w_dummy is not None else items[0][1].device
    if dev.type == "meta":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if mode0 == FrankMode.MODE_C_SLAB:
        if len(items) == 1:
            w_packed = items[0][1].to(dev).contiguous()
            w_scales = items[0][2].to(dev).contiguous()
            unpad_total = int(rs0)
        else:
            # Bit-exact vertical concat of Mode-C slabs when each shard ends on an 8-word (n8-byte) boundary!
            for it in items:
                if (int(it[7][0]) * (k0 // 8)) % 8 != 0:
                    return False
            parts = []
            for it in items:
                s_raw = it[1]
                s_1d = s_raw[0] if s_raw.ndim == 2 else s_raw
                parts.append(s_1d[: int(it[5])])
            cat_bytes = torch.cat(parts, dim=0)
            unpad_total = int(cat_bytes.numel())
            stride_b = pad_to_4kib(unpad_total)
            slab_buf = torch.zeros((1, stride_b), device=dev, dtype=torch.uint8)
            slab_buf[0, :unpad_total] = cat_bytes.to(dev)
            w_packed = slab_buf.contiguous()
            w_scales = torch.cat([it[2] for it in items], dim=-1).to(dev).contiguous()
        layer.register_buffer("frank_w_packed", w_packed)
        layer.register_buffer("frank_w_scales", w_scales)
        layer._frank_mode = mode0
        layer._frank_mode_int = int(mode0)
        layer._frank_shape = (total_out, k0)
        layer._frank_out_features = total_out
        layer._frank_in_features = k0
        layer._frank_s_global = 1.0
        layer._frank_group_size = 16
        layer._frank_rot_seed = 0
        layer._frank_mx_bits = 3
        layer._frank_mode_c_n16 = int(gs0)
        layer._frank_mode_c_unpadded_bytes = unpad_total
        layer._frank_use_triton = bool(triton_available(dev))
        layer._frank_qtensor = True
        layer._frank_preloaded_frk1 = True
        if "weight" in layer._parameters:
            del layer._parameters["weight"]
        return True

    w_packed = (
        items[0][1].to(dev).contiguous()
        if len(items) == 1
        else torch.cat([it[1] for it in items], dim=0).to(dev).contiguous()
    )
    w_scales = (
        items[0][2].to(dev).contiguous()
        if len(items) == 1
        else torch.cat([it[2] for it in items], dim=0).to(dev).contiguous()
    )

    layer.register_buffer("frank_w_packed", w_packed)
    layer.register_buffer("frank_w_scales", w_scales)
    layer._frank_mode = mode0
    layer._frank_mode_int = int(mode0)
    layer._frank_shape = (total_out, k0)
    layer._frank_out_features = total_out
    layer._frank_in_features = k0
    layer._frank_s_global = float(sg0)
    layer._frank_group_size = int(gs0)
    layer._frank_rot_seed = int(rs0)
    layer._frank_mx_bits = int(bits0)
    layer._frank_use_triton = bool(triton_available(dev))
    layer._frank_qtensor = True
    layer._frank_preloaded_frk1 = True
    if "weight" in layer._parameters:
        del layer._parameters["weight"]
    # Repack immediately per-layer while free VRAM is abundant (avoids 254 MiB peak OOM at end of load)
    _maybe_repack_layer_for_marlin(layer, dev, getattr(layer, "_frank_params_dtype", torch.bfloat16))
    return True


def _attach_compensators_to_layer(
    layer: nn.Module,
    comps: Sequence[Tuple[int, Optional[Tuple[torch.Tensor, torch.Tensor]]]],
    target_dtype: torch.dtype,
) -> None:
    """Attach one or fused block-diagonal BF16 linear compensators onto a vLLM Frank layer."""
    if not any(c is not None for _, c in comps):
        return
    buf = getattr(layer, "frank_marlin_qweight", None)
    if buf is None:
        buf = layer.frank_w_packed
    dev = buf.device
    if len(comps) == 1:
        _, pair = comps[0]
        assert pair is not None
        a_w, b_w = pair
        layer.register_buffer("frank_comp_a", a_w.to(device=dev, dtype=target_dtype).contiguous())
        layer.register_buffer("frank_comp_b", b_w.to(device=dev, dtype=target_dtype).contiguous())
        return
    # Fused output projection (e.g. gate_up_proj): stack A vertically and block-diagonalize B!
    total_out = sum(out_n for out_n, _ in comps)
    a_parts = [pair[0] for _, pair in comps if pair is not None]
    total_r = sum(int(a.shape[0]) for a in a_parts)
    in_f = int(a_parts[0].shape[1])
    a_cat = torch.cat(a_parts, dim=0).to(device=dev, dtype=target_dtype).contiguous()
    b_blk = torch.zeros((total_out, total_r), device=dev, dtype=target_dtype)
    n_off = 0
    r_off = 0
    for out_n, pair in comps:
        if pair is not None:
            r_i = int(pair[0].shape[0])
            b_blk[n_off : n_off + out_n, r_off : r_off + r_i] = pair[1].to(device=dev, dtype=target_dtype)
            r_off += r_i
        n_off += out_n
    layer.register_buffer("frank_comp_a", a_cat)
    layer.register_buffer("frank_comp_b", b_blk.contiguous())


def _frank_pinned_embed_impl(
    input_ids: torch.Tensor,
    weight_cpu: torch.Tensor,
    vocab_size: int,
    hidden_size: int,
) -> torch.Tensor:
    """Zero-VRAM, bounds-checked embedding gather from pinned host RAM (CUDA-graph safe on CUDA)."""
    orig_shape = input_ids.shape
    out_dev = input_ids.device
    out_dtype = weight_cpu.dtype
    if input_ids.numel() == 0:
        return torch.empty((*orig_shape, hidden_size), device=out_dev, dtype=out_dtype)

    if out_dev.type == "cuda" and weight_cpu.is_pinned() and triton_available(out_dev):
        flat_ids = input_ids.reshape(-1)
        if flat_ids.dtype != torch.int64:
            flat_ids = flat_ids.to(torch.int64)
        if not flat_ids.is_contiguous():
            flat_ids = flat_ids.contiguous()
        rows = fast_pinned_embed_lookup(flat_ids, weight_cpu, vocab_size, hidden_size, out_dtype)
        return rows.reshape(*orig_shape, hidden_size)

    w_dev = weight_cpu.device
    idx_w = input_ids.detach().to(device=w_dev, dtype=torch.long).reshape(-1)
    valid = (idx_w >= 0) & (idx_w < vocab_size)
    safe_idx = torch.where(valid, idx_w, torch.zeros_like(idx_w))
    gathered = F.embedding(safe_idx, weight_cpu)
    if not bool(valid.all()):
        gathered = gathered.masked_fill(~valid.unsqueeze(-1), 0)
    return gathered.reshape(*orig_shape, hidden_size).to(
        device=out_dev, dtype=out_dtype, non_blocking=(out_dev.type == "cuda" and w_dev.type == "cpu")
    )


if hasattr(torch.library, "custom_op") and not hasattr(getattr(torch.ops, "frank", None), "pinned_embed"):

    @torch.library.custom_op("frank::pinned_embed", mutates_args=())
    def _frank_pinned_embed_custom_op(
        input_ids: torch.Tensor,
        weight_cpu: torch.Tensor,
        vocab_size: int,
        hidden_size: int,
    ) -> torch.Tensor:
        return _frank_pinned_embed_impl(input_ids, weight_cpu, vocab_size, hidden_size)

    @_frank_pinned_embed_custom_op.register_fake
    def _frank_pinned_embed_custom_op_fake(
        input_ids: torch.Tensor,
        weight_cpu: torch.Tensor,
        vocab_size: int,
        hidden_size: int,
    ) -> torch.Tensor:
        return torch.empty(
            (*input_ids.shape, hidden_size),
            device=input_ids.device,
            dtype=weight_cpu.dtype,
        )


class FrankCPUOffloadEmbedding(nn.Module):
    """Pinned-host-RAM input `embed_tokens` (0 B GPU VRAM, 100% CUDA-graph & torch.compile safe).

    Input embeddings are pure O(seq_len) row gathers per step, so keeping an untied
    `embed_tokens` table in pinned host RAM and reading queried rows via zero-copy
    Triton UVA PCIe DMA frees 0.5-2.7 GB VRAM with zero CPU syncs and full
    `CUDAGraphMode.FULL_AND_PIECEWISE` / `VLLM_COMPILE` compatibility.
    """

    def __init__(self, weight_cpu: torch.Tensor, out_dtype: torch.dtype = torch.bfloat16) -> None:
        super().__init__()
        w = weight_cpu.detach().to(device="cpu", dtype=out_dtype).contiguous()
        if torch.cuda.is_available():
            try:
                w = w.pin_memory()
            except Exception:
                pass
        self.register_buffer("weight", w)
        self.num_embeddings = int(self.weight.shape[0])
        self.embedding_dim = int(self.weight.shape[1])
        self.out_dtype = out_dtype

    def _apply(self, fn, recurse: bool = True):
        """Keep `self.weight` pinned in CPU RAM even when callers invoke `model.to('cuda')` or `to_empty`."""
        w = self._buffers.get("weight", None)
        if w is not None:
            probe = fn(torch.empty((0,), device="cpu", dtype=w.dtype))
            if probe.dtype != w.dtype:
                w_new = w.to(device="cpu", dtype=probe.dtype).contiguous()
                if torch.cuda.is_available():
                    try:
                        w_new = w_new.pin_memory()
                    except Exception:
                        pass
                self._buffers["weight"] = w_new
                self.out_dtype = probe.dtype
        return self

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if hasattr(getattr(torch.ops, "frank", None), "pinned_embed"):
            return torch.ops.frank.pinned_embed(
                input_ids,
                self.weight,
                self.num_embeddings,
                self.embedding_dim,
            )
        return _frank_pinned_embed_impl(
            input_ids,
            self.weight,
            self.num_embeddings,
            self.embedding_dim,
        )


def _candidate_prefixes(mod_name: str, strip_routed_experts: bool = False) -> List[str]:
    """Generate candidate checkpoint prefix aliases across HF, VLM, Inkling2, and Mistral5."""
    base = mod_name
    if strip_routed_experts and base.endswith(".routed_experts"):
        base = base[: -len(".routed_experts")]
    cands: List[str] = [base]

    def _add(val: str) -> None:
        if val and val not in cands:
            cands.append(val)

    # Standard CausalLM <-> VLM <-> Inkling2 (`model.llm.*`) <-> Mistral (`layers.*`) mappings
    if base.startswith("language_model.model."):
        tail = base[len("language_model.model.") :]
        _add("model.language_model." + tail)
        _add("model.llm." + tail)
        _add("model." + tail)
        _add(tail)
    elif base.startswith("model.language_model."):
        tail = base[len("model.language_model.") :]
        _add("language_model.model." + tail)
        _add("model.llm." + tail)
        _add("model." + tail)
        _add(tail)
    elif base.startswith("model.llm."):
        tail = base[len("model.llm.") :]
        _add("model." + tail)
        _add("llm." + tail)
        _add("language_model.model." + tail)
        _add(tail)
    elif base.startswith("llm."):
        tail = base[len("llm.") :]
        _add("model.llm." + tail)
        _add("model." + tail)
        _add(tail)
    elif base.startswith("model."):
        tail = base[len("model.") :]
        _add("model.language_model." + tail)
        _add("model.llm." + tail)
        _add("llm." + tail)
        _add(tail)
    else:
        _add("model." + base)
        _add("model.llm." + base)
        _add("model.language_model." + base)

    alias_map = {
        "model.embed_tokens": ("model.llm.embed", "tok_embeddings", "embed_tokens", "embed"),
        "embed_tokens": ("model.embed_tokens", "model.llm.embed", "tok_embeddings", "embed"),
        "tok_embeddings": ("model.embed_tokens", "embed_tokens", "model.llm.embed", "embed"),
        "model.llm.embed": ("model.embed_tokens", "tok_embeddings", "embed_tokens", "embed"),
        "lm_head": ("model.llm.unembed", "unembed", "output"),
        "model.llm.unembed": ("lm_head", "unembed", "output"),
        "unembed": ("model.llm.unembed", "lm_head", "output"),
        "output": ("lm_head", "model.llm.unembed", "unembed"),
    }
    for key, extras in alias_map.items():
        if base == key:
            for ex in extras:
                _add(ex)
    return cands


class FrankModelLoader(_VLLM_BASE_MODEL_LOADER):
    """vLLM `BaseModelLoader` for `--load-format frank` loading pre-quantized `model.frk1` with ZERO double-quant."""

    def __init__(self, load_config: Any = None) -> None:
        if _VLLM_BASE_MODEL_LOADER is not object:
            super().__init__(load_config)
        else:
            self.load_config = load_config
        self._resolved_frk1_cache: Dict[Tuple[str, str, str], str] = {}

    def _resolve_frk1_path(self, model_config: Any) -> Any:
        from pathlib import Path

        model_ref = str(getattr(model_config, "model", ""))
        revision = str(getattr(model_config, "revision", None) or "")
        tier_env = os.environ.get("FRANK_TIER", "").strip()
        if tier_env:
            if (
                Path(tier_env).is_absolute()
                or tier_env in (".", "..")
                or any(sep in tier_env for sep in ("/", "\\", "\x00"))
            ):
                raise ValueError(
                    f"Invalid FRANK_TIER {tier_env!r}: must be a single relative tier directory name"
                )
        cache = self.__dict__.setdefault("_resolved_frk1_cache", {})
        cache_key = (model_ref, revision, tier_env)
        cached = cache.get(cache_key)
        if cached and Path(cached).is_file():
            return Path(cached)

        mdir = Path(model_ref)
        if mdir.is_file() and mdir.suffix == ".frk1":
            cache[cache_key] = str(mdir)
            return mdir
        if mdir.is_dir():
            mdir_res = mdir.resolve()
            if tier_env:
                cands = [mdir / tier_env / "model.frk1"]
                if mdir.name == tier_env:
                    cands.append(mdir / "model.frk1")
            else:
                cands = [mdir / "model.frk1", mdir / "nl" / "model.frk1"]
            for cand in cands:
                if cand.is_file() and cand.resolve().is_relative_to(mdir_res):
                    cache[cache_key] = str(cand)
                    return cand
            raise FileNotFoundError(
                f"FrankModelLoader: model.frk1 not found in {mdir}"
                + (f" for FRANK_TIER={tier_env!r}" if tier_env else "")
            )

        # HuggingFace Hub repo ID fallback: resolve `model.frk1` (or `<tier>/model.frk1` / `nl/model.frk1`)
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"FrankModelLoader: local path {mdir} not found and huggingface_hub is unavailable"
            ) from exc

        load_cfg = getattr(self, "load_config", None)
        download_dir = getattr(load_cfg, "download_dir", None) if load_cfg is not None else None
        hf_cands = [f"{tier_env}/model.frk1"] if tier_env else ["model.frk1", "nl/model.frk1"]
        last_exc: Optional[Exception] = None
        for filename in hf_cands:
            try:
                local_file = hf_hub_download(
                    repo_id=model_ref,
                    filename=filename,
                    revision=revision or None,
                    cache_dir=download_dir,
                )
                cache[cache_key] = str(local_file)
                return Path(local_file)
            except Exception as exc:
                last_exc = exc
        raise FileNotFoundError(
            f"FrankModelLoader: model.frk1 not found locally or on HF Hub repo {model_ref!r} "
            f"(candidates={hf_cands}, revision={revision or 'main'}): {last_exc}"
        ) from last_exc

    def download_model(self, model_config: Any) -> None:
        frk1_path = self._resolve_frk1_path(model_config)
        try:
            from .container import read_frk1_header

            hdr, _, _ = read_frk1_header(frk1_path, verify_sha256=False)
            hdr_meta = dict(hdr.get("metadata", {}))
        except Exception:
            hdr_meta = {}
        validate_vllm_arch_support(model_config, header_metadata=hdr_meta)
        return None

    def _yield_weight_from_obj(
        self,
        tname: str,
        obj: Any,
        target_dtype: torch.dtype,
        tied_src: Any,
        embed_name: Optional[str],
        lm_head_name: Optional[str],
        extra_meta: Optional[Dict[str, Any]] = None,
    ):
        from .container import FRK1TensorRecord
        from .zipf_mckp import ZipfMCKPVocab, _dequantize_signed_e4m3_rows

        p3d = (extra_meta or {}).get("packed_3d_shape")
        if isinstance(obj, ZipfMCKPVocab):
            w = obj.dequantize(dtype=target_dtype)
            key = tname if tname.endswith(".weight") else f"{tname}.weight"
            yield key, w
            if tied_src and embed_name and lm_head_name and key.startswith(lm_head_name):
                yield f"{embed_name}.weight", w
        elif isinstance(obj, FRK1TensorRecord):
            storage = obj.extra_meta.get("storage", "raw")
            role = obj.extra_meta.get("role", "raw")
            p3d = obj.extra_meta.get("packed_3d_shape") or p3d
            if storage in ("linear_compensator", "nonlinear_compensator", "moe_outer_compensator"):
                return
            if storage == "fp8_row":
                bmap = {b.name: b.tensor for b in obj.blobs}
                w = _dequantize_signed_e4m3_rows(bmap["w_fp8"], bmap["w_scales"]).to(target_dtype)
                if p3d and len(p3d) == 3:
                    w = w.reshape(int(p3d[0]), int(p3d[1]), int(p3d[2]))
                yield tname, w
                if tied_src and embed_name and lm_head_name and tname == f"{lm_head_name}.weight":
                    yield f"{embed_name}.weight", w
            elif storage == "fp8_block":
                from .hf_quantize import dequantize_native_fp8_block

                bmap = {b.name: b.tensor for b in obj.blobs}
                blk = obj.extra_meta.get("block_size", [128, 128])
                w = dequantize_native_fp8_block(
                    bmap["w_fp8"].view(torch.float8_e4m3fn),
                    bmap["weight_scale_inv"],
                    block_size=(int(blk[0]), int(blk[1])),
                    dtype=target_dtype,
                )
                yield tname, w
            else:
                raw = obj.blobs[0].tensor
                # Retroactive guard: older FRK1 files saved integer PLE hash buffers as BF16.
                # Skip yielding corrupted float hash buffers so vLLM keeps exact int64 config buffers.
                if raw.is_floating_point() and any(
                    tname.endswith(sfx)
                    for sfx in (".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes")
                ):
                    return
                if role in ("fp32_router", "fp32_k_bias"):
                    yield tname, raw.to(torch.float32)
                elif raw.is_floating_point():
                    yield tname, raw.to(target_dtype)
                else:
                    yield tname, raw
        elif hasattr(obj, "dequantize"):
            w = obj.dequantize(dtype=target_dtype)
            if p3d and len(p3d) == 3:
                w = w.reshape(int(p3d[0]), int(p3d[1]), int(p3d[2]))
            yield tname, w

    def get_all_weights(self, model_config: Any, model: nn.Module):
        from .container import iter_frk1_tensors, read_frk1_header

        frk1_path = self._resolve_frk1_path(model_config)

        header_obj, _, _ = read_frk1_header(frk1_path, verify_sha256=True)
        arch_meta = dict(header_obj.get("metadata", {}).get("architecture", {}))
        tied_src = arch_meta.get("tied_embed_tokens_source")
        embed_name = arch_meta.get("embed_tokens_name")
        lm_head_name = arch_meta.get("lm_head_name")
        target_dtype = getattr(model_config, "dtype", torch.bfloat16)

        for tname, obj in iter_frk1_tensors(frk1_path, verify_sha256=False, reconstruct_typed=True):
            yield from self._yield_weight_from_obj(tname, obj, target_dtype, tied_src, embed_name, lm_head_name)

    def load_weights(self, model: nn.Module, model_config: Any) -> None:
        from .container import (
            FRK1BlobSpec,
            FRK1TensorRecord,
            _bytes_to_tensor,
            from_frk1_record,
            read_frk1_header,
        )

        frk1_path = self._resolve_frk1_path(model_config)

        header_obj, payload_start, _ = read_frk1_header(frk1_path, verify_sha256=True)
        meta = dict(header_obj.get("metadata", {}))
        arch_meta = dict(meta.get("architecture", {}))
        tied_src = arch_meta.get("tied_embed_tokens_source")
        embed_name = arch_meta.get("embed_tokens_name")
        lm_head_name = arch_meta.get("lm_head_name")
        target_dtype = getattr(model_config, "dtype", torch.bfloat16)

        model.frank_metadata = meta
        model.absorbed_manifold_rv = bool(meta.get("absorbed_manifold_rv", {}).get("enabled", False))

        # O(1-layer) streaming random-access FRK1 loader: never materializes the full 15-30 GB
        # model.frk1 in CPU RAM while attaching bit-exact packed payloads directly onto GPU!
        tm_by_name = {str(tm["name"]): tm for tm in header_obj["tensors"]}
        attached_keys = set()

        with frk1_path.open("rb") as fh:
            def _read_one(tname: str) -> Any:
                tm = tm_by_name[tname]
                blobs = []
                for bd in tm["blobs"]:
                    fh.seek(payload_start + int(bd["rel_offset"]))
                    raw = fh.read(int(bd["nbytes"]))
                    t = _bytes_to_tensor(memoryview(raw), str(bd["dtype"]), bd["shape"])
                    blobs.append(FRK1BlobSpec(str(bd["name"]), t, str(bd["kind"]), int(bd["alignment"])))
                rec = FRK1TensorRecord(
                    name=tname,
                    mode=FrankMode(int(tm["mode"])),
                    logical_shape=tuple(int(d) for d in tm["logical_shape"]),
                    blobs=blobs,
                    fusion_group=int(tm["fusion_group"]),
                    rot_seed=int(tm["rot_seed"]),
                    s_global=float(tm["s_global"]),
                    group_size=int(tm["group_size"]),
                    superblock_size=int(tm["superblock_size"]),
                    extra_meta=dict(tm.get("extra_meta", {})),
                )
                return from_frk1_record(rec)

            host_mmap_ple = os.environ.get("FRANK_HOST_MMAP_PLE", "1").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            )
            ple_mounted = 0
            if host_mmap_ple:
                from .hf_loader import FrankHostMmapEmbedding, FrankShardedHostMmapEmbedding

                for mod_name, mod in list(model.named_modules()):
                    # A. Sharded vLLM Qwen4 PLE container (e.g. `*.ple.ple_embedding` holding `.ngram_embedding`)
                    if hasattr(mod, "ngram_embedding") and not isinstance(mod, nn.Embedding):
                        for cname in _candidate_prefixes(mod_name):
                            s0_key = f"{cname}.ngram_embedding.shard_0.weight"
                            tm0 = tm_by_name.get(s0_key)
                            if (
                                tm0 is None
                                or tm0.get("extra_meta", {}).get("role") != "engram_ple_4bit_mmap"
                                or int(tm0["mode"]) != int(FrankMode.MODE_N_INT4_G128)
                            ):
                                continue
                            prefix_sh = f"{cname}.ngram_embedding.shard_"
                            indexed_shards: List[Tuple[int, str, Dict[str, Any]]] = []
                            for k_tm, v_tm in tm_by_name.items():
                                if not (k_tm.startswith(prefix_sh) and k_tm.endswith(".weight")):
                                    continue
                                idx_str = k_tm[len(prefix_sh) : -len(".weight")]
                                if not idx_str.isdigit():
                                    continue
                                if (
                                    v_tm.get("extra_meta", {}).get("role") == "engram_ple_4bit_mmap"
                                    and int(v_tm["mode"]) == int(FrankMode.MODE_N_INT4_G128)
                                ):
                                    indexed_shards.append((int(idx_str), k_tm, v_tm))
                            if not indexed_shards:
                                continue
                            indexed_shards.sort(key=lambda x: x[0])
                            shard_descs: List[Tuple[int, int, int, int, int]] = []
                            shard_keys: List[str] = []
                            emb_dim = int(indexed_shards[0][2]["logical_shape"][1])
                            grp_sz = int(indexed_shards[0][2]["group_size"])
                            valid_all = True
                            for _, sk, v_tm in indexed_shards:
                                bm = {str(bd["name"]): bd for bd in v_tm["blobs"]}
                                if "w_packed" not in bm or "w_scales" not in bm:
                                    valid_all = False
                                    break
                                wp_bd, ws_bd = bm["w_packed"], bm["w_scales"]
                                shard_descs.append(
                                    (
                                        payload_start + int(wp_bd["rel_offset"]),
                                        int(wp_bd["nbytes"]),
                                        payload_start + int(ws_bd["rel_offset"]),
                                        int(ws_bd["nbytes"]),
                                        int(v_tm["logical_shape"][0]),
                                    )
                                )
                                shard_keys.append(sk)
                            if valid_all and shard_descs:
                                sharded_emb = FrankShardedHostMmapEmbedding(
                                    frk1_path=frk1_path,
                                    shards=shard_descs,
                                    embedding_dim=emb_dim,
                                    group_size=grp_sz,
                                    dtype=target_dtype,
                                )
                                mod.ngram_embedding = sharded_emb
                                attached_keys.update(shard_keys)
                                ple_mounted += len(shard_keys)
                                break
                        continue

                    # B. Per-shard `nn.Embedding` module (HF / standalone layout)
                    if not isinstance(mod, nn.Embedding):
                        continue
                    for cname in _candidate_prefixes(mod_name):
                        ekey = f"{cname}.weight"
                        tm = tm_by_name.get(ekey)
                        if (
                            tm is not None
                            and tm.get("extra_meta", {}).get("role") == "engram_ple_4bit_mmap"
                            and int(tm["mode"]) == int(FrankMode.MODE_N_INT4_G128)
                        ):
                            bmap_meta = {str(bd["name"]): bd for bd in tm["blobs"]}
                            if "w_packed" in bmap_meta and "w_scales" in bmap_meta:
                                wp_bd = bmap_meta["w_packed"]
                                ws_bd = bmap_meta["w_scales"]
                                mmap_emb = FrankHostMmapEmbedding(
                                    frk1_path=frk1_path,
                                    w_packed_abs_offset=payload_start + int(wp_bd["rel_offset"]),
                                    w_packed_nbytes=int(wp_bd["nbytes"]),
                                    w_scales_abs_offset=payload_start + int(ws_bd["rel_offset"]),
                                    w_scales_nbytes=int(ws_bd["nbytes"]),
                                    num_embeddings=int(tm["logical_shape"][0]),
                                    embedding_dim=int(tm["logical_shape"][1]),
                                    group_size=int(tm["group_size"]),
                                    dtype=target_dtype,
                                )
                                parent_path, _, leaf_attr = mod_name.rpartition(".")
                                parent_mod = model.get_submodule(parent_path) if parent_path else model
                                setattr(parent_mod, leaf_attr, mmap_emb)
                                attached_keys.add(ekey)
                                ple_mounted += 1
                                break
            model._frank_host_mmap_ple_count = ple_mounted

            # Optional 0-GPU-VRAM CPU offload for untied `embed_tokens` (controlled by env or vram_recipe)
            env_off_emb = os.environ.get("FRANK_OFFLOAD_EMBED_TOKENS", "").strip().lower()
            recipe_off_emb = bool(meta.get("vram_recipe", {}).get("offload_embed_tokens", False))
            offload_embed = (
                (env_off_emb in ("1", "true", "yes", "on"))
                if env_off_emb
                else recipe_off_emb
            )
            embed_offloaded = False
            if offload_embed and not tied_src:
                for mod_name, mod in list(model.named_modules()):
                    leaf = mod_name.rsplit(".", 1)[-1]
                    if leaf not in ("embed_tokens", "wte", "tok_embeddings", "word_embeddings", "embed"):
                        continue
                    if not (isinstance(mod, nn.Embedding) or hasattr(mod, "weight")):
                        continue
                    for cname in _candidate_prefixes(mod_name):
                        ekey = f"{cname}.weight"
                        if ekey in tm_by_name and ekey not in attached_keys:
                            obj = _read_one(ekey)
                            em = dict(tm_by_name[ekey].get("extra_meta", {}))
                            for _, w_cpu in self._yield_weight_from_obj(
                                ekey, obj, target_dtype, None, None, None, extra_meta=em
                            ):
                                cpu_emb = FrankCPUOffloadEmbedding(w_cpu, out_dtype=target_dtype)
                                parent_path, _, leaf_attr = mod_name.rpartition(".")
                                parent_mod = model.get_submodule(parent_path) if parent_path else model
                                setattr(parent_mod, leaf_attr, cpu_emb)
                                attached_keys.add(ekey)
                                embed_offloaded = True
                                break
                            if embed_offloaded:
                                break
                    if embed_offloaded:
                        break
            model._frank_embed_tokens_cpu_offloaded = embed_offloaded

            # Native compressed untied quantized `embed_tokens` (e.g. `q2`/`q2-xs` NVFP4 embeddings, 0 BF16 expansion!)
            if not embed_offloaded and not tied_src:
                from .hf_loader import FrankQuantizedEmbedding

                for mod_name, mod in list(model.named_modules()):
                    leaf = mod_name.rsplit(".", 1)[-1]
                    if leaf not in ("embed_tokens", "wte", "tok_embeddings", "word_embeddings", "embed"):
                        continue
                    if int(getattr(mod, "tp_size", 1)) != 1:
                        continue
                    if not (isinstance(mod, nn.Embedding) or hasattr(mod, "weight")):
                        continue
                    attached_q_emb = False
                    for cname in _candidate_prefixes(mod_name):
                        ekey = f"{cname}.weight"
                        tm_e = tm_by_name.get(ekey)
                        if tm_e is None or ekey in attached_keys:
                            continue
                        if int(tm_e["mode"]) in (
                            int(FrankMode.MODE_N_NVFP4),
                            int(FrankMode.MODE_N_INT4_G128),
                            int(FrankMode.MODE_M_MXFP4_H32),
                            int(FrankMode.MODE_M_MXFP6_H32),
                            int(FrankMode.MODE_C_SLAB),
                        ):
                            obj = _read_one(ekey)
                            w_ref = getattr(mod, "weight", None)
                            dev_e = (
                                w_ref.device
                                if (w_ref is not None and w_ref.device.type != "meta")
                                else torch.device("cuda" if torch.cuda.is_available() else "cpu")
                            )
                            q_emb = FrankQuantizedEmbedding(obj, dtype=target_dtype).to(dev_e)
                            from .hf_loader import _preserve_embedding_post_ops

                            q_emb = _preserve_embedding_post_ops(mod, q_emb, dev_e)
                            parent_path, _, leaf_attr = mod_name.rpartition(".")
                            parent_mod = model.get_submodule(parent_path) if parent_path else model
                            setattr(parent_mod, leaf_attr, q_emb)
                            attached_keys.add(ekey)
                            attached_q_emb = True
                            break
                    if attached_q_emb:
                        break

            # Native compressed Zipf-MCKP `lm_head` attachment (ZERO full-vocab BF16 dequant!)
            zipf_lm_head_attached = False
            attached_lm_head_mod: Optional[nn.Module] = None
            for mod_name, mod in list(model.named_modules()):
                qm_lm = getattr(mod, "quant_method", None)
                leaf_lm = mod_name.rsplit(".", 1)[-1]
                is_lm_target = (
                    isinstance(qm_lm, FrankZipfLMHeadMethod)
                    or bool(_VLLM_PARALLEL_LM_HEAD and isinstance(mod, _VLLM_PARALLEL_LM_HEAD))
                    or (leaf_lm in ("lm_head", "unembed", "output") and (isinstance(mod, (nn.Linear, FrankZipfLMHead)) or hasattr(mod, "weight")))
                )
                if not is_lm_target:
                    continue
                lm_cands: List[str] = []
                for cname in _candidate_prefixes(mod_name):
                    lm_cands.extend((f"{cname}.weight", cname))
                if lm_head_name:
                    lm_cands.extend((f"{lm_head_name}.weight", lm_head_name))
                lm_key = next(
                    (
                        k
                        for k in lm_cands
                        if k in tm_by_name
                        and k not in attached_keys
                        and int(tm_by_name[k]["mode"]) == int(FrankMode.ZIPF_MCKP_VOCAB)
                    ),
                    None,
                )
                if lm_key is not None and int(getattr(mod, "tp_size", 1)) == 1:
                    zipf_obj = _read_one(lm_key)
                    if isinstance(zipf_obj, ZipfMCKPVocab):
                        if isinstance(qm_lm, FrankZipfLMHeadMethod) or bool(
                            _VLLM_PARALLEL_LM_HEAD and isinstance(mod, _VLLM_PARALLEL_LM_HEAD)
                        ):
                            if not isinstance(qm_lm, FrankZipfLMHeadMethod):
                                qm_lm = FrankZipfLMHeadMethod(
                                    FrankQuantizationConfig(is_prequantized=True), prefix=mod_name
                                )
                                mod.quant_method = qm_lm
                            if qm_lm.attach_zipf_vocab(mod, zipf_obj, target_dtype=target_dtype):
                                attached_keys.add(lm_key)
                                zipf_lm_head_attached = True
                                attached_lm_head_mod = mod
                                break
                        else:
                            w_ref = getattr(mod, "weight", None)
                            dev_lm = w_ref.device if w_ref is not None else torch.device(
                                "cuda" if torch.cuda.is_available() else "cpu"
                            )
                            if dev_lm.type == "meta":
                                dev_lm = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                            z_mod = FrankZipfLMHead(
                                zipf_obj, device=dev_lm, bias=getattr(mod, "bias", None)
                            )
                            parent_path, _, leaf_attr = mod_name.rpartition(".")
                            parent_mod = model.get_submodule(parent_path) if parent_path else model
                            setattr(parent_mod, leaf_attr, z_mod)
                            attached_keys.add(lm_key)
                            zipf_lm_head_attached = True
                            attached_lm_head_mod = z_mod
                            break
                if isinstance(qm_lm, FrankZipfLMHeadMethod) and not getattr(mod, "_frank_zipf_preloaded", False):
                    qm_lm._materialize_fallback_weight(mod)

            model._frank_zipf_lm_head_attached = zipf_lm_head_attached
            if zipf_lm_head_attached and tied_src and attached_lm_head_mod is not None:
                for mod_name, mod in list(model.named_modules()):
                    leaf = mod_name.rsplit(".", 1)[-1]
                    if leaf not in ("embed_tokens", "wte", "tok_embeddings", "word_embeddings", "embed"):
                        continue
                    tied_emb = FrankZipfTiedEmbedding(attached_lm_head_mod, out_dtype=target_dtype)
                    from .hf_loader import _preserve_embedding_post_ops

                    dev_te = next((t.device for t in attached_lm_head_mod.buffers() if not t.is_meta), torch.device("cpu"))
                    tied_emb = _preserve_embedding_post_ops(mod, tied_emb, dev_te)
                    parent_path, _, leaf_attr = mod_name.rpartition(".")
                    parent_mod = model.get_submodule(parent_path) if parent_path else model
                    setattr(parent_mod, leaf_attr, tied_emb)
                    if embed_name:
                        attached_keys.add(f"{embed_name}.weight")
                    break

            # Resolve `FRANK_CPU_OFFLOAD_LAYERS` spec & total layer count for dense 12/8 GB streaming
            env_off_layers = os.environ.get("FRANK_CPU_OFFLOAD_LAYERS", "").strip()
            recipe_off_layers = str(meta.get("vram_recipe", {}).get("cpu_offload_layers", "") or "").strip()
            cpu_offload_spec = env_off_layers if env_off_layers else recipe_off_layers
            num_layers_hint = int(arch_meta.get("num_layers") or 0) or None
            if num_layers_hint is None and cpu_offload_spec:
                max_li = -1
                for mn, _ in model.named_modules():
                    li = extract_layer_index(mn)
                    if li is not None and li > max_li:
                        max_li = li
                if max_li >= 0:
                    num_layers_hint = max_li + 1
            cpu_offloaded_linears = 0
            hotness_meta_map = meta.get("expert_hotness") if isinstance(meta.get("expert_hotness"), dict) else {}

            def _maybe_offload_linear(m_name: str, m_mod: nn.Module) -> None:
                nonlocal cpu_offloaded_linears
                if cpu_offload_spec and _should_offload_layer_prefix(
                    m_name, cpu_offload_spec, num_layers=num_layers_hint
                ):
                    if offload_frank_linear_to_cpu(m_mod):
                        cpu_offloaded_linears += 1

            for mod_name, mod in model.named_modules():
                qm = getattr(mod, "quant_method", None)
                # 0. Direct 3D packed NVFP4 / FP8 / MXFP4 / Mode-C MoE expert attach (plus optional FrankMoECache)
                if isinstance(qm, FrankFusedMoEMethod):
                    cand_names = _candidate_prefixes(mod_name, strip_routed_experts=True)
                    moe_offload_gpu_exp: Optional[int] = None
                    if (
                        cpu_offload_spec
                        and not os.environ.get("FRANK_MOE_GPU_EXPERTS", "").strip()
                        and not os.environ.get("FRANK_MOE_CACHE_FRAC", "").strip()
                        and _should_offload_layer_prefix(mod_name, cpu_offload_spec, num_layers=num_layers_hint)
                    ):
                        moe_offload_gpu_exp = 0
                    for cname in cand_names:
                        w13_key = next(
                            (
                                k
                                for k in (
                                    f"{cname}.gate_up_proj",
                                    f"{cname}.gate_up_proj.weight",
                                    f"{cname}.w13_weight",
                                    f"{cname}.w13_weight.weight",
                                    f"{cname}.w1.weight",
                                    f"{cname}.w1",
                                    f"{cname}.feed_forward.experts.w1.weight",
                                )
                                if k in tm_by_name
                            ),
                            None,
                        )
                        w2_key = next(
                            (
                                k
                                for k in (
                                    f"{cname}.down_proj",
                                    f"{cname}.down_proj.weight",
                                    f"{cname}.w2_weight",
                                    f"{cname}.w2_weight.weight",
                                    f"{cname}.w2.weight",
                                    f"{cname}.w2",
                                    f"{cname}.feed_forward.experts.w2.weight",
                                )
                                if k in tm_by_name
                            ),
                            None,
                        )
                        if w13_key and w2_key:
                            o13 = _read_one(w13_key)
                            o2 = _read_one(w2_key)
                            exp_hot = (
                                tm_by_name[w13_key].get("extra_meta", {}).get("expert_hotness")
                                or tm_by_name[w2_key].get("extra_meta", {}).get("expert_hotness")
                                or hotness_meta_map.get(cname)
                                or hotness_meta_map.get(w13_key)
                            )
                            attached_moe = False
                            if isinstance(o13, NVFP4Tensor) and isinstance(o2, NVFP4Tensor):
                                attached_moe = qm.attach_frk1_experts(
                                    mod, o13, o2, expert_hotness=exp_hot, gpu_experts=moe_offload_gpu_exp
                                )
                            elif isinstance(o13, MXTensor) and isinstance(o2, MXTensor):
                                attached_moe = qm.attach_frk1_mxfp4_experts(
                                    mod, o13, o2, expert_hotness=exp_hot, gpu_experts=moe_offload_gpu_exp
                                )
                            elif getattr(o13, "slab_payload", None) is not None and getattr(o2, "slab_payload", None) is not None:
                                attached_moe = qm.attach_frk1_mode_c_experts(
                                    mod, o13, o2, expert_hotness=exp_hot, gpu_experts=moe_offload_gpu_exp
                                )
                            else:
                                # Direct Marlin W8A16 FP8 MoE attach (handles FP8-promoted layers AND mixed L0 FP8+NVFP4!)
                                t13 = _extract_frk1_packed_tuple(o13)
                                t2 = _extract_frk1_packed_tuple(o2)
                                is_13_fp8 = (t13 is not None and t13[0] == FrankMode.FP8_BLK128)
                                is_2_fp8 = (t2 is not None and t2[0] == FrankMode.FP8_BLK128)
                                if is_13_fp8 and (is_2_fp8 or isinstance(o2, NVFP4Tensor)):
                                    w13_fp8, w13_sc = t13[1], t13[2]  # type: ignore[index]
                                    if is_2_fp8:
                                        w2_fp8, w2_sc = t2[1], t2[2]  # type: ignore[index]
                                    else:
                                        w2_fp8, w2_sc = _quantize_signed_e4m3_rows(o2.dequantize(torch.float32))
                                    attached_moe = qm.attach_frk1_fp8_experts(
                                        mod, w13_fp8, w13_sc, w2_fp8, w2_sc,
                                        expert_hotness=exp_hot, gpu_experts=moe_offload_gpu_exp,
                                    )
                            if attached_moe:
                                attached_keys.update((w13_key, w2_key))
                                comp_key = f"{cname}.frank_moe_comp"
                                if comp_key in tm_by_name:
                                    if qm.attach_frk1_moe_compensator(mod, _read_one(comp_key)):
                                        attached_keys.add(comp_key)
                                break
                    if not getattr(mod, "_frank_moe_preloaded", False):
                        qm._materialize_fallback_weights(mod)
                    continue

                is_frank_target = isinstance(qm, FrankLinearMethod) or hasattr(mod, "_frank_preloaded_frk1")
                if not is_frank_target:
                    continue

                # Candidate module names covering CausalLM (`model.layers.*`) and
                # VLM checkpoints (`model.language_model.layers.*` / `language_model.model.layers.*`).
                cand_names = _candidate_prefixes(mod_name)

                # 1. Exact 1-to-1 match (plus MuseGlimmer `.self_attn.output_gate_proj` -> `.self_attn.gate_proj`)
                matched = False
                for cname in cand_names:
                    direct_keys = [f"{cname}.weight"]
                    if cname.endswith(".self_attn.output_gate_proj"):
                        direct_keys.append(cname[: -len("output_gate_proj")] + "gate_proj.weight")
                    for direct_key in direct_keys:
                        if direct_key in tm_by_name:
                            tup = _extract_frk1_packed_tuple(_read_one(direct_key))
                            if tup is not None and _attach_preloaded_frk1_to_layer(mod, [tup]):
                                attached_keys.add(direct_key)
                                comp_key = direct_key[: -len(".weight")] + ".frank_comp"
                                if comp_key in tm_by_name:
                                    c_obj = _read_one(comp_key)
                                    if hasattr(c_obj, "a_weight") and hasattr(c_obj, "b_weight"):
                                        _attach_compensators_to_layer(
                                            mod, [(tup[7][0], (c_obj.a_weight, c_obj.b_weight))], target_dtype
                                        )
                                        attached_keys.add(comp_key)
                                _maybe_offload_linear(mod_name, mod)
                                matched = True
                                break
                    if matched:
                        break
                if matched:
                    continue

                # 2. vLLM fused QKVParallelLinear (`*.qkv_proj`) -> bit-exact concat of (q, k, v)
                #    Supports standard `(q_proj, k_proj, v_proj)`, Mistral `(wq, wk, wv)`, and Inkling2 `(wq_du, wk_dv, wv_dv)`.
                parent, _, leaf = mod_name.rpartition(".")
                if leaf == "qkv_proj" and parent:
                    for cp in _candidate_prefixes(parent):
                        attached_qkv = False
                        for q_leaf, k_leaf, v_leaf in (
                            ("q_proj", "k_proj", "v_proj"),
                            ("wq", "wk", "wv"),
                            ("wq_du", "wk_dv", "wv_dv"),
                        ):
                            sib_keys = [f"{cp}.{q_leaf}.weight", f"{cp}.{k_leaf}.weight", f"{cp}.{v_leaf}.weight"]
                            if all(sk in tm_by_name for sk in sib_keys):
                                tups = [_extract_frk1_packed_tuple(_read_one(sk)) for sk in sib_keys]
                                if all(t is not None for t in tups) and _attach_preloaded_frk1_to_layer(mod, tups):  # type: ignore[arg-type]
                                    attached_keys.update(sib_keys)
                                    comp_items = []
                                    for sk, tp in zip(sib_keys, tups):
                                        ck = sk[: -len(".weight")] + ".frank_comp"
                                        if ck in tm_by_name:
                                            co = _read_one(ck)
                                            if hasattr(co, "a_weight") and hasattr(co, "b_weight"):
                                                comp_items.append((tp[7][0], (co.a_weight, co.b_weight)))  # type: ignore[index]
                                                attached_keys.add(ck)
                                                continue
                                        comp_items.append((tp[7][0], None))  # type: ignore[index]
                                    _attach_compensators_to_layer(mod, comp_items, target_dtype)
                                    _maybe_offload_linear(mod_name, mod)
                                    attached_qkv = True
                                    break
                        if attached_qkv:
                            break
                    if not getattr(mod, "_frank_preloaded_frk1", False) and isinstance(qm, FrankLinearMethod):
                        qm._materialize_fallback_weight(mod)
                    continue

                # 2b. Inkling2 fused `*.qkvr` projection -> bit-exact concat when shapes & modes match
                if leaf == "qkvr" and parent:
                    for cp in _candidate_prefixes(parent):
                        sib_keys = [
                            f"{cp}.wq_du.weight",
                            f"{cp}.wr_du.weight",
                            f"{cp}.gate_attn.weight",
                            f"{cp}.attn_sink_proj.weight",
                            f"{cp}.wk_dv.weight",
                            f"{cp}.wv_dv.weight",
                        ]
                        if all(sk in tm_by_name for sk in sib_keys):
                            tups = [_extract_frk1_packed_tuple(_read_one(sk)) for sk in sib_keys]
                            if all(t is not None for t in tups) and _attach_preloaded_frk1_to_layer(mod, tups):  # type: ignore[arg-type]
                                attached_keys.update(sib_keys)
                                _maybe_offload_linear(mod_name, mod)
                                break
                    if not getattr(mod, "_frank_preloaded_frk1", False) and isinstance(qm, FrankLinearMethod):
                        qm._materialize_fallback_weight(mod)
                    continue

                # 3. vLLM fused MergedColumnParallelLinear (`*.gate_up_proj`) -> bit-exact concat of (gate, up)
                if leaf == "gate_up_proj" and parent:
                    for cp in _candidate_prefixes(parent):
                        attached_gu = False
                        for g_leaf, u_leaf in (("gate_proj", "up_proj"), ("w1", "w3")):
                            sib_keys = [f"{cp}.{g_leaf}.weight", f"{cp}.{u_leaf}.weight"]
                            if all(sk in tm_by_name for sk in sib_keys):
                                tups = [_extract_frk1_packed_tuple(_read_one(sk)) for sk in sib_keys]
                                if all(t is not None for t in tups) and _attach_preloaded_frk1_to_layer(mod, tups):  # type: ignore[arg-type]
                                    attached_keys.update(sib_keys)
                                    comp_items = []
                                    for sk, tp in zip(sib_keys, tups):
                                        ck = sk[: -len(".weight")] + ".frank_comp"
                                        if ck in tm_by_name:
                                            co = _read_one(ck)
                                            if hasattr(co, "a_weight") and hasattr(co, "b_weight"):
                                                comp_items.append((tp[7][0], (co.a_weight, co.b_weight)))  # type: ignore[index]
                                                attached_keys.add(ck)
                                                continue
                                        comp_items.append((tp[7][0], None))  # type: ignore[index]
                                    _attach_compensators_to_layer(mod, comp_items, target_dtype)
                                    _maybe_offload_linear(mod_name, mod)
                                    attached_gu = True
                                    break
                        if attached_gu:
                            break
                    if not getattr(mod, "_frank_preloaded_frk1", False) and isinstance(qm, FrankLinearMethod):
                        qm._materialize_fallback_weight(mod)
                    continue

                if not getattr(mod, "_frank_preloaded_frk1", False) and isinstance(qm, FrankLinearMethod):
                    qm._materialize_fallback_weight(mod)

            model._frank_cpu_offloaded_linear_count = cpu_offloaded_linears

            from .hf_quantize import _is_vision_tensor

            model_has_vision = bool(
                getattr(model, "has_vision", False)
                or getattr(model, "vision_encoder", None) is not None
                or getattr(model, "vision_tower", None) is not None
            )

            def _remaining_weights():
                for tname in tm_by_name:
                    if tname in attached_keys:
                        continue
                    if not model_has_vision and _is_vision_tensor(tname):
                        continue
                    obj = _read_one(tname)
                    em = dict(tm_by_name[tname].get("extra_meta", {}))
                    yield from self._yield_weight_from_obj(
                        tname, obj, target_dtype, tied_src, embed_name, lm_head_name, extra_meta=em
                    )

            model.load_weights(_remaining_weights())


@dataclass(frozen=True)
class FrankVLLMRegistrationResult:
    """Outcome of `register()` for the Frank vLLM plugin."""

    vllm_available: bool
    registered: bool
    method_name: str
    reason: str

    @property
    def ok(self) -> bool:
        return self.registered

    def __bool__(self) -> bool:
        return self.ok


_REGISTRATION: Optional[FrankVLLMRegistrationResult] = None


def register(force: bool = False) -> FrankVLLMRegistrationResult:
    """Register `--quantization frank` with vLLM. Safe to call repeatedly or without vLLM."""
    global _REGISTRATION
    if _REGISTRATION is not None and not force:
        return _REGISTRATION

    if not have_vllm() or not _HAVE_VLLM_RUNTIME:
        res = FrankVLLMRegistrationResult(
            vllm_available=False,
            registered=False,
            method_name="frank",
            reason=INSTALL_HINT,
        )
        _REGISTRATION = res
        _LOG.info("Frank: %s", INSTALL_HINT)
        return res

    try:
        qmod = importlib.import_module("vllm.model_executor.layers.quantization")
        reg_fn = getattr(qmod, "register_quantization_config", None)
        if not callable(reg_fn):
            res = FrankVLLMRegistrationResult(
                vllm_available=True,
                registered=False,
                method_name="frank",
                reason="vLLM installed but register_quantization_config not found",
            )
            _REGISTRATION = res
            return res

        reg_fn("frank")(FrankQuantizationConfig)
        loader_note = ""
        if callable(_VLLM_REGISTER_MODEL_LOADER):
            try:
                _VLLM_REGISTER_MODEL_LOADER("frank")(FrankModelLoader)
                loader_note = " + '--load-format frank' model loader"
            except Exception:  # pragma: no cover
                pass
        # Also let stock vLLM `load_format="auto"` dispatch to FrankModelLoader whenever
        # `--quantization frank` is active or a `.frk1` checkpoint directory is served.
        try:
            from pathlib import Path
            from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

            def _is_frank_model_cfg(model_config: Any) -> bool:
                quant_name = str(getattr(model_config, "quantization", "") or "").lower()
                if quant_name == "frank":
                    return True
                model_str = str(getattr(model_config, "model", "") or "")
                if not model_str:
                    return False
                mp = Path(model_str)
                return bool(
                    (mp.is_dir() and ((mp / "model.frk1").is_file() or (mp / "nl" / "model.frk1").is_file()))
                    or (mp.is_file() and mp.suffix == ".frk1")
                )

            if not getattr(DefaultModelLoader.load_weights, "_frank_wrapped", False):
                _orig_dl_load_weights = DefaultModelLoader.load_weights

                def _frank_aware_load_weights(self_loader: Any, model: nn.Module, model_config: Any) -> Any:
                    if _is_frank_model_cfg(model_config):
                        return FrankModelLoader(self_loader.load_config).load_weights(model, model_config)
                    return _orig_dl_load_weights(self_loader, model, model_config)

                _frank_aware_load_weights._frank_wrapped = True  # type: ignore[attr-defined]
                DefaultModelLoader.load_weights = _frank_aware_load_weights  # type: ignore[method-assign]

            if not getattr(DefaultModelLoader.download_model, "_frank_wrapped", False):
                _orig_dl_download_model = DefaultModelLoader.download_model

                def _frank_aware_download_model(self_loader: Any, model_config: Any) -> Any:
                    if _is_frank_model_cfg(model_config):
                        return FrankModelLoader(self_loader.load_config).download_model(model_config)
                    return _orig_dl_download_model(self_loader, model_config)

                _frank_aware_download_model._frank_wrapped = True  # type: ignore[attr-defined]
                DefaultModelLoader.download_model = _frank_aware_download_model  # type: ignore[method-assign]
        except Exception:  # pragma: no cover
            pass
        res = FrankVLLMRegistrationResult(
            vllm_available=True,
            registered=True,
            method_name="frank",
            reason=(
                "registered '--quantization frank' via "
                f"vllm.model_executor.layers.quantization.register_quantization_config{loader_note}"
            ),
        )
        _REGISTRATION = res
        _LOG.info("Frank: %s", res.reason)
        return res
    except Exception as exc:  # pragma: no cover
        res = FrankVLLMRegistrationResult(
            vllm_available=True,
            registered=False,
            method_name="frank",
            reason=f"failed to register frank quantization config: {exc}",
        )
        _REGISTRATION = res
        _LOG.warning("Frank: %s", res.reason)
        return res


def reset_registration() -> None:
    """Reset cached registration state (useful in tests)."""
    global _REGISTRATION
    _REGISTRATION = None
