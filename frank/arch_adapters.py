"""Lightweight Architecture Adapters & Skeleton Builders for Non-Stock HF Models.

Provides:
  - `MistralParamsAdapter`: parses Mistral-native `params.json` + `tekken.json`
    checkpoints (e.g. Mistral 5 Nano / NemoChonk) when `config.json` is absent,
    decodes `hybrid_layer_pattern` (`M` GDP / `*` DSA / `-` Dense / `E` ShortcutMoE),
    and synthesizes a `PretrainedConfig`-compatible HF descriptor + `config.json` stub.
  - `build_inkling2_loop_skeleton(config)`: lightweight PyTorch skeleton for
    `Inkling2LoopForConditionalGeneration` (`model.llm.embed`, 3x looped core
    layers `6..17` with rank-64 controllers, `attn_res`, `unembed`), runnable on
    `meta` or live devices for Path-B block calibration and M3 `load_frank_model`.
  - `build_mistral5_nano_skeleton(config)`: lightweight PyTorch skeleton for
    Mistral 5 Nano / NemoChonk (`tok_embeddings`, GDP/DSA/Dense/ShortcutMoE blocks
    with canonical stacked 3D `feed_forward.experts.{w1,w2}`, `wide_residual_readout`,
    `output`), runnable on `meta` or live devices.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Mistral Native params.json Adapter (NemoChonk / Mistral 5 Nano)
# =============================================================================


@dataclass(frozen=True)
class MistralBlockSpec:
    """Decoded block layout from `hybrid_layer_pattern`."""

    block_idx: int
    mixer_sublayer: int
    ffn_sublayer: int
    is_gdp: bool
    ffn_kind: str  # "none" | "dense" | "shortcut_moe"
    has_indexer: bool = False
    gdp_idx: int = -1
    dsa_idx: int = -1
    moe_idx: int = -1


@dataclass
class MistralParamsSpec:
    """Parsed Mistral-native `params.json` descriptor."""

    raw: Dict[str, Any]
    dim: int
    n_sublayers: int
    head_dim: int
    hidden_dim: int
    n_heads: int
    n_kv_heads: int
    norm_eps: float
    vocab_size: int
    tied_embeddings: bool
    max_position_embeddings: int
    ffn_type: str
    squared_relu_tanh_clamp_scale: float
    hybrid_layer_pattern: str
    blocks: Tuple[MistralBlockSpec, ...]
    num_gdp_layers: int
    num_dsa_layers: int
    num_moe_layers: int
    num_dense_ffn_layers: int
    # GDP
    gdp_n_qk_heads: int
    gdp_n_v_heads: int
    gdp_qk_head_dim: int
    gdp_v_head_dim: int
    gdp_conv_kernel: int
    gdp_num_householder: int
    # DSA
    dsa_topk: int
    dsa_n_heads: int
    dsa_head_dim: int
    dsa_norm_eps: float
    dsa_sharing: Tuple[str, ...]
    # Wide Residual
    num_residuals: int
    # MoE
    num_experts: int
    num_experts_per_tok: int
    num_shared_experts: int
    expert_latent_dim: int
    expert_hidden_dim: int
    shortcut_moe_pos1: bool
    routed_scale: float
    experts_fake_quant: str
    # Quantization
    has_fp8_qscales: bool
    fp8_block_out: int
    fp8_block_in: int
    # Vision & MTP
    has_vision: bool
    vision_config: Dict[str, Any] = field(default_factory=dict)
    has_mtp: bool = False
    mtp_config: Dict[str, Any] = field(default_factory=dict)

    @property
    def gdp_q_dim(self) -> int:
        return self.gdp_n_qk_heads * self.gdp_qk_head_dim

    @property
    def gdp_k_dim(self) -> int:
        return self.gdp_n_qk_heads * self.gdp_num_householder * self.gdp_qk_head_dim

    @property
    def gdp_v_dim(self) -> int:
        return self.gdp_n_v_heads * self.gdp_num_householder * self.gdp_v_head_dim

    @property
    def gdp_out_dim(self) -> int:
        return self.gdp_n_v_heads * self.gdp_v_head_dim


def is_mistral_params_json(data: Mapping[str, Any]) -> bool:
    """True when `params.json` represents a Mistral hybrid GDP/DSA/MoE checkpoint."""
    if not isinstance(data, Mapping):
        return False
    return (
        "hybrid_layer_pattern" in data
        and "gdp" in data
        and isinstance(data.get("residual"), Mapping)
        and "wide_residual" in data["residual"]
    )


def is_mistral_params_dir(model_dir: Union[str, Path]) -> bool:
    """True when `model_dir` contains Mistral-native `params.json` (with or without `config.json`)."""
    p = Path(model_dir)
    params_path = p / "params.json"
    if not params_path.is_file():
        return False
    try:
        raw = json.loads(params_path.read_text(encoding="utf-8"))
        return is_mistral_params_json(raw)
    except Exception:
        return False


def decode_nemochonk_blocks(
    hybrid_layer_pattern: str,
    *,
    shortcut_moe_pos1: bool = True,
    dsa_sharing: Sequence[str] = (),
) -> Tuple[Tuple[MistralBlockSpec, ...], int, int, int, int]:
    """Decode `hybrid_layer_pattern` (`M`/`*`/`-`/`E`) into block descriptors."""
    blocks: List[MistralBlockSpec] = []
    num_gdp = 0
    num_dsa = 0
    num_moe = 0
    num_dense = 0

    for i, sym in enumerate(hybrid_layer_pattern):
        if sym in ("M", "*"):
            is_gdp = (sym == "M")
            has_idx = False
            gdp_idx = -1
            dsa_idx = -1
            if is_gdp:
                gdp_idx = num_gdp
                num_gdp += 1
            else:
                dsa_idx = num_dsa
                num_dsa += 1
                has_idx = (len(dsa_sharing) == 0) or (i < len(dsa_sharing) and dsa_sharing[i] == "full")
            blocks.append(
                MistralBlockSpec(
                    block_idx=len(blocks),
                    mixer_sublayer=i,
                    ffn_sublayer=-1,
                    is_gdp=is_gdp,
                    ffn_kind="none",
                    has_indexer=has_idx,
                    gdp_idx=gdp_idx,
                    dsa_idx=dsa_idx,
                    moe_idx=-1,
                )
            )
        elif sym == "-":
            if blocks and blocks[-1].ffn_kind == "none":
                prev = blocks[-1]
                blocks[-1] = MistralBlockSpec(
                    block_idx=prev.block_idx,
                    mixer_sublayer=prev.mixer_sublayer,
                    ffn_sublayer=i,
                    is_gdp=prev.is_gdp,
                    ffn_kind="dense",
                    has_indexer=prev.has_indexer,
                    gdp_idx=prev.gdp_idx,
                    dsa_idx=prev.dsa_idx,
                    moe_idx=-1,
                )
            else:
                blocks.append(
                    MistralBlockSpec(
                        block_idx=len(blocks),
                        mixer_sublayer=-1,
                        ffn_sublayer=i,
                        is_gdp=False,
                        ffn_kind="dense",
                        has_indexer=False,
                        gdp_idx=-1,
                        dsa_idx=-1,
                        moe_idx=-1,
                    )
                )
            num_dense += 1
        elif sym == "E":
            if blocks and blocks[-1].ffn_kind == "none":
                prev = blocks[-1]
                ffn_sub = prev.mixer_sublayer if shortcut_moe_pos1 else i
                blocks[-1] = MistralBlockSpec(
                    block_idx=prev.block_idx,
                    mixer_sublayer=prev.mixer_sublayer,
                    ffn_sublayer=ffn_sub,
                    is_gdp=prev.is_gdp,
                    ffn_kind="shortcut_moe",
                    has_indexer=prev.has_indexer,
                    gdp_idx=prev.gdp_idx,
                    dsa_idx=prev.dsa_idx,
                    moe_idx=num_moe,
                )
            else:
                blocks.append(
                    MistralBlockSpec(
                        block_idx=len(blocks),
                        mixer_sublayer=-1,
                        ffn_sublayer=i,
                        is_gdp=False,
                        ffn_kind="shortcut_moe",
                        has_indexer=False,
                        gdp_idx=-1,
                        dsa_idx=-1,
                        moe_idx=num_moe,
                    )
                )
            num_moe += 1
        else:
            raise ValueError(f"Invalid hybrid_layer_pattern symbol {sym!r} at index {i}")
    return tuple(blocks), num_gdp, num_dsa, num_moe, num_dense


class MistralParamsAdapter:
    """Adapter parsing Mistral-native `params.json` + `tekken.json` into HF config stubs."""

    @staticmethod
    def parse(params_or_path: Union[str, Path, Mapping[str, Any]]) -> MistralParamsSpec:
        if isinstance(params_or_path, Mapping):
            raw = dict(params_or_path)
        else:
            p = Path(params_or_path)
            if p.is_dir():
                p = p / "params.json"
            raw = json.loads(p.read_text(encoding="utf-8"))

        if not is_mistral_params_json(raw):
            raise ValueError("Input is not a valid Mistral NemoChonk params.json")

        dim = int(raw["dim"])
        n_sublayers = int(raw["n_layers"])
        head_dim = int(raw["head_dim"])
        hidden_dim = int(raw["hidden_dim"])
        n_heads = int(raw["n_heads"])
        n_kv_heads = int(raw["n_kv_heads"])
        norm_eps = float(raw.get("norm_eps", 1e-5))
        vocab_size = int(raw["vocab_size"])
        tied_emb = bool(raw.get("tied_embeddings", False))
        max_pos = int(raw.get("max_position_embeddings", 262144))
        ffn_type = str(raw.get("ffn_type", "squared_relu"))
        clamp_scale = float(raw.get("squared_relu_tanh_clamp_scale", 16.0))
        pattern = str(raw["hybrid_layer_pattern"])
        if len(pattern) != n_sublayers:
            raise ValueError(f"hybrid_layer_pattern length {len(pattern)} != n_layers {n_sublayers}")

        gdp = raw.get("gdp", {})
        dsa = raw.get("dsa", {})
        moe = raw.get("moe", {})
        wr = (raw.get("residual") or {}).get("wide_residual", {})

        sharing_raw = dsa.get("sharing", "")
        dsa_sharing = tuple(s.strip() for s in str(sharing_raw).split(",") if s.strip()) if sharing_raw else ()
        shortcut_pos1 = bool(moe.get("shortcut_moe_pos1", True))

        blocks, n_gdp, n_dsa, n_moe, n_dense = decode_nemochonk_blocks(
            pattern, shortcut_moe_pos1=shortcut_pos1, dsa_sharing=dsa_sharing
        )

        q_raw = raw.get("quantization")
        has_fp8_q = isinstance(q_raw, Mapping)
        fp8_out = int(q_raw.get("block_size_out", 1)) if has_fp8_q else 1
        fp8_in = int(q_raw.get("block_size_in", 32)) if has_fp8_q else 32

        vis_raw = raw.get("vision_encoder")
        has_vis = isinstance(vis_raw, Mapping) and bool(vis_raw)
        mtp_raw = raw.get("mtp")
        has_mtp = isinstance(mtp_raw, Mapping) and int(mtp_raw.get("n_layers", 0) or 0) > 0

        return MistralParamsSpec(
            raw=raw,
            dim=dim,
            n_sublayers=n_sublayers,
            head_dim=head_dim,
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            norm_eps=norm_eps,
            vocab_size=vocab_size,
            tied_embeddings=tied_emb,
            max_position_embeddings=max_pos,
            ffn_type=ffn_type,
            squared_relu_tanh_clamp_scale=clamp_scale,
            hybrid_layer_pattern=pattern,
            blocks=blocks,
            num_gdp_layers=n_gdp,
            num_dsa_layers=n_dsa,
            num_moe_layers=n_moe,
            num_dense_ffn_layers=n_dense,
            gdp_n_qk_heads=int(gdp["n_qk_heads"]),
            gdp_n_v_heads=int(gdp["n_v_heads"]),
            gdp_qk_head_dim=int(gdp["qk_head_dim"]),
            gdp_v_head_dim=int(gdp["v_head_dim"]),
            gdp_conv_kernel=int(gdp.get("conv_kernel_size", 4)),
            gdp_num_householder=int(gdp.get("num_householder", 3)),
            dsa_topk=int(dsa.get("topk", 2048)),
            dsa_n_heads=int(dsa["n_heads"]),
            dsa_head_dim=int(dsa["head_dim"]),
            dsa_norm_eps=float(dsa.get("norm_eps", 1e-6)),
            dsa_sharing=dsa_sharing,
            num_residuals=int(wr.get("num_residuals", 3)),
            num_experts=int(moe["num_experts"]),
            num_experts_per_tok=int(moe["num_experts_per_tok"]),
            num_shared_experts=int(moe.get("num_shared_experts", 1)),
            expert_latent_dim=int(moe["expert_latent_dim"]),
            expert_hidden_dim=int(moe["expert_hidden_dim"]),
            shortcut_moe_pos1=shortcut_pos1,
            routed_scale=float(moe.get("routed_scale", 1.0)),
            experts_fake_quant=str(moe.get("experts_fake_quant", "mxfp4")),
            has_fp8_qscales=has_fp8_q,
            fp8_block_out=fp8_out,
            fp8_block_in=fp8_in,
            has_vision=has_vis,
            vision_config=dict(vis_raw) if has_vis else {},
            has_mtp=has_mtp,
            mtp_config=dict(mtp_raw) if has_mtp else {},
        )

    @classmethod
    def to_hf_config_dict(
        cls,
        params_or_path: Union[str, Path, Mapping[str, Any], MistralParamsSpec],
        *,
        quantization_config: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Synthesize a minimal HF-compatible `config.json` stub (`model_type="nemochonk"`)."""
        spec = (
            params_or_path
            if isinstance(params_or_path, MistralParamsSpec)
            else cls.parse(params_or_path)
        )
        raw = spec.raw
        text_cfg: Dict[str, Any] = {
            "model_type": "nemochonk_text",
            "hidden_size": spec.dim,
            "num_hidden_layers": spec.n_sublayers,
            "num_blocks": len(spec.blocks),
            "intermediate_size": spec.hidden_dim,
            "num_attention_heads": spec.n_heads,
            "num_key_value_heads": spec.n_kv_heads,
            "head_dim": spec.head_dim,
            "rms_norm_eps": spec.norm_eps,
            "vocab_size": spec.vocab_size,
            "tie_word_embeddings": spec.tied_embeddings,
            "max_position_embeddings": spec.max_position_embeddings,
            "hybrid_layer_pattern": spec.hybrid_layer_pattern,
            "ffn_type": spec.ffn_type,
            "squared_relu_tanh_clamp_scale": spec.squared_relu_tanh_clamp_scale,
            "gdp_n_qk_heads": spec.gdp_n_qk_heads,
            "gdp_n_v_heads": spec.gdp_n_v_heads,
            "gdp_qk_head_dim": spec.gdp_qk_head_dim,
            "gdp_v_head_dim": spec.gdp_v_head_dim,
            "gdp_conv_kernel_size": spec.gdp_conv_kernel,
            "gdp_num_householder": spec.gdp_num_householder,
            "wide_residual_num_streams": spec.num_residuals,
            "dsa_topk": spec.dsa_topk,
            "dsa_n_heads": spec.dsa_n_heads,
            "dsa_head_dim": spec.dsa_head_dim,
            "dsa_norm_eps": spec.dsa_norm_eps,
            "dsa_sharing": ",".join(spec.dsa_sharing),
            "num_experts": spec.num_experts,
            "num_local_experts": spec.num_experts,
            "moe_num_experts": spec.num_experts,
            "num_experts_per_tok": spec.num_experts_per_tok,
            "moe_num_experts_per_tok": spec.num_experts_per_tok,
            "moe_num_shared_experts": spec.num_shared_experts,
            "moe_expert_latent_dim": spec.expert_latent_dim,
            "moe_expert_hidden_dim": spec.expert_hidden_dim,
            "moe_shortcut_pos1": spec.shortcut_moe_pos1,
            "moe_routed_scale": spec.routed_scale,
            "experts_fake_quant": spec.experts_fake_quant,
            "num_gdp_layers": spec.num_gdp_layers,
            "num_dsa_layers": spec.num_dsa_layers,
            "num_moe_layers": spec.num_moe_layers,
            "num_dense_ffn_layers": spec.num_dense_ffn_layers,
            "block_layer_types": [
                ("linear_attention" if b.is_gdp else "full_attention") for b in spec.blocks
            ],
            "linear_num_key_heads": spec.gdp_n_qk_heads,
            "linear_num_value_heads": spec.gdp_n_v_heads,
            "linear_key_head_dim": spec.gdp_qk_head_dim,
            "linear_value_head_dim": spec.gdp_v_head_dim,
        }
        if spec.has_mtp:
            mtp_dsa = spec.mtp_config.get("dsa", {})
            text_cfg.update({
                "mtp_num_hidden_layers": int(spec.mtp_config.get("n_layers", 1)),
                "mtp_depth": int(spec.mtp_config.get("depth", 3)),
                "mtp_is_moe": bool(spec.mtp_config.get("is_moe", True)),
                "mtp_shortcut_moe": bool(spec.mtp_config.get("shortcut_moe", True)),
                "mtp_dsa_topk": int(mtp_dsa.get("topk", spec.dsa_topk)),
                "mtp_dsa_n_heads": int(mtp_dsa.get("n_heads", spec.dsa_n_heads)),
                "mtp_dsa_head_dim": int(mtp_dsa.get("head_dim", spec.dsa_head_dim)),
            })

        stub: Dict[str, Any] = {
            "architectures": ["NemoChonkForConditionalGeneration"],
            "model_type": "nemochonk",
            "torch_dtype": "bfloat16",
            "hidden_size": spec.dim,
            "num_hidden_layers": spec.n_sublayers,
            "num_attention_heads": spec.n_heads,
            "num_key_value_heads": spec.n_kv_heads,
            "head_dim": spec.head_dim,
            "vocab_size": spec.vocab_size,
            "tie_word_embeddings": spec.tied_embeddings,
            "max_position_embeddings": spec.max_position_embeddings,
            "hybrid_layer_pattern": spec.hybrid_layer_pattern,
            "text_config": text_cfg,
            "mistral_params": raw,
        }
        if spec.has_vision:
            stub["vision_config"] = dict(spec.vision_config)
        if quantization_config is not None:
            stub["quantization_config"] = dict(quantization_config)
        return stub

    @classmethod
    def to_pretrained_config(
        cls,
        params_or_path: Union[str, Path, Mapping[str, Any], MistralParamsSpec],
        *,
        quantization_config: Optional[Mapping[str, Any]] = None,
    ) -> Any:
        """Synthesize a `transformers.PretrainedConfig` instance from `params.json`."""
        from transformers import PretrainedConfig

        stub = cls.to_hf_config_dict(params_or_path, quantization_config=quantization_config)
        cfg = PretrainedConfig.from_dict(stub)
        if "text_config" in stub and isinstance(stub["text_config"], dict):
            cfg.text_config = PretrainedConfig.from_dict(stub["text_config"])
        return cfg


# =============================================================================
# Lightweight Skeleton Modules: Inkling-2-Mini (3x Looped Core)
# =============================================================================


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, *, has_weight: bool = True) -> None:
        super().__init__()
        self.eps = float(eps)
        self.has_weight = bool(has_weight)
        if self.has_weight:
            self.weight = nn.Parameter(torch.ones(dim))
        else:
            self.register_parameter("weight", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(x.dtype)
        if self.weight is not None:
            out = out * self.weight.to(dtype=x.dtype)
        return out


class _InklingL2Clip(nn.Module):
    def __init__(self, num_heads: int, dim: int) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.ones(num_heads, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale.to(device=x.device, dtype=x.dtype)


class _InklingRelProj(nn.Module):
    def __init__(self, d_rel: int, kv_dim: int) -> None:
        super().__init__()
        self.proj = nn.Parameter(torch.empty(d_rel, kv_dim))

    def forward(self, k: torch.Tensor) -> torch.Tensor:
        return F.linear(k, self.proj)


class _InklingController(nn.Module):
    def __init__(self, hidden_size: int, rank: int) -> None:
        super().__init__()
        self.down_weight = nn.Parameter(torch.empty(rank, hidden_size * 2))
        self.forget_weight = nn.Parameter(torch.empty(hidden_size, rank))
        self.gain_weight = nn.Parameter(torch.empty(hidden_size, rank))

    def forward(self, x: torch.Tensor, prev_state: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([x, prev_state], dim=-1)
        h = torch.tanh(F.linear(cat, self.down_weight))
        forget = torch.sigmoid(F.linear(h, self.forget_weight))
        gain = torch.sigmoid(F.linear(h, self.gain_weight))
        return forget * prev_state + gain * x


class _InklingAttention(nn.Module):
    def __init__(self, tcfg: Any, layer_idx: int) -> None:
        super().__init__()
        h = int(_cfg_get(tcfg, "hidden_size", 2304))
        nq = int(_cfg_get(tcfg, "num_attention_heads", 24))
        nkv = int(_cfg_get(tcfg, "num_key_value_heads", 8))
        hd = int(_cfg_get(tcfg, "head_dim", 128))
        d_rel = int(_cfg_get(tcfg, "d_rel", 16))
        rel_ext = int(_cfg_get(tcfg, "rel_extent", 1024))
        sconv_k = int(_cfg_get(tcfg, "sconv_kernel_size", 4))
        local_ids = set(int(x) for x in (_cfg_get(tcfg, "local_layer_ids", []) or []))
        is_local = (layer_idx in local_ids) if local_ids else ((layer_idx % 6) != 5)

        q_dim = nq * hd
        kv_dim = nkv * hd
        self.num_heads = nq
        self.num_kv_heads = nkv
        self.head_dim = hd
        self.q_dim = q_dim
        self.kv_dim = kv_dim

        self.wq_du = nn.Linear(h, q_dim, bias=False)
        self.wk_dv = nn.Linear(h, kv_dim, bias=False)
        self.wv_dv = nn.Linear(h, kv_dim, bias=False)
        self.wo_ud = nn.Linear(q_dim, h, bias=False)
        self.wr_du = nn.Linear(h, nq * d_rel, bias=False)
        self.gate_attn = nn.Linear(h, q_dim, bias=False)
        self.attn_sink_proj = nn.Linear(h, nq, bias=False)
        self.q_l2_clip = _InklingL2Clip(nq, hd)
        self.rel_l2_clip = _InklingL2Clip(nq, d_rel)
        self.rel_logits_proj = _InklingRelProj(d_rel, rel_ext)

        if is_local:
            self.k_sconv = nn.Conv1d(kv_dim, kv_dim, kernel_size=sconv_k, groups=kv_dim, bias=False)
            self.v_sconv = nn.Conv1d(kv_dim, kv_dim, kernel_size=sconv_k, groups=kv_dim, bias=False)
        else:
            self.k_sconv = nn.Module()
            self.k_sconv.static_w = nn.Parameter(torch.empty(sconv_k, kv_dim))
            self.k_sconv.weight_proj = nn.Parameter(torch.empty(32, h))
            self.v_sconv = nn.Module()
            self.v_sconv.static_w = nn.Parameter(torch.empty(sconv_k, kv_dim))
            self.v_sconv.weight_proj = nn.Parameter(torch.empty(32, h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.wq_du(x).view(bsz, seq, self.num_heads, self.head_dim)
        k = self.wk_dv(x).view(bsz, seq, self.num_kv_heads, self.head_dim)
        v = self.wv_dv(x).view(bsz, seq, self.num_kv_heads, self.head_dim)
        _ = self.wr_du(x)
        _ = self.attn_sink_proj(x)
        q = self.q_l2_clip(q)

        rep = max(1, self.num_heads // self.num_kv_heads)
        k_exp = k.repeat_interleave(rep, dim=2).transpose(1, 2)
        v_exp = v.repeat_interleave(rep, dim=2).transpose(1, 2)
        q_t = q.transpose(1, 2)
        attn_out = F.scaled_dot_product_attention(q_t, k_exp, v_exp, is_causal=(seq > 1))
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq, self.q_dim)
        gate = torch.sigmoid(self.gate_attn(x))
        return self.wo_ud(attn_out * gate)


class _InklingMoE(nn.Module):
    def __init__(self, tcfg: Any) -> None:
        super().__init__()
        h = int(_cfg_get(tcfg, "hidden_size", 2304))
        inter = int(_cfg_get(tcfg, "intermediate_size", 1152))
        n_exp = int(_cfg_get(tcfg, "n_routed_experts", _cfg_get(tcfg, "num_experts", 128)))
        top_k = int(_cfg_get(tcfg, "num_experts_per_tok", 8))
        use_bias = bool(_cfg_get(tcfg, "use_gate_bias", True))
        self.gate_softcap = float(_cfg_get(tcfg, "mlp_gate_softcap", 4.0) or 4.0)
        self.up_softcap = float(_cfg_get(tcfg, "mlp_up_softcap", 25.0) or 25.0)
        self.num_experts = n_exp
        self.top_k = min(top_k, n_exp)
        self.inter = inter
        self.hidden_size = h

        self.gate = nn.Linear(h, n_exp, bias=use_bias)
        self.experts = nn.Module()
        self.experts.w13_weight = nn.Parameter(torch.empty(n_exp, 2 * inter, h))
        self.experts.w2_weight = nn.Parameter(torch.empty(n_exp, h, inter))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, self.hidden_size)
        logits = self.gate(flat.to(self.gate.weight.dtype))
        probs = torch.softmax(logits.to(torch.float32), dim=-1)
        topk_w, topk_i = torch.topk(probs, self.top_k, dim=-1)
        topk_w = topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        out = torch.zeros_like(flat, dtype=torch.float32)
        w13 = self.experts.w13_weight
        w2 = self.experts.w2_weight
        # Fast vectorized gather across active experts for calibration forward
        for k_slot in range(self.top_k):
            eids = topk_i[:, k_slot]
            ew = topk_w[:, k_slot].unsqueeze(-1)
            for eid in torch.unique(eids).tolist():
                mask = (eids == eid)
                xe = flat[mask].to(torch.float32)
                g_u = F.linear(xe, w13[eid].to(torch.float32))
                g, u = g_u.chunk(2, dim=-1)
                if self.gate_softcap > 0:
                    g = self.gate_softcap * torch.tanh(g / self.gate_softcap)
                if self.up_softcap > 0:
                    u = self.up_softcap * torch.tanh(u / self.up_softcap)
                act = F.silu(g) * u
                ye = F.linear(act, w2[eid].to(torch.float32))
                out[mask] += ew[mask] * ye
        return out.reshape_as(x).to(x.dtype)


class _InklingDecoderLayer(nn.Module):
    def __init__(self, tcfg: Any, layer_idx: int, *, in_loop_core: bool) -> None:
        super().__init__()
        h = int(_cfg_get(tcfg, "hidden_size", 2304))
        eps = float(_cfg_get(tcfg, "rms_norm_eps", 1e-6))
        sconv_k = int(_cfg_get(tcfg, "sconv_kernel_size", 4))
        local_ids = set(int(x) for x in (_cfg_get(tcfg, "local_layer_ids", []) or []))
        is_local = (layer_idx in local_ids) if local_ids else ((layer_idx % 6) != 5)
        loop_cfg = _cfg_get(tcfg, "loop_config", {}) or {}
        gate_rank = int(_cfg_get(loop_cfg, "gate_rank", 64))

        self.layer_idx = int(layer_idx)
        self.attn = _InklingAttention(tcfg, layer_idx)
        self.mlp = _InklingMoE(tcfg)
        self.mlp_norm = _RMSNorm(h, eps=eps)
        self.attn_sconv = nn.Conv1d(h, h, kernel_size=sconv_k, groups=h, bias=False)
        self.mlp_sconv = nn.Conv1d(h, h, kernel_size=sconv_k, groups=h, bias=False)
        if is_local:
            self.attn_norm = _RMSNorm(h, eps=eps)
        else:
            self.q_input_norm = _RMSNorm(h, eps=eps)
            self.k_input_norm = _RMSNorm(h, eps=eps)
            self.v_input_norm = _RMSNorm(h, eps=eps)

        if in_loop_core:
            self.controllers = nn.Module()
            self.controllers.attn = _InklingController(h, gate_rank)
            self.controllers.k = _InklingController(h, gate_rank)
            self.controllers.v = _InklingController(h, gate_rank)
            self.controllers.mlp = _InklingController(h, gate_rank)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        h_in = self.attn_norm(hidden_states) if hasattr(self, "attn_norm") else self.q_input_norm(hidden_states)
        a_out = self.attn(h_in)
        if hasattr(self, "controllers"):
            a_out = self.controllers.attn(a_out, hidden_states)
        h = hidden_states + a_out
        m_out = self.mlp(self.mlp_norm(h))
        if hasattr(self, "controllers"):
            m_out = self.controllers.mlp(m_out, h)
        return h + m_out


class Inkling2LoopSkeleton(nn.Module):
    """Lightweight PyTorch skeleton for `Inkling2LoopForConditionalGeneration`."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        tcfg = _cfg_get(config, "text_config", config)
        h = int(_cfg_get(tcfg, "hidden_size", 2304))
        n_layers = int(_cfg_get(tcfg, "num_hidden_layers", 24))
        vocab = int(_cfg_get(tcfg, "vocab_size", 201024))
        eps = float(_cfg_get(tcfg, "rms_norm_eps", 1e-6))
        loop_cfg = _cfg_get(tcfg, "loop_config", {}) or {}
        self.core_start = int(_cfg_get(loop_cfg, "core_start", 6))
        self.core_end = int(_cfg_get(loop_cfg, "core_end", min(18, n_layers)))
        self.num_passes = max(1, int(_cfg_get(loop_cfg, "num_passes", 3)))

        self.model = nn.Module()
        self.model.llm = nn.Module()
        self.model.llm.embed = nn.Embedding(vocab, h)
        self.model.llm.embed_norm = _RMSNorm(h, eps=eps)
        self.model.llm.layers = nn.ModuleList([
            _InklingDecoderLayer(
                tcfg,
                li,
                in_loop_core=(self.core_start <= li < self.core_end),
            )
            for li in range(n_layers)
        ])
        self.model.llm.norm = _RMSNorm(h, eps=eps)
        self.model.llm.unembed = nn.Linear(h, vocab, bias=False)

        # AttnRes & middle-cycle cross-pass parameters (FP32 Law-5 spine)
        self.model.llm.attn_res = nn.Module()
        self.model.llm.attn_res.attn_queries = nn.ParameterList([
            nn.Parameter(torch.zeros(h, dtype=torch.float32)) for _ in range(max(0, n_layers - 1))
        ])
        self.model.llm.attn_res.mlp_queries = nn.ParameterList([
            nn.Parameter(torch.zeros(h, dtype=torch.float32)) for _ in range(n_layers)
        ])
        self.model.llm.attn_res.output_query = nn.Parameter(torch.zeros(h, dtype=torch.float32))
        self.model.llm.middle_cycle_cross_pass_queries = nn.Parameter(torch.zeros(n_layers, h, dtype=torch.float32))
        self.model.llm.middle_cycle_cross_pass_kv_queries = nn.Parameter(torch.zeros(n_layers, h, dtype=torch.float32))

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        x = self.model.llm.embed_norm(self.model.llm.embed(input_ids))
        layers = self.model.llm.layers
        n = len(layers)
        c0 = max(0, min(self.core_start, n))
        c1 = max(c0, min(self.core_end, n))
        for li in range(0, c0):
            x = layers[li](x)
        for _pass in range(self.num_passes):
            for li in range(c0, c1):
                x = layers[li](x)
        for li in range(c1, n):
            x = layers[li](x)
        x = self.model.llm.norm(x)
        logits = self.model.llm.unembed(x)
        return type("_Out", (), {"logits": logits})()


def build_inkling2_loop_skeleton(config: Any) -> Inkling2LoopSkeleton:
    """Build an `Inkling2LoopSkeleton` on the active torch device (e.g. inside `with torch.device('meta')`)."""
    return Inkling2LoopSkeleton(config)


# =============================================================================
# Lightweight Skeleton Modules: Mistral 5 Nano (NemoChonk)
# =============================================================================


class _WideResidualReader(nn.Module):
    def __init__(self, num_res: int) -> None:
        super().__init__()
        self.read_logit = nn.Parameter(torch.zeros(num_res))


class _WideResidualWriter(nn.Module):
    def __init__(self, num_res: int) -> None:
        super().__init__()
        self.write_logit = nn.Parameter(torch.zeros(num_res))
        self.discount = nn.Module()
        self.discount.retention_logit = nn.Parameter(torch.zeros(num_res))


class _WideResidualConnection(nn.Module):
    def __init__(self, num_res: int) -> None:
        super().__init__()
        self.reader = _WideResidualReader(num_res)
        self.writer = _WideResidualWriter(num_res)


class _NemoChonkGDP(nn.Module):
    def __init__(self, spec: MistralParamsSpec) -> None:
        super().__init__()
        self.wq = nn.Linear(spec.dim, spec.gdp_q_dim, bias=False)
        self.wk = nn.Linear(spec.dim, spec.gdp_k_dim, bias=False)
        self.wv = nn.Linear(spec.dim, spec.gdp_v_dim, bias=False)
        self.wo_gate = nn.Linear(spec.dim, spec.gdp_out_dim, bias=False)
        self.wo = nn.Linear(spec.gdp_out_dim, spec.dim, bias=False)
        self.w_decay = nn.Linear(spec.dim, spec.gdp_n_v_heads, bias=False)
        self.w_beta = nn.Linear(spec.dim, spec.gdp_n_v_heads * spec.gdp_num_householder, bias=False)
        self.q_conv1d = nn.Conv1d(spec.gdp_q_dim, spec.gdp_q_dim, kernel_size=spec.gdp_conv_kernel, groups=spec.gdp_q_dim, bias=False)
        self.k_conv1d = nn.Conv1d(spec.gdp_k_dim, spec.gdp_k_dim, kernel_size=spec.gdp_conv_kernel, groups=spec.gdp_k_dim, bias=False)
        self.v_conv1d = nn.Conv1d(spec.gdp_v_dim, spec.gdp_v_dim, kernel_size=spec.gdp_conv_kernel, groups=spec.gdp_v_dim, bias=False)
        self.decay = nn.Module()
        self.decay.A_log = nn.Parameter(torch.zeros(spec.gdp_n_v_heads))
        self.decay.dt_bias = nn.Parameter(torch.zeros(spec.gdp_n_v_heads))
        self.o_norm = _RMSNorm(spec.gdp_out_dim, eps=spec.norm_eps)
        self.out_dim = spec.gdp_out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _ = self.wq(x)
        _ = self.wk(x)
        v = self.wv(x)
        _ = self.w_decay(x)
        _ = self.w_beta(x)
        g = torch.sigmoid(self.wo_gate(x))
        # Broadcast/slice v down to out_dim for fast calibration pass shape consistency
        v_proj = v[..., : self.out_dim] if v.shape[-1] >= self.out_dim else F.pad(v, (0, self.out_dim - v.shape[-1]))
        return self.wo(self.o_norm(v_proj) * g)


class _NemoChonkDSAIndexer(nn.Module):
    def __init__(self, spec: MistralParamsSpec) -> None:
        super().__init__()
        self.q_input_norm = nn.LayerNorm(spec.dim, eps=spec.dsa_norm_eps)
        self.wq_b = nn.Linear(spec.dim, spec.dsa_n_heads * spec.dsa_head_dim, bias=False)
        self.wk = nn.Linear(spec.dim, spec.dsa_head_dim, bias=False)
        self.k_norm = nn.LayerNorm(spec.dsa_head_dim, eps=spec.dsa_norm_eps)
        self.weights_proj = nn.Linear(spec.dim, spec.dsa_n_heads, bias=False)


class _NemoChonkDSA(nn.Module):
    def __init__(self, spec: MistralParamsSpec, has_indexer: bool) -> None:
        super().__init__()
        self.n_heads = spec.n_heads
        self.n_kv_heads = spec.n_kv_heads
        self.head_dim = spec.head_dim
        self.wq = nn.Linear(spec.dim, spec.n_heads * spec.head_dim, bias=False)
        self.wk = nn.Linear(spec.dim, spec.n_kv_heads * spec.head_dim, bias=False)
        self.wv = nn.Linear(spec.dim, spec.n_kv_heads * spec.head_dim, bias=False)
        self.wo = nn.Linear(spec.n_heads * spec.head_dim, spec.dim, bias=False)
        if has_indexer:
            self.indexer = _NemoChonkDSAIndexer(spec)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq, _ = x.shape
        q = self.wq(x).view(bsz, seq, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(bsz, seq, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(bsz, seq, self.n_kv_heads, self.head_dim)
        rep = max(1, self.n_heads // self.n_kv_heads)
        k = k.repeat_interleave(rep, dim=2).transpose(1, 2)
        v = v.repeat_interleave(rep, dim=2).transpose(1, 2)
        if hasattr(self, "indexer"):
            _ = self.indexer.wq_b(self.indexer.q_input_norm(x))
            _ = self.indexer.k_norm(self.indexer.wk(x))
            _ = self.indexer.weights_proj(x)
        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=(seq > 1))
        return self.wo(attn_out.transpose(1, 2).reshape(bsz, seq, self.n_heads * self.head_dim))


class _NemoChonkDenseFFN(nn.Module):
    def __init__(self, spec: MistralParamsSpec) -> None:
        super().__init__()
        self.clamp_scale = spec.squared_relu_tanh_clamp_scale
        self.w1 = nn.Linear(spec.dim, spec.hidden_dim, bias=False)
        self.w2 = nn.Linear(spec.hidden_dim, spec.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.w1(x)).pow(2)
        if self.clamp_scale > 0:
            h = self.clamp_scale * torch.tanh(h / self.clamp_scale)
        return self.w2(h)


class _NemoChonkShortcutMoE(nn.Module):
    def __init__(self, spec: MistralParamsSpec) -> None:
        super().__init__()
        self.num_experts = spec.num_experts
        self.top_k = min(spec.num_experts_per_tok, spec.num_experts)
        self.routed_scale = spec.routed_scale
        self.clamp_scale = spec.squared_relu_tanh_clamp_scale
        self.dim = spec.dim
        self.latent_dim = spec.expert_latent_dim
        self.expert_hidden = spec.expert_hidden_dim

        self.shortcut_moe_reader = _WideResidualReader(spec.num_residuals)
        self.shortcut_moe_pre_norm = _RMSNorm(spec.dim, eps=spec.norm_eps)
        self.gate = nn.Linear(spec.dim, spec.num_experts, bias=False)
        self.router_biases = nn.Parameter(torch.zeros(spec.num_experts, dtype=torch.float32))
        self.routed_expert_down_proj = nn.Linear(spec.dim, spec.expert_latent_dim, bias=False)
        self.routed_expert_norm = _RMSNorm(spec.expert_latent_dim, eps=spec.norm_eps)
        self.routed_expert_up_proj = nn.Linear(spec.expert_latent_dim, spec.dim, bias=False)
        self.shared_experts = nn.Module()
        self.shared_experts.w1 = nn.Linear(spec.dim, spec.expert_hidden_dim, bias=False)
        self.shared_experts.w2 = nn.Linear(spec.expert_hidden_dim, spec.dim, bias=False)
        # Canonical stacked 3D FRK1 expert naming: `feed_forward.experts.{w1,w2}.weight`
        self.feed_forward = nn.Module()
        self.feed_forward.experts = nn.Module()
        self.feed_forward.experts.w1 = nn.Module()
        self.feed_forward.experts.w1.weight = nn.Parameter(
            torch.empty(spec.num_experts, spec.expert_hidden_dim, spec.expert_latent_dim)
        )
        self.feed_forward.experts.w2 = nn.Module()
        self.feed_forward.experts.w2.weight = nn.Parameter(
            torch.empty(spec.num_experts, spec.expert_latent_dim, spec.expert_hidden_dim)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sh = F.relu(self.shared_experts.w1(x)).pow(2)
        if self.clamp_scale > 0:
            sh = self.clamp_scale * torch.tanh(sh / self.clamp_scale)
        y_shared = self.shared_experts.w2(sh)

        u = self.routed_expert_norm(self.routed_expert_down_proj(x))
        flat_x = x.reshape(-1, self.dim)
        flat_u = u.reshape(-1, self.latent_dim)
        scores = torch.sigmoid(self.gate(flat_x.to(self.gate.weight.dtype)).to(torch.float32))
        topk_w, topk_i = torch.topk(scores, self.top_k, dim=-1)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp(min=1e-6)) * self.routed_scale

        y_lat = torch.zeros_like(flat_u, dtype=torch.float32)
        w1 = self.feed_forward.experts.w1.weight
        w2 = self.feed_forward.experts.w2.weight
        for slot in range(self.top_k):
            eids = topk_i[:, slot]
            ew = topk_w[:, slot].unsqueeze(-1)
            for eid in torch.unique(eids).tolist():
                mask = (eids == eid)
                ue = flat_u[mask].to(torch.float32)
                he = F.relu(F.linear(ue, w1[eid].to(torch.float32))).pow(2)
                if self.clamp_scale > 0:
                    he = self.clamp_scale * torch.tanh(he / self.clamp_scale)
                y_lat[mask] += ew[mask] * F.linear(he, w2[eid].to(torch.float32))

        y_routed = self.routed_expert_up_proj(y_lat.reshape_as(u).to(x.dtype))
        return y_shared + y_routed


class _NemoChonkSublayer(nn.Module):
    """Sublayer `layers.{i}` holding mixer and/or FFN matching NemoChonk consolidated layout."""

    def __init__(
        self,
        spec: MistralParamsSpec,
        *,
        mixer_kind: Optional[str] = None,  # "gdp" | "dsa" | None
        has_indexer: bool = False,
        ffn_kind: str = "none",  # "none" | "dense" | "shortcut_moe"
    ) -> None:
        super().__init__()
        self.mixer_kind = mixer_kind
        self.ffn_kind = ffn_kind
        if mixer_kind is not None:
            self.attention_norm = _RMSNorm(spec.dim, eps=spec.norm_eps)
            self.attention_connection = _WideResidualConnection(spec.num_residuals)
            self.attention = _NemoChonkGDP(spec) if mixer_kind == "gdp" else _NemoChonkDSA(spec, has_indexer)
        if ffn_kind != "none":
            self.ffn_norm = _RMSNorm(spec.dim, eps=spec.norm_eps)
            self.ffn_connection = _WideResidualConnection(spec.num_residuals)
            if ffn_kind == "dense":
                self.ffn = _NemoChonkDenseFFN(spec)
            elif ffn_kind == "shortcut_moe":
                self._moe = _NemoChonkShortcutMoE(spec)
                # Expose shortcut_moe_* / gate / router_biases / shared_experts / feed_forward directly under sublayer!
                self.shortcut_moe_reader = self._moe.shortcut_moe_reader
                self.shortcut_moe_pre_norm = self._moe.shortcut_moe_pre_norm
                self.gate = self._moe.gate
                self.router_biases = self._moe.router_biases
                self.routed_expert_down_proj = self._moe.routed_expert_down_proj
                self.routed_expert_norm = self._moe.routed_expert_norm
                self.routed_expert_up_proj = self._moe.routed_expert_up_proj
                self.shared_experts = self._moe.shared_experts
                self.feed_forward = self._moe.feed_forward

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        h = hidden_states
        if self.mixer_kind is not None:
            h = h + self.attention(self.attention_norm(h))
        if self.ffn_kind == "dense":
            h = h + self.ffn(self.ffn_norm(h))
        elif self.ffn_kind == "shortcut_moe":
            h = h + self._moe(self.ffn_norm(h))
        return h


class Mistral5NanoSkeleton(nn.Module):
    """Lightweight PyTorch skeleton for Mistral 5 Nano (NemoChonk) with canonical 3D MoE tensors."""

    def __init__(self, spec: MistralParamsSpec) -> None:
        super().__init__()
        self.spec = spec
        self.config = MistralParamsAdapter.to_pretrained_config(spec)
        self.tok_embeddings = nn.Embedding(spec.vocab_size, spec.dim)
        self.norm = _RMSNorm(spec.dim, eps=spec.norm_eps)
        self.output = nn.Linear(spec.dim, spec.vocab_size, bias=False)
        self.wide_residual_readout = _WideResidualReader(spec.num_residuals)

        sublayers: List[Optional[_NemoChonkSublayer]] = [None] * spec.n_sublayers
        for b in spec.blocks:
            if b.ffn_kind == "shortcut_moe" and b.ffn_sublayer == b.mixer_sublayer:
                sublayers[b.mixer_sublayer] = _NemoChonkSublayer(
                    spec,
                    mixer_kind=("gdp" if b.is_gdp else "dsa"),
                    has_indexer=b.has_indexer,
                    ffn_kind="shortcut_moe",
                )
            else:
                if b.mixer_sublayer >= 0:
                    sublayers[b.mixer_sublayer] = _NemoChonkSublayer(
                        spec,
                        mixer_kind=("gdp" if b.is_gdp else "dsa"),
                        has_indexer=b.has_indexer,
                        ffn_kind="none",
                    )
                if b.ffn_kind != "none" and b.ffn_sublayer >= 0:
                    sublayers[b.ffn_sublayer] = _NemoChonkSublayer(
                        spec,
                        mixer_kind=None,
                        has_indexer=False,
                        ffn_kind=b.ffn_kind,
                    )

        self.layers = nn.ModuleList([
            (sl if sl is not None else _NemoChonkSublayer(spec))
            for sl in sublayers
        ])

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        x = self.tok_embeddings(input_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        logits = self.output(x)
        return type("_Out", (), {"logits": logits})()


def build_mistral5_nano_skeleton(config_or_params: Any) -> Mistral5NanoSkeleton:
    """Build a `Mistral5NanoSkeleton` from `params.json`, `MistralParamsSpec`, or HF config stub."""
    if isinstance(config_or_params, MistralParamsSpec):
        spec = config_or_params
    elif isinstance(config_or_params, (str, Path)):
        spec = MistralParamsAdapter.parse(config_or_params)
    elif isinstance(config_or_params, Mapping):
        if is_mistral_params_json(config_or_params):
            spec = MistralParamsAdapter.parse(config_or_params)
        elif isinstance(config_or_params.get("mistral_params"), Mapping):
            spec = MistralParamsAdapter.parse(config_or_params["mistral_params"])
        else:
            raise ValueError("Mapping does not contain mistral_params or params.json fields")
    else:
        mp = getattr(config_or_params, "mistral_params", None)
        if isinstance(mp, Mapping):
            spec = MistralParamsAdapter.parse(mp)
        else:
            raise ValueError("Config object lacks mistral_params for Mistral 5 Nano skeleton")
    return Mistral5NanoSkeleton(spec)
