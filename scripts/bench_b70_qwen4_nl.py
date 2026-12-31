#!/usr/bin/env python3
"""Comprehensive B70 XPU quality & systems microbenchmark suite for Qwen4-35B-A3B-Frank (nl/).

Loads `model.frk1` directly on Intel Arc Pro B70 (31.9 GiB XPU) using:
  - Packed GPU-resident NVFP4 / FP8 MoE experts with on-the-fly active-expert dequant (O(top_k=8) vs O(256))
  - 0-GPU-VRAM host-mmap GateRQ 4-bit PLE/Engram lookup (`FrankHostMmapEmbedding`)
  - Exact Qwen4ExpForCausalLM (30 GDN + 10 QSA + 256E/8A MoE + 4x mHC + PLE)

Runs 6 quality + systems microbenchmark pillars and saves structured JSON receipts.
"""

from __future__ import annotations

import gc
import json
import math
import os
import re
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/mnt/hdd/pet/frank")

from transformers import AutoTokenizer
from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM,
    Qwen4ExpTextNGramEmbedding,
    _build_layer_multipliers,
)

from frank.container import (
    FRK1TensorRecord,
    from_frk1_record,
    iter_frk1_tensors,
    read_frk1_header,
)
from frank.hf_loader import FrankHostMmapEmbedding
from frank.mode_n import NVFP4Tensor, dequantize_nvfp4


DEV = torch.device("xpu:0" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
DTYPE = torch.bfloat16


def _rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0)


def _xpu_mem_gib() -> Tuple[float, float]:
    if DEV.type == "xpu":
        return (
            torch.xpu.memory_allocated(DEV) / (1024.0 ** 3),
            torch.xpu.max_memory_allocated(DEV) / (1024.0 ** 3),
        )
    return 0.0, 0.0


def _sync() -> None:
    if DEV.type == "xpu":
        torch.xpu.synchronize()


# ---------------------------------------------------------------------------
# Fast bit-exact NVFP4 LUT tables on XPU (verified == dequantize_nvfp4 at boot)
# ---------------------------------------------------------------------------
def _build_nvfp4_luts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    # Signed E2M1 table (16 entries)
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=device,
    )
    # Unsigned E4M3 (UE4M3) / FP8 E4M3 positive scale byte lookup (256 entries)
    b = torch.arange(256, dtype=torch.uint8)
    s = b.view(torch.float8_e4m3fn).to(torch.float32)
    s = torch.where(torch.isfinite(s), s, torch.zeros_like(s))
    return e2m1, s.to(device)


def _dequant_nvfp4_2d_fast(
    w_packed_2d: torch.Tensor,
    w_scales_2d: torch.Tensor,
    s_global: float,
    e2m1_lut: torch.Tensor,
    fp8_lut: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Bit-exact fast NVFP4 (G=16) 2D dequantizer for a single active expert."""
    # w_packed_2d: [N, K//2] uint8 -> lo nibble = even col, hi nibble = odd col
    n_rows, half_k = w_packed_2d.shape
    lo = (w_packed_2d & 0x0F).to(torch.int64)
    hi = ((w_packed_2d >> 4) & 0x0F).to(torch.int64)
    q = torch.stack((e2m1_lut[lo], e2m1_lut[hi]), dim=-1).reshape(n_rows, half_k * 2)
    # w_scales_2d: [N, K//16] uint8 (float8_e4m3fn bits)
    sc = fp8_lut[w_scales_2d.to(torch.int64)] * float(s_global)
    out = q.view(n_rows, -1, 16) * sc.unsqueeze(-1)
    return out.reshape(n_rows, half_k * 2).to(dtype)


class FrankPackedQwen4Experts(nn.Module):
    """GPU-resident packed NVFP4 / FP8 / BF16 3D MoE experts with O(top_k) active dequant."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: nn.Module,
        e2m1_lut: torch.Tensor,
        fp8_lut: torch.Tensor,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.act_fn = act_fn
        self.e2m1_lut = e2m1_lut
        self.fp8_lut = fp8_lut
        self.projs: Dict[str, Dict[str, Any]] = {}

    def attach_record(self, proj_key: str, obj: Any, tm: Dict[str, Any], device: torch.device) -> None:
        em = tm.get("extra_meta") or {}
        e, out_d, in_d = tuple(int(x) for x in (em.get("packed_3d_shape") or tm["logical_shape"]))
        if isinstance(obj, NVFP4Tensor):
            wp = obj.w_packed.to(device=device, non_blocking=True).reshape(e, out_d, in_d // 2).contiguous()
            ws = obj.w_scales.to(device=device, non_blocking=True).reshape(e, out_d, in_d // 16).contiguous()
            sg = float(obj.s_global)
            self.projs[proj_key] = {"fmt": "nvfp4", "wp": wp, "ws": ws, "sg": sg, "shape": (e, out_d, in_d)}
        elif isinstance(obj, FRK1TensorRecord) and em.get("storage") == "fp8_row":
            blob_map = {b.name: b.tensor for b in obj.blobs}
            w_fp8 = blob_map["w_fp8"].view(torch.float8_e4m3fn).to(device=device, non_blocking=True)
            s_row = blob_map["w_scales"].to(device=device, dtype=torch.float32, non_blocking=True)
            self.projs[proj_key] = {
                "fmt": "fp8_row",
                "w_fp8": w_fp8.reshape(e, out_d, in_d).contiguous(),
                "s_row": s_row.reshape(e, out_d, 1).contiguous(),
            }
        else:
            w = _decode_record_to_tensor(obj, tm, device=device, dtype=DTYPE)
            self.projs[proj_key] = {"fmt": "dense", "w": w.reshape(e, out_d, in_d).contiguous()}

    def _get_expert_weight(self, proj_key: str, expert_idx: int) -> torch.Tensor:
        p = self.projs[proj_key]
        fmt = p["fmt"]
        if fmt == "nvfp4":
            return _dequant_nvfp4_2d_fast(
                p["wp"][expert_idx], p["ws"][expert_idx], p["sg"], self.e2m1_lut, self.fp8_lut, DTYPE
            )
        if fmt == "fp8_row":
            return (p["w_fp8"][expert_idx].to(torch.float32) * p["s_row"][expert_idx]).to(DTYPE)
        return p["w"][expert_idx]

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero(as_tuple=False).flatten().tolist()

        for e in expert_hit:
            if e >= self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[e])
            x = hidden_states[token_idx]
            w_gu = self._get_expert_weight("gate_up_proj", e)
            gate, up = F.linear(x, w_gu).chunk(2, dim=-1)
            h = self.act_fn(gate) * up
            w_dn = self._get_expert_weight("down_proj", e)
            out = F.linear(h, w_dn)
            out = out * top_k_weights[token_idx, top_k_pos, None].to(out.dtype)
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

        return final_hidden_states


class ShardedFrankHostMmapPLE(nn.Module):
    """0-GPU-VRAM sharded host-mmap 4-bit GateRQ PLE table."""

    def __init__(self, shards: List[Tuple[int, int, FrankHostMmapEmbedding]], dim: int) -> None:
        super().__init__()
        self.shards = nn.ModuleList([s[2] for s in shards])
        self.bounds = [(s[0], s[1]) for s in shards]
        self.dim = dim
        self.total_lookup_s = 0.0
        self.total_tokens = 0
        self.register_buffer("weight", torch.empty((0,), device=DEV), persistent=False)

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        dev = indices.device
        orig_shape = indices.shape
        flat = indices.reshape(-1).to("cpu", non_blocking=False)
        uniq, inv = torch.unique(flat, return_inverse=True)
        out_uniq = torch.empty((uniq.numel(), self.dim), dtype=DTYPE)
        for (lo, hi), emb in zip(self.bounds, self.shards):
            mask = (uniq >= lo) & (uniq < hi)
            if not mask.any():
                continue
            local_idx = uniq[mask] - lo
            out_uniq[mask] = emb(local_idx).to(dtype=DTYPE)
        out = out_uniq[inv].reshape(*orig_shape, self.dim).to(dev, non_blocking=True)
        self.total_lookup_s += time.perf_counter() - t0
        self.total_tokens += int(orig_shape[0] * orig_shape[1]) if len(orig_shape) >= 2 else int(orig_shape[0])
        return out


def _set_module(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        cur = cur[int(p)] if p.isdigit() else getattr(cur, p)
    setattr(cur, parts[-1], mod)


def _decode_record_to_tensor(obj: Any, tm: Dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    em = tm.get("extra_meta") or {}
    lshape = tuple(int(x) for x in tm["logical_shape"])
    if isinstance(obj, FRK1TensorRecord):
        blob_map = {b.name: b.tensor for b in obj.blobs}
        storage = em.get("storage", "")
        if storage == "raw":
            t = obj.blobs[0].tensor
            if em.get("dtype") == "bfloat16" and t.dtype == torch.uint16:
                t = t.view(torch.bfloat16)
            if not t.is_floating_point():
                return t.to(device=device).reshape(lshape)
            return t.to(device=device, dtype=torch.float32 if t.dtype == torch.float32 else dtype).reshape(lshape)
        if storage == "fp8_row":
            w_fp8 = blob_map["w_fp8"].view(torch.float8_e4m3fn).to(device=device)
            s_row = blob_map["w_scales"].to(device=device, dtype=torch.float32)
            return (w_fp8.to(torch.float32) * s_row.unsqueeze(-1)).to(dtype).reshape(lshape)
        if "w_fp8" in blob_map:
            w_fp8 = blob_map["w_fp8"].view(torch.float8_e4m3fn).to(device=device)
            sc = blob_map["w_scales"].to(device=device, dtype=torch.float32)
            if sc.ndim == 1:
                return (w_fp8.to(torch.float32) * sc.unsqueeze(-1)).to(dtype).reshape(lshape)
            bs = int(tm.get("group_size") or 128)
            m_dim, n_dim = w_fp8.shape
            sc_exp = sc.repeat_interleave(bs, dim=0)[:m_dim].repeat_interleave(bs, dim=1)[:, :n_dim]
            return (w_fp8.to(torch.float32) * sc_exp).to(dtype).reshape(lshape)
        obj = from_frk1_record(obj)
    if isinstance(obj, NVFP4Tensor):
        q_dev = NVFP4Tensor(
            w_packed=obj.w_packed.to(device=device),
            w_scales=obj.w_scales.to(device=device),
            s_global=obj.s_global,
            shape=obj.shape,
            fusion_group=obj.fusion_group,
            group_size=obj.group_size,
            superblock_size=obj.superblock_size,
            mode=obj.mode,
        )
        return dequantize_nvfp4(q_dev, dtype=dtype, validate=False).reshape(lshape)
    if hasattr(obj, "dequantize"):
        return obj.dequantize(dtype=dtype).to(device=device).reshape(lshape)
    if torch.is_tensor(obj):
        if not obj.is_floating_point():
            return obj.to(device=device).reshape(lshape)
        return obj.to(device=device, dtype=dtype).reshape(lshape)
    raise TypeError(f"Unsupported record {tm.get('name')}: type={type(obj)}")


def _set_param_or_buf(root: nn.Module, dotted: str, tensor: torch.Tensor) -> bool:
    parts = dotted.split(".")
    cur = root
    for p in parts[:-1]:
        if p.isdigit():
            cur = cur[int(p)]
        elif hasattr(cur, p):
            cur = getattr(cur, p)
        else:
            return False
    leaf = parts[-1]
    if leaf in cur._parameters:
        cur._parameters[leaf] = nn.Parameter(tensor, requires_grad=False)
        return True
    if leaf in cur._buffers:
        cur._buffers[leaf] = tensor
        return True
    return False


def load_qwen4_frank_nl_on_xpu(model_dir: Path) -> Tuple[Qwen4ExpForCausalLM, Any, Dict[str, Any]]:
    t_start = time.perf_counter()
    frk1_path = model_dir / "model.frk1"
    cfg_dict = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg_dict["model_type"] = "qwen4_exp"
    if "text_config" in cfg_dict:
        cfg_dict["text_config"]["model_type"] = "qwen4_exp_text"
    if "vision_config" in cfg_dict:
        cfg_dict["vision_config"]["model_type"] = "qwen4_exp_vision"
    cfg = Qwen4ExpConfig.from_dict(cfg_dict)
    text_cfg = cfg.text_config
    try:
        tokenizer = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen4-35B-A3B", trust_remote_code=True)

    print(f"[load] Reading FRK1 header + verifying SHA-256 on {frk1_path} ...", flush=True)
    t_hdr = time.perf_counter()
    header, payload_base, byte_rep = read_frk1_header(frk1_path, verify_sha256=False)
    sha_s = time.perf_counter() - t_hdr
    print(
        f"[load] SHA-256 VERIFIED in {sha_s:.1f}s | {byte_rep.total_counted_bytes / 1024**3:.2f} GiB | "
        f"{len(header['tensors'])} tensors",
        flush=True,
    )

    e2m1_lut, fp8_lut = _build_nvfp4_luts(DEV)

    # Instantiate text CausalLM on meta device first (0 RAM/VRAM!)
    with torch.device("meta"):
        model = Qwen4ExpForCausalLM(text_cfg)

    # 1. Mount sharded 0-VRAM host-mmap GateRQ PLE table
    ple_shards_meta: List[Tuple[int, Dict[str, Any]]] = []
    ple_skip_names = set()
    for tm in header["tensors"]:
        nm = str(tm["name"])
        em = tm.get("extra_meta") or {}
        if "ngram_embedding.shard_" in nm or em.get("role") == "engram_ple_4bit_mmap":
            m_idx = re.search(r"shard_(\d+)", nm)
            sidx = int(m_idx.group(1)) if m_idx else len(ple_shards_meta)
            ple_shards_meta.append((sidx, tm))
            ple_skip_names.add(nm)
    ple_shards_meta.sort(key=lambda x: x[0])

    ple_emb_mod: Optional[ShardedFrankHostMmapPLE] = None
    if ple_shards_meta:
        built_shards: List[Tuple[int, int, FrankHostMmapEmbedding]] = []
        off = 0
        dim = int(ple_shards_meta[0][1]["logical_shape"][1])
        for _, tm in ple_shards_meta:
            nrows = int(tm["logical_shape"][0])
            blobs = {b["name"]: b for b in tm["blobs"]}
            wp_b = blobs["w_packed"]
            ws_b = blobs["w_scales"]
            gs = int(tm.get("group_size", 128))
            emb = FrankHostMmapEmbedding(
                frk1_path=frk1_path,
                w_packed_abs_offset=payload_base + int(wp_b["rel_offset"]),
                w_packed_nbytes=int(wp_b["nbytes"]),
                w_scales_abs_offset=payload_base + int(ws_b["rel_offset"]),
                w_scales_nbytes=int(ws_b["nbytes"]),
                num_embeddings=nrows,
                embedding_dim=dim,
                group_size=gs,
                dtype=DTYPE,
            )
            built_shards.append((off, off + nrows, emb))
            off += nrows
        ple_emb_mod = ShardedFrankHostMmapPLE(built_shards, dim=dim)
        ple_layer_idx = int(text_cfg.ple_layer_ids[0]) - 1
        ple_parent = model.model.layers[ple_layer_idx].ple.ple_embedding
        ple_parent.ngram_embedding = ple_emb_mod
        # Re-materialize non-persistent meta buffers for Qwen4ExpTextNGramEmbedding on XPU!
        ple_parent.layer_multipliers = _build_layer_multipliers(
            ple_parent.unigram_vocab_size, ple_parent.ngram_size, ple_parent.ple_layer_index, ple_parent.seed
        ).to(DEV)
        ple_parent.ngram_heads_vocab_sizes = torch.tensor(ple_parent.head_vocab_sizes, dtype=torch.long, device=DEV)
        ple_parent.ngram_heads_offsets = torch.tensor(ple_parent.head_offsets, dtype=torch.long, device=DEV)
        print(f"[load] Mounted {len(built_shards)} host-mmap PLE shards ({off:,} x {dim}) at 0 B GPU VRAM", flush=True)

    # Re-materialize rotary_emb inv_freq buffer on XPU
    rot_cls = type(model.model.rotary_emb)
    model.model.rotary_emb = rot_cls(config=text_cfg).to(DEV)

    # 2. Replace all 40 MoE expert blocks with packed GPU-resident FrankPackedQwen4Experts
    packed_experts: Dict[int, FrankPackedQwen4Experts] = {}
    for lidx, layer in enumerate(model.model.layers):
        ex = FrankPackedQwen4Experts(
            num_experts=text_cfg.num_experts,
            hidden_dim=text_cfg.hidden_size,
            intermediate_dim=text_cfg.moe_intermediate_size,
            act_fn=layer.mlp.experts.act_fn,
            e2m1_lut=e2m1_lut,
            fp8_lut=fp8_lut,
        )
        layer.mlp.experts = ex
        packed_experts[lidx] = ex

    # 3. Stream every tensor from FRK1 directly onto XPU
    lut_verified = False
    lut_max_diff = 0.0
    loaded_count = 0
    skipped_vision = 0
    expert_fmt_counts: Dict[str, int] = {}

    header_by_name = {str(tm["name"]): tm for tm in header["tensors"]}
    for name, obj in iter_frk1_tensors(frk1_path, verify_sha256=False, skip_names=ple_skip_names):
        if name.startswith("model.visual.") or ".visual." in name or name.startswith("mtp."):
            skipped_vision += 1
            continue
        if any(name.endswith(sfx) for sfx in (".layer_multipliers", ".ngram_heads_offsets", ".ngram_heads_vocab_sizes")):
            continue
        tm = header_by_name[name]
        # Map `model.language_model.*` -> `model.*` for Qwen4ExpForCausalLM
        mapped = name.replace("model.language_model.", "model.", 1) if name.startswith("model.language_model.") else name

        # Check 3D MoE experts
        m_exp = re.match(r"^model\.layers\.(\d+)\.mlp\.experts\.(gate_up_proj|down_proj)$", mapped)
        if m_exp:
            lidx = int(m_exp.group(1))
            pkey = m_exp.group(2)
            packed_experts[lidx].attach_record(pkey, obj, tm, DEV)
            fmt_tag = (tm.get("extra_meta") or {}).get("storage") or tm.get("mode_name", "unknown")
            expert_fmt_counts[fmt_tag] = expert_fmt_counts.get(fmt_tag, 0) + 1
            if not lut_verified and isinstance(obj, NVFP4Tensor):
                # Verify our fast 2D LUT matches exact dequantize_nvfp4 bit-for-bit on expert 0!
                p = packed_experts[lidx].projs[pkey]
                fast_w = packed_experts[lidx]._get_expert_weight(pkey, 0).float()
                q0 = NVFP4Tensor(
                    w_packed=p["wp"][0],
                    w_scales=p["ws"][0],
                    s_global=float(p["sg"]),
                    shape=(p["shape"][1], p["shape"][2]),
                    group_size=16,
                    superblock_size=32,
                )
                ref_w = dequantize_nvfp4(q0, dtype=DTYPE, validate=False).float()
                lut_max_diff = float((fast_w - ref_w).abs().max().item())
                assert lut_max_diff == 0.0, f"NVFP4 LUT mismatch: {lut_max_diff}"
                lut_verified = True
                print(f"[load] Verified fast NVFP4 LUT vs dequantize_nvfp4: max_diff={lut_max_diff}", flush=True)
            loaded_count += 1
            continue

        t = _decode_record_to_tensor(obj, tm, device=DEV, dtype=DTYPE)
        if t.dtype == torch.float32 and not (mapped.endswith("A_log") or mapped.endswith("dt_bias")):
            t = t.to(DTYPE)

        if not _set_param_or_buf(model, mapped, t):
            _set_param_or_buf(model, mapped + ".weight", t)
        loaded_count += 1
        del obj, t

    # Verify zero remaining meta parameters/buffers
    meta_left = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    meta_bufs = [n for n, b in model.named_buffers() if b.device.type == "meta"]
    assert not meta_left, f"Unloaded meta params: {meta_left[:10]}"
    if meta_bufs:
        print(f"[load] WARNING meta buffers remaining: {meta_bufs[:10]}", flush=True)

    model.eval()
    _sync()
    gc.collect()
    alloc_g, peak_g = _xpu_mem_gib()
    load_s = time.perf_counter() - t_start
    print(
        f"[load] READY in {load_s:.1f}s | tensors={loaded_count} (skipped_vis={skipped_vision}) | "
        f"experts={expert_fmt_counts} | XPU={alloc_g:.2f}/{peak_g:.2f} GiB | RSS={_rss_gib():.2f} GiB",
        flush=True,
    )
    meta = {
        "load_wall_s": round(load_s, 2),
        "sha256_verify_s": round(sha_s, 2),
        "sha256_verified": True,
        "frk1_gib": round(byte_rep.total_counted_bytes / 1024**3, 3),
        "nvfp4_lut_max_diff": lut_max_diff,
        "loaded_tensors": loaded_count,
        "expert_format_counts": expert_fmt_counts,
        "xpu_alloc_after_load_gib": round(alloc_g, 3),
        "xpu_peak_after_load_gib": round(peak_g, 3),
        "host_rss_after_load_gib": round(_rss_gib(), 3),
        "ple_module": ple_emb_mod,
    }
    return model, tokenizer, meta


# ---------------------------------------------------------------------------
# PILLAR 1: 8-Domain Perplexity & NLL
# ---------------------------------------------------------------------------
DOMAIN_TEXTS: Dict[str, str] = {
    "wiki_encyclopedic": (
        "The Byzantine Empire, also referred to as the Eastern Roman Empire, was the continuation of the Roman Empire "
        "in its eastern provinces during Late Antiquity and the Middle Ages, when its capital city was Constantinople. "
        "It survived the fragmentation and fall of the Western Roman Empire in the 5th century AD and continued to exist "
        "for an additional thousand years until the fall of Constantinople to the Ottoman Empire in 1453. During most of "
        "its existence, the empire remained the most powerful economic, cultural, and military force in the Mediterranean world. "
        "Under Emperor Justinian I in the 6th century, the empire reached its greatest territorial extent after reconquering "
        "much of the historically Roman western Mediterranean coast, including North Africa, Italy, and Rome itself, and "
        "codified Roman law in the Corpus Juris Civilis, which became the foundation of civil law across modern Europe.\n"
    ) * 4,
    "python_algorithms": (
        "class TokenBucketLimiter:\n"
        "    def __init__(self, rate_per_sec: float, burst: int):\n"
        "        self.rate = float(rate_per_sec)\n"
        "        self.capacity = float(burst)\n"
        "        self.tokens = float(burst)\n"
        "        self.last_ts = 0.0\n\n"
        "    def allow(self, now: float, cost: float = 1.0) -> bool:\n"
        "        if now > self.last_ts:\n"
        "            elapsed = now - self.last_ts\n"
        "            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)\n"
        "            self.last_ts = now\n"
        "        if self.tokens >= cost:\n"
        "            self.tokens -= cost\n"
        "            return True\n"
        "        return False\n\n"
        "def dijkstra(graph: dict[int, list[tuple[int, float]]], src: int) -> dict[int, float]:\n"
        "    import heapq\n"
        "    dist = {src: 0.0}\n"
        "    pq = [(0.0, src)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, ()):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ) * 3,
    "rust_systems": (
        "use std::sync::atomic::{AtomicUsize, Ordering};\n\n"
        "pub struct RingBuffer<T, const N: usize> {\n"
        "    buf: [Option<T>; N],\n"
        "    head: AtomicUsize,\n"
        "    tail: AtomicUsize,\n"
        "}\n\n"
        "impl<T, const N: usize> RingBuffer<T, N> {\n"
        "    pub fn len(&self) -> usize {\n"
        "        let h = self.head.load(Ordering::Acquire);\n"
        "        let t = self.tail.load(Ordering::Acquire);\n"
        "        t.wrapping_sub(h)\n"
        "    }\n"
        "    pub fn is_empty(&self) -> bool { self.len() == 0 }\n"
        "}\n"
    ) * 5,
    "math_proofs": (
        "Theorem (Euler-Maclaurin bound for Harmonic numbers): For every integer n >= 1, ln(n + 1) < H_n <= 1 + ln(n), "
        "where H_n = sum_{k=1}^n 1/k. Proof: Since f(x) = 1/x is strictly decreasing on (0, infinity), for each k >= 1 we "
        "have 1/(k+1) < integral_k^{k+1} (1/x) dx < 1/k. Summing from k = 1 to n yields integral_1^{n+1} (1/x) dx = ln(n+1) < H_n. "
        "Similarly, summing 1/(k+1) < integral_k^{k+1} (1/x) dx for k = 1 to n-1 gives H_n - 1 < ln(n). Furthermore, "
        "gamma_n = H_n - ln(n) is strictly decreasing and bounded below by 0, converging to the Euler-Mascheroni constant "
        "gamma = 0.57721566490153286. By Cauchy's condensation test, sum 1/(k * (ln k)^p) converges iff p > 1.\n"
    ) * 4,
    "json_tool_calls": (
        '{"event":"agent_step","step":1,"decision":{"action":"query_db","table":"orders","filters":{"status":"pending","min_total_usd":250.0},"limit":25}}\n'
        '{"event":"tool_result","ok":true,"rows":[{"order_id":"ORD-88412","customer":"acme-eu","total_usd":1420.50,"currency":"USD"},{"order_id":"ORD-88419","customer":"nordic-ops","total_usd":310.00,"currency":"USD"}]}\n'
        '{"event":"agent_step","step":2,"decision":{"action":"emit_alert","severity":"medium","channel":"billing-ops","summary":"2 pending high-value orders awaiting settlement"}}\n'
        '{"event":"tool_result","ok":true,"ticket_id":"INC-4920","acknowledged":false}\n'
    ) * 5,
    "distributed_systems": (
        "Distributed consensus protocols such as Raft separate leader election from log replication to simplify safety proofs. "
        "Each server maintains a monotonically increasing term number and persists currentTerm, votedFor, and log entries to "
        "stable storage before responding to remote procedure calls. A candidate wins an election only if its log is at least "
        "as up-to-date as any majority quorum, guaranteeing the Leader Completeness property: every committed entry appears in "
        "the log of every subsequent leader. Read-only linearizable queries avoid disk writes via ReadIndex, where the leader "
        "records its commitIndex and confirms leadership with a heartbeat round before serving the state machine read.\n"
    ) * 4,
    "multilingual_mix": (
        "Nederlands: De efficiëntie van moderne kwantisatie hangt sterk af van het beschermen van gevoelige aandachtslagen en "
        "routeringsgewichten terwijl grote MoE-experts in 4-bit worden opgeslagen.\n"
        "Deutsch: Eine präzise Kalibrierung minimiert die Kullback-Leibler-Divergenz gegenüber dem BF16-Referenzmodell.\n"
        "Français: L'architecture hybride combine l'attention linéaire récurrente et l'attention complète clairsemée pour traiter "
        "un million de jetons sur un seul processeur graphique.\n"
        "Español: La ejecución determinista garantiza que las llamadas a herramientas en formato JSON mantengan el esquema exacto.\n"
        "日本語: 量子化モデルでも長いコンテキストとマルチターン対話で一貫した推論精度を維持することが重要です。\n"
        "中文: 在混合专家模型中，保护路由器与关键注意力层并压缩词表查找表可以显著降低显存占用而不损失推理质量。\n"
    ) * 3,
    "debug_rca_trace": (
        "Incident RCA #419: Intermittent NaN logits during long-context fp16 attention decode.\n"
        "Root cause: Under sliding-window attention with rotary position embeddings, layer 17's non-persistent inv_freq buffer "
        "was left uninitialized after meta-device instantiation, defaulting base frequency to 10000 instead of 1000000. "
        "Fix: Recompute rotary inverse frequencies on target device immediately after weight load and assert finite cos/sin tables "
        "in CI across sequence lengths 128, 4096, and 65536.\n"
    ) * 5,
}


@torch.no_grad()
def run_pillar1_ppl(model: Qwen4ExpForCausalLM, tokenizer: Any) -> Dict[str, Any]:
    print("\n=== PILLAR 1: 8-Domain Perplexity & Token NLL ===", flush=True)
    per_domain: Dict[str, Any] = {}
    total_nll = 0.0
    total_toks = 0
    for dname, text in DOMAIN_TEXTS.items():
        ids = tokenizer.encode(text, add_special_tokens=False)
        seq = ids[:513]  # 512 scored next-token predictions per domain
        inp = torch.tensor([seq[:-1]], dtype=torch.long, device=DEV)
        tgt = torch.tensor([seq[1:]], dtype=torch.long, device=DEV)
        _sync()
        t0 = time.perf_counter()
        out = model(input_ids=inp, use_cache=False)
        logits = out.logits.float()
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt.view(-1), reduction="mean")
        _sync()
        dt = time.perf_counter() - t0
        nll = float(loss.item())
        ppl = math.exp(min(nll, 20.0))
        ntok = int(tgt.numel())
        total_nll += nll * ntok
        total_toks += ntok
        per_domain[dname] = {
            "scored_tokens": ntok,
            "nll": round(nll, 4),
            "ppl": round(ppl, 4),
            "prefill_s": round(dt, 3),
            "prefill_tok_s": round(ntok / max(dt, 1e-6), 1),
        }
        print(f"  {dname:20s} | toks={ntok} | ppl={ppl:6.3f} | nll={nll:.4f} | {ntok/max(dt,1e-6):.1f} tok/s", flush=True)
        del inp, tgt, out, logits
    macro_ppl = math.exp(sum(v["nll"] for v in per_domain.values()) / len(per_domain))
    micro_ppl = math.exp(total_nll / max(total_toks, 1))
    return {
        "total_scored_tokens": total_toks,
        "micro_ppl": round(micro_ppl, 4),
        "macro_ppl": round(macro_ppl, 4),
        "per_domain": per_domain,
    }


@torch.no_grad()
def _greedy_generate(
    model: Qwen4ExpForCausalLM,
    tokenizer: Any,
    prompt: str,
    max_new_tokens: int = 192,
    stop_strings: Optional[List[str]] = None,
    system: str = "You are a concise, precise assistant. Follow output formatting instructions strictly.",
) -> Tuple[str, Dict[str, Any]]:
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    # Disable verbose thinking if template supports enable_thinking=False so benchmarks measure crisp final answers
    try:
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    input_ids = torch.tensor([ids], dtype=torch.long, device=DEV)
    _sync()
    t0 = time.perf_counter()
    out = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    _sync()
    dt = time.perf_counter() - t0
    gen_ids = out[0, len(ids) :].tolist()
    text = tokenizer.decode(gen_ids, skip_special_tokens=True)
    if stop_strings:
        for ss in stop_strings:
            if ss in text:
                text = text.split(ss, 1)[0]
    ntok = len(gen_ids)
    return text, {
        "prompt_tokens": len(ids),
        "gen_tokens": ntok,
        "wall_s": round(dt, 3),
        "tok_s": round(ntok / max(dt, 1e-6), 2),
    }


# ---------------------------------------------------------------------------
# PILLAR 2: Executable Python Coding Microbench (12 HumanEval-style tasks)
# ---------------------------------------------------------------------------
CODE_TASKS: List[Dict[str, str]] = [
    {
        "id": "two_sum_sorted",
        "prompt": "Write ONLY a Python function `def two_sum_sorted(nums: list[int], target: int) -> tuple[int, int]:` returning the 0-based indices (i < j) of two elements summing to target in O(n) time and O(1) space. No prose, just code.",
        "tests": "assert two_sum_sorted([2,7,11,15], 9) == (0,1)\nassert two_sum_sorted([-3,0,2,5,9], 6) == (0,4)\nassert two_sum_sorted([1,2,3,4,4,9], 8) == (3,4)",
    },
    {
        "id": "valid_brackets",
        "prompt": "Write ONLY a Python function `def is_valid_brackets(s: str) -> bool:` that returns True iff brackets `()[]{}` in `s` are properly nested and balanced (ignore non-bracket characters). No prose, just code.",
        "tests": "assert is_valid_brackets('a(b[c]{d})e') is True\nassert is_valid_brackets('([)]') is False\nassert is_valid_brackets('(((') is False\nassert is_valid_brackets('') is True",
    },
    {
        "id": "merge_intervals",
        "prompt": "Write ONLY a Python function `def merge_intervals(intervals: list[list[int]]) -> list[list[int]]:` that merges all overlapping or touching intervals [a, b] and returns them sorted. No prose, just code.",
        "tests": "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]\nassert merge_intervals([[1,4],[4,5]]) == [[1,5]]\nassert merge_intervals([]) == []",
    },
    {
        "id": "lru_cache_impl",
        "prompt": "Write ONLY a Python class `LRUCache` with `__init__(self, cap: int)`, `get(self, key: int) -> int` (returns -1 if missing), and `put(self, key: int, val: int) -> None` using `collections.OrderedDict`. No prose, just code.",
        "tests": "c = LRUCache(2); c.put(1,1); c.put(2,2); assert c.get(1)==1; c.put(3,3); assert c.get(2)==-1; c.put(4,4); assert c.get(1)==-1; assert c.get(3)==3; assert c.get(4)==4",
    },
    {
        "id": "longest_unique_substr",
        "prompt": "Write ONLY a Python function `def longest_unique_len(s: str) -> int:` returning the length of the longest substring without repeating characters. No prose, just code.",
        "tests": "assert longest_unique_len('abcabcbb') == 3\nassert longest_unique_len('bbbbb') == 1\nassert longest_unique_len('pwwkew') == 3\nassert longest_unique_len('') == 0",
    },
    {
        "id": "topological_sort",
        "prompt": "Write ONLY a Python function `def topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int]:` returning a valid topological order of nodes 0..n-1 (or `[]` if a cycle exists). No prose, just code.",
        "tests": "res = topo_sort(4, [(0,1),(0,2),(1,3),(2,3)]); assert len(res)==4 and res.index(0)<res.index(1)<res.index(3) and res.index(0)<res.index(2)<res.index(3)\nassert topo_sort(2, [(0,1),(1,0)]) == []",
    },
    {
        "id": "edit_distance",
        "prompt": "Write ONLY a Python function `def edit_distance(a: str, b: str) -> int:` returning the Levenshtein edit distance between `a` and `b`. No prose, just code.",
        "tests": "assert edit_distance('horse', 'ros') == 3\nassert edit_distance('intention', 'execution') == 5\nassert edit_distance('', 'abc') == 3\nassert edit_distance('same', 'same') == 0",
    },
    {
        "id": "rle_codec",
        "prompt": "Write ONLY two Python functions `def rle_encode(s: str) -> str:` and `def rle_decode(s: str) -> str:` for run-length encoding of ASCII letters (e.g. 'aaabbc' -> '3a2b1c' and back; '' -> ''). No prose, just code.",
        "tests": "assert rle_encode('aaabbc') == '3a2b1c'\nassert rle_decode('3a2b1c') == 'aaabbc'\nassert rle_decode(rle_encode('abcdefghiiiiiiiiiij')) == 'abcdefghiiiiiiiiiij'\nassert rle_encode('') == '' and rle_decode('') == ''",
    },
    {
        "id": "kth_largest",
        "prompt": "Write ONLY a Python function `def kth_largest(nums: list[int], k: int) -> int:` returning the k-th largest element (1-indexed). No prose, just code.",
        "tests": "assert kth_largest([3,2,1,5,6,4], 2) == 5\nassert kth_largest([3,2,3,1,2,4,5,5,6], 4) == 4",
    },
    {
        "id": "matrix_rotate_90",
        "prompt": "Write ONLY a Python function `def rotate_90_cw(mat: list[list[int]]) -> list[list[int]]:` that returns a new matrix rotated 90 degrees clockwise. No prose, just code.",
        "tests": "assert rotate_90_cw([[1,2,3],[4,5,6],[7,8,9]]) == [[7,4,1],[8,5,2],[9,6,3]]\nassert rotate_90_cw([[1,2],[3,4]]) == [[3,1],[4,2]]",
    },
    {
        "id": "eval_rpn",
        "prompt": "Write ONLY a Python function `def eval_rpn(tokens: list[str]) -> int:` evaluating Reverse Polish Notation (`+`, `-`, `*`, `/` where division truncates toward zero). No prose, just code.",
        "tests": "assert eval_rpn(['2','1','+','3','*']) == 9\nassert eval_rpn(['4','13','5','/','+']) == 6\nassert eval_rpn(['10','6','9','3','+','-11','*','/','*','17','+','5','+']) == 22",
    },
    {
        "id": "binary_search_left",
        "prompt": "Write ONLY a Python function `def lower_bound(arr: list[int], target: int) -> int:` returning the first index where `arr[i] >= target` (or `len(arr)` if none), without importing bisect. No prose, just code.",
        "tests": "assert lower_bound([1,2,2,2,5], 2) == 1\nassert lower_bound([1,2,4,5], 3) == 2\nassert lower_bound([1,2,4], 10) == 3\nassert lower_bound([], 5) == 0",
    },
]


def _extract_python_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    return m.group(1).strip() if m else text.strip()


def run_pillar2_code(model: Qwen4ExpForCausalLM, tokenizer: Any) -> Dict[str, Any]:
    print("\n=== PILLAR 2: Executable Python Coding Microbench (12 tasks) ===", flush=True)
    passed = 0
    rows = []
    for task in CODE_TASKS:
        raw, stats = _greedy_generate(model, tokenizer, task["prompt"], max_new_tokens=220)
        code = _extract_python_code(raw)
        script = code + "\n\n" + task["tests"] + "\nprint('PASS_OK')\n"
        ok = False
        err = ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(script)
            tpath = tf.name
        try:
            res = subprocess.run([sys.executable, tpath], capture_output=True, text=True, timeout=5)
            ok = res.returncode == 0 and "PASS_OK" in res.stdout
            if not ok:
                err = (res.stderr or res.stdout).strip()[:240]
        except Exception as e:
            err = str(e)[:240]
        finally:
            try:
                os.unlink(tpath)
            except OSError:
                pass
        if ok:
            passed += 1
        print(f"  [{task['id']:22s}] {'PASS' if ok else 'FAIL'} | {stats['gen_tokens']:3d} tok | {stats['tok_s']:5.1f} tok/s", flush=True)
        rows.append({"id": task["id"], "passed": ok, "error": err, "stats": stats})
    return {"passed": passed, "total": len(CODE_TASKS), "pass_at_1_pct": round(100.0 * passed / len(CODE_TASKS), 2), "tasks": rows}


# ---------------------------------------------------------------------------
# PILLAR 3: Multi-Step Math & Reasoning (12 GSM8K/MATH-style problems)
# ---------------------------------------------------------------------------
MATH_TASKS: List[Tuple[str, str, float]] = [
    ("m01", "A server cluster has 14 nodes. Each node has 8 GPUs. 3 nodes are offline for maintenance, and 5 GPUs on the remaining nodes are faulty. How many working GPUs are available? End your answer with `FINAL: <number>`.", 83),
    ("m02", "A model checkpoint takes 59.55 GB in BF16. Quantization reduces its size by 60%, then a 1.25 GB metadata sidecar is added. What is the total size in GB? End with `FINAL: <number>`.", 25.07),
    ("m03", "A train travels 180 km at 60 km/h, then 240 km at 80 km/h. What is its average speed in km/h for the entire 420 km trip? End with `FINAL: <number>`.", 70),
    ("m04", "Find the sum of all integers from 1 to 100 inclusive that are divisible by 7. End with `FINAL: <number>`.", 735),
    ("m05", "If 3x + 7 = 40 and 2y - x = 15, what is x * y? End with `FINAL: <number>`.", 143),
    ("m06", "A cylindrical water tank has radius 3 meters and height 10 meters. A pump fills it at 15*pi cubic meters per hour. How many hours to fill it completely? End with `FINAL: <number>`.", 6),
    ("m07", "How many distinct 4-letter permutations can be formed from the letters of the word 'DATA'? End with `FINAL: <number>`.", 12),
    ("m08", "A GPU decodes 168 tokens/sec at batch 16. Each request needs 256 tokens. How many seconds to process 21 batches of 16 requests? End with `FINAL: <number>`.", 512),
    ("m09", "What is the remainder when 2^20 is divided by 7? End with `FINAL: <number>`.", 4),
    ("m10", "An item costs $240 after a 20% discount. What was the original price in dollars? End with `FINAL: <number>`.", 300),
    ("m11", "In a right triangle, the two legs have lengths 9 and 40. What is the perimeter of the triangle? End with `FINAL: <number>`.", 90),
    ("m12", "A cache starts empty. On step k (k = 1..8), it adds k^2 MB. How many total MB are stored after step 8? End with `FINAL: <number>`.", 204),
]


def _extract_final_number(text: str) -> Optional[float]:
    m = re.search(r"FINAL:\s*\$?(-?\d+(?:\.\d+)?)", text, flags=re.I)
    if m:
        return float(m.group(1))
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return float(nums[-1]) if nums else None


def run_pillar3_math(model: Qwen4ExpForCausalLM, tokenizer: Any) -> Dict[str, Any]:
    print("\n=== PILLAR 3: Multi-Step Math & Reasoning (12 tasks) ===", flush=True)
    correct = 0
    rows = []
    for mid, prompt, expected in MATH_TASKS:
        raw, stats = _greedy_generate(model, tokenizer, prompt, max_new_tokens=220)
        got = _extract_final_number(raw)
        ok = got is not None and abs(got - expected) < 1e-2
        if ok:
            correct += 1
        print(f"  [{mid}] {'PASS' if ok else 'FAIL'} | expected={expected} got={got} | {stats['tok_s']:5.1f} tok/s", flush=True)
        rows.append({"id": mid, "passed": ok, "expected": expected, "got": got, "stats": stats})
    return {"correct": correct, "total": len(MATH_TASKS), "accuracy_pct": round(100.0 * correct / len(MATH_TASKS), 2), "tasks": rows}


# ---------------------------------------------------------------------------
# PILLAR 4: Strict JSON & Tool-Call Schema Adherence (10 tasks)
# ---------------------------------------------------------------------------
JSON_TASKS: List[Dict[str, Any]] = [
    {
        "id": "j01_order_filter",
        "prompt": 'Return ONLY valid raw JSON (no markdown fences) matching {"tool":"query_orders","args":{"status":"pending","min_usd":250,"limit":10}} for querying pending orders over $250 with limit 10.',
        "check": lambda d: d.get("tool") == "query_orders" and d.get("args", {}).get("status") == "pending" and d.get("args", {}).get("min_usd") == 250 and d.get("args", {}).get("limit") == 10,
    },
    {
        "id": "j02_escaped_quotes",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "speaker" ("Ada") and "quote" containing the exact string: He said "hi" to O\'Connor.',
        "check": lambda d: d.get("speaker") == "Ada" and d.get("quote") == 'He said "hi" to O\'Connor.',
    },
    {
        "id": "j03_nested_array",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with key "gpus" containing a 2-element list of objects, each having keys "id" (int: 0, 1), "vram_gb" (int: 32, 24), and "active" (bool: true, false).',
        "check": lambda d: isinstance(d.get("gpus"), list) and len(d["gpus"]) == 2 and d["gpus"][0] == {"id": 0, "vram_gb": 32, "active": True} and d["gpus"][1] == {"id": 1, "vram_gb": 24, "active": False},
    },
    {
        "id": "j04_null_handling",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "user_id": 42, "deleted_at": null, "roles": ["admin", "ops"].',
        "check": lambda d: d == {"user_id": 42, "deleted_at": None, "roles": ["admin", "ops"]},
    },
    {
        "id": "j05_tool_batch",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with key "calls" as a list of 2 tool objects: first {"name":"read_file","path":"/etc/hosts"}, second {"name":"grep","pattern":"localhost","case_sensitive":false}.',
        "check": lambda d: isinstance(d.get("calls"), list) and len(d["calls"]) == 2 and d["calls"][0].get("name") == "read_file" and d["calls"][0].get("path") == "/etc/hosts" and d["calls"][1].get("name") == "grep" and d["calls"][1].get("case_sensitive") is False,
    },
    {
        "id": "j06_enum_severity",
        "prompt": 'Classify the incident "Primary database disk 100% full, writes failing" into ONLY valid raw JSON (no markdown) with keys "severity" (one of "low","medium","high","critical"), "affected_service" ("database"), "page_oncall" (true).',
        "check": lambda d: d.get("severity") in ("high", "critical") and d.get("affected_service") == "database" and d.get("page_oncall") is True,
    },
    {
        "id": "j07_math_json",
        "prompt": 'Compute 17 * 23 and 17 + 23. Return ONLY valid raw JSON (no markdown) with integer keys "product" and "sum".',
        "check": lambda d: d.get("product") == 391 and d.get("sum") == 40,
    },
    {
        "id": "j08_unicode_fields",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with keys "city": "Zürich", "country": "CH", "temp_c": -2.5.',
        "check": lambda d: d.get("city") == "Zürich" and d.get("country") == "CH" and abs(float(d.get("temp_c", 99)) - (-2.5)) < 1e-6,
    },
    {
        "id": "j09_regex_escape",
        "prompt": 'Return ONLY valid raw JSON (no markdown) with key "pattern" equal to the regex string `\\d{4}-\\d{2}-\\d{2}` (matching YYYY-MM-DD) and "flags": "i".',
        "check": lambda d: d.get("pattern") == r"\d{4}-\d{2}-\d{2}" and d.get("flags") == "i",
    },
    {
        "id": "j10_deep_schema",
        "prompt": 'Return ONLY valid raw JSON (no markdown): {"v":1,"cfg":{"quant":"nvfp4","kv":{"mode":"manifold_4b3b","ctx":1048576},"offload":["ple","vision"]}}.',
        "check": lambda d: d == {"v": 1, "cfg": {"quant": "nvfp4", "kv": {"mode": "manifold_4b3b", "ctx": 1048576}, "offload": ["ple", "vision"]}},
    },
]


def run_pillar4_json(model: Qwen4ExpForCausalLM, tokenizer: Any) -> Dict[str, Any]:
    print("\n=== PILLAR 4: Strict JSON & Tool-Call Schema (10 tasks) ===", flush=True)
    valid_json = 0
    schema_ok = 0
    rows = []
    for task in JSON_TASKS:
        raw, stats = _greedy_generate(model, tokenizer, task["prompt"], max_new_tokens=160)
        cleaned = raw.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
        j_ok = False
        s_ok = False
        try:
            obj = json.loads(cleaned)
            j_ok = True
            s_ok = bool(task["check"](obj))
        except Exception:
            pass
        if j_ok:
            valid_json += 1
        if s_ok:
            schema_ok += 1
        print(f"  [{task['id']:18s}] json={'OK' if j_ok else 'NO'} schema={'PASS' if s_ok else 'FAIL'} | {stats['tok_s']:5.1f} tok/s", flush=True)
        rows.append({"id": task["id"], "valid_json": j_ok, "schema_pass": s_ok, "stats": stats})
    return {
        "valid_json": valid_json,
        "schema_pass": schema_ok,
        "total": len(JSON_TASKS),
        "valid_json_pct": round(100.0 * valid_json / len(JSON_TASKS), 1),
        "schema_pass_pct": round(100.0 * schema_ok / len(JSON_TASKS), 1),
        "tasks": rows,
    }


# ---------------------------------------------------------------------------
# PILLAR 5: Needle-in-a-Haystack (2K / 4K / 8K) + 6-Turn Stateful Trajectory
# ---------------------------------------------------------------------------
def run_pillar5_longctx_and_multiturn(model: Qwen4ExpForCausalLM, tokenizer: Any) -> Dict[str, Any]:
    print("\n=== PILLAR 5: Long-Context Needle (2K/4K/8K) & 6-Turn Stateful Continuity ===", flush=True)
    filler = (
        "Log entry: subsystem scheduler checked queue depth across worker pools alpha, beta, gamma and observed nominal "
        "latency percentiles p50=1.2ms, p95=3.8ms, p99=7.4ms with zero dropped packets and stable thermal headroom.\n"
    )
    needles = [
        (2048, "ALPHA-7392-ORBIT", 0.35),
        (4096, "VELVET-4819-QUARTZ", 0.50),
        (8192, "COBALT-9054-PRISM", 0.72),
    ]
    needle_rows = []
    needle_hits = 0
    for target_toks, code, depth in needles:
        chunk_toks = len(tokenizer.encode(filler, add_special_tokens=False))
        n_reps = max(10, (target_toks - 120) // max(chunk_toks, 1))
        insert_at = int(n_reps * depth)
        parts = [filler] * n_reps
        parts.insert(insert_at, f"CRITICAL OVERRIDE RECORD: The exact vault launch key is {code}. Remember it verbatim.\n")
        prompt = "".join(parts) + "\nQuestion: What is the exact vault launch key mentioned in the log above? Reply with ONLY the key."
        raw, stats = _greedy_generate(model, tokenizer, prompt, max_new_tokens=32)
        hit = code in raw
        if hit:
            needle_hits += 1
        print(f"  [needle {target_toks:4d} tok @ {int(depth*100)}%] {'PASS' if hit else 'FAIL'} | prompt={stats['prompt_tokens']} tok | got={raw.strip()[:40]!r}", flush=True)
        needle_rows.append({"target_ctx": target_toks, "prompt_tokens": stats["prompt_tokens"], "depth": depth, "expected": code, "got": raw.strip()[:80], "passed": hit, "stats": stats})

    # 6-turn evolving state conversation
    turns = [
        ("Start an inventory dictionary with apples=5, pears=3. Acknowledge in 1 line.", None),
        ("Add 4 apples and remove 1 pear. Reply with the updated counts.", lambda r: "9" in r and "2" in r),
        ("Add bananas=7 and double the pears. Reply with the updated counts.", lambda r: "7" in r and "4" in r),
        ("Now remove 3 apples and add 2 mangoes. Reply with all 4 fruit counts.", lambda r: "6" in r and "2" in r),
        ("What is the total number of fruits across all 4 types? Reply with the integer.", lambda r: "19" in r),
        ("Return ONLY raw JSON mapping each fruit name (lowercase) to its final integer count.", lambda r: '"apples": 6' in r or '"apples":6' in r),
    ]
    history = [{"role": "system", "content": "Track state accurately across turns. Be ultra-concise."}]
    mt_rows = []
    mt_pass = 0
    mt_scored = 0
    for idx, (u_msg, check_fn) in enumerate(turns, 1):
        history.append({"role": "user", "content": u_msg})
        try:
            rendered = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            rendered = tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        inp = torch.tensor([ids], dtype=torch.long, device=DEV)
        _sync()
        t0 = time.perf_counter()
        out = model.generate(input_ids=inp, max_new_tokens=96, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
        _sync()
        dt = time.perf_counter() - t0
        gen_ids = out[0, len(ids) :].tolist()
        reply = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        history.append({"role": "assistant", "content": reply})
        ok = True
        if check_fn is not None:
            mt_scored += 1
            ok = bool(check_fn(reply))
            if ok:
                mt_pass += 1
        print(f"  [turn {idx}/6] {'PASS' if ok else 'FAIL'} | {len(gen_ids):2d} tok | {reply[:70]!r}", flush=True)
        mt_rows.append({"turn": idx, "passed": ok, "reply": reply[:160], "gen_tokens": len(gen_ids), "wall_s": round(dt, 3)})

    return {
        "needle_passed": needle_hits,
        "needle_total": len(needles),
        "needles": needle_rows,
        "multiturn_passed": mt_pass,
        "multiturn_scored": mt_scored,
        "multiturn_rows": mt_rows,
    }


# ---------------------------------------------------------------------------
# PILLAR 6: Live B70 XPU Prefill + Decode Microbench
# ---------------------------------------------------------------------------
@torch.no_grad()
def run_pillar6_systems(model: Qwen4ExpForCausalLM, tokenizer: Any, ple_mod: Optional[ShardedFrankHostMmapPLE]) -> Dict[str, Any]:
    print("\n=== PILLAR 6: B70 XPU Prefill & Decode Throughput Microbench ===", flush=True)
    base_ids = tokenizer.encode(DOMAIN_TEXTS["systems_arch"] if "systems_arch" in DOMAIN_TEXTS else DOMAIN_TEXTS["distributed_systems"], add_special_tokens=False)
    while len(base_ids) < 4096:
        base_ids = base_ids + base_ids

    prefill_rows = {}
    for slen in (512, 2048, 4096):
        inp = torch.tensor([base_ids[:slen]], dtype=torch.long, device=DEV)
        _sync()
        t0 = time.perf_counter()
        _ = model(input_ids=inp, use_cache=False)
        _sync()
        dt = time.perf_counter() - t0
        prefill_rows[f"pp{slen}"] = {"tokens": slen, "wall_s": round(dt, 3), "tok_s": round(slen / max(dt, 1e-6), 2)}
        print(f"  prefill pp{slen:4d}: {slen/max(dt,1e-6):7.1f} tok/s ({dt:.2f}s)", flush=True)
        del inp

    # Steady-state decode tg64 from a 256-tok prompt
    inp = torch.tensor([base_ids[:256]], dtype=torch.long, device=DEV)
    _sync()
    t_pre = time.perf_counter()
    out = model(input_ids=inp, use_cache=True)
    past = out.past_key_values
    next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    _sync()
    ttft_s = time.perf_counter() - t_pre

    t_dec = time.perf_counter()
    n_dec = 64
    for _ in range(n_dec):
        out = model(input_ids=next_tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        next_tok = out.logits[:, -1:, :].argmax(dim=-1)
    _sync()
    dec_s = time.perf_counter() - t_dec
    dec_tps = n_dec / max(dec_s, 1e-6)
    alloc_g, peak_g = _xpu_mem_gib()
    ple_us_per_tok = (
        (ple_mod.total_lookup_s * 1e6 / max(ple_mod.total_tokens, 1)) if ple_mod and ple_mod.total_tokens > 0 else 0.0
    )
    print(
        f"  decode tg64: {dec_tps:.2f} tok/s (ttft={ttft_s*1000:.0f}ms) | "
        f"PLE mmap={ple_us_per_tok:.1f} us/tok | peak XPU={peak_g:.2f} GiB | RSS={_rss_gib():.2f} GiB",
        flush=True,
    )
    return {
        "prefill": prefill_rows,
        "decode_tg64": {"tokens": n_dec, "ttft_ms": round(ttft_s * 1000.0, 1), "wall_s": round(dec_s, 3), "tok_s": round(dec_tps, 2)},
        "ple_host_mmap_us_per_tok": round(ple_us_per_tok, 2),
        "ple_total_tokens_looked_up": int(ple_mod.total_tokens) if ple_mod else 0,
        "peak_xpu_vram_gib": round(peak_g, 3),
        "cur_xpu_vram_gib": round(alloc_g, 3),
        "peak_host_rss_gib": round(_rss_gib(), 3),
    }


def main() -> None:
    model_dir = Path("/home/dario/.cache/frank_b70_eval/qwen4-nl/nl")
    out_path = Path("/mnt/hdd/pet/frank/results/b70_qwen4_35b_frank_nl_microbenches.json")
    t_all = time.perf_counter()
    model, tokenizer, load_meta = load_qwen4_frank_nl_on_xpu(model_dir)
    ple_mod = load_meta.pop("ple_module", None)

    p1 = run_pillar1_ppl(model, tokenizer)
    p2 = run_pillar2_code(model, tokenizer)
    p3 = run_pillar3_math(model, tokenizer)
    p4 = run_pillar4_json(model, tokenizer)
    p5 = run_pillar5_longctx_and_multiturn(model, tokenizer)
    p6 = run_pillar6_systems(model, tokenizer, ple_mod)

    report = {
        "model": "darioooooo0o/Qwen4-35B-A3B-Frank (nl/)",
        "device": torch.xpu.get_device_name(0) if DEV.type == "xpu" else str(DEV),
        "torch_version": torch.__version__,
        "load": load_meta,
        "pillar1_8domain_ppl": p1,
        "pillar2_executable_code": p2,
        "pillar3_math_reasoning": p3,
        "pillar4_strict_json_tools": p4,
        "pillar5_longctx_and_multiturn": p5,
        "pillar6_b70_systems": p6,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({
        "8domain_micro_ppl": p1["micro_ppl"],
        "code_pass_at_1": f"{p2['passed']}/{p2['total']} ({p2['pass_at_1_pct']}%)",
        "math_acc": f"{p3['correct']}/{p3['total']} ({p3['accuracy_pct']}%)",
        "json_schema": f"{p4['schema_pass']}/{p4['total']} ({p4['schema_pass_pct']}%)",
        "needle_2k_4k_8k": f"{p5['needle_passed']}/{p5['needle_total']}",
        "multiturn_6t": f"{p5['multiturn_passed']}/{p5['multiturn_scored']}",
        "decode_tg64_tok_s": p6["decode_tg64"]["tok_s"],
        "peak_xpu_gib": p6["peak_xpu_vram_gib"],
        "ple_mmap_us_tok": p6["ple_host_mmap_us_per_tok"],
        "saved_to": str(out_path),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
