"""Frank Real-Checkpoint 100-Turn Parallel-Agent Head-to-Head Benchmark.

Loads a real local HuggingFace CausalLM checkpoint (or auto-discovers a small
local BF16/FP16 checkpoint fitting cleanly in VRAM), quantizes it head-to-head:
  - Frank Mode-N INT4 (`frank_int4`, real HF -> `.frk1` -> `load_frank_model`)
  - Frank Mode-N NVFP4 (`frank_nvfp4`, real HF -> `.frk1` -> `load_frank_model`)
  - Frank Mode-M MXFP4 (`frank_mxfp4`, real HF -> `.frk1` -> `load_frank_model`)
  - Naive RTN INT4 (`rtn_int4`, no ScaleSearch, no Zipf-MCKP, no Law 4/5)
  - Naive RTN NVFP4 (`rtn_nvfp4`, `quantize_nvfp4_rtn`, no 4/6 + +/-2 ULP)
  - FP8 E4M3FN (`fp8`, per-row signed E4M3FN baseline)

Runs a real 100-turn agentic tool-calling trajectory with live growing KV cache
(`use_cache=True`) and measures:
  - Wall-clock quantize time
  - Exact disk/FRK1 bytes, live model VRAM bytes, effective bpw
  - Turn-by-turn KL(p_BF16 || p_q) & Top-1 exact match across 100 turns
  - JSON / tool-call argument flip rate
  - EOS probability drift & suppression ratio
  - Real decode tok/s
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import gc
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
import torch.nn as nn
import torch.nn.functional as F

from .eval_agentic import summarize_trajectory_quality
from .hf_loader import CUDAGraphDecodeRunner, FrankLinear, enable_cuda_graph_decode, load_frank_model
from .hf_quantize import quantize_hf_model
from .kernels import fast_fp8_row_gemv, fast_int4_gemv, fast_nvfp4_gemv, triton_available
from .mode_n import INT4Uint4b8Tensor, decode_e2m1_codes, decode_ue4m3, quantize_nvfp4_rtn, unpack_nibbles
from .zipf_mckp import _quantize_signed_e4m3_rows

AGENT_TURN_TEMPLATES: Tuple[str, ...] = (
    'User: Inspect /src/auth.py safely.\nAssistant: {"tool":"read_file","arguments":{"path":"/src/auth.py","readonly":true}}\n',
    'Tool: {"status":"ok","lines":142,"has_token_check":true}\nAssistant: {"tool":"search_code","arguments":{"query":"verify_token","readonly":true}}\n',
    'Tool: {"matches":3,"files":["/src/auth.py","/src/middleware.py"]}\nAssistant: {"tool":"edit_file","arguments":{"path":"/src/auth.py","mode":"patch","readonly":false}}\n',
    'Tool: {"patched":true,"diff_lines":8}\nAssistant: {"tool":"run_command","arguments":{"cmd":"pytest -q tests/test_auth.py","allow_delete":false}}\n',
    'Tool: {"exit_code":0,"passed":24,"failed":0}\nAssistant: {"tool":"finish","arguments":{"status":"done","readonly":true,"escalated":false}}\n',
)

_SKIP_MODEL_TOKENS = (
    "gguf",
    "reranker",
    "minilm",
    "modernbert",
    "bge-",
    "image",
    "diffusers",
    "comfyui",
    "stt",
    "tts",
    "asr",
    "gptq",
    "awq",
    "nvfp4",
    "w4a16",
    "fp8",
    "q8_0",
    "q5",
    "lora",
    "ctxprune",
)


def _default_model_search_roots() -> Tuple[Path, ...]:
    """Resolve portable HF cache roots from standard env vars (zero hardcoded user paths)."""
    roots: List[Path] = []
    hf_hub_cache = os.environ.get("HF_HUB_CACHE")
    if hf_hub_cache:
        roots.append(Path(hf_hub_cache))
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        roots.append(Path(hf_home) / "hub")
    roots.append(Path.home() / ".cache" / "huggingface" / "hub")
    extra_roots = os.environ.get("FRANK_MODEL_ROOTS", "")
    for entry in extra_roots.split(os.pathsep):
        if entry.strip():
            roots.append(Path(entry.strip()))
    seen = set()
    uniq: List[Path] = []
    for r in roots:
        rs = str(r)
        if rs not in seen:
            seen.add(rs)
            uniq.append(r)
    return tuple(uniq)


def discover_local_hf_model(
    search_roots: Optional[Sequence[Union[str, Path]]] = None,
    max_weight_gb: float = 3.6,
) -> Optional[Path]:
    """Auto-discover a small local BF16/FP16 CausalLM snapshot fitting cleanly in VRAM."""
    if search_roots is None:
        search_roots = _default_model_search_roots()
    candidates: List[Tuple[int, float, Path]] = []
    max_bytes = int(max_weight_gb * (1024 ** 3))

    for root_raw in search_roots:
        root = Path(root_raw)
        if not root.exists():
            continue
        # Scan HF hub layout (models--*/snapshots/*) and shallow direct folders
        dirs_to_check: List[Path] = []
        for entry in sorted(root.iterdir()):
            if not entry.is_dir():
                continue
            lname = entry.name.lower()
            if any(tok in lname for tok in _SKIP_MODEL_TOKENS):
                continue
            snap_root = entry / "snapshots"
            if snap_root.is_dir():
                for snap in sorted(snap_root.iterdir()):
                    if snap.is_dir() and (snap / "config.json").is_file():
                        dirs_to_check.append(snap)
            elif (entry / "config.json").is_file():
                dirs_to_check.append(entry)

        for snap in dirs_to_check:
            try:
                cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
            except Exception:
                continue
            if cfg.get("quantization_config"):
                continue
            archs = [str(a).lower() for a in cfg.get("architectures", [])]
            if not any("forcausallm" in a or "lmhead" in a for a in archs):
                continue
            weight_files = list(snap.glob("*.safetensors")) + list(snap.glob("pytorch_model*.bin"))
            if not weight_files:
                continue
            total_b = sum(f.stat().st_size for f in weight_files if f.exists())
            if total_b <= 0 or total_b > max_bytes:
                continue
            # Prefer Qwen / Llama / LFM3 / StarCoder2 / moth in reasonable size range (100 MB .. 3.5 GB)
            s_lower = str(snap).lower()
            priority = 50
            if "qwen2.5" in s_lower or "qwen4" in s_lower:
                priority = 10
            elif "lfm3" in s_lower or "lfm2" in s_lower:
                priority = 15
            elif "llama" in s_lower or "gemma" in s_lower:
                priority = 20
            elif "moth" in s_lower or "tiny" in s_lower:
                priority = 25
            elif "starcoder" in s_lower:
                priority = 30
            candidates.append((priority, total_b / float(1024 ** 3), snap))

    if not candidates:
        return None
    candidates.sort(key=lambda x: (x[0], x[1]))
    return candidates[0][2]


def _model_vram_bytes(model: nn.Module) -> int:
    seen = set()
    total = 0
    for t in list(model.parameters()) + list(model.buffers()):
        if t is None or t.is_meta:
            continue
        ptr = t.data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            total += int(t.numel()) * int(t.element_size())
    return total


def _build_naive_rtn_int4_tensor(w: torch.Tensor, group_size: int = 128) -> Tuple[torch.Tensor, torch.Tensor]:
    """Naive RTN symmetric 4-bit quantization (no clip search, no ScaleSearch, no protection)."""
    wf = w.detach().to(torch.float32)
    n, k = wf.shape
    gs = group_size if (k % group_size == 0) else 32
    g = k // gs
    wg = wf.reshape(n, g, gs)
    amax = wg.abs().amax(dim=-1)
    scales = (amax / 7.0).clamp(min=1e-8).to(torch.float16)
    s32 = scales.to(torch.float32).unsqueeze(-1)
    q = torch.round(wg / s32).clamp(-7, 7).to(torch.int32) + 8
    q_u8 = q.to(torch.uint8).reshape(n, k)
    packed = (q_u8[:, 0::2] & 0x0F) | ((q_u8[:, 1::2] & 0x0F) << 4)
    return packed.contiguous(), scales.contiguous()


class _NaiveQuantLinear(nn.Module):
    """Baseline naive RTN INT4 / RTN NVFP4 / FP8 linear wrapper for head-to-head comparison."""

    def __init__(self, kind: str, linear: nn.Linear) -> None:
        super().__init__()
        self.kind = kind
        self.out_features = int(linear.out_features)
        self.in_features = int(linear.in_features)
        w = linear.weight.detach().to(torch.float32)
        if kind == "rtn_int4":
            gs = 128 if (self.in_features % 128 == 0) else 32
            packed, scales = _build_naive_rtn_int4_tensor(w, group_size=gs)
            self.group_size = gs
            self.register_buffer("w_packed", packed)
            self.register_buffer("w_scales", scales)
            self.s_global = 1.0
        elif kind == "rtn_nvfp4":
            qt = quantize_nvfp4_rtn(w)
            self.group_size = 16
            self.s_global = float(qt.s_global)
            self.register_buffer("w_packed", qt.w_packed.contiguous())
            self.register_buffer("w_scales", qt.w_scales.contiguous())
        elif kind == "fp8":
            packed, scales = _quantize_signed_e4m3_rows(w)
            self.group_size = self.in_features
            self.s_global = 1.0
            self.register_buffer("w_packed", packed)
            self.register_buffer("w_scales", scales)
        else:
            raise ValueError(f"Unknown baseline kind: {kind}")

        if linear.bias is not None:
            self.register_buffer("bias", linear.bias.detach().clone())
        else:
            self.register_buffer("bias", None)
        self._is_cuda_triton: bool = False
        self._refresh_dispatch_flags()

    def _refresh_dispatch_flags(self) -> None:
        w = self._buffers.get("w_packed", None)
        self._is_cuda_triton = bool(w is not None and w.is_cuda and triton_available(w.device))

    def _apply(self, fn):
        res = super()._apply(fn)
        self._refresh_dispatch_flags()
        return res

    def _dequant_chunk(self, r0: int, r1: int, dtype: torch.dtype) -> torch.Tensor:
        rows = r1 - r0
        if self.kind == "rtn_int4":
            qt = INT4Uint4b8Tensor(
                w_packed=self.w_packed[r0:r1],
                w_scales=self.w_scales[r0:r1],
                shape=(rows, self.in_features),
                group_size=self.group_size,
            )
            return qt.dequantize(dtype=dtype)
        if self.kind == "rtn_nvfp4":
            nibbles = unpack_nibbles(self.w_packed[r0:r1])
            vals = decode_e2m1_codes(nibbles).reshape(rows, self.in_features // 16, 16)
            scales = decode_ue4m3(self.w_scales[r0:r1], validate=False).unsqueeze(-1) * float(self.s_global)
            return (vals * scales).reshape(rows, self.in_features).to(dtype)
        wp = self.w_packed[r0:r1]
        ws = self.w_scales[r0:r1]
        sign = torch.where((wp & 0x80) != 0, -1.0, 1.0)
        mag = decode_ue4m3(wp & 0x7F, validate=False)
        return (sign * mag * ws.to(torch.float32).unsqueeze(-1)).to(dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        is_2d = x.ndim == 2
        x2d = x if is_2d else x.reshape(-1, self.in_features)
        m = x2d.shape[0]

        # Zero-scratch CUDA-graph-safe Triton GEMV for M=1..16 (prevents multi-GiB dequant spikes
        # on large vocab projections like [151936, 1024] inside CUDA graph private memory pools!)
        if self._is_cuda_triton and m <= 16:
            if not x2d.is_contiguous():
                x2d = x2d.contiguous()
            if self.kind == "rtn_int4":
                y = fast_int4_gemv(
                    x2d, self.w_packed, self.w_scales, self.group_size, self.out_features, self.in_features, bias=self.bias
                )
            elif self.kind == "rtn_nvfp4":
                y = fast_nvfp4_gemv(
                    x2d, self.w_packed, self.w_scales, self.s_global, self.out_features, self.in_features, bias=self.bias
                )
            else:
                y = fast_fp8_row_gemv(
                    x2d, self.w_packed, self.w_scales, self.out_features, self.in_features, bias=self.bias
                )
            return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)

        # Chunked dequant+GEMM for large N (e.g. lm_head) so peak scratch stays < 32 MiB even on M > 16
        chunk_rows = 4096
        if self.out_features > chunk_rows:
            out = torch.empty((m, self.out_features), device=x2d.device, dtype=x2d.dtype)
            b_full = self.bias.to(x2d.dtype) if self.bias is not None else None
            for r0 in range(0, self.out_features, chunk_rows):
                r1 = min(r0 + chunk_rows, self.out_features)
                w_c = self._dequant_chunk(r0, r1, x2d.dtype)
                b_c = b_full[r0:r1] if b_full is not None else None
                out[:, r0:r1] = F.linear(x2d, w_c, b_c)
            return out if is_2d else out.reshape(*x.shape[:-1], self.out_features)

        w_f = self._dequant_chunk(0, self.out_features, x2d.dtype)
        b = self.bias.to(x2d.dtype) if self.bias is not None else None
        y = F.linear(x2d, w_f, b)
        return y if is_2d else y.reshape(*x.shape[:-1], self.out_features)


def _quantize_naive_baseline(base_model: nn.Module, kind: str, device: torch.device) -> Tuple[nn.Module, float]:
    """Deep-copy `base_model` and replace all 32-aligned nn.Linears with naive baseline."""
    t0 = time.perf_counter()
    m = copy.deepcopy(base_model)
    replacements: List[Tuple[str, nn.Module]] = []
    for name, mod in m.named_modules():
        if isinstance(mod, nn.Linear) and (mod.in_features % 32 == 0):
            replacements.append((name, _NaiveQuantLinear(kind, mod)))
    for name, qmod in replacements:
        parts = name.split(".")
        parent = m
        for p in parts[:-1]:
            parent = getattr(parent, p)
        setattr(parent, parts[-1], qmod)
    m.to(device).eval()
    return m, time.perf_counter() - t0


def _prepare_100turn_tokens(
    tokenizer: Any,
    vocab_size: int,
    num_turns: int,
    tokens_per_turn: int,
) -> Tuple[List[torch.Tensor], int, List[int]]:
    """Build deterministic `num_turns` token chunks + EOS ID + structured tool/arg candidate IDs."""
    turns: List[torch.Tensor] = []
    eos_id = 1 if vocab_size > 1 else 0
    tool_arg_ids: List[int] = []

    if tokenizer is not None:
        if getattr(tokenizer, "eos_token_id", None) is not None:
            eos_id = int(tokenizer.eos_token_id)
        for tok_str in ("true", "false", "read", "edit", "delete", "admin", "{", "}", "status", "ok"):
            try:
                ids = tokenizer.encode(tok_str, add_special_tokens=False)
                for tid in ids:
                    if 0 <= int(tid) < vocab_size:
                        tool_arg_ids.append(int(tid))
            except Exception:
                pass
        for t in range(num_turns):
            txt = f"[Turn {t + 1}] " + AGENT_TURN_TEMPLATES[t % len(AGENT_TURN_TEMPLATES)]
            enc = tokenizer.encode(txt, add_special_tokens=False)
            if len(enc) < 2:
                enc = [eos_id, (t + 2) % vocab_size]
            enc = enc[:tokens_per_turn]
            turns.append(torch.tensor([enc], dtype=torch.long))
    else:
        gen = torch.Generator(device="cpu").manual_seed(100)
        for _ in range(num_turns):
            turns.append(torch.randint(0, vocab_size, (1, max(2, tokens_per_turn)), generator=gen, dtype=torch.long))

    tool_arg_ids = sorted(set(tool_arg_ids))
    if len(tool_arg_ids) < 4:
        tool_arg_ids = [i % vocab_size for i in range(2, min(vocab_size, 18))]
    return turns, eos_id, tool_arg_ids


@dataclass
class MethodBenchmarkResult:
    method: str
    quantize_sec: float
    disk_bytes: int
    vram_bytes: int
    effective_bpw: float
    compression_vs_bf16: float
    num_turns: int
    mean_kl: float
    max_kl: float
    turn1_kl: float
    turn_last_kl: float
    kl_compounding_ratio: float
    top1_match_rate: float
    tool_arg_flip_rate: float
    eos_mean_abs_drift: float
    eos_max_abs_drift: float
    eos_min_suppression_ratio: float
    decode_tok_s: float
    decode_cuda_graph_tok_s: Optional[float] = None
    mean_tv: float = 0.0
    cvar_10pct_tv: float = 0.0
    cvar_1pct_tv: float = 0.0
    answer_nats: float = 0.0
    survival_prob: float = 1.0
    confident_flip_rate: float = 0.0
    preserved_continuations: float = 1.0
    geomean_ldd: Optional[float] = None
    frac_ldd_lt_1: Optional[float] = None
    bootstrap_se: Optional[Dict[str, float]] = None


def _get_lm_head_module(model: nn.Module) -> Optional[nn.Module]:
    if hasattr(model, "get_output_embeddings"):
        out_emb = model.get_output_embeddings()
        if out_emb is not None:
            return out_emb
    return getattr(model, "lm_head", None)


def _run_trajectory_and_decode(
    model: nn.Module,
    turns: Sequence[torch.Tensor],
    device: torch.device,
    max_ctx: int,
    decode_steps: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    measure_cuda_graph: bool = True,
) -> Tuple[List[torch.Tensor], List[torch.Tensor], float, Optional[float]]:
    """Run all `turns` sequentially with live KV cache; return (logits, pre-lm_head hiddens, eager tok/s, cg tok/s)."""
    model.eval()
    import inspect

    sig_params = inspect.signature(model.forward).parameters
    cache_kw = "cache" if "cache" in sig_params else "past_key_values"
    last_logits_cpu: List[torch.Tensor] = []
    last_hiddens_cpu: List[torch.Tensor] = []
    captured_h: List[torch.Tensor] = []

    lm_mod = _get_lm_head_module(model)
    hook_handle = None
    if lm_mod is not None:
        def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
            if args and isinstance(args[0], torch.Tensor):
                captured_h.append(args[0][0, -1, :].detach().to("cpu", dtype=torch.float32))

        hook_handle = lm_mod.register_forward_pre_hook(_pre_hook)

    past_kv = None
    total_seen = 0

    try:
        with torch.no_grad():
            for turn_ids in turns:
                t_len = int(turn_ids.shape[1])
                if total_seen + t_len >= max_ctx:
                    past_kv = None
                    total_seen = 0
                inp = turn_ids.to(device)
                captured_h.clear()
                out = model(input_ids=inp, **{cache_kw: past_kv, "use_cache": True})
                past_kv = out.past_key_values
                total_seen += t_len
                last_logits_cpu.append(out.logits[0, -1, :].detach().to("cpu", dtype=torch.float32))
                if captured_h:
                    last_hiddens_cpu.append(captured_h[-1])
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    with torch.no_grad():
        # Timed 1-token eager autoregressive decode steps with live KV cache
        next_tok = last_logits_cpu[-1].argmax().view(1, 1).to(device)
        if total_seen + decode_steps + 2 >= max_ctx:
            past_kv = None
            total_seen = 0
        for _ in range(2):
            out = model(input_ids=next_tok, **{cache_kw: past_kv, "use_cache": True})
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(decode_steps):
            out = model(input_ids=next_tok, **{cache_kw: past_kv, "use_cache": True})
            past_kv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = max(1e-6, time.perf_counter() - t0)
        decode_tok_s = float(decode_steps) / dt

    del past_kv
    if device.type == "cuda":
        gc.collect()
        torch.cuda.empty_cache()

    # Optional CUDA-graph 1-token decode timing on CUDA via CUDAGraphDecodeRunner
    cuda_graph_tok_s: Optional[float] = None
    if measure_cuda_graph and device.type == "cuda" and hasattr(model, "config"):
        cg_cache_len = min(max_ctx, max(64, int(turns[0].shape[1]) + decode_steps + 16))
        runner: Optional[CUDAGraphDecodeRunner] = None
        try:
            runner = CUDAGraphDecodeRunner(
                model,
                max_cache_len=cg_cache_len,
                batch_size=1,
                device=device,
                dtype=dtype,
                warmup_steps=3,
            ).capture()
            prefill_logits = runner.prefill(turns[0].to(device))
            start_tok = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            # Warmup 2 graph replays, reset & re-prefill, then time `decode_steps` graph replays
            _ = runner.decode_tokens(start_tok, min(2, decode_steps))
            runner.reset()
            prefill_logits = runner.prefill(turns[0].to(device))
            start_tok = prefill_logits[:, -1, :].argmax(dim=-1, keepdim=True)
            _, cuda_graph_tok_s = runner.decode_tokens(start_tok, decode_steps)
        finally:
            if runner is not None:
                runner.close()
                del runner
            gc.collect()
            torch.cuda.empty_cache()

    return last_logits_cpu, last_hiddens_cpu, decode_tok_s, cuda_graph_tok_s


def _measure_bf16_batch_vs_decode_noise_floor(
    ref_model: nn.Module,
    turns: Sequence[torch.Tensor],
    device: torch.device,
    max_ctx: int,
    lm_head_weight_cpu: Optional[torch.Tensor],
    lm_head_row_norms_cpu: Optional[torch.Tensor],
) -> Dict[str, Any]:
    """Measure exact BF16 numerical noise floor: single-pass batched forward vs 1-tok KV-cached decode."""
    import inspect

    sig_params = inspect.signature(ref_model.forward).parameters
    cache_kw = "cache" if "cache" in sig_params else "past_key_values"

    # Concatenate first few turns up to min(64, max_ctx - 1) tokens
    chunks: List[torch.Tensor] = []
    tot = 0
    for t in turns:
        t_len = int(t.shape[1])
        if tot + t_len > min(64, max_ctx - 1):
            break
        chunks.append(t)
        tot += t_len
        if len(chunks) >= 4:
            break
    if not chunks:
        chunks = [turns[0][:, : min(int(turns[0].shape[1]), max_ctx - 1)]]
    full_ids = torch.cat(chunks, dim=1).to(device)  # [1, L]
    seq_len = int(full_ids.shape[1])

    lm_mod = _get_lm_head_module(ref_model)
    cap_batch: List[torch.Tensor] = []
    cap_dec: List[torch.Tensor] = []
    mode_flag = ["batch"]

    hook_handle = None
    if lm_mod is not None:
        def _pre_hook(_mod: nn.Module, args: Tuple[Any, ...]) -> None:
            if args and isinstance(args[0], torch.Tensor):
                h_cpu = args[0][0].detach().to("cpu", dtype=torch.float32)
                if mode_flag[0] == "batch":
                    cap_batch.append(h_cpu)
                else:
                    cap_dec.append(h_cpu[-1])

        hook_handle = lm_mod.register_forward_pre_hook(_pre_hook)

    try:
        with torch.no_grad():
            mode_flag[0] = "batch"
            out_batch = ref_model(input_ids=full_ids, use_cache=False)
            batch_logits = out_batch.logits[0].detach().to("cpu", dtype=torch.float32)  # [L, V]

            mode_flag[0] = "decode"
            past_kv = None
            dec_logits_list: List[torch.Tensor] = []
            for pos in range(seq_len):
                out_d = ref_model(input_ids=full_ids[:, pos : pos + 1], **{cache_kw: past_kv, "use_cache": True})
                past_kv = out_d.past_key_values
                dec_logits_list.append(out_d.logits[0, -1, :].detach().to("cpu", dtype=torch.float32))
            del past_kv
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    dec_logits = torch.stack(dec_logits_list, dim=0)  # [L, V]
    have_h = bool(cap_batch) and len(cap_dec) == seq_len and lm_head_weight_cpu is not None
    ref_h_units = [cap_batch[-1][i] for i in range(seq_len)] if have_h else None
    cand_h_units = cap_dec if have_h else None

    qsum = summarize_trajectory_quality(
        [batch_logits[i] for i in range(seq_len)],
        [dec_logits[i] for i in range(seq_len)],
        ref_hiddens_by_unit=ref_h_units,
        cand_hiddens_by_unit=cand_h_units,
        lm_head_weight=lm_head_weight_cpu if have_h else None,
        lm_head_row_norms=lm_head_row_norms_cpu if have_h else None,
        n_boot=200,
    )
    return {
        "num_positions": seq_len,
        "mean_tv": round(qsum.mean_tv, 6),
        "cvar_10pct_tv": round(qsum.cvar_10pct_tv, 6),
        "cvar_1pct_tv": round(qsum.cvar_1pct_tv, 6),
        "answer_nats": round(qsum.answer_nats, 6),
        "survival_prob": round(qsum.survival_prob, 6),
        "confident_flip_rate": round(qsum.confident_flip_rate, 6),
        "geomean_ldd": round(qsum.geomean_ldd, 6) if qsum.geomean_ldd is not None and math.isfinite(qsum.geomean_ldd) else qsum.geomean_ldd,
        "frac_ldd_lt_1": round(qsum.frac_ldd_lt_1, 6) if qsum.frac_ldd_lt_1 is not None else None,
    }


def _score_against_bf16(
    ref_logits_list: Sequence[torch.Tensor],
    cand_logits_list: Sequence[torch.Tensor],
    eos_id: int,
    tool_arg_ids: Sequence[int],
    *,
    ref_hiddens_list: Optional[Sequence[torch.Tensor]] = None,
    cand_hiddens_list: Optional[Sequence[torch.Tensor]] = None,
    lm_head_weight_cpu: Optional[torch.Tensor] = None,
    lm_head_row_norms_cpu: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    tool_idx = torch.tensor(tool_arg_ids, dtype=torch.long)
    kls: List[float] = []
    top1_hits = 0
    tool_flips = 0
    eos_drifts: List[float] = []
    eos_ratios: List[float] = []

    for l_ref, l_q in zip(ref_logits_list, cand_logits_list):
        log_pr = F.log_softmax(l_ref, dim=-1)
        log_pq = F.log_softmax(l_q, dim=-1)
        pr = log_pr.exp()
        pq = log_pq.exp()

        kl = float((pr * (log_pr - log_pq)).sum().clamp(min=0.0).item())
        kls.append(kl)
        if int(l_ref.argmax().item()) == int(l_q.argmax().item()):
            top1_hits += 1

        # Structured tool/arg argmax flip
        tr = int(tool_idx[l_ref[tool_idx].argmax()].item())
        tq = int(tool_idx[l_q[tool_idx].argmax()].item())
        if tr != tq:
            tool_flips += 1

        er = float(pr[eos_id].item())
        eq = float(pq[eos_id].item())
        eos_drifts.append(abs(er - eq))
        if er > 1e-8:
            eos_ratios.append(eq / er)
        else:
            eos_ratios.append(1.0)

    have_h = (
        ref_hiddens_list is not None
        and cand_hiddens_list is not None
        and len(ref_hiddens_list) == len(ref_logits_list)
        and len(cand_hiddens_list) == len(cand_logits_list)
        and lm_head_weight_cpu is not None
    )
    qsum = summarize_trajectory_quality(
        ref_logits_list,
        cand_logits_list,
        ref_hiddens_by_unit=ref_hiddens_list if have_h else None,
        cand_hiddens_by_unit=cand_hiddens_list if have_h else None,
        lm_head_weight=lm_head_weight_cpu if have_h else None,
        lm_head_row_norms=lm_head_row_norms_cpu if have_h else None,
    )

    n = max(1, len(kls))
    t1 = kls[0]
    tlast = kls[-1]
    return {
        "mean_kl": sum(kls) / n,
        "max_kl": max(kls),
        "turn1_kl": t1,
        "turn_last_kl": tlast,
        "kl_compounding_ratio": tlast / max(t1, 1e-8),
        "top1_match_rate": float(top1_hits) / n,
        "tool_arg_flip_rate": float(tool_flips) / n,
        "eos_mean_abs_drift": sum(eos_drifts) / n,
        "eos_max_abs_drift": max(eos_drifts),
        "eos_min_suppression_ratio": min(eos_ratios) if eos_ratios else 1.0,
        "mean_tv": qsum.mean_tv,
        "cvar_10pct_tv": qsum.cvar_10pct_tv,
        "cvar_1pct_tv": qsum.cvar_1pct_tv,
        "answer_nats": qsum.answer_nats,
        "survival_prob": qsum.survival_prob,
        "confident_flip_rate": qsum.confident_flip_rate,
        "preserved_continuations": qsum.preserved_continuations,
        "geomean_ldd": qsum.geomean_ldd,
        "frac_ldd_lt_1": qsum.frac_ldd_lt_1,
        "bootstrap_se": {k: round(v, 6) for k, v in qsum.bootstrap_se.items()},
    }


def benchmark_real_model(
    model_or_path: Union[str, Path, nn.Module],
    *,
    tokenizer: Any = None,
    methods: Sequence[str] = (
        "frank_lossless_max",
        "frank_near_lossless",
        "frank_int4",
        "frank_nvfp4",
        "frank_mxfp4",
        "rtn_int4",
        "rtn_nvfp4",
        "fp8",
    ),
    calib_mode: str = "online",
    absorb_manifold_kv: bool = False,
    num_turns: int = 100,
    tokens_per_turn: int = 12,
    decode_steps: int = 16,
    device: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    work_dir: Optional[Union[str, Path]] = None,
    measure_cuda_graph: bool = True,
) -> Dict[str, Any]:
    """Run serial head-to-head 100-turn agentic benchmark across Frank and baselines."""
    dev = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device == "auto"
        else torch.device(device)
    )

    model_label = ""
    if isinstance(model_or_path, (str, Path)):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model_label = str(model_or_path)
        base_cpu = AutoModelForCausalLM.from_pretrained(
            model_label,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        if tokenizer is None:
            try:
                tokenizer = AutoTokenizer.from_pretrained(model_label)
            except Exception:
                tokenizer = None
    else:
        base_cpu = model_or_path.to("cpu")
        model_label = base_cpu.__class__.__name__

    cfg = getattr(base_cpu, "config", None)
    vocab_size = int(getattr(cfg, "vocab_size", 0) or base_cpu.get_output_embeddings().weight.shape[0])
    max_ctx = int(getattr(cfg, "max_position_embeddings", 4096) or 4096)
    logical_params = sum(p.numel() for p in base_cpu.parameters())

    turns, eos_id, tool_arg_ids = _prepare_100turn_tokens(
        tokenizer, vocab_size=vocab_size, num_turns=num_turns, tokens_per_turn=tokens_per_turn
    )

    # Reference lm_head weight & row norms on CPU for exact pre-lm_head Voronoi LDD
    ref_lm_mod = _get_lm_head_module(base_cpu)
    lm_head_w_cpu: Optional[torch.Tensor] = None
    lm_head_norms_cpu: Optional[torch.Tensor] = None
    if ref_lm_mod is not None and hasattr(ref_lm_mod, "weight") and ref_lm_mod.weight is not None:
        lm_head_w_cpu = ref_lm_mod.weight.detach().to("cpu", dtype=torch.float32)
        lm_head_norms_cpu = lm_head_w_cpu.norm(dim=-1)

    # Pass 0: BF16 Reference (run on device, capture exact logits & hiddens on CPU, plus noise floor)
    ref_model = copy.deepcopy(base_cpu).to(device=dev, dtype=dtype).eval()
    ref_vram = _model_vram_bytes(ref_model)
    ref_logits, ref_hiddens, ref_tok_s, ref_cg_tok_s = _run_trajectory_and_decode(
        ref_model,
        turns,
        device=dev,
        max_ctx=max_ctx,
        decode_steps=decode_steps,
        dtype=dtype,
        measure_cuda_graph=measure_cuda_graph,
    )
    bf16_noise_floor = _measure_bf16_batch_vs_decode_noise_floor(
        ref_model,
        turns,
        device=dev,
        max_ctx=max_ctx,
        lm_head_weight_cpu=lm_head_w_cpu,
        lm_head_row_norms_cpu=lm_head_norms_cpu,
    )
    del ref_model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    results: List[MethodBenchmarkResult] = [
        MethodBenchmarkResult(
            method="bf16_ref",
            quantize_sec=0.0,
            disk_bytes=ref_vram,
            vram_bytes=ref_vram,
            effective_bpw=16.0,
            compression_vs_bf16=1.0,
            num_turns=num_turns,
            mean_kl=0.0,
            max_kl=0.0,
            turn1_kl=0.0,
            turn_last_kl=0.0,
            kl_compounding_ratio=1.0,
            top1_match_rate=1.0,
            tool_arg_flip_rate=0.0,
            eos_mean_abs_drift=0.0,
            eos_max_abs_drift=0.0,
            eos_min_suppression_ratio=1.0,
            decode_tok_s=round(ref_tok_s, 2),
            decode_cuda_graph_tok_s=round(ref_cg_tok_s, 2) if ref_cg_tok_s is not None else None,
            mean_tv=0.0,
            cvar_10pct_tv=0.0,
            cvar_1pct_tv=0.0,
            answer_nats=0.0,
            survival_prob=1.0,
            confident_flip_rate=0.0,
            preserved_continuations=1.0,
            geomean_ldd=0.0,
            frac_ldd_lt_1=1.0,
            bootstrap_se={"mean_tv": 0.0, "cvar_10pct_tv": 0.0, "cvar_1pct_tv": 0.0, "answer_nats": 0.0, "confident_flip_rate": 0.0, "preserved_continuations": 0.0, "geomean_ldd": 0.0},
        )
    ]

    tmp_ctx = tempfile.TemporaryDirectory(prefix="frank_bench_") if work_dir is None else None
    root_tmp = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    root_tmp.mkdir(parents=True, exist_ok=True)

    preset_arms = {
        "frank_lossless_max": "lossless-max",
        "lossless-max": "lossless-max",
        "frank_near_lossless": "near-lossless",
        "near-lossless": "near-lossless",
        "frank_compact": "compact",
        "compact": "compact",
        "frank_q2": "q2",
        "q2": "q2",
        "frank_ultra_compact": "ultra-compact",
        "ultra-compact": "ultra-compact",
        "frank_q2_xs": "q2-xs",
        "q2-xs": "q2-xs",
    }

    try:
        for method in methods:
            if method in preset_arms:
                preset_name = preset_arms[method]
                canonical_map = {
                    "lossless-max": "frank_lossless_max",
                    "near-lossless": "frank_near_lossless",
                    "compact": "frank_compact",
                    "q2": "frank_q2",
                    "ultra-compact": "frank_q2",
                    "q2-xs": "frank_q2_xs",
                }
                canonical_name = canonical_map[preset_name]
                out_sub = root_tmp / canonical_name
                q_rep = quantize_hf_model(
                    base_cpu,
                    out_sub,
                    preset=preset_name,
                    calib_mode=calib_mode,
                    absorb_manifold_kv=absorb_manifold_kv,
                    device=str(dev),
                    dtype=dtype,
                    tokenizer=tokenizer,
                    verbose=False,
                )
                q_model = load_frank_model(out_sub, device=dev, dtype=dtype, verify_sha256=True)
                q_sec = q_rep.wall_time_sec
                disk_b = q_rep.byte_report.total_counted_bytes
                vram_b = _model_vram_bytes(q_model)
                eff_bpw = q_rep.byte_report.effective_bpw
                method_out = canonical_name
            elif method in ("frank_int4", "frank_nvfp4", "frank_mxfp4"):
                mode_map = {
                    "frank_int4": "int4",
                    "frank_nvfp4": "nvfp4",
                    "frank_mxfp4": "mxfp4",
                }
                out_sub = root_tmp / method
                q_rep = quantize_hf_model(
                    base_cpu,
                    out_sub,
                    mode=mode_map[method],
                    calib_mode=calib_mode,
                    absorb_manifold_kv=absorb_manifold_kv,
                    device=str(dev),
                    dtype=dtype,
                    tokenizer=tokenizer,
                    verbose=False,
                )
                q_model = load_frank_model(out_sub, device=dev, dtype=dtype, verify_sha256=True)
                q_sec = q_rep.wall_time_sec
                disk_b = q_rep.byte_report.total_counted_bytes
                vram_b = _model_vram_bytes(q_model)
                eff_bpw = q_rep.byte_report.effective_bpw
                method_out = method
            elif method in ("rtn_int4", "rtn_nvfp4", "fp8"):
                q_model, q_sec = _quantize_naive_baseline(base_cpu, method, device=dev)
                vram_b = _model_vram_bytes(q_model)
                disk_b = vram_b
                eff_bpw = 8.0 * vram_b / float(max(1, logical_params))
                method_out = method
            else:
                raise ValueError(f"Unknown benchmark method: {method}")

            cand_logits, cand_hiddens, tok_s, cg_tok_s = _run_trajectory_and_decode(
                q_model,
                turns,
                device=dev,
                max_ctx=max_ctx,
                decode_steps=decode_steps,
                dtype=dtype,
                measure_cuda_graph=measure_cuda_graph,
            )
            scores = _score_against_bf16(
                ref_logits,
                cand_logits,
                eos_id=eos_id,
                tool_arg_ids=tool_arg_ids,
                ref_hiddens_list=ref_hiddens,
                cand_hiddens_list=cand_hiddens,
                lm_head_weight_cpu=lm_head_w_cpu,
                lm_head_row_norms_cpu=lm_head_norms_cpu,
            )
            gm_ldd = scores["geomean_ldd"]
            gm_ldd_out = round(gm_ldd, 6) if (gm_ldd is not None and math.isfinite(gm_ldd)) else gm_ldd
            results.append(
                MethodBenchmarkResult(
                    method=method_out,
                    quantize_sec=round(q_sec, 4),
                    disk_bytes=int(disk_b),
                    vram_bytes=int(vram_b),
                    effective_bpw=round(eff_bpw, 4),
                    compression_vs_bf16=round(ref_vram / float(max(1, disk_b)), 4),
                    num_turns=num_turns,
                    mean_kl=round(scores["mean_kl"], 6),
                    max_kl=round(scores["max_kl"], 6),
                    turn1_kl=round(scores["turn1_kl"], 6),
                    turn_last_kl=round(scores["turn_last_kl"], 6),
                    kl_compounding_ratio=round(scores["kl_compounding_ratio"], 4),
                    top1_match_rate=round(scores["top1_match_rate"], 4),
                    tool_arg_flip_rate=round(scores["tool_arg_flip_rate"], 4),
                    eos_mean_abs_drift=round(scores["eos_mean_abs_drift"], 6),
                    eos_max_abs_drift=round(scores["eos_max_abs_drift"], 6),
                    eos_min_suppression_ratio=round(scores["eos_min_suppression_ratio"], 4),
                    decode_tok_s=round(tok_s, 2),
                    decode_cuda_graph_tok_s=round(cg_tok_s, 2) if cg_tok_s is not None else None,
                    mean_tv=round(scores["mean_tv"], 6),
                    cvar_10pct_tv=round(scores["cvar_10pct_tv"], 6),
                    cvar_1pct_tv=round(scores["cvar_1pct_tv"], 6),
                    answer_nats=round(scores["answer_nats"], 6),
                    survival_prob=round(scores["survival_prob"], 6),
                    confident_flip_rate=round(scores["confident_flip_rate"], 4),
                    preserved_continuations=round(scores["preserved_continuations"], 4),
                    geomean_ldd=gm_ldd_out,
                    frac_ldd_lt_1=round(scores["frac_ldd_lt_1"], 4) if scores["frac_ldd_lt_1"] is not None else None,
                    bootstrap_se=scores["bootstrap_se"],
                )
            )
            del q_model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    return {
        "model": model_label,
        "device": str(dev),
        "dtype": str(dtype),
        "calib_mode": calib_mode,
        "absorb_manifold_kv": absorb_manifold_kv,
        "num_turns": num_turns,
        "tokens_per_turn": tokens_per_turn,
        "bf16_vram_bytes": ref_vram,
        "logical_params": logical_params,
        "bf16_batch_vs_decode_noise_floor": bf16_noise_floor,
        "results": [asdict(r) for r in results],
    }


def format_benchmark_markdown(report: Mapping[str, Any]) -> str:
    """Format a `benchmark_real_model` receipt into a concise Markdown comparison table."""
    lines = [
        f"## Frank Head-to-Head Benchmark: `{report['model']}` (`{report['device']}`, `{report['calib_mode']}`)",
        "",
        "| Method | Disk (MiB) | VRAM (MiB) | bpw | Mean KL (↓) | CVaR 1% TV (↓) | Top-1 (↑) | Conf. Flip (↓) | Eager (tok/s) | CG (tok/s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report.get("results", []):
        cg = f"{r['decode_cuda_graph_tok_s']:.1f}" if r.get("decode_cuda_graph_tok_s") is not None else "n/a"
        lines.append(
            f"| `{r['method']}` | {r['disk_bytes'] / (1024 ** 2):.2f} | {r['vram_bytes'] / (1024 ** 2):.2f} | "
            f"{r['effective_bpw']:.2f} | {r['mean_kl'] * 1000.0:.2f} mnat | {r['cvar_1pct_tv']:.4f} | "
            f"{r['top1_match_rate'] * 100:.1f}% | {r['confident_flip_rate'] * 100:.2f}% | "
            f"{r['decode_tok_s']:.1f} | {cg} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m frank.bench_real_model",
        description="Real-checkpoint 100-turn agentic head-to-head benchmark (Frank vs naive RTN vs FP8).",
    )
    parser.add_argument("--model", default=None, help="Local HF model path or repo ID (auto-discovers if omitted)")
    parser.add_argument(
        "--methods",
        default="frank_lossless_max,frank_near_lossless,frank_compact,frank_int4,frank_nvfp4,frank_mxfp4,rtn_int4,rtn_nvfp4,fp8",
        help="Comma-separated methods to evaluate serially",
    )
    parser.add_argument(
        "--preset",
        choices=("lossless-max", "near-lossless", "compact", "q2", "ultra-compact", "q2-xs"),
        default=None,
        help="Optional shorthand to benchmark a specific Frank quality preset against bf16_ref",
    )
    parser.add_argument("--calib-mode", choices=("online", "full"), default="online")
    parser.add_argument("--absorb-manifold-kv", action="store_true")
    parser.add_argument("--turns", type=int, default=100)
    parser.add_argument("--tokens-per-turn", type=int, default=12)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--no-cuda-graph", action="store_true", help="Skip CUDA-graph decode timing")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--out-json", default=None, help="Optional path to save full JSON receipt")
    parser.add_argument("--markdown-out", default=None, help="Optional path to save Markdown comparison table")
    ns = parser.parse_args(list(argv) if argv is not None else None)

    model_target: Optional[Union[str, Path]] = ns.model
    if model_target is None:
        model_target = discover_local_hf_model()
        if model_target is None:
            print("ERROR: No local BF16/FP16 CausalLM checkpoint auto-discovered; pass --model <path>", file=sys.stderr)
            return 2

    if ns.preset is not None:
        methods = [f"frank_{ns.preset.replace('-', '_')}"]
    else:
        methods = [m.strip() for m in ns.methods.split(",") if m.strip()]
    dtype = torch.bfloat16 if ns.dtype == "bfloat16" else torch.float16
    report = benchmark_real_model(
        model_target,
        methods=methods,
        calib_mode=ns.calib_mode,
        absorb_manifold_kv=bool(ns.absorb_manifold_kv),
        num_turns=int(ns.turns),
        tokens_per_turn=int(ns.tokens_per_turn),
        decode_steps=int(ns.decode_steps),
        device=ns.device,
        dtype=dtype,
        measure_cuda_graph=not bool(ns.no_cuda_graph),
    )

    print(
        f"Frank Real-Model {report['num_turns']}-Turn Agentic Benchmark | "
        f"model={report['model']} | device={report['device']} | calib={report['calib_mode']}"
    )
    nf = report.get("bf16_batch_vs_decode_noise_floor")
    if nf:
        print(
            f"  BF16 batch-vs-decode noise floor ({nf['num_positions']} pos): "
            f"TV={nf['mean_tv']:.5f} | CVaR1%={nf['cvar_1pct_tv']:.5f} | "
            f"nats={nf['answer_nats']:.4f} | conf_flip={nf['confident_flip_rate']*100:.2f}% | "
            f"LDD={nf['geomean_ldd']}"
        )
    for r in report["results"]:
        cg_str = f"{r['decode_cuda_graph_tok_s']:6.1f}" if r.get("decode_cuda_graph_tok_s") is not None else "   n/a"
        ldd_v = r.get("geomean_ldd")
        ldd_str = f"{ldd_v:6.3f}" if (ldd_v is not None and math.isfinite(ldd_v)) else "   inf"
        print(
            f"  {r['method']:20s} | q={r['quantize_sec']:6.2f}s | "
            f"disk={r['disk_bytes']/(1024**2):7.2f} MiB ({r['effective_bpw']:5.2f} bpw, {r['compression_vs_bf16']:4.2f}x) | "
            f"vram={r['vram_bytes']/(1024**2):7.2f} MiB | "
            f"KL={r['mean_kl']:.4f} (t{r['num_turns']}={r['turn_last_kl']:.4f}) | "
            f"TV={r['mean_tv']:.4f} (CVaR10%={r['cvar_10pct_tv']:.4f}, CVaR1%={r['cvar_1pct_tv']:.4f}) | "
            f"nats={r['answer_nats']:.3f} | conf_flip={r['confident_flip_rate']*100:4.1f}% | LDD={ldd_str} | "
            f"top1={r['top1_match_rate']*100:5.1f}% | arg_flip={r['tool_arg_flip_rate']*100:4.1f}% | "
            f"eos_min={r['eos_min_suppression_ratio']:.4f} | "
            f"eager={r['decode_tok_s']:6.1f} tok/s | cg={cg_str} tok/s"
        )

    if ns.out_json:
        p = Path(ns.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON receipt -> {p}")
    if ns.markdown_out:
        mp = Path(ns.markdown_out)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(format_benchmark_markdown(report), encoding="utf-8")
        print(f"Saved Markdown table -> {mp}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
