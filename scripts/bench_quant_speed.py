#!/usr/bin/env python3
"""Reproducible per-stage quantization micro-profiler & parity verifier for Frank.

Measures exact wall-clock timing, throughput (GB/s or Mparams/s), and peak host/device
memory across all real-world 30B-100B+ quantization bottlenecks:
  1. Dense 30B layers:
     - MLP gate/up [19968, 6656] (NVFP4, NVFP4+H_diag, MXFP4+H32, MXFP6+H32, INT4, FP8-row)
     - MLP down_proj [6656, 19968] (NVFP4+H_diag, MXFP6+H32)
     - Attention Q/O [6656, 6656] (FP8-row, NVFP4)
  2. MoE 256-expert 3D tensors:
     - gate_up_proj [256, 1024, 2048] (NVFP4 3D, FP8-row 3D, MXFP4 3D)
     - down_proj [256, 2048, 512] (NVFP4 3D, FP8-row 3D)
  3. 4-bit GateRQ PLE shard: [1250028, 128]
  4. SVD residual compensators:
     - fit_linear_svd_compensator rank=64 on [6656, 19968] and rank=32 on [19968, 6656]
  5. StreamingFRK1Writer I/O (sync + async write + finalize on realistic ~512 MiB payload)
  6. End-to-end streaming multi-layer quantization + multi-tier ladder build

Usage:
  /mnt/ssd/b70-venv/bin/python scripts/bench_quant_speed.py --device xpu --save-json results/bench_before_xpu.json
  /home/dario/unispec/.venv-vllm/bin/python scripts/bench_quant_speed.py --device cuda --save-json results/bench_before_cuda.json
"""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frank.calibrate import schur_replay_mode_c_quantize
from frank.compensator import fit_linear_svd_compensator
from frank.container import (
    FRK1BlobSpec,
    FRK1TensorRecord,
    StreamingFRK1Writer,
    make_fp8_row_frk1_record,
    read_frk1_header,
)
from frank.hf_quantize import (
    _quantize_engram_gaterq_4bit,
    dequantize_source_mxfp4,
)
from frank.laws import FrankMode
from frank.mode_c import dequantize_mode_c, quantize_mode_c
from frank.mode_m import quantize_mxfp4, quantize_mxfp6
from frank.mode_n import (
    NVFP4Tensor,
    compute_shared_s_global,
    quantize_int4_uint4b8,
    quantize_nvfp4,
    quantize_nvfp4_rtn,
)


def _sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "xpu":
        torch.xpu.synchronize()


def _empty_cache(dev: torch.device) -> None:
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "xpu":
        torch.xpu.empty_cache()


def _peak_device_mb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    if dev.type == "xpu" and hasattr(torch.xpu, "max_memory_allocated"):
        return float(torch.xpu.max_memory_allocated(dev)) / (1024.0 ** 2)
    return 0.0


def _reset_peak_device(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    elif dev.type == "xpu" and hasattr(torch.xpu, "reset_peak_memory_stats"):
        torch.xpu.reset_peak_memory_stats(dev)


def _rss_mb() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _resolve_dev(name: str) -> torch.device:
    if name == "auto":
        if torch.xpu.is_available():
            return torch.device("xpu")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def _make_weight(shape: Tuple[int, ...], seed: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    # Realistic LLM weight distribution: Gaussian + mild channel outliers
    w = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.02
    if len(shape) >= 2:
        col_scale = 1.0 + 0.35 * torch.randn((shape[-1],), generator=gen, dtype=torch.float32).abs()
        w = w * col_scale
    return w.to(dtype).contiguous()


def _time_fn(
    name: str,
    dev: torch.device,
    fn: Callable[[], Any],
    *,
    num_params: int,
    warmup: int = 1,
    iters: int = 3,
    extra_fn: Optional[Callable[[Any], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    _empty_cache(dev)
    for _ in range(warmup):
        out = fn()
        _sync(dev)
        del out
    _empty_cache(dev)
    _reset_peak_device(dev)

    times: List[float] = []
    last_out: Any = None
    for _ in range(iters):
        _sync(dev)
        t0 = time.perf_counter()
        last_out = fn()
        _sync(dev)
        dt = time.perf_counter() - t0
        times.append(dt)

    times_sorted = sorted(times)
    med = times_sorted[len(times_sorted) // 2]
    mn = times_sorted[0]
    mparams_s = (num_params / 1e6) / max(med, 1e-9)
    rec: Dict[str, Any] = {
        "stage": name,
        "num_params": int(num_params),
        "median_ms": round(med * 1000.0, 2),
        "min_ms": round(mn * 1000.0, 2),
        "mparams_per_sec": round(mparams_s, 2),
        "peak_dev_mb": round(_peak_device_mb(dev), 1),
        "peak_rss_mb": round(_rss_mb(), 1),
    }
    if extra_fn is not None and last_out is not None:
        rec["quality"] = extra_fn(last_out)
    del last_out
    _empty_cache(dev)
    return rec


def _quant_3d_moe_nvfp4_via_hf_path(w_cpu: torch.Tensor, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Benchmarks the current 3D MoE NVFP4 path (mirroring hf_quantize.py)."""
    from frank import mode_n as mn

    if hasattr(mn, "quantize_nvfp4_3d_moe"):
        qt = mn.quantize_nvfp4_3d_moe(w_cpu, device=dev)
        return qt.w_packed, qt.w_scales, float(qt.s_global)
    e_cnt, n_out, k_in = int(w_cpu.shape[0]), int(w_cpu.shape[1]), int(w_cpu.shape[2])
    sg_3d = compute_shared_s_global([w_cpu.reshape(e_cnt * n_out, k_in)])
    packed_chunks: List[torch.Tensor] = []
    scale_chunks: List[torch.Tensor] = []
    chunk_e = 32
    for e0 in range(0, e_cnt, chunk_e):
        e1 = min(e_cnt, e0 + chunk_e)
        wc = w_cpu[e0:e1].reshape((e1 - e0) * n_out, k_in).to(device=dev, dtype=torch.float32)
        qc = quantize_nvfp4(wc, s_global=sg_3d, fusion_group=0)
        packed_chunks.append(qc.w_packed.cpu())
        scale_chunks.append(qc.w_scales.cpu())
        del wc, qc
    return torch.cat(packed_chunks, dim=0).contiguous(), torch.cat(scale_chunks, dim=0).contiguous(), float(sg_3d)


def _quant_3d_moe_mxfp4_via_hf_path(w_cpu: torch.Tensor, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Benchmarks 3D MoE MXFP4+H32 quantization."""
    from frank import mode_m as mm

    if hasattr(mm, "quantize_mxfp4_3d_moe"):
        qt = mm.quantize_mxfp4_3d_moe(w_cpu, rot_seed=1337, device=dev)
        return qt.w_packed, qt.w_scales
    e_cnt, n_out, k_in = int(w_cpu.shape[0]), int(w_cpu.shape[1]), int(w_cpu.shape[2])
    packed_chunks: List[torch.Tensor] = []
    scale_chunks: List[torch.Tensor] = []
    chunk_e = 32
    for e0 in range(0, e_cnt, chunk_e):
        e1 = min(e_cnt, e0 + chunk_e)
        wc = w_cpu[e0:e1].reshape((e1 - e0) * n_out, k_in).to(device=dev, dtype=torch.float32)
        qc = quantize_mxfp4(wc, rot_seed=1337, fusion_group=0)
        packed_chunks.append(qc.w_packed.cpu())
        scale_chunks.append(qc.w_scales.cpu())
        del wc, qc
    return torch.cat(packed_chunks, dim=0).contiguous(), torch.cat(scale_chunks, dim=0).contiguous()


def _quant_3d_moe_fp8_via_hf_path(w_cpu: torch.Tensor, dev: torch.device) -> FRK1TensorRecord:
    e_cnt, n_out, k_in = int(w_cpu.shape[0]), int(w_cpu.shape[1]), int(w_cpu.shape[2])
    return make_fp8_row_frk1_record(
        "model.layers.0.mlp.experts.gate_up_proj",
        w_cpu.reshape(e_cnt * n_out, k_in),
        role="moe_packed_3d_fp8",
        extra_meta={"packed_3d_shape": [e_cnt, n_out, k_in]},
        device=dev,
    )


def _deq_mse_nvfp4(w_ref_cpu: torch.Tensor, qt: NVFP4Tensor) -> Dict[str, float]:
    w_hat = qt.dequantize(dtype=torch.float32).cpu()
    w_f = w_ref_cpu.to(torch.float32)
    mse = float((w_f - w_hat).pow(2).mean().item())
    cos = float(torch.nn.functional.cosine_similarity(w_f.reshape(-1), w_hat.reshape(-1), dim=0).item())
    return {"mse": mse, "cosine": cos, "s_global": float(qt.s_global)}


def run_benchmark(
    dev: torch.device,
    *,
    iters: int = 3,
    warmup: int = 1,
    io_dir: Optional[Path] = None,
    quick: bool = False,
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    dev_name = (
        torch.xpu.get_device_name(0)
        if dev.type == "xpu"
        else (torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU")
    )
    print(f"=== Frank Quantization Speed Micro-Profiler ===")
    print(f"Device: {dev} ({dev_name}) | PyTorch {torch.__version__} | iters={iters} warmup={warmup}")

    # ------------------------------------------------------------------
    # 1. Dense 30B Layers
    # ------------------------------------------------------------------
    w_mlp_up_cpu = _make_weight((19968, 6656), seed=101)
    h_diag_6656_cpu = torch.rand((6656,), generator=torch.Generator().manual_seed(102), dtype=torch.float32) + 0.1
    sg_mlp_up = compute_shared_s_global([w_mlp_up_cpu])

    # Move once for pure compute timing AND also measure realistic CPU->GPU->CPU end-to-end
    w_mlp_up_dev = w_mlp_up_cpu.to(dev)
    h_diag_6656_dev = h_diag_6656_cpu.to(dev)

    results.append(
        _time_fn(
            "dense_30b_mlp_19968x6656_nvfp4_fixed_sg",
            dev,
            lambda: quantize_nvfp4(w_mlp_up_dev, s_global=sg_mlp_up, fusion_group=1),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
            extra_fn=lambda q: _deq_mse_nvfp4(w_mlp_up_cpu[:256], NVFP4Tensor(q.w_packed[:256].cpu(), q.w_scales[:256].cpu(), q.s_global, (256, 6656))),
        )
    )
    results.append(
        _time_fn(
            "dense_30b_mlp_19968x6656_nvfp4_hdiag_snap",
            dev,
            lambda: quantize_nvfp4(w_mlp_up_dev, s_global=None, hessian_diag=h_diag_6656_dev),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
            extra_fn=lambda q: _deq_mse_nvfp4(w_mlp_up_cpu[:256], NVFP4Tensor(q.w_packed[:256].cpu(), q.w_scales[:256].cpu(), q.s_global, (256, 6656))),
        )
    )
    results.append(
        _time_fn(
            "dense_30b_mlp_19968x6656_mxfp4_h32",
            dev,
            lambda: quantize_mxfp4(w_mlp_up_dev, rot_seed=1337),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "dense_30b_mlp_19968x6656_mxfp6_h32",
            dev,
            lambda: quantize_mxfp6(w_mlp_up_dev, rot_seed=1337),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "dense_30b_mlp_19968x6656_int4_g128",
            dev,
            lambda: quantize_int4_uint4b8(w_mlp_up_dev, group_size=128),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "dense_30b_mlp_19968x6656_fp8_row",
            dev,
            lambda: make_fp8_row_frk1_record("mlp.up_proj.weight", w_mlp_up_dev),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
        )
    )

    del w_mlp_up_dev, h_diag_6656_dev
    _empty_cache(dev)

    # Down proj [6656, 19968]
    w_down_cpu = _make_weight((6656, 19968), seed=103)
    h_diag_19968_dev = (torch.rand((19968,), generator=torch.Generator().manual_seed(104), dtype=torch.float32) + 0.1).to(dev)
    w_down_dev = w_down_cpu.to(dev)

    results.append(
        _time_fn(
            "dense_30b_down_6656x19968_nvfp4_hdiag",
            dev,
            lambda: quantize_nvfp4(w_down_dev, s_global=None, hessian_diag=h_diag_19968_dev),
            num_params=6656 * 19968,
            warmup=warmup,
            iters=iters,
        )
    )

    # SVD rank-64 compensator on down_proj [6656, 19968]
    qt_down = quantize_nvfp4(w_down_dev, s_global=None, hessian_diag=h_diag_19968_dev)
    w_down_deq_dev = qt_down.dequantize(dtype=torch.float32)
    x_cal_19968_dev = torch.randn((256, 19968), generator=torch.Generator().manual_seed(105), dtype=torch.float32).to(dev)
    results.append(
        _time_fn(
            "svd_comp_rank64_6656x19968",
            dev,
            lambda: fit_linear_svd_compensator(w_down_dev, w_down_deq_dev, x_cal=x_cal_19968_dev, rank=64, dtype=torch.bfloat16),
            num_params=6656 * 19968,
            warmup=warmup,
            iters=iters,
            extra_fn=lambda res: res[1],
        )
    )
    del qt_down, w_down_deq_dev, x_cal_19968_dev, w_down_dev, h_diag_19968_dev
    _empty_cache(dev)

    # SVD rank-32 compensator on gate/up [19968, 6656]
    w_mlp_up_dev = w_mlp_up_cpu.to(dev)
    qt_up = quantize_nvfp4(w_mlp_up_dev, s_global=sg_mlp_up)
    w_up_deq_dev = qt_up.dequantize(dtype=torch.float32)
    x_cal_6656_dev = torch.randn((256, 6656), generator=torch.Generator().manual_seed(106), dtype=torch.float32).to(dev)
    results.append(
        _time_fn(
            "svd_comp_rank32_19968x6656",
            dev,
            lambda: fit_linear_svd_compensator(w_mlp_up_dev, w_up_deq_dev, x_cal=x_cal_6656_dev, rank=32, dtype=torch.bfloat16),
            num_params=19968 * 6656,
            warmup=warmup,
            iters=iters,
            extra_fn=lambda res: res[1],
        )
    )
    del qt_up, w_up_deq_dev, x_cal_6656_dev, w_mlp_up_dev, w_mlp_up_cpu, w_down_cpu
    _empty_cache(dev)

    # Attn QKV/O [8192, 6656]
    w_attn_dev = _make_weight((8192, 6656), seed=107).to(dev)
    results.append(
        _time_fn(
            "dense_30b_attn_8192x6656_fp8_row",
            dev,
            lambda: make_fp8_row_frk1_record("self_attn.q_proj.weight", w_attn_dev),
            num_params=8192 * 6656,
            warmup=warmup,
            iters=iters,
        )
    )
    del w_attn_dev
    _empty_cache(dev)

    # ------------------------------------------------------------------
    # 2. Realistic MoE 256-Expert 3D Tensors
    # ------------------------------------------------------------------
    w_moe_gu_cpu = _make_weight((256, 1024, 2048), seed=201)
    results.append(
        _time_fn(
            "moe_256x1024x2048_gate_up_nvfp4_e2e",
            dev,
            lambda: _quant_3d_moe_nvfp4_via_hf_path(w_moe_gu_cpu, dev),
            num_params=256 * 1024 * 2048,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "moe_256x1024x2048_gate_up_mxfp4_h32_e2e",
            dev,
            lambda: _quant_3d_moe_mxfp4_via_hf_path(w_moe_gu_cpu, dev),
            num_params=256 * 1024 * 2048,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "moe_256x1024x2048_gate_up_fp8_row_e2e",
            dev,
            lambda: _quant_3d_moe_fp8_via_hf_path(w_moe_gu_cpu, dev),
            num_params=256 * 1024 * 2048,
            warmup=warmup,
            iters=iters,
        )
    )
    del w_moe_gu_cpu
    _empty_cache(dev)

    w_moe_down_cpu = _make_weight((256, 2048, 512), seed=202)
    results.append(
        _time_fn(
            "moe_256x2048x512_down_nvfp4_e2e",
            dev,
            lambda: _quant_3d_moe_nvfp4_via_hf_path(w_moe_down_cpu, dev),
            num_params=256 * 2048 * 512,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "moe_256x2048x512_down_fp8_row_e2e",
            dev,
            lambda: _quant_3d_moe_fp8_via_hf_path(w_moe_down_cpu, dev),
            num_params=256 * 2048 * 512,
            warmup=warmup,
            iters=iters,
        )
    )
    del w_moe_down_cpu
    _empty_cache(dev)

    # ------------------------------------------------------------------
    # 2b. Mode-C Slab (Dense + 3D MoE + Schur Replay) & MXFP4 Source Dequant
    # ------------------------------------------------------------------
    w_mc_dense_dev = _make_weight((6656, 19968), seed=251).to(dev)
    h_diag_mc_dev = (torch.rand((19968,), generator=torch.Generator().manual_seed(252), dtype=torch.float32) + 0.1).to(dev)
    results.append(
        _time_fn(
            "dense_30b_6656x19968_mode_c_n16_44",
            dev,
            lambda: quantize_mode_c(w_mc_dense_dev, n16=44),
            num_params=6656 * 19968,
            warmup=warmup,
            iters=iters,
        )
    )
    q_mc_ref = quantize_mode_c(w_mc_dense_dev, n16=44)
    results.append(
        _time_fn(
            "dense_30b_6656x19968_mode_c_dequant",
            dev,
            lambda: dequantize_mode_c(q_mc_ref, dtype=torch.bfloat16),
            num_params=6656 * 19968,
            warmup=warmup,
            iters=iters,
        )
    )
    del q_mc_ref
    results.append(
        _time_fn(
            "dense_30b_6656x19968_schur_mode_c_hdiag",
            dev,
            lambda: schur_replay_mode_c_quantize(w_mc_dense_dev, n16=44, hessian_diag=h_diag_mc_dev),
            num_params=6656 * 19968,
            warmup=warmup,
            iters=iters,
        )
    )
    del w_mc_dense_dev, h_diag_mc_dev
    _empty_cache(dev)

    w_moe_mc_dev = _make_weight((256, 1024, 2048), seed=253).to(dev)
    h_diag_moe_dev = (torch.rand((2048,), generator=torch.Generator().manual_seed(254), dtype=torch.float32) + 0.1).to(dev)
    results.append(
        _time_fn(
            "moe_256x1024x2048_mode_c_n16_32",
            dev,
            lambda: quantize_mode_c(w_moe_mc_dev.reshape(-1, 2048), n16=32),
            num_params=256 * 1024 * 2048,
            warmup=warmup,
            iters=iters,
        )
    )
    results.append(
        _time_fn(
            "moe_256x1024x2048_schur_mode_c_hdiag",
            dev,
            lambda: schur_replay_mode_c_quantize(w_moe_mc_dev, n16=32, hessian_diag=h_diag_moe_dev),
            num_params=256 * 1024 * 2048,
            warmup=warmup,
            iters=iters,
        )
    )
    del w_moe_mc_dev, h_diag_moe_dev
    _empty_cache(dev)

    mx_p_dev = torch.randint(0, 256, (128, 4096, 384), dtype=torch.uint8, device=dev)
    mx_s_dev = torch.randint(115, 130, (128, 4096, 24), dtype=torch.uint8, device=dev)
    results.append(
        _time_fn(
            "mistral_128x4096x768_mxfp4_source_dequant",
            dev,
            lambda: dequantize_source_mxfp4(mx_p_dev, mx_s_dev, dtype=torch.bfloat16),
            num_params=128 * 4096 * 768,
            warmup=warmup,
            iters=iters,
        )
    )
    del mx_p_dev, mx_s_dev
    _empty_cache(dev)

    # ------------------------------------------------------------------
    # 3. 4-bit GateRQ PLE Shard [1250028, 128]
    # ------------------------------------------------------------------
    w_ple_cpu = _make_weight((1250028, 128), seed=301)

    def _run_ple() -> Any:
        # Mirror hf_quantize.py path (supports both CUDA & XPU with chunked BF16 transfer)
        qt = _quantize_engram_gaterq_4bit(w_ple_cpu, group_size=128, device=dev)
        return (qt.w_packed, qt.w_scales)

    results.append(
        _time_fn(
            "gaterq_4bit_ple_1250028x128_e2e",
            dev,
            _run_ple,
            num_params=1250028 * 128,
            warmup=warmup,
            iters=iters,
        )
    )
    del w_ple_cpu
    _empty_cache(dev)

    # ------------------------------------------------------------------
    # 4. StreamingFRK1Writer I/O (8 x 64 MiB = 512 MiB realistic payload)
    # ------------------------------------------------------------------
    tmp_ctx = tempfile.TemporaryDirectory(dir=str(io_dir) if io_dir else None)
    try:
        out_frk = Path(tmp_ctx.name) / "bench_io.frk1"
        n_blobs = 4 if quick else 8
        # Each blob: [16384, 4096] uint8 = 64 MiB + scales [16384, 512] uint8 = 8 MiB (K=8192, group=16)
        sample_p = torch.randint(0, 255, (16384, 4096), dtype=torch.uint8)
        sample_s = torch.randint(1, 126, (16384, 512), dtype=torch.uint8)
        total_io_bytes = n_blobs * (sample_p.numel() + sample_s.numel())

        def _bench_writer() -> int:
            with StreamingFRK1Writer(out_frk, reserve_header_bytes=4 * 1024 * 1024) as w:
                for i in range(n_blobs):
                    qt = NVFP4Tensor(sample_p, sample_s, s_global=0.01, shape=(16384, 8192))
                    w.add_tensor(f"model.layers.{i}.mlp.gate_proj.weight", qt)
                rep = w.finalize(metadata={"bench": True})
            return int(rep.total_counted_bytes)

        io_rec = _time_fn(
            f"streaming_frk1_writer_{total_io_bytes // (1024**2)}mib",
            torch.device("cpu"),
            _bench_writer,
            num_params=total_io_bytes,
            warmup=0,
            iters=max(1, min(2, iters)),
        )
        io_rec["throughput_mb_s"] = round((total_io_bytes / (1024.0 ** 2)) / max(io_rec["median_ms"] / 1000.0, 1e-9), 1)
        results.append(io_rec)
        # Verify integrity of written FRK1
        read_frk1_header(out_frk, verify_sha256=True)
    finally:
        tmp_ctx.cleanup()

    # Print compact report
    print(f"\n{'Stage':<44s} | {'Median ms':>10s} | {'Min ms':>9s} | {'Mparam/s':>9s} | {'Dev MB':>7s} | {'RSS MB':>7s}")
    print("-" * 100)
    total_ms = 0.0
    for r in results:
        total_ms += r["median_ms"]
        print(
            f"{r['stage']:<44s} | {r['median_ms']:10.2f} | {r['min_ms']:9.2f} | "
            f"{r['mparams_per_sec']:9.2f} | {r['peak_dev_mb']:7.1f} | {r['peak_rss_mb']:7.1f}"
        )
    print("-" * 100)
    print(f"{'SUM OF STAGES':<44s} | {total_ms:10.2f} ms")

    return {
        "device": str(dev),
        "device_name": dev_name,
        "torch_version": torch.__version__,
        "iters": iters,
        "warmup": warmup,
        "total_median_ms": round(total_ms, 2),
        "stages": results,
    }


def _print_comparison(before: Dict[str, Any], after: Dict[str, Any]) -> None:
    bmap = {s["stage"]: s for s in before["stages"]}
    print(f"\n=== BEFORE vs AFTER ({after['device_name']}) ===")
    print(f"{'Stage':<44s} | {'Before ms':>10s} | {'After ms':>10s} | {'Speedup':>8s}")
    print("-" * 82)
    for s in after["stages"]:
        b = bmap.get(s["stage"])
        if b:
            sp = b["median_ms"] / max(s["median_ms"], 1e-6)
            print(f"{s['stage']:<44s} | {b['median_ms']:10.2f} | {s['median_ms']:10.2f} | {sp:7.2f}x")
    tot_sp = before["total_median_ms"] / max(after["total_median_ms"], 1e-6)
    print("-" * 82)
    print(f"{'TOTAL':<44s} | {before['total_median_ms']:10.2f} | {after['total_median_ms']:10.2f} | {tot_sp:7.2f}x")


def main() -> int:
    ap = argparse.ArgumentParser(description="Frank quantization speed micro-profiler")
    ap.add_argument("--device", default="auto", help="auto|xpu|cuda|cpu")
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--io-dir", default=None, help="Directory for StreamingFRK1Writer I/O benchmark")
    ap.add_argument("--save-json", default=None)
    ap.add_argument("--compare", default=None, help="Path to BEFORE json to print speedup table")
    ns = ap.parse_args()

    dev = _resolve_dev(ns.device)
    report = run_benchmark(
        dev,
        iters=ns.iters,
        warmup=ns.warmup,
        io_dir=Path(ns.io_dir) if ns.io_dir else None,
        quick=ns.quick,
    )
    if ns.save_json:
        p = Path(ns.save_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark JSON to {p}")
    if ns.compare:
        before = json.loads(Path(ns.compare).read_text(encoding="utf-8"))
        _print_comparison(before, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
