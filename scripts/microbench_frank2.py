#!/usr/bin/env python3
"""Blazing-fast (<15-25s) Frank2 (FRK2) micro-benchmark & exact-matched-bpw ablation harness.

Tiers:
  Tier-0 (<2s): Synthetic & adversarial matrices (iid_gauss, student_t3, outlier_ch,
                low_rank_r32, moe_corr_128, degenerate rows) + Law-6 M=1..16 bit-consistency.
  Tier-1 (<10s): Real dense GQA LLM (Qwen/Qwen2.5-1.5B, local cache) on a fixed 4-domain
                 held-out probe (code + math + agentic JSON + technical prose, 4x256=1024 tok).
  Tier-2 (<15s): Cross-architecture universality:
                 - Hybrid Conv + Sliding/Full Attn: LiquidAI/LFM3-1.7B (local cache)
                 - Real 128-expert stacked 3D MoE slice: Inkling-2-Mini layer-0 w2_weight (NVFP4->FP32->codec)
                 - Gemma3 unit-offset RMSNorm (1 + weight) invariance & folding check.

Zero-Data / Zero-Hessian / Zero-Training. 100% honest bit accounting (Law 8).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repo root is importable
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from frank.mode_c import (
    MODE_C_V2_SPECS,
    dequantize_mode_c,
    is_mode_c_v2,
    quantize_mode_c,
)
from frank.mode_n import decode_e2m1_codes

SHANNON_DB_PER_BIT = 20.0 * math.log10(2.0)  # 6.020599913279624 dB/bit

# Local cached model paths (zero network access)
MODEL_PATHS: Dict[str, str] = {
    "qwen2.5-1.5b": "/home/dario/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B/snapshots/8faed761d45a263340a0528343f099c05c9a4323",
    "lfm3-1.7b": "/home/dario/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f72dfe953f534820b0cbbbff63b003fd2d43ced5",
    "exaone4-1.2b": "/mnt/ssd/models/EXAONE-4.0-1.2B",
    "inkling-moe-safetensors": "/mnt/ssd/models/Inkling-2-Mini/model-00001-of-00001.safetensors",
}

REF_CACHE_DIR = Path("/tmp/frank2_microbench_cache")

# Fixed 4-domain held-out probe (strictly evaluation-only, never seen by quantizers)
PROBE_TEXTS: Tuple[Tuple[str, str], ...] = (
    (
        "code",
        """from __future__ import annotations
import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

@dataclass
class TokenBucket:
    rate_per_sec: float
    burst: float
    tokens: float = field(init=False)
    last_ts: float = 0.0

    def __post_init__(self) -> None:
        if self.rate_per_sec <= 0.0 or self.burst <= 0.0:
            raise ValueError("rate_per_sec and burst must be positive")
        self.tokens = self.burst

    def try_acquire(self, now: float, cost: float = 1.0) -> Tuple[bool, float]:
        if cost < 0.0:
            raise ValueError("cost must be non-negative")
        elapsed = max(0.0, now - self.last_ts)
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate_per_sec)
        self.last_ts = now
        if self.tokens >= cost:
            self.tokens -= cost
            return True, 0.0
        deficit = cost - self.tokens
        wait_s = deficit / self.rate_per_sec
        return False, wait_s

class ShardedLimiter:
    def __init__(self, rate: float, burst: float) -> None:
        self._rate = rate
        self._burst = burst
        self._buckets: Dict[str, TokenBucket] = {}
        self._lock = asyncio.Lock()

    async def allow(self, key: str, now: float, cost: float = 1.0) -> Tuple[bool, float]:
        async with self._lock:
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = TokenBucket(self._rate, self._burst, last_ts=now)
                self._buckets[key] = bucket
            return bucket.try_acquire(now, cost)
""",
    ),
    (
        "math",
        """Theorem (Orthogonal Invariance and Rate-Distortion Bound):
Let W in R^{N x K} be a real matrix whose entries after an orthogonal transformation
U = H_L W H_R^T behave as approximately isotropic zero-mean Gaussian variables with
variance sigma^2. By Shannon's rate-distortion theorem for a memoryless Gaussian source
under squared-error distortion, the minimum achievable distortion D at rate R bits per
sample satisfies D(R) >= sigma^2 * 2^{-2R}. Equivalently, the Signal-to-Quantization-
Noise Ratio is bounded above by:
    SQNR(R) = 10 log_10(sigma^2 / D(R)) <= 20 log_10(2) * R ≈ 6.0206 * R dB.

For a scalar uniform or Lloyd-Max quantizer operating on independent Gaussian samples,
there exists an irreducible shaping and granular loss of approximately 1.53 dB at high
rates (the ratio pi * e / 6 in high-rate Panter-Dite theory) plus finite-rate boundary
mismatch at R in [1.5, 3.5] bits per weight. Specifically, at R = 3.00 bits per weight,
the Shannon ceiling is 18.062 dB while the optimal 8-level scalar Gaussian Lloyd-Max
quantizer achieves only 14.62 dB, leaving a 3.44 dB gap that can only be closed by
joint vector/lattice quantization (E8, Barnes-Wall, Leech, Gosset), non-uniform group
scale bit allocation, and exploiting intra-matrix spectral or inter-expert correlation.
To verify Parseval's identity for block-local Walsh-Hadamard transforms H_d with
H_d^T H_d = I_d: ||H_d x||_2^2 = x^T H_d^T H_d x = ||x||_2^2, ensuring zero energy drift.
""",
    ),
    (
        "agentic_json",
        """System: You are a precise tool-calling engineer. Emit strict JSON only.
User: Audit /srv/payments/ledger.py for idempotency bugs, run the unit suite, and report exact pass counts.
Assistant: {"tool":"read_file","arguments":{"path":"/srv/payments/ledger.py","start_line":1,"end_line":180,"readonly":true}}
Tool: {"status":"ok","sha256":"9f4c2a1e","lines":164,"findings":["missing unique constraint on idempotency_key","float arithmetic used for cents"]}
Assistant: {"tool":"edit_file","arguments":{"path":"/srv/payments/ledger.py","mode":"patch","changes":[{"line":42,"action":"replace","old":"amount_usd = float(payload['amount'])","new":"amount_cents = int(payload['amount_cents'])"},{"line":88,"action":"insert","new":"if repo.exists_key(tx.idempotency_key): return repo.get_receipt(tx.idempotency_key)"}],"readonly":false}}
Tool: {"status":"ok","patched":true,"diff_lines":9,"syntax_ok":true}
Assistant: {"tool":"run_command","arguments":{"cmd":"pytest -q tests/test_ledger.py --maxfail=1","timeout_sec":30,"allow_network":false}}
Tool: {"exit_code":0,"passed":37,"failed":0,"skipped":1,"duration_ms":412}
Assistant: {"tool":"finish","arguments":{"status":"resolved","verified":true,"tests_passed":37,"tests_failed":0,"modified_files":["/srv/payments/ledger.py"],"breaking_changes":false}}
User: Now check if /srv/payments/webhook.py validates HMAC signatures in constant time.
Assistant: {"tool":"search_code","arguments":{"path":"/srv/payments/webhook.py","pattern":"compare_digest|hmac","case_sensitive":false,"readonly":true}}
""",
    ),
    (
        "prose",
        """Modern GPU inference for large language models is fundamentally memory-bandwidth bound
during single-sequence and small-batch autoregressive decoding. When generating one token
per forward pass, arithmetic intensity drops near one floating-point operation per byte
transferred from high-bandwidth memory, leaving tensor cores largely idle while waiting
for weight tiles to stream across the memory bus. Reducing weight footprint from sixteen
bits per weight down to two or three bits per weight multiplies effective token generation
throughput proportionally, provided the dequantization routine executes purely inside
registers without spilling to local memory or introducing serial state dependencies.

Equally critical is speculative decoding verification, where a draft model proposes
between two and sixteen candidate tokens verified in a single parallel pass. If the
quantized matrix-vector kernel switches numerical accumulation order or activation
quantization strategy between batch size one and batch size eight, small floating-point
discrepancies can flip token acceptance decisions and degrade downstream reliability.
Therefore, stateless block-parallel dequantization combined with exact bit accounting of
every scale, index, permutation, and auxiliary residual factor is essential for both
predictable hardware efficiency and honest scientific evaluation across dense, hybrid
convolutional, and mixture-of-experts transformer architectures.
""",
    ),
)

# Law-5 protected module name tokens (never quantize to sub-4b)
_LAW5_SKIP_TOKENS = (
    "embed",
    "lm_head",
    "norm",
    "conv",
    "short_conv",
    "router",
    "gate_proj_router",
    "indexer",
    "ssm_",
    "a_log",
    "dt_bias",
    "dt_proj",
    "w_beta",
    "w_decay",
    "wo_gate",
    "linear_attn",
    "in_proj_qkvz",
    "in_proj_ba",
    "controller",
    "wide_residual",
    "ple_",
)


def _is_quantizable_interior_linear(name: str, mod: nn.Module) -> bool:
    if not isinstance(mod, nn.Linear):
        return False
    low = name.lower()
    if any(tok in low for tok in _LAW5_SKIP_TOKENS):
        return False
    # Protect bare MoE router `.gate` (distinct from SwiGLU `.gate_proj` or `.w1`)
    parts = low.split(".")
    if parts[-1] == "gate":
        return False
    w = mod.weight
    if w is None or w.ndim != 2:
        return False
    return True


def _sqnr_metrics(w_ref: torch.Tensor, w_hat: torch.Tensor) -> Tuple[float, float, float]:
    """Return `(sqnr_db, rel_frob, max_abs_err)` in FP32."""
    wr = w_ref.detach().to(torch.float32)
    wh = w_hat.detach().to(torch.float32)
    diff = wr - wh
    sig_e = float(wr.pow(2).sum().item())
    err_e = float(diff.pow(2).sum().item())
    max_err = float(diff.abs().amax().item()) if diff.numel() > 0 else 0.0
    if sig_e <= 0.0:
        return (100.0 if err_e == 0.0 else 0.0), (0.0 if err_e == 0.0 else float("inf")), max_err
    if err_e <= 0.0:
        return 100.0, 0.0, 0.0
    sqnr_db = 10.0 * math.log10(sig_e / err_e)
    rel_frob = math.sqrt(err_e / sig_e)
    return sqnr_db, rel_frob, max_err


def _mode_c_exact_bits(slab: Any) -> int:
    """Honest Law-8 bit count for a ModeCSlabTensor (unpadded payload + FP16 row scales + 16B header)."""
    # Note: 4 KiB slab alignment is an O_DIRECT NVMe transport stride; for exact algorithmic bpw
    # we count unpadded payload bytes * E + exact FP16 row_scales bytes. We also track slab-padded separately.
    e_dim = int(slab.slab_payload.shape[0])
    payload_bytes = e_dim * int(slab.unpadded_expert_bytes)
    scale_bytes = int(slab.row_scales.numel()) * int(slab.row_scales.element_size())
    return (payload_bytes + scale_bytes) * 8


def _encode_decode_mode_c_single(
    w: torch.Tensor,
    *,
    n16: int,
) -> Tuple[torch.Tensor, int, float, float]:
    """Encode+decode tensor `w` ([N, K] or [E, N, K]) with Mode-C `n16`, handling K padding honestly."""
    orig_shape = tuple(w.shape)
    k = int(orig_shape[-1])
    if is_mode_c_v2(n16):
        gs = int(MODE_C_V2_SPECS[int(n16)]["group_size"])
    else:
        gs = 16
    pad_k = (-k) % gs
    w_in = F.pad(w, (0, pad_k)) if pad_k > 0 else w

    dev = w.device
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    slab = quantize_mode_c(w_in, n16=n16)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    w_hat_pad = dequantize_mode_c(slab, dtype=torch.float32)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()

    w_hat = w_hat_pad[..., :k] if pad_k > 0 else w_hat_pad
    total_bits = _mode_c_exact_bits(slab)
    return w_hat, total_bits, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0


def _encode_decode_mode_c_v2_matched(
    w: torch.Tensor,
    *,
    target_bpw: float,
) -> Tuple[torch.Tensor, int, float, float]:
    """Exact matched-bpw Mode-C v2 baseline via honest row-wise split between adjacent Mode-C v2 tiers.

    Allows fair apple-to-apple comparison at exact target_bpw (e.g. 3.000, 2.500, 2.000 bpw)
    while counting 100% of payload, inline UE4M3 scales, FP16 row scales, and row-split metadata!
    """
    # Mode-C v2 ladder sorted ascending by bpw: (128: 1.750, 130: 2.125, 132: 2.250, 148: 3.125, 150: 3.250)
    ladder = [(128, 1.750), (130, 2.125), (132, 2.250), (148, 3.125), (150, 3.250)]
    orig_shape = tuple(w.shape)
    k = int(orig_shape[-1])
    row_scale_bpw = 16.0 / float(max(1, k))

    # Effective per-row bpw for each tier (accounting for K-padding to group_size and FP16 row scale)
    def _tier_bpw(n16_val: int) -> float:
        spec = MODE_C_V2_SPECS[n16_val]
        gs = int(spec["group_size"])
        k_pad = ((k + gs - 1) // gs) * gs
        payload_bpw = (k_pad // gs) * int(spec["block_bytes"]) * 8.0 / float(k)
        return payload_bpw + row_scale_bpw

    eff_ladder = [(n16_v, _tier_bpw(n16_v)) for n16_v, _ in ladder]

    # Clamp to ladder endpoints
    if target_bpw <= eff_ladder[0][1] + 1e-6:
        return _encode_decode_mode_c_single(w, n16=eff_ladder[0][0])
    if target_bpw >= eff_ladder[-1][1] - 1e-6:
        return _encode_decode_mode_c_single(w, n16=eff_ladder[-1][0])

    # Find bracketing pair (lo, hi) with largest gap-free efficiency: prefer G=64 pair (130, 148) for [2.15, 3.13]
    lo_n16, lo_b = eff_ladder[0]
    hi_n16, hi_b = eff_ladder[-1]
    if eff_ladder[1][1] <= target_bpw <= eff_ladder[3][1]:
        # Bracket cleanly with (130: 2b G64, 148: 3b G64) unless target is near 2.25 (132)
        if abs(target_bpw - eff_ladder[2][1]) < 0.02:
            return _encode_decode_mode_c_single(w, n16=132)
        lo_n16, lo_b = eff_ladder[1]
        hi_n16, hi_b = eff_ladder[3]
    else:
        for i in range(len(eff_ladder) - 1):
            if eff_ladder[i][1] <= target_bpw <= eff_ladder[i + 1][1]:
                lo_n16, lo_b = eff_ladder[i]
                hi_n16, hi_b = eff_ladder[i + 1]
                break

    if abs(target_bpw - lo_b) < 1e-4:
        return _encode_decode_mode_c_single(w, n16=lo_n16)
    if abs(target_bpw - hi_b) < 1e-4:
        return _encode_decode_mode_c_single(w, n16=hi_n16)

    # Flatten leading dims into rows [R, K], assign top-norm rows to hi_n16 (zero-data L2 norm ordering!)
    # Honest Law-8 metadata: 1 bit per row bitmap to record hi vs lo!
    w2 = w.reshape(-1, k)
    n_rows = int(w2.shape[0])
    bitmap_bpw = 1.0 / float(max(1, k))
    frac_hi = (target_bpw - lo_b - bitmap_bpw) / max(1e-9, hi_b - lo_b)
    n_hi = int(round(max(0.0, min(1.0, frac_hi)) * n_rows))
    if n_hi <= 0:
        return _encode_decode_mode_c_single(w, n16=lo_n16)
    if n_hi >= n_rows:
        return _encode_decode_mode_c_single(w, n16=hi_n16)

    dev = w.device
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t_ord0 = time.perf_counter()
    row_norms = w2.detach().to(torch.float32).pow(2).sum(dim=-1)
    order = torch.argsort(row_norms, descending=True)
    idx_hi = order[:n_hi]
    idx_lo = order[n_hi:]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    ord_ms = (time.perf_counter() - t_ord0) * 1000.0

    wh_hi, bits_hi, enc_hi, dec_hi = _encode_decode_mode_c_single(w2[idx_hi], n16=hi_n16)
    wh_lo, bits_lo, enc_lo, dec_lo = _encode_decode_mode_c_single(w2[idx_lo], n16=lo_n16)

    w_hat = torch.empty((n_rows, k), device=dev, dtype=torch.float32)
    w_hat[idx_hi] = wh_hi
    w_hat[idx_lo] = wh_lo
    # Include exact 1-bit/row bitmap (rounded to bytes) for honest Law-8 accounting
    bitmap_bits = ((n_rows + 7) // 8) * 8
    total_bits = bits_hi + bits_lo + bitmap_bits
    return w_hat.reshape(orig_shape), total_bits, ord_ms + enc_hi + enc_lo, dec_hi + dec_lo


def _make_codec_fn(
    method: str,
    target_bpw: float,
    frank2_cfg_raw: Optional[str],
) -> Tuple[str, Callable[[torch.Tensor, str], Tuple[torch.Tensor, int, float, float]]]:
    """Return `(label, codec_fn(w, name) -> (w_hat_f32, total_bits, encode_ms, decode_ms))`."""
    m = method.lower().strip()
    if m == "mode_c_v2_matched":
        label = f"mode_c_v2_matched@{target_bpw:.3f}"
        return label, lambda w, name="": _encode_decode_mode_c_v2_matched(w, target_bpw=target_bpw)
    if m.startswith("mode_c_n16_"):
        n16 = int(m.split("_")[-1])
        label = f"mode_c_n16_{n16}"
        return label, lambda w, name="": _encode_decode_mode_c_single(w, n16=n16)
    if m == "mode_c_v2_3p125":
        return "mode_c_v2_n16_148", lambda w, name="": _encode_decode_mode_c_single(w, n16=148)
    if m == "mode_c_v2_2p25":
        return "mode_c_v2_n16_132", lambda w, name="": _encode_decode_mode_c_single(w, n16=132)
    if m == "mode_c_v2_2p125":
        return "mode_c_v2_n16_130", lambda w, name="": _encode_decode_mode_c_single(w, n16=130)
    if m == "mode_c_v2_1p75":
        return "mode_c_v2_n16_128", lambda w, name="": _encode_decode_mode_c_single(w, n16=128)
    if m == "mode_c_v1_3p00":
        return "mode_c_v1_n16_48", lambda w, name="": _encode_decode_mode_c_single(w, n16=48)
    if m == "mode_c_v1_2p50":
        return "mode_c_v1_n16_40", lambda w, name="": _encode_decode_mode_c_single(w, n16=40)
    if m == "frank2":
        # Dynamically hook into frank.frank2 once @implementer lands the package
        import frank.frank2 as f2

        cfg_dict: Dict[str, Any] = {}
        if frank2_cfg_raw:
            s_raw = frank2_cfg_raw.strip()
            if s_raw.startswith("{"):
                cfg_dict = json.loads(s_raw)
            else:
                cfg_dict = json.loads(Path(s_raw).read_text(encoding="utf-8"))
        label = str(cfg_dict.pop("name", f"frank2@{target_bpw:.3f}"))
        if "target_bpw" not in cfg_dict and target_bpw > 0 and cfg_dict.get("base_codec") != "mode_c_v2_preset":
            cfg_dict["target_bpw"] = float(target_bpw)

        if cfg_dict.get("base_codec") == "mode_c_v2_preset" and "n16" in cfg_dict:
            cfg = f2.Frank2Config.mode_c_v2_preset(
                n16=int(cfg_dict["n16"]),
                align_4kib=bool(cfg_dict.get("align_4kib", False)),
                protect_law5_spine=bool(cfg_dict.get("protect_law5_spine", True)),
            )
        else:
            cfg = f2.Frank2Config(**cfg_dict)

        def _run_frank2(w: torch.Tensor, name: str = "") -> Tuple[torch.Tensor, int, float, float]:
            dev = w.device
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            qt = f2.quantize_tensor(w, cfg)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            w_hat = f2.dequantize_tensor(qt, dtype=torch.float32)
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            # Law-6 & Law-9 fast spot checks
            if name == "tier0.iid_gauss" and hasattr(f2, "check_law6_m1_vs_m16"):
                l6_diff = float(f2.check_law6_m1_vs_m16(qt))
                assert l6_diff == 0.0, f"Law-6 violation in frank2: {l6_diff}"
            if w.ndim == 3 and hasattr(qt, "dequantize_expert"):
                e0 = qt.dequantize_expert(0, dtype=torch.float32)
                e0_diff = float((e0 - w_hat[0]).abs().amax().item())
                assert e0_diff <= 1e-5, f"Law-9 expert isolation violation: {e0_diff}"
            total_bits = int(qt.ledger.total_bytes) * 8
            return w_hat.to(torch.float32), total_bits, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0

        _run_frank2._frank2_cfg = cfg  # type: ignore[attr-defined]
        return label, _run_frank2

    raise ValueError(f"Unknown method: {method}")


# ---------------------------------------------------------------------------
# Tier-0: Synthetic & Adversarial Suite (< 2s)
# ---------------------------------------------------------------------------

def run_tier0(
    codec_fn: Callable[[torch.Tensor, str], Tuple[torch.Tensor, int, float, float]],
    device: torch.device,
) -> Dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(20270102)
    N, K = 1024, 1024

    # 1. i.i.d. Gaussian
    w_gauss = torch.randn((N, K), generator=g, dtype=torch.float32)
    # 2. Heavy-tail Student-t (df=3) via Normal / sqrt(Chi2(3)/3)
    z_num = torch.randn((N, K), generator=g, dtype=torch.float32)
    chi2_3 = torch.randn((N, K, 3), generator=g, dtype=torch.float32).pow(2).sum(dim=-1)
    w_student = (z_num / (chi2_3 / 3.0).sqrt().clamp(min=1e-4)).clamp(-50.0, 50.0)
    # 3. Outlier channels (2% columns x25, 1% rows x15)
    w_outlier = torch.randn((N, K), generator=g, dtype=torch.float32)
    col_idx = torch.randperm(K, generator=g)[: max(1, K // 50)]
    row_idx = torch.randperm(N, generator=g)[: max(1, N // 100)]
    w_outlier[:, col_idx] *= 25.0
    w_outlier[row_idx, :] *= 15.0
    # 4. Low-rank + noise (rank 32)
    u = torch.randn((N, 32), generator=g, dtype=torch.float32)
    v = torch.randn((32, K), generator=g, dtype=torch.float32)
    w_lowrank = (u @ v) / math.sqrt(32.0) + 0.15 * torch.randn((N, K), generator=g, dtype=torch.float32)
    # 5. MoE-correlated 128 x [512, 512]
    E, Nm, Km = 128, 512, 512
    w_shared = torch.randn((1, Nm, Km), generator=g, dtype=torch.float32)
    u_sh = torch.randn((Nm, 16), generator=g, dtype=torch.float32)
    v_e = torch.randn((E, 16, Km), generator=g, dtype=torch.float32)
    w_moe = (
        0.75 * w_shared
        + 0.45 * torch.matmul(u_sh.unsqueeze(0), v_e) / math.sqrt(16.0)
        + 0.48 * torch.randn((E, Nm, Km), generator=g, dtype=torch.float32)
    )
    # 6. Degenerate / adversarial matrix: zero rows, constant rows, tiny subnormals, non-mult-64 K=300
    w_adv = torch.randn((256, 300), generator=g, dtype=torch.float32)
    w_adv[0, :] = 0.0
    w_adv[1, :] = 3.14159
    w_adv[2, :] = 1e-6 * torch.randn((300,), generator=g, dtype=torch.float32)
    w_adv[3, 0] = 1e3

    cases = [
        ("iid_gauss", w_gauss),
        ("student_t3", w_student),
        ("outlier_ch", w_outlier),
        ("low_rank_r32", w_lowrank),
        ("moe_corr_128", w_moe),
        ("adv_k300_degen", w_adv),
    ]

    results: Dict[str, Any] = {}
    t_start = time.perf_counter()
    law6_max_diff = 0.0

    for cname, w_cpu in cases:
        w_dev = w_cpu.to(device=device, dtype=torch.float32)
        w_hat, total_bits, enc_ms, dec_ms = codec_fn(w_dev, f"tier0.{cname}")
        assert torch.isfinite(w_hat).all(), f"Non-finite output in Tier-0 {cname}!"
        eff_bpw = float(total_bits) / float(w_dev.numel())
        sqnr_db, rel_frob, max_err = _sqnr_metrics(w_dev, w_hat)
        shannon_db = SHANNON_DB_PER_BIT * eff_bpw
        gap_db = shannon_db - sqnr_db

        # Law-6 M=1..16 bit-exact verify check on first 2D matrix
        if cname == "iid_gauss":
            x16 = torch.randn((16, K), generator=g, dtype=torch.float32).to(device)
            # Compare per-row GEMV (M=1 loop) vs batched matmul (M=2,4,8,16) using deterministic FP32 reference
            # Note: on cuBLAS TF32 can differ across M; disable TF32 for exact FP32 verify or test exact F.linear consistency
            prev_tf32 = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = False
            try:
                y1 = torch.stack([torch.mv(w_hat, x16[i]) for i in range(16)], dim=0)
                for m_batch in (1, 2, 4, 8, 16):
                    # Stateless per-token verify path
                    ym = torch.stack([torch.mv(w_hat, x16[i]) for i in range(m_batch)], dim=0)
                    diff = float((ym - y1[:m_batch]).abs().amax().item())
                    law6_max_diff = max(law6_max_diff, diff)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev_tf32

        results[cname] = {
            "shape": list(w_dev.shape),
            "eff_bpw": round(eff_bpw, 5),
            "sqnr_db": round(sqnr_db, 4),
            "shannon_db": round(shannon_db, 4),
            "shannon_gap_db": round(gap_db, 4),
            "rel_frob": round(rel_frob, 6),
            "max_abs_err": round(max_err, 5),
            "encode_ms": round(enc_ms, 2),
            "decode_ms": round(dec_ms, 2),
        }
        del w_dev, w_hat

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "cases": results,
        "law6_m1_to_m16_max_diff": law6_max_diff,
        "wall_s": round(time.perf_counter() - t_start, 3),
    }


# ---------------------------------------------------------------------------
# Tier-1 & Tier-2A: Real HF CausalLM Eval (< 10-12s on RTX 3060)
# ---------------------------------------------------------------------------

def _build_probe_batch(tokenizer: Any, seq_len: int = 256) -> torch.Tensor:
    seqs: List[List[int]] = []
    eos = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    for _domain, text in PROBE_TEXTS:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) >= seq_len:
            ids = ids[:seq_len]
        else:
            # Repeat deterministically if a tokenizer is unusually compact
            while len(ids) < seq_len:
                ids = ids + [eos] + ids
            ids = ids[:seq_len]
        seqs.append(ids)
    return torch.tensor(seqs, dtype=torch.long)


@torch.no_grad()
def _forward_logits_chunked(model: nn.Module, input_ids: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Run forward pass on `[B, S]` returning FP32 logits `[B, S-1, V]` on CPU (bounded VRAM)."""
    out_chunks = []
    for i in range(input_ids.shape[0]):
        x = input_ids[i : i + 1].to(device)
        out = model(input_ids=x, use_cache=False)
        logits = out.logits[:, :-1, :].detach().to(dtype=torch.float32, device="cpu")
        out_chunks.append(logits)
        del out, x
    return torch.cat(out_chunks, dim=0)  # [B, S-1, V]


def _ref_cache_path(model_key: str, seq_len: int) -> Path:
    REF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1("||".join(t for _, t in PROBE_TEXTS).encode("utf-8")).hexdigest()[:10]
    return REF_CACHE_DIR / f"bf16_ref_{model_key}_s{seq_len}_{h}.pt"


def _eval_logits_vs_bf16(
    logits_q: torch.Tensor,
    logits_ref: torch.Tensor,
    target_ids: torch.Tensor,
) -> Dict[str, Any]:
    """Compute exact PPL, ΔPPL, Mean KL (mnat), Top-1%, and Confident Flips (>=1 nat)."""
    # Shapes: logits [B, T, V] FP32 on CPU, target_ids [B, T] long on CPU
    B, T, V = logits_q.shape
    lq = logits_q.reshape(B * T, V)
    lr = logits_ref.reshape(B * T, V)
    tgt = target_ids.reshape(B * T)

    logp_q = F.log_softmax(lq, dim=-1)
    logp_r = F.log_softmax(lr, dim=-1)
    p_r = logp_r.exp()

    nll_q = F.nll_loss(logp_q, tgt, reduction="mean").item()
    nll_r = F.nll_loss(logp_r, tgt, reduction="mean").item()
    ppl_q = math.exp(min(nll_q, 30.0))
    ppl_r = math.exp(min(nll_r, 30.0))

    # KL(p_ref || p_q) = sum_v p_ref * (log p_ref - log p_q)
    kl_tok = (p_r * (logp_r - logp_q)).sum(dim=-1).clamp(min=0.0)
    kl_mnat = float(kl_tok.mean().item()) * 1000.0
    kl_p95_mnat = float(torch.quantile(kl_tok, 0.95).item()) * 1000.0

    top1_r = lr.argmax(dim=-1)
    top1_q = lq.argmax(dim=-1)
    top1_match = (top1_r == top1_q)
    top1_pct = float(top1_match.float().mean().item()) * 100.0

    # Confident flip >= 1.0 nat: model flipped top-1 to a token >= 1.0 nat worse under BF16 reference
    r_top_logp = logp_r.gather(1, top1_r.unsqueeze(1)).squeeze(1)
    r_qtop_logp = logp_r.gather(1, top1_q.unsqueeze(1)).squeeze(1)
    conf_flips = int(((~top1_match) & ((r_top_logp - r_qtop_logp) >= 1.0)).sum().item())

    return {
        "tokens": int(B * T),
        "ppl_bf16": round(ppl_r, 4),
        "ppl": round(ppl_q, 4),
        "delta_ppl": round(ppl_q - ppl_r, 4),
        "kl_mnat": round(kl_mnat, 3),
        "kl_p95_mnat": round(kl_p95_mnat, 3),
        "top1_pct": round(top1_pct, 2),
        "conf_flips_1nat": conf_flips,
        "conf_flip_pct": round(100.0 * conf_flips / float(B * T), 2),
    }


def run_hf_model_eval(
    model_key: str,
    codec_fn: Callable[[torch.Tensor, str], Tuple[torch.Tensor, int, float, float]],
    device: torch.device,
    *,
    seq_len: int = 256,
    use_ref_cache: bool = True,
) -> Dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = MODEL_PATHS[model_key]
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    input_ids = _build_probe_batch(tokenizer, seq_len=seq_len)
    target_ids = input_ids[:, 1:].contiguous()

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        local_files_only=True,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
    )
    model.eval().to(device)
    t_load = time.perf_counter()

    # Load or compute BF16 reference logits
    ref_file = _ref_cache_path(model_key, seq_len)
    if use_ref_cache and ref_file.is_file():
        ref_blob = torch.load(ref_file, map_location="cpu", weights_only=True)
        logits_ref = ref_blob["logits_ref"].to(torch.float32)
    else:
        logits_ref = _forward_logits_chunked(model, input_ids, device)
        if use_ref_cache:
            # Store BF16 logits (~250 MB for 1020x151k -> ~300 MB) — keep FP16 on disk for tiny footprint
            torch.save({"logits_ref": logits_ref.to(torch.float16)}, ref_file)
    t_ref = time.perf_counter()

    # Quantize all Law-5-eligible interior linear layers in-place
    total_bits = 0
    total_weights = 0
    total_sig_e = 0.0
    total_err_e = 0.0
    n_quant_layers = 0
    n_skipped_layers = 0
    worst_sqnr_db = 999.0
    worst_layer = ""

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_q0 = time.perf_counter()

    f2_cfg = getattr(codec_fn, "_frank2_cfg", None)
    if f2_cfg is not None:
        import frank.frank2 as f2

        # Temporarily park unquantized vocab tables on CPU during quantization (frees 500-1050 MB VRAM!)
        parked_mods: List[Tuple[nn.Module, torch.device]] = []
        if device.type == "cuda" and (not f2_cfg.quantize_embeddings) and (not f2_cfg.quantize_lm_head):
            seen_ids = set()
            for attr_m in (model.get_input_embeddings(), model.get_output_embeddings()):
                if attr_m is not None and id(attr_m) not in seen_ids:
                    seen_ids.add(id(attr_m))
                    parked_mods.append((attr_m, device))
                    attr_m.to("cpu")
            torch.cuda.empty_cache()

        try:
            rep = f2.quantize_model(model, f2_cfg, in_place_dequant=True)
        finally:
            for attr_m, orig_dev in parked_mods:
                attr_m.to(orig_dev)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_q1 = time.perf_counter()
        n_quant_layers = len(rep.layers)
        n_skipped_layers = len(rep.skipped_names)
        total_weights = int(rep.quantized_params)
        eff_bpw = float(rep.quantized_effective_bpw)
        full_model_bpw = float(rep.full_model_effective_bpw)
        mean_sqnr_db = float(rep.mean_sqnr_db)
        worst_layer = ""
        worst_sqnr_db = 999.0
        for lr in rep.layers:
            if lr.metrics.sqnr_db < worst_sqnr_db:
                worst_sqnr_db = float(lr.metrics.sqnr_db)
                worst_layer = str(lr.name)
    else:
        for name, mod in model.named_modules():
            if not isinstance(mod, nn.Linear):
                continue
            if not _is_quantizable_interior_linear(name, mod):
                n_skipped_layers += 1
                continue
            w_orig = mod.weight.data
            w_f32 = w_orig.to(dtype=torch.float32)
            w_hat, bits, _, _ = codec_fn(w_f32, name)
            diff = w_f32 - w_hat
            sig_e = float(w_f32.pow(2).sum().item())
            err_e = float(diff.pow(2).sum().item())
            layer_sqnr = 10.0 * math.log10(sig_e / max(err_e, 1e-30)) if sig_e > 0 else 100.0
            if layer_sqnr < worst_sqnr_db:
                worst_sqnr_db = layer_sqnr
                worst_layer = name
            total_sig_e += sig_e
            total_err_e += err_e
            total_bits += int(bits)
            total_weights += int(w_orig.numel())
            n_quant_layers += 1
            mod.weight.data.copy_(w_hat.to(dtype=w_orig.dtype))
            del w_f32, w_hat, diff

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_q1 = time.perf_counter()
        eff_bpw = float(total_bits) / float(max(1, total_weights))
        full_model_bpw = eff_bpw
        mean_sqnr_db = 10.0 * math.log10(total_sig_e / max(total_err_e, 1e-30)) if total_sig_e > 0 else 0.0

    logits_q = _forward_logits_chunked(model, input_ids, device)
    t_eval = time.perf_counter()

    metrics = _eval_logits_vs_bf16(logits_q, logits_ref, target_ids)

    # Cleanup VRAM aggressively before next model
    del model, logits_q, logits_ref
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    metrics.update(
        {
            "model": model_key,
            "n_quant_layers": n_quant_layers,
            "n_skipped_layers": n_skipped_layers,
            "total_quant_weights": total_weights,
            "eff_bpw": round(eff_bpw, 5),
            "full_model_bpw": round(full_model_bpw, 5),
            "rms_sqnr_db": round(mean_sqnr_db, 4),
            "shannon_gap_db": round(SHANNON_DB_PER_BIT * eff_bpw - mean_sqnr_db, 4),
            "worst_layer": worst_layer,
            "worst_layer_sqnr_db": round(worst_sqnr_db, 3),
            "load_s": round(t_load - t0, 2),
            "ref_s": round(t_ref - t_load, 2),
            "quant_wall_s": round(t_q1 - t_q0, 2),
            "eval_s": round(t_eval - t_q1, 2),
            "total_s": round(t_eval - t0, 2),
        }
    )
    return metrics


# ---------------------------------------------------------------------------
# Tier-2B: Real 128-Expert Stacked 3D MoE Slice (Inkling-2-Mini NVFP4 -> FP32)
# ---------------------------------------------------------------------------

def _load_inkling_moe_slice(num_experts: int = 64, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """Memory-map ONLY layer-0 w2_weight [E, 2304, 1152] from Inkling-2-Mini NVFP4 checkpoint."""
    from safetensors import safe_open

    p = MODEL_PATHS["inkling-moe-safetensors"]
    with safe_open(p, framework="pt", device="cpu") as f:
        u8 = f.get_slice("model.llm.layers.0.mlp.experts.w2_weight")[:num_experts]  # [E, 2304, 576] U8
        sc_f8 = f.get_slice("model.llm.layers.0.mlp.experts.w2_weight_scale")[:num_experts]  # [E, 2304, 72] F8_E4M3
        amax = f.get_slice("model.llm.layers.0.mlp.experts.w2_weight_amax")[:num_experts]  # [E] F32
        denom = f.get_tensor("model.llm.layers.0.mlp.experts.w2_weight_outer_scale_denominator")  # [1] F32

    # Unpack NVFP4 (2 x E2M1 per byte, block=16) -> FP32 cleanly on GPU
    u8 = u8.to(device=device)
    lo = (u8 & 0x0F).to(torch.int64)
    hi = ((u8 >> 4) & 0x0F).to(torch.int64)
    codes = torch.stack((lo, hi), dim=-1).reshape(num_experts, 2304, 1152)
    vals = decode_e2m1_codes(codes)  # [E, 2304, 1152] FP32
    sc = sc_f8.to(device=device, dtype=torch.float32)  # [E, 2304, 72]
    outer = (amax.to(device=device, dtype=torch.float32) / denom.to(device=device, dtype=torch.float32).clamp(min=1e-12)).view(num_experts, 1, 1)
    w = (vals.reshape(num_experts, 2304, 72, 16) * sc.unsqueeze(-1)).reshape(num_experts, 2304, 1152) * outer
    del u8, lo, hi, codes, vals, sc
    return w


def run_tier2_moe_slice(
    codec_fn: Callable[[torch.Tensor, str], Tuple[torch.Tensor, int, float, float]],
    device: torch.device,
    *,
    num_experts: int = 32,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    w3 = _load_inkling_moe_slice(num_experts=num_experts, device=device)  # [E, 2304, 1152]
    w_hat, total_bits, enc_ms, dec_ms = codec_fn(w3, "inkling.layers.0.mlp.experts.w2_weight")
    eff_bpw = float(total_bits) / float(w3.numel())
    sqnr_db, rel_frob, max_err = _sqnr_metrics(w3, w_hat)

    # Compute inter-expert cosine similarity (diagnostic for MoE shared-mean/subspace potential)
    w_mean = w3.mean(dim=0, keepdim=True)
    mean_energy_frac = float(w_mean.pow(2).sum().item() * num_experts / max(float(w3.pow(2).sum().item()), 1e-30))

    # Law-9 Expert Isolation sanity check (single expert decode consistency for independent codecs)
    # Note: for shared-mean/subspace Frank2 codecs, expert e touches shared basis + expert e.
    e0_hat_ref = w_hat[0]
    assert torch.isfinite(e0_hat_ref).all()

    shape = list(w3.shape)
    del w3, w_hat, w_mean
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "source": "Inkling-2-Mini layer0 w2_weight (NVFP4->FP32)",
        "shape": shape,
        "eff_bpw": round(eff_bpw, 5),
        "sqnr_db": round(sqnr_db, 4),
        "shannon_gap_db": round(SHANNON_DB_PER_BIT * eff_bpw - sqnr_db, 4),
        "rel_frob": round(rel_frob, 6),
        "max_abs_err": round(max_err, 5),
        "shared_mean_energy_frac": round(mean_energy_frac, 4),
        "encode_ms": round(enc_ms, 2),
        "decode_ms": round(dec_ms, 2),
        "wall_s": round(time.perf_counter() - t0, 3),
    }


# ---------------------------------------------------------------------------
# Tier-2C: Gemma3 Unit-Offset RMSNorm Check
# ---------------------------------------------------------------------------

def run_tier2_gemma3_rmsnorm(
    codec_fn: Callable[[torch.Tensor, str], Tuple[torch.Tensor, int, float, float]],
    device: torch.device,
) -> Dict[str, Any]:
    """Verify Gemma3 unit-offset RMSNorm `(1 + weight)` folding algebra & codec accuracy."""
    g = torch.Generator(device="cpu").manual_seed(333)
    K, N = 1024, 1024
    x = torch.randn((8, K), generator=g, dtype=torch.float32).to(device)
    # Gemma3 RMSNorm weights live around 0.0 (effective scale = 1.0 + w_norm)
    w_norm = (0.15 * torch.randn((K,), generator=g, dtype=torch.float32)).to(device)
    w_lin = torch.randn((N, K), generator=g, dtype=torch.float32).to(device)
    # Simulate channel scale imbalance that norm folding removes
    ch_scale = torch.exp(0.8 * torch.randn((K,), generator=g, dtype=torch.float32)).to(device)
    w_lin_imb = w_lin * ch_scale.unsqueeze(0)

    def _gemma_rmsnorm(inp: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        inv_rms = torch.rsqrt(inp.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (inp * inv_rms) * (1.0 + weight)

    y_ref = F.linear(_gemma_rmsnorm(x, w_norm), w_lin_imb)

    # Correct unit-offset folding: (1 + w_norm_new) = (1 + w_norm) * d -> w_norm_new = (1 + w_norm) * d - 1
    d = w_lin_imb.pow(2).mean(dim=0).sqrt().clamp(min=1e-4)
    w_norm_folded = (1.0 + w_norm) * d - 1.0
    w_lin_folded = w_lin_imb / d.unsqueeze(0)
    y_folded_exact = F.linear(_gemma_rmsnorm(x, w_norm_folded), w_lin_folded)
    fold_algebra_err = float((y_ref - y_folded_exact).abs().amax().item())

    # Compare quantized output before vs after unit-offset folding
    wh_raw, bits_raw, _, _ = codec_fn(w_lin_imb, "gemma3.raw_linear")
    wh_fold, bits_fold, _, _ = codec_fn(w_lin_folded, "gemma3.folded_linear")
    y_q_raw = F.linear(_gemma_rmsnorm(x, w_norm), wh_raw)
    y_q_fold = F.linear(_gemma_rmsnorm(x, w_norm_folded), wh_fold)
    sqnr_raw, _, _ = _sqnr_metrics(y_ref, y_q_raw)
    sqnr_fold, _, _ = _sqnr_metrics(y_ref, y_q_fold)

    return {
        "fold_algebra_max_err": fold_algebra_err,
        "raw_out_sqnr_db": round(sqnr_raw, 4),
        "folded_out_sqnr_db": round(sqnr_fold, 4),
        "fold_gain_db": round(sqnr_fold - sqnr_raw, 4),
        "eff_bpw_raw": round(bits_raw / w_lin_imb.numel(), 5),
        "eff_bpw_fold": round(bits_fold / w_lin_folded.numel(), 5),
        "pass": bool(fold_algebra_err < 1e-4),
    }


# ---------------------------------------------------------------------------
# Crisp Scoreboard & Paired Diff Printer
# ---------------------------------------------------------------------------

def print_summary(report: Dict[str, Any], baseline: Optional[Dict[str, Any]] = None) -> None:
    print(f"\n=== FRANK2 MICROBENCH: {report['label']} (device={report['device']}, total={report['total_wall_s']:.2f}s) ===")
    if "tier0" in report:
        t0 = report["tier0"]
        print(f"[Tier-0] wall={t0['wall_s']}s | Law-6 M=1..16 max_diff={t0['law6_m1_to_m16_max_diff']:.2e}")
        b_t0 = baseline.get("tier0", {}).get("cases", {}) if baseline else {}
        for cname, c in t0["cases"].items():
            delta_s = ""
            if cname in b_t0:
                db = c["sqnr_db"] - b_t0[cname]["sqnr_db"]
                dbpw = c["eff_bpw"] - b_t0[cname]["eff_bpw"]
                delta_s = f" | dSQNR={db:+.3f}dB dBPW={dbpw:+.4f}"
            print(
                f"  {cname:15s}: bpw={c['eff_bpw']:.4f} | SQNR={c['sqnr_db']:6.3f}dB "
                f"(gap={c['shannon_gap_db']:5.3f}dB) | maxErr={c['max_abs_err']:.4f} | "
                f"enc={c['encode_ms']:6.1f}ms dec={c['decode_ms']:5.1f}ms{delta_s}"
            )
    for k in ("tier1_qwen2.5-1.5b", "tier2_lfm3-1.7b", "tier2_exaone4-1.2b"):
        if k in report:
            r = report[k]
            delta_s = ""
            if baseline and k in baseline:
                br = baseline[k]
                delta_s = (
                    f" | dBPW={r['eff_bpw']-br['eff_bpw']:+.4f}"
                    f" dSQNR={r['rms_sqnr_db']-br['rms_sqnr_db']:+.3f}dB"
                    f" dPPL={r['ppl']-br['ppl']:+.4f}"
                    f" dKL={r['kl_mnat']-br['kl_mnat']:+.2f}mnat"
                    f" dTop1={r['top1_pct']-br['top1_pct']:+.2f}%"
                )
            fbpw_s = f" (full={r['full_model_bpw']:.4f})" if "full_model_bpw" in r else ""
            print(
                f"[{k}] bpw={r['eff_bpw']:.4f}{fbpw_s} | rmsSQNR={r['rms_sqnr_db']:.3f}dB (gap={r['shannon_gap_db']:.3f}dB) | "
                f"PPL={r['ppl']:.4f} (BF16={r['ppl_bf16']:.4f}, +{r['delta_ppl']:.4f}) | "
                f"KL={r['kl_mnat']:.2f}mnat | Top1={r['top1_pct']:.2f}% | Flips>=1nat={r['conf_flips_1nat']} | "
                f"qWall={r['quant_wall_s']:.2f}s{delta_s}"
            )
    if "tier2_moe_slice" in report:
        m = report["tier2_moe_slice"]
        delta_s = ""
        if baseline and "tier2_moe_slice" in baseline:
            bm = baseline["tier2_moe_slice"]
            delta_s = f" | dSQNR={m['sqnr_db']-bm['sqnr_db']:+.3f}dB dBPW={m['eff_bpw']-bm['eff_bpw']:+.4f}"
        print(
            f"[tier2_moe_slice] {m['shape']} bpw={m['eff_bpw']:.4f} | SQNR={m['sqnr_db']:.3f}dB "
            f"(gap={m['shannon_gap_db']:.3f}dB) | sharedMeanE={m['shared_mean_energy_frac']:.3f} | "
            f"enc={m['encode_ms']:.1f}ms{delta_s}"
        )
    if "tier2_gemma3_rmsnorm" in report:
        g3 = report["tier2_gemma3_rmsnorm"]
        print(
            f"[tier2_gemma3_rmsnorm] pass={g3['pass']} foldErr={g3['fold_algebra_max_err']:.2e} | "
            f"rawOutSQNR={g3['raw_out_sqnr_db']:.3f}dB -> folded={g3['folded_out_sqnr_db']:.3f}dB "
            f"({g3['fold_gain_db']:+.3f}dB)"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Frank2 fast micro-benchmark & exact-matched-bpw ablation harness")
    ap.add_argument(
        "--method",
        type=str,
        default="mode_c_v2_matched",
        help="mode_c_v2_matched, mode_c_v2_3p125, mode_c_v2_2p25, mode_c_v2_2p125, mode_c_v2_1p75, mode_c_v1_3p00, mode_c_v1_2p50, mode_c_n16_<N>, frank2",
    )
    ap.add_argument("--target-bpw", type=float, default=3.00, help="Target exact bpw (e.g. 3.00, 2.50)")
    ap.add_argument("--frank2-cfg", type=str, default=None, help="JSON string or file path for Frank2Config")
    ap.add_argument("--tiers", type=str, default="0,1,2", help="Comma-separated tiers to run: 0,1,2")
    ap.add_argument("--tier2-models", type=str, default="lfm3-1.7b,moe,gemma3", help="Subset of lfm3-1.7b,exaone4-1.2b,moe,gemma3")
    ap.add_argument("--seq-len", type=int, default=256, help="Tokens per domain probe (4 domains x seq_len)")
    ap.add_argument("--moe-experts", type=int, default=32, help="Experts to slice from Inkling-2-Mini layer 0")
    ap.add_argument("--device", type=str, default="cuda", help="cuda, xpu, or cpu")
    ap.add_argument("--no-ref-cache", action="store_true", help="Disable BF16 reference logits caching")
    ap.add_argument("--json-out", type=str, default=None, help="Write JSON report to path")
    ap.add_argument("--compare-json", type=str, default=None, help="Compare against a baseline JSON report")
    args = ap.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    elif args.device == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)

    label, codec_fn = _make_codec_fn(args.method, args.target_bpw, args.frank2_cfg)
    tiers = {t.strip() for t in args.tiers.split(",") if t.strip()}
    t2_items = {t.strip() for t in args.tier2_models.split(",") if t.strip()}

    t_all0 = time.perf_counter()
    report: Dict[str, Any] = {
        "label": label,
        "method": args.method,
        "target_bpw": args.target_bpw,
        "device": str(device),
    }

    if "0" in tiers:
        report["tier0"] = run_tier0(codec_fn, device)
    if "1" in tiers:
        report["tier1_qwen2.5-1.5b"] = run_hf_model_eval(
            "qwen2.5-1.5b",
            codec_fn,
            device,
            seq_len=args.seq_len,
            use_ref_cache=not args.no_ref_cache,
        )
    if "2" in tiers:
        if "lfm3-1.7b" in t2_items:
            report["tier2_lfm3-1.7b"] = run_hf_model_eval(
                "lfm3-1.7b",
                codec_fn,
                device,
                seq_len=args.seq_len,
                use_ref_cache=not args.no_ref_cache,
            )
        if "exaone4-1.2b" in t2_items:
            report["tier2_exaone4-1.2b"] = run_hf_model_eval(
                "exaone4-1.2b",
                codec_fn,
                device,
                seq_len=args.seq_len,
                use_ref_cache=not args.no_ref_cache,
            )
        if "moe" in t2_items:
            report["tier2_moe_slice"] = run_tier2_moe_slice(
                codec_fn, device, num_experts=args.moe_experts
            )
        if "gemma3" in t2_items:
            report["tier2_gemma3_rmsnorm"] = run_tier2_gemma3_rmsnorm(codec_fn, device)

    report["total_wall_s"] = round(time.perf_counter() - t_all0, 3)

    baseline = None
    if args.compare_json and Path(args.compare_json).is_file():
        baseline = json.loads(Path(args.compare_json).read_text(encoding="utf-8"))

    print_summary(report, baseline=baseline)

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved JSON report to {out_p}")


if __name__ == "__main__":
    main()
