#!/usr/bin/env python3
"""QuantSep-2m (Muse Glimmer 1.5 30B): Sub-2-Minute B70 Quantization-Separation Microbenchmark.

Adapted from QuantSep-2m (#260) specifically for Meta Muse-Glimmer-1.5-30B (52L hybrid:
39 SWA-2048 RoPE + 13 Global-NoPE, V=202,048), comparing native Frank FRK1 (`nl/`, 5.16 bpw no-emb:
NVFP4 + FP8-row + 200 BF16 SVD compensators + Zipf LM head) vs local QAT INT4 (`fractional_q4` gs=256).

Strictly 2 xe-serve boots per model, --kv-quant bf16 --no-vision (pure weight isolation):
  - Part 1 (Boot #1, --eval-prefill-logits, S=4 x L=2304 -> 9,216 tokens):
      Straddles Muse-Glimmer's SWA-2048 sliding-window boundary (in_swa pos<2048 vs post_swa pos>=2048)
      across 4 orthogonal domains (code_ast, comp_math, agent_30t, rare_long_ctx).
      Computes exact full-vocab (V=202,048) FP32 logsumexp + FP64 NLL/PPL, Tail-NLL CVaR 5%/1%,
      64-cluster bootstrap 95% CIs, optional Tier-1 KL/TV/CVaR1%/CF/LDD vs BF16 ref, and symmetric
      pairwise JSD/KL/Top-1/CVaR1%/CF/LDD matrix. Temp FP16 .bin written on NVMe & unlinked immediately.
  - Part 2 (Boot #2, --serve --kv-quant bf16 --max-seq 36864 --no-vision):
      4 non-saturated discriminative families (10 bug-fix code / 73 unit assertions, 9 calibrated math/CSP
      incl. 3 CoT tasks, 16K+32K prefix-cached multi-hop overwrite docs deep past SWA=2048, 4x5-turn
      agentic schema drift) + dedicated tg256 decode speed, 16K/32K pp tok/s, boot s & VRAM GiB.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from tokenizers import Tokenizer

# Import verified probe builders & Part 2 discriminative tasks/graders from bench_quantsep_2m
sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_quantsep_2m as qsep


XE_SERVE = "/home/dario/xe-serve/build/xe-serve"
KERNELS = "/home/dario/xe-serve/kernels"
DEFAULT_PORT = 18438
DEFAULT_TMP_DIR = Path("/home/dario/.cache/frank_b70_eval/tmp_logits")
DEFAULT_OUT_JSON = Path("/mnt/hdd/pet/frank/results/b70_quantsep_2m_muse_h2h.json")

SWA_WINDOW = 2048
PROBE_S = 4
DEFAULT_PROBE_L = 2304  # 2048 in-SWA + 256 post-SWA per sequence (9,216 tok total)

DEFAULT_MODELS: Dict[str, Tuple[str, List[str]]] = {
    "muse_frank_nl": ("/home/dario/.cache/frank_b70_eval/muse-nl", []),
    "muse_int4_qat": ("/home/dario/models/Muse-Glimmer-1.5-30B-INT4", []),
}


def build_muse_probe_tensor(tok_path: Path, out_bin: Path, probe_l: int = DEFAULT_PROBE_L) -> Tuple[np.ndarray, Dict[str, Any]]:
    tok = Tokenizer.from_file(str(tok_path))
    tok.no_truncation()
    builders = [
        ("code_ast", qsep._build_probe_code_ast),
        ("comp_math", qsep._build_probe_comp_math),
        ("agent_30t", qsep._build_probe_agent_30t),
        ("rare_long_ctx", qsep._build_probe_rare_ple_qsa),
    ]
    seqs: List[List[int]] = []
    meta_seqs: List[Dict[str, Any]] = []
    for name, fn in builders:
        txt = fn()
        ids = tok.encode(txt, add_special_tokens=False).ids
        if len(ids) < probe_l:
            raise RuntimeError(f"Muse probe {name!r} too short: {len(ids)} < {probe_l}")
        ids = ids[:probe_l]
        seqs.append(ids)
        meta_seqs.append({
            "domain": name,
            "length": probe_l,
            "unique_ratio": round(len(set(ids)) / float(probe_l), 4),
            "post_swa_tokens": max(0, probe_l - SWA_WINDOW),
        })
    arr = np.asarray(seqs, dtype=np.int32)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<ii", PROBE_S, probe_l))
        f.write(arr.tobytes())
    sha = hashlib.sha256(arr.tobytes()).hexdigest()
    meta = {
        "S": PROBE_S,
        "L": probe_l,
        "swa_boundary_pos": SWA_WINDOW,
        "sha256": sha,
        "sequences": meta_seqs,
    }
    return arr, meta


def _bootstrap_ci64(vals: np.ndarray, n_boot: int = 500, seed: int = 42) -> Tuple[float, float]:
    n = int(vals.size)
    if n < 64:
        m = float(np.mean(vals)) if n else 0.0
        return m, m
    nb = n // 64
    blocks = vals[: nb * 64].reshape(nb, 64).mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nb, size=(n_boot, nb))
    means = blocks[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def _read_logits_hdr(path: Path) -> Tuple[int, int, int]:
    with open(path, "rb") as f:
        s, l, v = struct.unpack("<iii", f.read(12))
    return int(s), int(l), int(v)


def score_muse_nll(logits_bin: Path, ids: np.ndarray, chunk: int = 64) -> Dict[str, Any]:
    """Reference-free exact FP32 logsumexp + FP64 NLL/PPL + Tail-NLL CVaR 5%/1%, split at SWA=2048."""
    s, l, v = _read_logits_hdr(logits_bin)
    assert (s, l) == ids.shape, f"Shape mismatch: logits ({s},{l}) vs ids {ids.shape}"
    # Predict token t+1 from logits at position t (for t = 0..L-2)
    n_pred = l - 1
    nll_mat = np.empty((s, n_pred), dtype=np.float64)
    mm = np.memmap(logits_bin, dtype=np.float16, mode="r", offset=12, shape=(s, l, v))
    try:
        for si in range(s):
            targets = ids[si, 1:]
            for t0 in range(0, n_pred, chunk):
                t1 = min(n_pred, t0 + chunk)
                z = mm[si, t0:t1, :].astype(np.float32)
                m = np.max(z, axis=1, keepdims=True)
                lse = m[:, 0] + np.log(np.sum(np.exp(z - m), axis=1, dtype=np.float64))
                tgt = targets[t0:t1]
                z_t = z[np.arange(t1 - t0), tgt].astype(np.float64)
                nll_mat[si, t0:t1] = lse - z_t
    finally:
        del mm

    def _agg(x: np.ndarray) -> Dict[str, Any]:
        flat = x.reshape(-1)
        mean_nll = float(np.mean(flat))
        ci_lo, ci_hi = _bootstrap_ci64(flat)
        k5 = max(1, int(math.ceil(0.05 * flat.size)))
        k1 = max(1, int(math.ceil(0.01 * flat.size)))
        s_desc = np.sort(flat)[::-1]
        return {
            "n_tokens": int(flat.size),
            "mean_nll": round(mean_nll, 5),
            "ci95_nll": [round(ci_lo, 5), round(ci_hi, 5)],
            "ppl": round(float(math.exp(min(mean_nll, 20.0))), 4),
            "tail_nll_cvar5": round(float(np.mean(s_desc[:k5])), 4),
            "tail_nll_cvar1": round(float(np.mean(s_desc[:k1])), 4),
        }

    domains = ["code_ast", "comp_math", "agent_30t", "rare_long_ctx"]
    res: Dict[str, Any] = {
        "overall": _agg(nll_mat),
        "in_swa_pos_lt_2048": _agg(nll_mat[:, : min(SWA_WINDOW, n_pred)]),
        "per_domain": {domains[i]: _agg(nll_mat[i]) for i in range(s)},
    }
    if n_pred > SWA_WINDOW:
        res["post_swa_pos_ge_2048"] = _agg(nll_mat[:, SWA_WINDOW:])
    return res


def score_muse_pair(ref_bin: Path, cand_bin: Path, chunk: int = 64, ldd_margin_floor: float = 0.5) -> Dict[str, Any]:
    """Exact full-vocab FP32 softmax + FP64 KL/JSD/TV/CVaR1%/Top-1/Top-5/CF/Logit-LDD, split at SWA=2048."""
    sr, lr, vr = _read_logits_hdr(ref_bin)
    sc, lc, vc = _read_logits_hdr(cand_bin)
    assert (sr, lr, vr) == (sc, lc, vc), f"Shape mismatch: {(sr, lr, vr)} vs {(sc, lc, vc)}"

    kl = np.empty((sr, lr), dtype=np.float64)
    jsd = np.empty((sr, lr), dtype=np.float64)
    tv = np.empty((sr, lr), dtype=np.float64)
    top1 = np.empty((sr, lr), dtype=np.float64)
    top5 = np.empty((sr, lr), dtype=np.float64)
    margin_ref = np.empty((sr, lr), dtype=np.float64)
    ldd = np.empty((sr, lr), dtype=np.float64)

    mr = np.memmap(ref_bin, dtype=np.float16, mode="r", offset=12, shape=(sr, lr, vr))
    mc = np.memmap(cand_bin, dtype=np.float16, mode="r", offset=12, shape=(sr, lr, vr))
    try:
        for si in range(sr):
            for t0 in range(0, lr, chunk):
                t1 = min(lr, t0 + chunk)
                n = t1 - t0
                zr = mr[si, t0:t1, :].astype(np.float32)
                zc = mc[si, t0:t1, :].astype(np.float32)

                # Reference softmax in FP32
                rmax = np.max(zr, axis=1, keepdims=True)
                er = np.exp(zr - rmax)
                sr_sum = np.sum(er, axis=1, keepdims=True, dtype=np.float64)
                pr = (er / sr_sum).astype(np.float64)
                log_pr = (zr - rmax).astype(np.float64) - np.log(sr_sum)

                # Candidate softmax in FP32
                cmax = np.max(zc, axis=1, keepdims=True)
                ec = np.exp(zc - cmax)
                sc_sum = np.sum(ec, axis=1, keepdims=True, dtype=np.float64)
                pc = (ec / sc_sum).astype(np.float64)
                log_pc = (zc - cmax).astype(np.float64) - np.log(sc_sum)

                kl_b = np.sum(pr * (log_pr - log_pc), axis=1)
                kl_b = np.maximum(kl_b, 0.0)
                pm = 0.5 * (pr + pc)
                log_pm = np.log(np.maximum(pm, 1e-300))
                jsd_b = 0.5 * np.sum(pr * (log_pr - log_pm), axis=1) + 0.5 * np.sum(pc * (log_pc - log_pm), axis=1)
                jsd_b = np.maximum(jsd_b, 0.0)
                tv_b = 0.5 * np.sum(np.abs(pr - pc), axis=1)

                # Top-2 of ref & Top-5 of cand
                r_top2 = np.argpartition(zr, -2, axis=1)[:, -2:]
                rows = np.arange(n)
                v0 = zr[rows, r_top2[:, 0]]
                v1 = zr[rows, r_top2[:, 1]]
                swap = v1 > v0
                a1 = np.where(swap, r_top2[:, 1], r_top2[:, 0])
                a2 = np.where(swap, r_top2[:, 0], r_top2[:, 1])
                z_a1 = zr[rows, a1].astype(np.float64)
                z_a2 = zr[rows, a2].astype(np.float64)
                marg = z_a1 - z_a2

                c_top5 = np.argpartition(zc, -5, axis=1)[:, -5:]
                c_a1 = c_top5[rows, np.argmax(zc[rows[:, None], c_top5], axis=1)]
                t1_hit = (c_a1 == a1).astype(np.float64)
                t5_hit = np.any(c_top5 == a1[:, None], axis=1).astype(np.float64)

                # Singularity-safe Logit-Space LDD on confident ref tokens
                dz = np.abs((zc[rows, a1].astype(np.float64) - zc[rows, a2].astype(np.float64)) - marg)
                ldd_b = np.where(marg >= ldd_margin_floor, dz / np.maximum(marg, ldd_margin_floor), np.nan)

                kl[si, t0:t1] = kl_b
                jsd[si, t0:t1] = jsd_b
                tv[si, t0:t1] = tv_b
                top1[si, t0:t1] = t1_hit
                top5[si, t0:t1] = t5_hit
                margin_ref[si, t0:t1] = marg
                ldd[si, t0:t1] = ldd_b
    finally:
        del mr, mc

    def _agg_slice(sl: Any) -> Dict[str, Any]:
        k_f = kl[sl].reshape(-1)
        j_f = jsd[sl].reshape(-1)
        tv_f = tv[sl].reshape(-1)
        t1_f = top1[sl].reshape(-1)
        t5_f = top5[sl].reshape(-1)
        m_f = margin_ref[sl].reshape(-1)
        l_f = ldd[sl].reshape(-1)
        k1 = max(1, int(math.ceil(0.01 * tv_f.size)))
        cvar1 = float(np.mean(np.sort(tv_f)[::-1][:k1]))
        cf1_mask = m_f >= 1.0
        cf2_mask = m_f >= 2.0
        cf1 = float(np.mean((t1_f[cf1_mask] < 0.5)) * 100.0) if np.any(cf1_mask) else 0.0
        cf2 = float(np.mean((t1_f[cf2_mask] < 0.5)) * 100.0) if np.any(cf2_mask) else 0.0
        valid_l = l_f[np.isfinite(l_f)]
        geo_ldd = float(np.exp(np.mean(np.log(np.maximum(valid_l, 1e-6))))) if valid_l.size else 0.0
        ci_kl = _bootstrap_ci64(k_f * 1000.0)
        return {
            "n_tokens": int(k_f.size),
            "mean_kl_mnat": round(float(np.mean(k_f) * 1000.0), 3),
            "ci95_kl_mnat": [round(ci_kl[0], 3), round(ci_kl[1], 3)],
            "median_kl_mnat": round(float(np.median(k_f) * 1000.0), 3),
            "p99_kl_mnat": round(float(np.percentile(k_f, 99) * 1000.0), 3),
            "mean_jsd_mnat": round(float(np.mean(j_f) * 1000.0), 3),
            "mean_tv": round(float(np.mean(tv_f)), 5),
            "cvar_1pct_tv": round(cvar1, 5),
            "top1_pct": round(float(np.mean(t1_f) * 100.0), 3),
            "top5_pct": round(float(np.mean(t5_f) * 100.0), 3),
            "confident_flips_1nat_pct": round(cf1, 4),
            "confident_flips_2nat_pct": round(cf2, 4),
            "geomean_logit_ldd_m05": round(geo_ldd, 4),
        }

    domains = ["code_ast", "comp_math", "agent_30t", "rare_long_ctx"]
    out: Dict[str, Any] = {
        "overall": _agg_slice((slice(None), slice(None))),
        "in_swa_pos_lt_2048": _agg_slice((slice(None), slice(0, min(SWA_WINDOW, lr)))),
        "per_domain": {domains[i]: _agg_slice((i, slice(None))) for i in range(sr)},
    }
    if lr > SWA_WINDOW:
        out["post_swa_pos_ge_2048"] = _agg_slice((slice(None), slice(SWA_WINDOW, lr)))
    return out


def _run_part1_eval_prefill_logits(
    xe_bin: str, kernels: str, model_dir: str, extra: List[str],
    probe_bin: Path, out_bin: Path, kv_quant: str = "bf16", max_seq: int = 4096,
) -> Dict[str, Any]:
    cmd = [
        xe_bin, "--model", model_dir, "--kernels", kernels,
        "--kv-quant", kv_quant, "--no-vision", "--max-seq", str(max_seq),
        "--eval-prefill-logits", str(probe_bin), str(out_bin),
    ] + extra
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall = time.perf_counter() - t0
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    eval_s = None
    m_ev = re.search(r"\[eval-prefill-logits\].*?in\s+([0-9.]+)s", txt)
    if m_ev:
        eval_s = float(m_ev.group(1))
    w_gib = None
    m_w = re.search(r"weights=([0-9.]+)GiB", txt)
    if m_w:
        w_gib = float(m_w.group(1))
    kv_gib = None
    m_kv = re.search(r"kv=([0-9.]+)GiB", txt)
    if m_kv:
        kv_gib = float(m_kv.group(1))
    return {
        "part1_boot_and_eval_wall_s": round(wall, 2),
        "eval_logits_s": round(eval_s, 2) if eval_s is not None else None,
        "engine_load_s": round(max(0.0, wall - (eval_s or 0.0)), 2),
        "vram_weights_gib": w_gib,
        "vram_kv_gib": kv_gib,
    }


def _start_muse_server(
    xe_bin: str, kernels: str, model_dir: str, extra: List[str],
    port: int, kv_quant: str, log_path: Path, max_seq: int = 36864,
) -> Tuple[subprocess.Popen, Dict[str, Any]]:
    cmd = [
        xe_bin, "--model", model_dir, "--kernels", kernels,
        "--serve", "--port", str(port),
        "--kv-quant", kv_quant, "--no-vision",
        "--max-seq", str(max_seq),
    ] + extra
    log_f = open(log_path, "wb")
    t0 = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}/v1/models"
    ready = False
    while time.perf_counter() - t0 < 180.0:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(errors="ignore")[-2000:]
            raise RuntimeError(f"xe-serve exited early (rc={proc.returncode}):\n{tail}")
        try:
            with urllib.request.urlopen(url, timeout=1.0) as resp:
                if resp.status == 200:
                    ready = True
                    break
        except Exception:
            time.sleep(0.25)
    boot_s = time.perf_counter() - t0
    log_f.close()
    if not ready:
        proc.terminate()
        raise TimeoutError(f"xe-serve failed to become ready in 180s (log={log_path})")
    txt = log_path.read_text(errors="ignore")
    w_gib = None
    m_w = re.search(r"weights=([0-9.]+)GiB", txt)
    if m_w:
        w_gib = float(m_w.group(1))
    kv_gib = None
    m_kv = re.search(r"kv=([0-9.]+)GiB", txt)
    if m_kv:
        kv_gib = float(m_kv.group(1))
    return proc, {
        "boot_wall_s": round(boot_s, 2),
        "vram_weights_gib": w_gib,
        "vram_kv_gib": kv_gib,
    }


def _stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=10.0)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=5.0)
        except Exception:
            pass


def _chat_muse(
    base_url: str, messages: List[Dict[str, str]], max_tokens: int,
    enable_thinking: bool = False,
) -> Tuple[str, str, Dict[str, Any], float]:
    body: Dict[str, Any] = {
        "model": "default",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "top_p": 1.0,
        "seed": 42,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if enable_thinking:
        body["reasoning_effort"] = "medium"
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=data,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180.0) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = raw["choices"][0]["message"]
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
    usage = raw.get("usage") or {}
    return content, reasoning, usage, dt


def _run_tg256(base_url: str) -> Dict[str, Any]:
    """Dedicated greedy tg256 throughput measurement (warmed once)."""
    # Short warmup (8 tokens) to record L0 decode graph cleanly
    _chat_muse(base_url, [{"role": "user", "content": "Count 1 to 5."}], max_tokens=8, enable_thinking=False)
    prompt = (
        "Write a detailed, continuous technical explanation of how modern GPU memory hierarchies, "
        "L2 cache partitioning, subgroup warp scheduling, and mixed-precision matrix multiply-accumulate "
        "pipelines interact during autoregressive transformer decoding. Do not stop early."
    )
    content, _, usage, dt = _chat_muse(base_url, [{"role": "user", "content": prompt}], max_tokens=256, enable_thinking=False)
    comp = int(usage.get("completion_tokens", 0))
    ptok = int(usage.get("prompt_tokens", 0))
    tps = (comp / dt) if dt > 0 else 0.0
    return {
        "prompt_tokens": ptok,
        "completion_tokens": comp,
        "wall_s": round(dt, 3),
        "tg256_tok_s": round(tps, 2),
        "sample_head": content[:120],
    }


def _run_part2_muse(base_url: str, long_docs: List[Dict[str, Any]], trajs: List[Dict[str, Any]]) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tg256 = _run_tg256(base_url)

    # Fam 1: Hard Bug-Fix & Edge-Case Code (10 tasks)
    code_pass = 0
    code_assert_pass = 0
    code_assert_tot = 0
    binary_items: Dict[str, bool] = {}
    code_details = []
    for t in qsep.CODE_TASKS:
        content, _, usage, dt = _chat_muse(
            base_url,
            [
                {"role": "system", "content": "Follow instructions precisely. Output only the requested code or JSON."},
                {"role": "user", "content": t["prompt"]},
            ],
            max_tokens=int(t.get("max_tokens", 240)),
            enable_thinking=False,
        )
        if t["kind"] == "trace":
            exp = t["expected_json"]
            got = qsep._extract_json(content)
            ok_n = sum(1 for k, v in exp.items() if isinstance(got, dict) and got.get(k) == v)
            tot_n = len(exp)
            passed = (ok_n == tot_n)
        else:
            code = qsep._extract_code(content)
            ok_n, tot_n, _ = qsep._eval_code_assertions(code, t["assertions"])
            passed = (ok_n == tot_n)
        code_pass += int(passed)
        code_assert_pass += ok_n
        code_assert_tot += tot_n
        binary_items[f"code:{t['id']}"] = passed
        code_details.append({"id": t["id"], "pass": passed, "assertions": f"{ok_n}/{tot_n}", "tok": usage.get("completion_tokens", 0)})

    # Fam 2: Calibrated Math & Logic CSPs (9 tasks: 6 no-think + 3 CoT)
    math_pass = 0
    cot_pass = 0
    cot_hits = 0
    cot_tot = 0
    math_details = []
    for mt in qsep.MATH_CSP_TASKS:
        think = bool(mt.get("enable_thinking", False))
        max_t = int(mt.get("max_tokens", 1024 if think else 320))
        content, reasoning, usage, dt = _chat_muse(
            base_url,
            [
                {"role": "system", "content": "Solve accurately and end with `FINAL: <integer>`."},
                {"role": "user", "content": mt["prompt"]},
            ],
            max_tokens=max_t,
            enable_thinking=think,
        )
        got = qsep._extract_final_int(content)
        if got is None and reasoning:
            got = qsep._extract_final_int(reasoning)
        passed = (got == mt["expected"])
        math_pass += int(passed)
        comp_t = int(usage.get("completion_tokens", 0))
        if think:
            cot_tot += 1
            cot_pass += int(passed)
            if comp_t >= max_t - 2:
                cot_hits += 1
        binary_items[f"math:{mt['id']}"] = passed
        math_details.append({"id": mt["id"], "pass": passed, "got": got, "exp": mt["expected"], "think": think, "tok": comp_t})

    # Fam 3: 16K + 32K Long-Ctx Multi-Hop Overwrite Aggregation (1 single-pass 6-key JSON request per doc)
    long_pass = 0
    long_tot = 0
    long_pp_stats = []
    for doc in long_docs:
        sys_doc = (
            "Answer ALL 6 questions from the provided technical log. "
            "Return ONLY valid raw JSON (no markdown fences) mapping each exact question key to its answer."
        )
        q_lines = "\n".join(f'- "{qid}": {qtxt}' for qid, qtxt, _, _ in doc["queries"])
        user_prompt = doc["prefix"] + "\nQuestions (return ONE raw JSON object with these 6 exact keys):\n" + q_lines
        content, _, usage, dt = _chat_muse(
            base_url,
            [{"role": "system", "content": sys_doc}, {"role": "user", "content": user_prompt}],
            max_tokens=180,
            enable_thinking=False,
        )
        obj = qsep._extract_json(content)
        ptok = int(usage.get("prompt_tokens", doc["prompt_tokens_est"]))
        long_pp_stats.append({
            "doc": doc["id"],
            "prompt_tokens": ptok,
            "wall_s": round(dt, 2),
            "est_pp_tok_s": round(ptok / max(dt, 1e-4), 1),
        })
        for qid, _, qtype, qexp in doc["queries"]:
            val = obj.get(qid) if isinstance(obj, dict) else None
            if qtype == "int":
                got_v = val if isinstance(val, int) and not isinstance(val, bool) else qsep._extract_final_int(str(val))
                passed = (got_v == qexp)
            else:
                got_v = str(val).strip() if val is not None else ""
                passed = (val is not None and qexp.lower() in got_v.lower())
            long_pass += int(passed)
            long_tot += 1
            binary_items[f"long:{doc['id']}:{qid}"] = passed

    # Fam 4: Agentic Tool/Schema Drift (4 x 5-turn = 20 turns: 3 checkpointed + 1 autonomous)
    ag_pass = 0
    ag_tot = 0
    ag_field_pass = 0
    ag_field_tot = 0
    auto_first_err: Optional[int] = None
    for tr in trajs:
        msgs: List[Dict[str, str]] = [{"role": "system", "content": tr["system"]}]
        for ti, turn in enumerate(tr["turns"], 1):
            msgs.append({"role": "user", "content": turn["user"]})
            content, _, usage, dt = _chat_muse(base_url, msgs, max_tokens=120, enable_thinking=False)
            obj = qsep._extract_json(content)
            valid_json = isinstance(obj, dict)
            passed = bool(valid_json and turn["check"](obj))
            f_ok = sum(1 for fn in turn["field_checks"] if valid_json and qsep._safe_call(fn, obj))
            ag_pass += int(passed)
            ag_tot += 1
            ag_field_pass += f_ok
            ag_field_tot += len(turn["field_checks"])
            binary_items[f"agent:{tr['id']}:t{ti}"] = passed
            if tr["mode"] == "checkpointed":
                msgs.append({"role": "assistant", "content": turn["gold_reply"]})
            else:
                if not passed and auto_first_err is None:
                    auto_first_err = ti
                msgs.append({"role": "assistant", "content": content})

    tot_pass = sum(int(v) for v in binary_items.values())
    tot_items = len(binary_items)
    return {
        "wall_s": round(time.perf_counter() - t0, 2),
        "tg256": tg256,
        "summary": {
            "overall_pass": f"{tot_pass}/{tot_items}",
            "overall_pct": round(100.0 * tot_pass / max(1, tot_items), 2),
            "code_pass": f"{code_pass}/{len(qsep.CODE_TASKS)}",
            "code_assertions": f"{code_assert_pass}/{code_assert_tot}",
            "code_assertion_pct": round(100.0 * code_assert_pass / max(1, code_assert_tot), 2),
            "math_pass": f"{math_pass}/{len(qsep.MATH_CSP_TASKS)}",
            "cot_pass": f"{cot_pass}/{cot_tot}",
            "cot_max_tokens_hits": f"{cot_hits}/{cot_tot}",
            "long_ctx_pass": f"{long_pass}/{long_tot}",
            "agentic_turns": f"{ag_pass}/{ag_tot}",
            "agentic_fields": f"{ag_field_pass}/{ag_field_tot}",
            "agentic_auto_first_err": auto_first_err,
        },
        "long_ctx_prefill": long_pp_stats,
        "code_details": code_details,
        "math_details": math_details,
        "binary_items": binary_items,
    }


def run_self_test(tok_path: Path) -> None:
    print("=== Running Muse QuantSep-2m Pure-CPU Self-Test ===", flush=True)
    with tempfile.TemporaryDirectory() as td:
        pbin = Path(td) / "muse_probe.bin"
        ids, pmeta = build_muse_probe_tensor(tok_path, pbin, probe_l=DEFAULT_PROBE_L)
        assert ids.shape == (PROBE_S, DEFAULT_PROBE_L)
        for s in pmeta["sequences"]:
            assert s["unique_ratio"] > 0.15
            assert s["post_swa_tokens"] == DEFAULT_PROBE_L - SWA_WINDOW
        print(f"  [OK] Muse probe: S={PROBE_S} L={DEFAULT_PROBE_L} (post-SWA={DEFAULT_PROBE_L - SWA_WINDOW}/seq) sha={pmeta['sha256'][:12]}")

        rng = np.random.default_rng(13)
        s_t, l_t, v_t = 4, 128, 512
        zr = rng.normal(0.0, 2.5, size=(s_t, l_t, v_t)).astype(np.float16)
        zr[0, 0, 0] = zr[0, 0, 1] = np.float16(12.0)  # FP16 tie
        zr[0, 1:5, 0] = np.float16(15.0)
        zr[0, 1:5, 1:] = np.float16(0.0)
        zc = zr.copy()
        zc[0, 1, 0] = np.float16(0.0)
        zc[0, 1, 2] = np.float16(15.0)

        rb, cb = Path(td) / "r.bin", Path(td) / "c.bin"
        for pth, arr in ((rb, zr), (cb, zc)):
            with open(pth, "wb") as f:
                f.write(struct.pack("<iii", s_t, l_t, v_t))
                f.write(arr.tobytes())
        nll = score_muse_nll(rb, ids[:, :l_t] % v_t, chunk=32)
        assert math.isfinite(nll["overall"]["ppl"])
        pm = score_muse_pair(rb, cb, chunk=32)
        assert math.isfinite(pm["overall"]["geomean_logit_ldd_m05"])
        assert pm["overall"]["confident_flips_2nat_pct"] > 0.0
        print(f"  [OK] Muse metric engine: PPL={nll['overall']['ppl']}, LDD={pm['overall']['geomean_logit_ldd_m05']}, CF@2nat={pm['overall']['confident_flips_2nat_pct']}%")
    print("=== MUSE QUANTSEP-2M SELF-TEST PASSED ===")


def main() -> None:
    ap = argparse.ArgumentParser(description="QuantSep-2m for Muse-Glimmer-1.5-30B (Frank NL vs local INT4 QAT).")
    ap.add_argument("--xe-bin", default=XE_SERVE)
    ap.add_argument("--kernels", default=KERNELS)
    ap.add_argument("--models", default="muse_frank_nl,muse_int4_qat")
    ap.add_argument("--kv-quant", default="bf16")
    ap.add_argument("--probe-len", type=int, default=DEFAULT_PROBE_L)
    ap.add_argument("--ref-logits", default="")
    ap.add_argument("--tmp-dir", default=str(DEFAULT_TMP_DIR))
    ap.add_argument("--out-json", default=str(DEFAULT_OUT_JSON))
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--part1-only", action="store_true")
    ap.add_argument("--part2-only", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    model_specs: List[Tuple[str, str, List[str]]] = []
    for item in [x.strip() for x in args.models.split(",") if x.strip()]:
        if "=" in item:
            tag, mdir = item.split("=", 1)
            model_specs.append((tag.strip(), mdir.strip(), []))
        else:
            mdir, extra = DEFAULT_MODELS[item]
            model_specs.append((item, mdir, list(extra)))

    tok_path = Path(model_specs[0][1]) / "tokenizer.json"
    if args.self_test:
        run_self_test(tok_path)
        return

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    probe_bin = tmp_dir / f"muse_quantsep2m_probe_{PROBE_S}x{args.probe_len}.bin"
    ids, probe_meta = build_muse_probe_tensor(tok_path, probe_bin, probe_l=args.probe_len)
    tok = Tokenizer.from_file(str(tok_path))
    tok.no_truncation()
    long_docs = qsep._build_longctx_docs(tok)
    trajs = qsep._build_agentic_trajectories()

    ref_logits_path = Path(args.ref_logits) if args.ref_logits else None
    cand_bins: Dict[str, Path] = {}
    models_out: Dict[str, Any] = {}
    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for tag, mdir, extra in model_specs:
            print(f"\n==================== Muse QuantSep-2m: {tag} ({mdir}) ====================", flush=True)
            t_m = time.perf_counter()
            rec: Dict[str, Any] = {"tag": tag, "model_dir": mdir, "kv_quant": args.kv_quant}

            if not args.part2_only:
                lbin = tmp_dir / f"muse_logits_{tag}_{args.kv_quant}.bin"
                p1_sys = _run_part1_eval_prefill_logits(
                    args.xe_bin, args.kernels, mdir, extra, probe_bin, lbin,
                    kv_quant=args.kv_quant, max_seq=max(4096, args.probe_len + 256),
                )
                t_sc = time.perf_counter()
                nll_res = score_muse_nll(lbin, ids)
                p1_sys["cpu_nll_score_s"] = round(time.perf_counter() - t_sc, 2)
                rec["part1_systems"] = p1_sys
                rec["part1_ref_free_nll"] = nll_res
                cand_bins[tag] = lbin
                print(
                    f"  [part1] load={p1_sys['engine_load_s']}s eval={p1_sys['eval_logits_s']}s "
                    f"weights={p1_sys['vram_weights_gib']}GiB | PPL={nll_res['overall']['ppl']} "
                    f"(in_swa={nll_res['in_swa_pos_lt_2048']['ppl']}, "
                    f"post_swa={nll_res.get('post_swa_pos_ge_2048', {}).get('ppl')}) | "
                    f"tail5={nll_res['overall']['tail_nll_cvar5']}",
                    flush=True,
                )
                if ref_logits_path is not None:
                    vs_ref = score_muse_pair(ref_logits_path, lbin)
                    rec["part1_vs_bf16_ref"] = vs_ref

            if not args.part1_only:
                log_path = tmp_dir / f"xe_serve_muse_{tag}.log"
                proc, boot_meta = _start_muse_server(
                    args.xe_bin, args.kernels, mdir, extra, args.port, args.kv_quant, log_path
                )
                print(
                    f"  [boot2] ready={boot_meta['boot_wall_s']}s | "
                    f"weights={boot_meta['vram_weights_gib']}GiB | kv={boot_meta['vram_kv_gib']}GiB",
                    flush=True,
                )
                try:
                    p2_res = _run_part2_muse(f"http://127.0.0.1:{args.port}", long_docs, trajs)
                    rec["part2_boot"] = boot_meta
                    rec["part2_generation"] = p2_res
                    s = p2_res["summary"]
                    print(
                        f"  [part2] overall={s['overall_pass']} ({s['overall_pct']}%) | "
                        f"code={s['code_pass']} ({s['code_assertions']}) | math={s['math_pass']} | "
                        f"long={s['long_ctx_pass']} | agent={s['agentic_turns']} | "
                        f"tg256={p2_res['tg256']['tg256_tok_s']} tok/s | wall={p2_res['wall_s']}s",
                        flush=True,
                    )
                finally:
                    _stop_server(proc)

            rec["total_model_wall_s"] = round(time.perf_counter() - t_m, 2)
            models_out[tag] = rec

        pairwise_logits: Dict[str, Dict[str, Any]] = {}
        tags = [t for t, _, _ in model_specs]
        if len(cand_bins) >= 2:
            print("\n=== Computing Exact Full-Vocab Pairwise JSD/KL/Top-1/CVaR-1% Matrix ===", flush=True)
            for a in tags:
                pairwise_logits[a] = {}
                for b in tags:
                    if a == b:
                        continue
                    pm = score_muse_pair(cand_bins[a], cand_bins[b])
                    pairwise_logits[a][b] = pm
                    o = pm["overall"]
                    print(
                        f"  {a:14s} -> {b:14s} | KL={o['mean_kl_mnat']:6.2f} mnat | JSD={o['mean_jsd_mnat']:5.2f} mnat | "
                        f"CVaR1%={o['cvar_1pct_tv']:.4f} | Top1={o['top1_pct']:5.2f}% | "
                        f"CF@1n={o['confident_flips_1nat_pct']:.2f}% | LDD={o['geomean_logit_ldd_m05']:.4f}",
                        flush=True,
                    )

        pairwise_mcnemar: Dict[str, Any] = {}
        if not args.part1_only and len(tags) >= 2:
            for i in range(len(tags)):
                for j in range(i + 1, len(tags)):
                    a, b = tags[i], tags[j]
                    ba = models_out[a]["part2_generation"]["binary_items"]
                    bb = models_out[b]["part2_generation"]["binary_items"]
                    a_only = [k for k in ba if ba[k] and not bb[k]]
                    b_only = [k for k in ba if bb[k] and not ba[k]]
                    pairwise_mcnemar[f"{a}_vs_{b}"] = {
                        "a_only_pass": len(a_only),
                        "b_only_pass": len(b_only),
                        "mcnemar_exact_p": round(qsep._exact_mcnemar_p(len(a_only), len(b_only)), 5),
                        "a_only_items": a_only,
                        "b_only_items": b_only,
                    }

        payload = {
            "suite": "QuantSep-2m-Muse",
            "version": "1.0",
            "kv_quant": args.kv_quant,
            "probe_meta": probe_meta,
            "models": models_out,
            "pairwise_full_vocab": pairwise_logits,
            "pairwise_mcnemar": pairwise_mcnemar,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSAVED -> {out_path}", flush=True)
    finally:
        for p in cand_bins.values():
            p.unlink(missing_ok=True)
        probe_bin.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
