#!/usr/bin/env python3
"""Fast pipelined B70 quality + live decode benchmark across all 16 Frank flagship tiers.

Uses `xe-serve --eval-prefill-logits` across 4 held-out QuantSep-2m domains
(`code_ast`, `comp_math`, `agent_30t`, `rare_long_ctx`) to measure exact full-vocab:
  - Perplexity (PPL) & ΔPPL (%) vs `nl/`
  - Worst-5% / Worst-1% Tail NLL
  - Full-vocab KL(p_nl || p_tier) in mnat, JSD, Top-1%, Top-5%, Confident Flips >=1 nat
  - Fresh live B70 decode `tok/s` + 32-token greedy coherence check

Pipelined NVMe staging: downloads tier N+1 while B70 evaluates tier N, deleting each tier
immediately after scoring to keep NVMe usage bounded.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import Future, ThreadPoolExecutor
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

from huggingface_hub import snapshot_download
import numpy as np
import tiktoken
from tokenizers import Tokenizer

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import bench_quantsep_2m as qsep  # noqa: E402

XE_SERVE = "/home/dario/xe-serve/build/xe-serve"
KERNELS = "/home/dario/xe-serve/kernels"
STAGE_ROOT = Path("/home/dario/.cache/frank_eval_nvme")
LOGITS_DIR = STAGE_ROOT / "_logits"
OUT_JSON = REPO_ROOT / "results" / "b70_all_16_tiers_quality.json"

MODEL_SPECS: Dict[str, Dict[str, Any]] = {
    "muse": {
        "model_key": "muse-glimmer-30b",
        "repo_id": "darioooooo0o/Muse-Glimmer-1.5-30B-Frank",
        "tiers": ["nl", "compact", "q2", "q2-xs"],
        "probe_l": 256,  # S=4 x 256 = 1,024 tokens
        "max_seq": 2048,
        "tokenizer": "hf_json",
        "tier_flags": {
            "nl": ["--kv-quant", "bf16", "--no-vision"],
            "compact": ["--kv-quant", "bf16", "--no-vision"],
            "q2": ["--kv-quant", "bf16", "--no-vision"],
            "q2-xs": ["--kv-quant", "bf16", "--no-vision"],
        },
        "serial_download_tiers": set(),
    },
    "inkling": {
        "model_key": "inkling-2-mini",
        "repo_id": "darioooooo0o/Inkling-2-Mini-Frank",
        "tiers": ["nl", "compact", "q2", "q2-xs"],
        "probe_l": 128,  # S=4 x 128 = 512 tokens (~20s on Inkling Mode-C)
        "max_seq": 2048,
        "tokenizer": "hf_json",
        "tier_flags": {
            "nl": ["--no-vision"],
            "compact": ["--no-vision"],
            "q2": ["--no-vision"],
            "q2-xs": ["--no-vision"],
        },
        "serial_download_tiers": set(),
    },
    "qwen4": {
        "model_key": "qwen4-35b-a3b",
        "repo_id": "darioooooo0o/Qwen4-35B-A3B-Frank",
        "tiers": ["nl", "compact", "q2", "q2-xs"],
        "probe_l": 256,  # S=4 x 256 = 1,024 tokens
        "max_seq": 2048,
        "tokenizer": "hf_json",
        "tier_flags": {
            "nl": ["--kv-quant", "bf16", "--no-vision"],
            "compact": ["--kv-quant", "bf16", "--no-vision"],
            "q2": ["--kv-quant", "bf16", "--no-vision"],
            "q2-xs": ["--kv-quant", "bf16", "--no-vision"],
        },
        "serial_download_tiers": set(),
    },
    "mistral": {
        "model_key": "mistral-5-nano",
        "repo_id": "darioooooo0o/Mistral-5-Nano-Frank",
        "tiers": ["nl", "compact", "q2", "q2-xs"],
        "probe_l": 64,  # S=4 x 64 = 256 tokens (~40-60s on Mistral 95B)
        "max_seq": 1024,
        "tokenizer": "tekken",
        "tier_flags": {
            "nl": ["--no-vision", "--no-mtp", "--expert-vram-slots", "64", "--moe-cpu-cold", "auto", "--moe-host-gb", "4"],
            "compact": ["--no-vision", "--no-mtp", "--expert-vram-slots", "256", "--moe-cpu-cold", "auto", "--moe-host-gb", "4"],
            "q2": ["--no-vision", "--no-mtp", "--expert-vram-slots", "256", "--moe-cpu-cold", "auto", "--moe-host-gb", "4"],
            "q2-xs": ["--no-vision", "--no-mtp", "--expert-vram-slots", "256", "--moe-cpu-cold", "auto", "--moe-host-gb", "4"],
        },
        # Download nl/ and compact/ serially after previous cleanup to stay well under NVMe headroom
        "serial_download_tiers": {"nl", "compact"},
    },
}

DOMAINS = [
    ("code_ast", qsep._build_probe_code_ast),
    ("comp_math", qsep._build_probe_comp_math),
    ("agent_30t", qsep._build_probe_agent_30t),
    ("rare_long_ctx", qsep._build_probe_rare_ple_qsa),
]


def _encode_tekken(tekken_path: Path, text: str) -> List[int]:
    d = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = d["config"]
    n_spec = int(cfg["default_num_special_tokens"])
    n_vocab = int(cfg["default_vocab_size"])
    mergeable = {base64.b64decode(e["token_bytes"]): int(e["rank"]) for e in d["vocab"][: n_vocab - n_spec]}
    enc = tiktoken.Encoding(name="tekken_v15", pat_str=cfg["pattern"], mergeable_ranks=mergeable, special_tokens={})
    return [int(tid) + n_spec for tid in enc.encode(text)]


def build_probe_bin(tier_dir: Path, tok_kind: str, probe_l: int, out_bin: Path) -> np.ndarray:
    seqs: List[List[int]] = []
    if tok_kind == "hf_json":
        tok = Tokenizer.from_file(str(tier_dir / "tokenizer.json"))
        tok.no_truncation()
        for name, fn in DOMAINS:
            ids = tok.encode(fn(), add_special_tokens=False).ids
            if len(ids) < probe_l:
                raise RuntimeError(f"Probe {name} too short ({len(ids)} < {probe_l})")
            seqs.append([int(x) for x in ids[:probe_l]])
    elif tok_kind == "tekken":
        tek_path = tier_dir / "tekken.json"
        for name, fn in DOMAINS:
            ids = _encode_tekken(tek_path, fn())
            if len(ids) < probe_l:
                raise RuntimeError(f"Tekken probe {name} too short ({len(ids)} < {probe_l})")
            seqs.append([int(x) for x in ids[:probe_l]])
    else:
        raise ValueError(f"Unknown tok_kind={tok_kind}")

    arr = np.asarray(seqs, dtype=np.int32)
    out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(out_bin, "wb") as f:
        f.write(struct.pack("<ii", len(seqs), probe_l))
        f.write(arr.tobytes())
    return arr


def _read_logits_hdr(path: Path) -> Tuple[int, int, int]:
    with open(path, "rb") as f:
        s, l, v = struct.unpack("<iii", f.read(12))
    return int(s), int(l), int(v)


def score_nll(logits_bin: Path, ids: np.ndarray, chunk: int = 64) -> Dict[str, Any]:
    s, l, v = _read_logits_hdr(logits_bin)
    assert (s, l) == ids.shape, f"Shape mismatch: logits ({s},{l}) vs ids {ids.shape}"
    n_pred = l - 1
    nll_mat = np.empty((s, n_pred), dtype=np.float64)
    mm = np.memmap(logits_bin, dtype=np.float16, mode="r", offset=12, shape=(s, l, v))
    nan_rows = 0
    try:
        for si in range(s):
            targets = ids[si, 1:]
            for t0 in range(0, n_pred, chunk):
                t1 = min(n_pred, t0 + chunk)
                z = mm[si, t0:t1, :].astype(np.float32)
                if not np.all(np.isfinite(z)):
                    nan_rows += int(np.sum(~np.all(np.isfinite(z), axis=1)))
                    z = np.nan_to_num(z, nan=-1e4, posinf=1e4, neginf=-1e4)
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
        k5 = max(1, int(math.ceil(0.05 * flat.size)))
        k1 = max(1, int(math.ceil(0.01 * flat.size)))
        s_desc = np.sort(flat)[::-1]
        return {
            "n_tokens": int(flat.size),
            "mean_nll": round(mean_nll, 5),
            "ppl": round(float(math.exp(min(mean_nll, 20.0))), 4),
            "tail_nll_cvar5": round(float(np.mean(s_desc[:k5])), 4),
            "tail_nll_cvar1": round(float(np.mean(s_desc[:k1])), 4),
        }

    return {
        "overall": _agg(nll_mat),
        "per_domain": {DOMAINS[i][0]: _agg(nll_mat[i]) for i in range(s)},
        "non_finite_rows": nan_rows,
        "vocab_size": v,
    }


def score_vs_ref(ref_bin: Path, cand_bin: Path, chunk: int = 64) -> Dict[str, Any]:
    sr, lr, vr = _read_logits_hdr(ref_bin)
    sc, lc, vc = _read_logits_hdr(cand_bin)
    assert (sr, lr, vr) == (sc, lc, vc), f"Shape mismatch {(sr, lr, vr)} vs {(sc, lc, vc)}"
    kl = np.empty((sr, lr), dtype=np.float64)
    jsd = np.empty((sr, lr), dtype=np.float64)
    tv = np.empty((sr, lr), dtype=np.float64)
    top1 = np.empty((sr, lr), dtype=np.float64)
    top5 = np.empty((sr, lr), dtype=np.float64)
    margin_ref = np.empty((sr, lr), dtype=np.float64)

    mr = np.memmap(ref_bin, dtype=np.float16, mode="r", offset=12, shape=(sr, lr, vr))
    mc = np.memmap(cand_bin, dtype=np.float16, mode="r", offset=12, shape=(sr, lr, vr))
    try:
        for si in range(sr):
            for t0 in range(0, lr, chunk):
                t1 = min(lr, t0 + chunk)
                n = t1 - t0
                zr = np.nan_to_num(mr[si, t0:t1, :].astype(np.float32), nan=-1e4, posinf=1e4, neginf=-1e4)
                zc = np.nan_to_num(mc[si, t0:t1, :].astype(np.float32), nan=-1e4, posinf=1e4, neginf=-1e4)

                rmax = np.max(zr, axis=1, keepdims=True)
                er = np.exp(zr - rmax)
                sr_sum = np.sum(er, axis=1, keepdims=True, dtype=np.float64)
                pr = (er / sr_sum).astype(np.float64)
                log_pr = (zr - rmax).astype(np.float64) - np.log(sr_sum)

                cmax = np.max(zc, axis=1, keepdims=True)
                ec = np.exp(zc - cmax)
                sc_sum = np.sum(ec, axis=1, keepdims=True, dtype=np.float64)
                pc = (ec / sc_sum).astype(np.float64)
                log_pc = (zc - cmax).astype(np.float64) - np.log(sc_sum)

                kl_b = np.maximum(np.sum(pr * (log_pr - log_pc), axis=1), 0.0)
                pm = 0.5 * (pr + pc)
                log_pm = np.log(np.maximum(pm, 1e-300))
                jsd_b = np.maximum(
                    0.5 * np.sum(pr * (log_pr - log_pm), axis=1) + 0.5 * np.sum(pc * (log_pc - log_pm), axis=1),
                    0.0,
                )
                tv_b = 0.5 * np.sum(np.abs(pr - pc), axis=1)

                r_top2 = np.argpartition(zr, -2, axis=1)[:, -2:]
                rows = np.arange(n)
                v0 = zr[rows, r_top2[:, 0]]
                v1 = zr[rows, r_top2[:, 1]]
                swap = v1 > v0
                a1 = np.where(swap, r_top2[:, 1], r_top2[:, 0])
                a2 = np.where(swap, r_top2[:, 0], r_top2[:, 1])
                marg = zr[rows, a1].astype(np.float64) - zr[rows, a2].astype(np.float64)

                c_top5 = np.argpartition(zc, -5, axis=1)[:, -5:]
                c_a1 = c_top5[rows, np.argmax(zc[rows[:, None], c_top5], axis=1)]

                kl[si, t0:t1] = kl_b
                jsd[si, t0:t1] = jsd_b
                tv[si, t0:t1] = tv_b
                top1[si, t0:t1] = (c_a1 == a1).astype(np.float64)
                top5[si, t0:t1] = np.any(c_top5 == a1[:, None], axis=1).astype(np.float64)
                margin_ref[si, t0:t1] = marg
    finally:
        del mr, mc

    k_f = kl.reshape(-1)
    j_f = jsd.reshape(-1)
    t1_f = top1.reshape(-1)
    t5_f = top5.reshape(-1)
    m_f = margin_ref.reshape(-1)
    cf1_mask = m_f >= 1.0
    cf1 = float(np.mean(t1_f[cf1_mask] < 0.5) * 100.0) if np.any(cf1_mask) else 0.0
    return {
        "mean_kl_vs_nl_mnat": round(float(np.mean(k_f) * 1000.0), 3),
        "median_kl_vs_nl_mnat": round(float(np.median(k_f) * 1000.0), 3),
        "p99_kl_vs_nl_mnat": round(float(np.percentile(k_f, 99) * 1000.0), 3),
        "mean_jsd_vs_nl_mnat": round(float(np.mean(j_f) * 1000.0), 3),
        "mean_tv_vs_nl": round(float(np.mean(tv.reshape(-1))), 5),
        "top1_vs_nl_pct": round(float(np.mean(t1_f) * 100.0), 3),
        "top5_vs_nl_pct": round(float(np.mean(t5_f) * 100.0), 3),
        "confident_flips_1nat_pct": round(cf1, 4),
    }


def download_tier(model_alias: str, tier: str) -> Path:
    spec = MODEL_SPECS[model_alias]
    local_root = STAGE_ROOT / model_alias
    local_root.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    snapshot_download(
        spec["repo_id"],
        allow_patterns=[f"{tier}/*"],
        local_dir=str(local_root),
        max_workers=8,
    )
    tier_dir = local_root / tier
    dt = time.perf_counter() - t0
    sz_gb = (tier_dir / "model.frk1").stat().st_size / 1e9 if (tier_dir / "model.frk1").is_file() else 0.0
    print(f"  [dl] {model_alias}/{tier} ({sz_gb:.2f} GB) in {dt:.1f}s", flush=True)
    return tier_dir


def run_eval_logits(tier_dir: Path, flags: List[str], max_seq: int, probe_bin: Path, out_bin: Path) -> Dict[str, Any]:
    cmd = [
        XE_SERVE,
        "--model",
        str(tier_dir),
        "--kernels",
        KERNELS,
        "--max-seq",
        str(max_seq),
        "--eval-prefill-logits",
        str(probe_bin),
        str(out_bin),
        *flags,
    ]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        raise RuntimeError(f"xe-serve eval-prefill-logits failed (rc={r.returncode}):\n{txt[-2500:]}")
    eval_s = None
    m_ev = re.search(r"\[eval-prefill-logits\].*?in\s+([0-9.]+)s", txt)
    if m_ev:
        eval_s = float(m_ev.group(1))
    w_gib = None
    m_w = re.search(r"weights=([0-9.]+)\s*GiB", txt)
    if m_w:
        w_gib = float(m_w.group(1))
    return {
        "eval_wall_s": round(wall, 2),
        "eval_logits_s": round(eval_s, 2) if eval_s is not None else None,
        "vram_weights_gib": w_gib,
    }


def run_decode_smoke(tier_dir: Path, flags: List[str], max_seq: int) -> Dict[str, Any]:
    cmd = [
        XE_SERVE,
        "--model",
        str(tier_dir),
        "--kernels",
        KERNELS,
        "--max-seq",
        str(max_seq),
        "--prompt",
        "Write a short Python function is_prime(n) returning True if n is prime:\n```python\ndef is_prime(n: int) -> bool:\n",
        "--max-tokens",
        "48",
        "--temp",
        "0",
        *flags,
    ]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    txt = (r.stdout or "") + "\n" + (r.stderr or "")
    if r.returncode != 0:
        return {"ok": False, "error": txt[-600:]}
    tg_tok_s = None
    # Explicitly match decode/generation tok/s (never prefill or sam-tree tok/step)
    for pat in (
        r"\[decode\][^\n]*?([0-9.]+)\s*tok/s",
        r"(?:decode|decoded|gen(?:erated)?)[^0-9\n]*?([0-9.]+)\s*tok/s",
        r"tg\s*[:=]\s*([0-9.]+)\s*tok/s",
    ):
        matches = re.findall(pat, txt, flags=re.IGNORECASE)
        if matches:
            tg_tok_s = float(matches[-1])
            break
    if tg_tok_s is None:
        # Fallback: take last tok/s line that does NOT mention prefill/prompt
        for ln in reversed(txt.splitlines()):
            if "tok/s" in ln.lower() and "prefill" not in ln.lower() and "prompt" not in ln.lower():
                m_t = re.findall(r"([0-9.]+)\s*tok/s", ln, flags=re.IGNORECASE)
                if m_t:
                    tg_tok_s = float(m_t[-1])
                    break
    # Extract generated sample (stdout lines without [log] prefix)
    gen_lines = [ln for ln in (r.stdout or "").splitlines() if not ln.startswith("[") and "tok/s" not in ln and "weights=" not in ln]
    sample = "\n".join(gen_lines).strip()[:240]
    # Repetition / prompt-echo / collapse detector
    tokens_rough = sample.split()
    unique_ratio = (len(set(tokens_rough)) / max(1, len(tokens_rough))) if tokens_rough else 0.0
    bigrams = list(zip(tokens_rough, tokens_rough[1:]))
    bigram_unique_ratio = (len(set(bigrams)) / max(1, len(bigrams))) if bigrams else 1.0
    echoed_prompt = sample.lower().count("write a short python function") >= 1
    coherent = (
        (len(sample) >= 16)
        and (unique_ratio >= 0.30)
        and (bigram_unique_ratio >= 0.45)
        and (not echoed_prompt)
        and ("return" in sample or "if" in sample or "for" in sample or "range" in sample)
    )
    return {
        "ok": True,
        "b70_decode_tok_s": round(tg_tok_s, 2) if tg_tok_s is not None else None,
        "decode_wall_s": round(wall, 2),
        "coherent": bool(coherent),
        "sample_head": sample[:140],
    }


def save_results(data: Dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT_JSON.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(OUT_JSON)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="muse,inkling,qwen4,mistral")
    ap.add_argument("--tiers", default="", help="Optional comma-separated tier filter (e.g. nl,compact,q2,q2-xs)")
    ap.add_argument("--local-tier", action="append", default=[], help="Override tier path as model:tier:/abs/dir (never deleted)")
    ap.add_argument("--keep-nl-logits", action="store_true", help="Keep nl reference logits in LOGITS_DIR for later KL comparisons")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    local_overrides: Dict[Tuple[str, str], Path] = {}
    for item in args.local_tier:
        parts = item.split(":", 2)
        if len(parts) != 3:
            raise SystemExit(f"Invalid --local-tier {item!r}; expected model:tier:/path")
        local_overrides[(parts[0].strip(), parts[1].strip())] = Path(parts[2].strip())
    tier_filter = {t.strip() for t in args.tiers.split(",") if t.strip()}

    selected = [m.strip() for m in args.models.split(",") if m.strip()]
    results: Dict[str, Any] = {}
    if OUT_JSON.is_file():
        try:
            results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            results = {}
    results.setdefault("models", {})
    results["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # Build flat schedule of (model_alias, tier)
    schedule: List[Tuple[str, str]] = []
    for m in selected:
        spec = MODEL_SPECS[m]
        for t in spec["tiers"]:
            if tier_filter and t not in tier_filter:
                continue
            if args.skip_existing and t in results["models"].get(m, {}).get("tiers", {}) and results["models"][m]["tiers"][t].get("ok"):
                continue
            schedule.append((m, t))

    if not schedule:
        print("Nothing to run.")
        return 0

    STAGE_ROOT.mkdir(parents=True, exist_ok=True)
    LOGITS_DIR.mkdir(parents=True, exist_ok=True)

    t_all = time.perf_counter()
    probe_cache: Dict[str, Tuple[Path, np.ndarray]] = {}
    ref_logits_by_model: Dict[str, Path] = {}
    nl_ppl_by_model: Dict[str, float] = {}

    with ThreadPoolExecutor(max_workers=1) as dl_pool:
        next_fut: Optional[Tuple[Tuple[str, str], Future[Path]]] = None

        for idx, (m_alias, tier) in enumerate(schedule):
            spec = MODEL_SPECS[m_alias]
            m_entry = results["models"].setdefault(
                m_alias,
                {
                    "model_key": spec["model_key"],
                    "repo_id": spec["repo_id"],
                    "probe_s": len(DOMAINS),
                    "probe_l": spec["probe_l"],
                    "probe_tokens": len(DOMAINS) * (spec["probe_l"] - 1),
                    "tiers": {},
                },
            )

            # Wait for current tier download (or use local override)
            is_local = (m_alias, tier) in local_overrides
            if is_local:
                tier_dir = local_overrides[(m_alias, tier)]
            elif next_fut is not None and next_fut[0] == (m_alias, tier):
                tier_dir = next_fut[1].result()
                next_fut = None
            else:
                tier_dir = download_tier(m_alias, tier)

            # Kick off prefetch of next tier unless next tier is local or requires serial cleanup first
            if idx + 1 < len(schedule):
                nm, nt = schedule[idx + 1]
                if (nm, nt) not in local_overrides and nt not in MODEL_SPECS[nm]["serial_download_tiers"] and tier not in spec["serial_download_tiers"]:
                    next_fut = ((nm, nt), dl_pool.submit(download_tier, nm, nt))

            # Build probe tensor once per model (on its first tier)
            if m_alias not in probe_cache:
                p_bin = LOGITS_DIR / f"{m_alias}_probe.bin"
                ids_arr = build_probe_bin(tier_dir, spec["tokenizer"], spec["probe_l"], p_bin)
                probe_cache[m_alias] = (p_bin, ids_arr)
            p_bin, ids_arr = probe_cache[m_alias]

            out_bin = LOGITS_DIR / f"{m_alias}_{tier}_logits.bin"
            flags = spec["tier_flags"][tier]
            print(f"[EVAL] {m_alias}/{tier} (S={len(DOMAINS)}xL={spec['probe_l']}) ...", flush=True)
            t_ev0 = time.perf_counter()
            tier_rec: Dict[str, Any] = {
                "tier": tier,
                "frk1_bytes": (tier_dir / "model.frk1").stat().st_size,
            }
            try:
                ev_meta = run_eval_logits(tier_dir, flags, spec["max_seq"], p_bin, out_bin)
                nll_res = score_nll(out_bin, ids_arr)
                tier_rec.update(ev_meta)
                tier_rec["nll"] = nll_res
                ppl = float(nll_res["overall"]["ppl"])
                tier_rec["ppl"] = ppl
                tier_rec["tail_nll_cvar5"] = nll_res["overall"]["tail_nll_cvar5"]
                tier_rec["tail_nll_cvar1"] = nll_res["overall"]["tail_nll_cvar1"]

                if tier == "nl":
                    ref_logits_by_model[m_alias] = out_bin
                    nl_ppl_by_model[m_alias] = ppl
                    tier_rec["delta_ppl_vs_nl_pct"] = 0.0
                    tier_rec["vs_nl"] = {
                        "mean_kl_vs_nl_mnat": 0.0,
                        "mean_jsd_vs_nl_mnat": 0.0,
                        "top1_vs_nl_pct": 100.0,
                        "top5_vs_nl_pct": 100.0,
                        "confident_flips_1nat_pct": 0.0,
                    }
                else:
                    nl_ppl = nl_ppl_by_model.get(m_alias) or m_entry["tiers"].get("nl", {}).get("ppl")
                    if nl_ppl and nl_ppl > 0:
                        tier_rec["delta_ppl_vs_nl_pct"] = round((ppl - nl_ppl) / nl_ppl * 100.0, 2)
                    nl_bin_cached = ref_logits_by_model.get(m_alias) or (LOGITS_DIR / f"{m_alias}_nl_logits.bin")
                    if nl_bin_cached.is_file():
                        tier_rec["vs_nl"] = score_vs_ref(nl_bin_cached, out_bin)
                    if out_bin.is_file():
                        out_bin.unlink()

                # Fresh live decode speed & coherence smoke check
                dec_res = run_decode_smoke(tier_dir, flags, spec["max_seq"])
                tier_rec["decode_smoke"] = dec_res
                tier_rec["ok"] = True

                kl_s = tier_rec.get("vs_nl", {}).get("mean_kl_vs_nl_mnat", None)
                t1_s = tier_rec.get("vs_nl", {}).get("top1_vs_nl_pct", None)
                dp_s = tier_rec.get("delta_ppl_vs_nl_pct", None)
                tg_s = dec_res.get("b70_decode_tok_s")
                coh = dec_res.get("coherent")
                print(
                    f"[DONE] {m_alias}/{tier}: PPL={ppl:.4f} (dPPL={dp_s:+.2f}% vs nl) | "
                    f"KL={kl_s} mnat | Top1={t1_s}% | Tail1%={tier_rec['tail_nll_cvar1']} | "
                    f"tg={tg_s} tok/s coh={coh} | {time.perf_counter()-t_ev0:.1f}s",
                    flush=True,
                )
            except Exception as exc:
                tier_rec["ok"] = False
                tier_rec["error"] = str(exc)
                print(f"[FAIL] {m_alias}/{tier}: {exc}", flush=True)
                if out_bin.is_file() and tier != "nl":
                    out_bin.unlink()

            m_entry["tiers"][tier] = tier_rec
            results["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            save_results(results)

            # Immediately delete downloaded tier weights to free NVMe (never delete --local-tier!)
            if not is_local:
                shutil.rmtree(tier_dir, ignore_errors=True)

            # If this was the last tier of m_alias, unlink its nl reference logits bin unless --keep-nl-logits
            is_last_of_model = (idx + 1 == len(schedule)) or (schedule[idx + 1][0] != m_alias)
            if is_last_of_model and m_alias in ref_logits_by_model and not args.keep_nl_logits:
                ref_p = ref_logits_by_model.pop(m_alias)
                if ref_p.is_file():
                    ref_p.unlink()
                shutil.rmtree(STAGE_ROOT / m_alias, ignore_errors=True)

    if not args.keep_nl_logits:
        shutil.rmtree(STAGE_ROOT, ignore_errors=True)
    print(f"\n=== ALL {len(schedule)} TIERS FINISHED IN {(time.perf_counter()-t_all)/60.0:.1f} min -> {OUT_JSON} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
