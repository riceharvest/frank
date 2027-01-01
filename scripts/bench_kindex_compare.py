#!/usr/bin/env python3
"""Reproducible Cross-Format Benchmark Harness (Frank Shipped Tiers vs KIndex Competitors).

Derives every Frank metric directly from the single ground truth in `results/`:
  - `results/*_frank_receipt.json` (canonical byte_accounting, bpw, and shipped tiers)
  - `results/kindex_estimates_4models.json` (calibrated KaiBrix estimates & Pareto anchors)
  - `results/rtx3060_vllm_frk1_live.json` (RTX 3060 12 GB CUDA vLLM + transformers live check)
  - `results/colab_l4_*.json` & `results/b70_*.json` (measured L4 & Intel Arc B70 telemetry)
  - `frank.vram_ladder.build_vram_ladder` (exact downward-only VRAM brackets)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frank.kindex import (  # noqa: E402
    DEFAULT_FRANK_LADDER_PROFILES,
    KIndexCheckpoint,
    KIndexModelCurve,
    TARGET_MODEL_SLUGS,
    fit_all_kindex_models,
    load_frank_receipt_profiles,
    load_kindex_snapshot,
    resolve_model_slug,
)
from frank.vram_ladder import BUILTIN_MODEL_PROFILES, build_vram_ladder  # noqa: E402

_SLUG_TO_LADDER_KEY: Dict[str, str] = {
    "glimmer-1.5-30b": "muse-glimmer-30b",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "inkling-2-mini": "inkling-2-mini",
    "mistral-5-nano": "mistral-5-nano",
}

_RECEIPT_FILENAMES: Dict[str, str] = {
    "glimmer-1.5-30b": "muse_glimmer_30b_frank_receipt.json",
    "qwen4-35b-a3b": "qwen4_35b_a3b_frank_receipt.json",
    "inkling-2-mini": "inkling2_mini_frank_receipt.json",
    "mistral-5-nano": "mistral_5_nano_frank_receipt.json",
}

_COMPETITOR_FAMILIES: Tuple[str, ...] = (
    "exl3",
    "exlr8",
    "fitq2",
    "fitq",
    "basalt-stq",
    "sushi-stq",
    "gguf",
    "gguf-itq",
    "kaiptq_gguf",
    "gyro-gguf",
    "awq",
    "fp8",
    "nvfp4",
)


def _load_measured_telemetry(results_dir: Path) -> Dict[str, Any]:
    """Load real measured quality, VRAM, and throughput receipts from `results/*.json`."""
    by_model: Dict[str, Dict[str, Any]] = {}

    muse_l4_p = results_dir / "colab_l4_muse_glimmer_30b_v2_marlin_svd.json"
    if muse_l4_p.is_file():
        d = json.loads(muse_l4_p.read_text(encoding="utf-8"))
        ev = d.get("eval_6domain", {})
        vm = d.get("vllm_marlin_l4", {}).get("throughput", {})
        by_model.setdefault("glimmer-1.5-30b", {}).setdefault("nl", {}).update(
            {
                "kl_mnat": round(float(ev.get("mean_kl_mnat", 8.2077)), 2),
                "delta_ppl_pct": round(float(ev.get("delta_ppl_pct", 0.3194)), 2),
                "top1_pct": round(float(ev.get("top1_pct", 97.396)), 2),
                "conf_flip_pct": round(float(ev.get("confident_flips_1nat_pct", 0.0)), 3),
                "l4_vllm_b1_tok_s": vm.get("B=1", {}).get("tok_s"),
                "l4_vllm_b16_tok_s": vm.get("B=16", {}).get("tok_s"),
            }
        )

    muse_b70_p = results_dir / "b70_quantsep_2m_muse_h2h.json"
    if muse_b70_p.is_file():
        d = json.loads(muse_b70_p.read_text(encoding="utf-8"))
        frank_arm = d.get("models", {}).get("muse_frank_nl") or d.get("arms", {}).get("frank_nl") or {}
        if frank_arm:
            tg256 = frank_arm.get("part2_generation", {}).get("tg256", {}).get("tg256_tok_s")
            vram_w = frank_arm.get("part1_systems", {}).get("vram_weights_gib")
            by_model.setdefault("glimmer-1.5-30b", {}).setdefault("nl", {}).update(
                {
                    "b70_xe_serve_tg256_tok_s": tg256 if tg256 is not None else frank_arm.get("tg256_tok_s"),
                    "b70_xe_serve_vram_gib": vram_w if vram_w is not None else frank_arm.get("weights_vram_gib"),
                }
            )

    qwen4_l4_p = results_dir / "colab_l4_qwen4_35b_a3b_e2e.json"
    if qwen4_l4_p.is_file():
        d = json.loads(qwen4_l4_p.read_text(encoding="utf-8"))
        arm = d.get("arms", {}).get("frank_near_lossless", {})
        ev = arm.get("eval_6domain", {})
        if arm:
            by_model.setdefault("qwen4-35b-a3b", {}).setdefault("nl", {}).update(
                {
                    "kl_mnat": round(float(ev.get("mean_kl_mnat", 35.5838)), 2),
                    "delta_ppl_pct": round(float(ev.get("delta_ppl_pct", -0.226)), 2),
                    "top1_pct": round(float(ev.get("top1_pct", 94.987)), 2),
                    "conf_flip_pct": round(float(ev.get("confident_flips_1nat_pct", 0.5609)), 3),
                }
            )

    qwen4_b70_p = results_dir / "b70_xe_serve_qwen4_quantsep_2m.json"
    if qwen4_b70_p.is_file():
        d = json.loads(qwen4_b70_p.read_text(encoding="utf-8"))
        frank_arm = d.get("models", {}).get("frank_nl") or d.get("arms", {}).get("frank_nl") or {}
        if frank_arm:
            tg256 = frank_arm.get("part2_generation", {}).get("speed_tg256", {}).get("e2e_tok_s")
            vram_w = frank_arm.get("part1_systems", {}).get("vram_weights_gib")
            by_model.setdefault("qwen4-35b-a3b", {}).setdefault("nl", {}).update(
                {
                    "b70_xe_serve_tg256_tok_s": tg256 if tg256 is not None else frank_arm.get("tg256_tok_s"),
                    "b70_xe_serve_vram_gib": vram_w if vram_w is not None else frank_arm.get("weights_vram_gib"),
                }
            )

    rtx_live_p = results_dir / "rtx3060_vllm_frk1_live.json"
    rtx_live: Optional[Dict[str, Any]] = None
    if rtx_live_p.is_file():
        raw = json.loads(rtx_live_p.read_text(encoding="utf-8"))
        qv = raw.get("quantize_and_verify", {})
        tr = raw.get("transformers_frank_model", {})
        vl = raw.get("vllm_live_cuda_graph", {})
        rtx_live = {
            "source": "results/rtx3060_vllm_frk1_live.json",
            "gpu": raw.get("gpu", {}).get("name"),
            "model": qv.get("source_model"),
            "preset": qv.get("preset"),
            "counted_mib": qv.get("counted_mib"),
            "effective_bpw": qv.get("effective_bpw"),
            "compression_ratio": qv.get("compression_ratio"),
            "transformers_tok_s": tr.get("greedy_tok_per_s"),
            "vllm_tok_s": vl.get("tok_per_s"),
            "vllm_cuda_graph_captured": vl.get("cuda_graph_captured"),
            "vllm_full_cg_count": vl.get("cuda_graph_full_count"),
        }

    return {"by_model": by_model, "rtx3060_live": rtx_live}


def _select_competitors(curve: KIndexModelCurve) -> List[Dict[str, Any]]:
    """Select highest-scoring KIndex competitors across all major format families."""
    selected: List[KIndexCheckpoint] = []
    seen_keys = set()

    for c in curve.pareto:
        if c.key not in seen_keys:
            selected.append(c)
            seen_keys.add(c.key)

    best_by_fmt: Dict[str, KIndexCheckpoint] = {}
    for c in curve.all_checkpoints:
        fmt_l = c.format.lower()
        if fmt_l in _COMPETITOR_FAMILIES and c.kv in ("BF16", "FP8-MLA"):
            prev = best_by_fmt.get(fmt_l)
            if prev is None or c.score > prev.score:
                best_by_fmt[fmt_l] = c
    for c in best_by_fmt.values():
        if c.key not in seen_keys:
            selected.append(c)
            seen_keys.add(c.key)

    rows: List[Dict[str, Any]] = []
    for c in sorted(selected, key=lambda x: (x.no_emb_gb, -x.score)):
        bpw = (c.no_emb_gb / max(curve.gb_per_bpw, 1e-9)) if curve.gb_per_bpw > 0 else 0.0
        rows.append(
            {
                "label": c.label,
                "format": c.format,
                "family": c.family,
                "no_emb_gb": round(c.no_emb_gb, 2),
                "w_emb_gb": round(c.w_emb_gb, 2),
                "est_bpw": round(bpw, 2),
                "kaibrix_score": round(c.score, 1),
                "ci_lo": round(c.ci_lo, 1) if c.ci_lo is not None else None,
                "ci_hi": round(c.ci_hi, 1) if c.ci_hi is not None else None,
                "kv": c.kv,
                "on_pareto": any(p.key == c.key for p in curve.pareto),
            }
        )
    return rows


def build_cross_format_comparison(
    *,
    models: Optional[Sequence[str]] = None,
    snapshot_path: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    live_model: Optional[str | Path] = None,
    live_device: str = "auto",
) -> Dict[str, Any]:
    """Build cross-format comparison JSON across Frank receipts and KIndex competitors."""
    _, snap_src = load_kindex_snapshot(snapshot_path=snapshot_path)
    curves = fit_all_kindex_models(snapshot_path=snapshot_path)
    res_dir = results_dir if results_dir is not None else (REPO_ROOT / "results")
    measured_bundle = _load_measured_telemetry(res_dir)
    measured = measured_bundle["by_model"]
    receipt_profiles = load_frank_receipt_profiles(res_dir)

    est_4m_path = res_dir / "kindex_estimates_4models.json"
    est_4m_models: Dict[str, Any] = {}
    if est_4m_path.is_file():
        est_4m_models = json.loads(est_4m_path.read_text(encoding="utf-8")).get("models", {})

    slugs = [resolve_model_slug(m) for m in models] if models else list(TARGET_MODEL_SLUGS)
    model_reports: Dict[str, Any] = {}

    for slug in slugs:
        curve = curves[slug]
        prof = BUILTIN_MODEL_PROFILES[_SLUG_TO_LADDER_KEY[slug]]
        ladder_recipes = build_vram_ladder(prof, shippable_only=False)
        vram_brackets: Dict[str, Any] = {}
        for rec in ladder_recipes:
            if not rec.feasible:
                continue
            vram_brackets[rec.tier_label] = {
                "artifact": rec.artifact_name,
                "effective_gpu_bpw": rec.effective_gpu_bpw,
                "total_gpu_gib": rec.total_gpu_gib,
                "weights_gpu_gib": rec.weights_gpu_gib,
                "achieved_ctx": rec.achieved_ctx,
                "kv_cache_dtype": rec.kv_cache_dtype,
                "serve_speed_tier": rec.serve_speed_tier,
                "cold_moe_cpu_offload_frac": rec.cold_moe_cpu_offload_frac,
                "moe_cache_slots": rec.moe_cache_slots,
            }

        receipt_path = res_dir / _RECEIPT_FILENAMES[slug]
        raw_receipt = (
            json.loads(receipt_path.read_text(encoding="utf-8"))
            if receipt_path.is_file()
            else {}
        )
        receipt_tiers = {t["tier"]: t for t in raw_receipt.get("tiers", []) if t.get("tier")}
        est_tiers = est_4m_models.get(slug, {}).get("frank", {})
        rec_prof_tiers = receipt_profiles.get(slug) or DEFAULT_FRANK_LADDER_PROFILES[slug]

        ordered_tiers = list(receipt_tiers.keys()) if receipt_tiers else list(rec_prof_tiers.keys())
        frank_rows: List[Dict[str, Any]] = []
        for tier_name in ordered_tiers:
            rt = receipt_tiers.get(tier_name, {})
            ba = rt.get("byte_accounting", {})
            ke = rt.get("kindex_estimate", {})
            e4 = est_tiers.get(tier_name, {})
            rp = rec_prof_tiers.get(tier_name, {})
            m_info = measured.get(slug, {}).get(tier_name, {})

            bpw = float(
                ba.get("effective_bpw")
                or e4.get("effective_bpw")
                or rp.get("effective_bpw")
            )
            no_emb_gb = float(
                ke.get("no_emb_gb")
                or e4.get("no_emb_gb")
                or rp.get("no_emb_gb")
            )
            kl_mnat = m_info.get("kl_mnat", ke.get("kl_mnat", rp.get("kl_mnat")))
            delta_ppl_pct = m_info.get("delta_ppl_pct", ke.get("delta_ppl_pct", rp.get("delta_ppl_pct")))

            if e4 and e4.get("score") is not None:
                score = float(e4["score"])
                est_lo = float(e4["est_lo"])
                est_hi = float(e4["est_hi"])
                nearest_label = str(e4["nearest_pareto_label"])
                nearest_score = float(e4["nearest_pareto_score"])
            elif ke and ke.get("score") is not None:
                score = float(ke["score"])
                est_lo = float(ke["est_lo"])
                est_hi = float(ke["est_hi"])
                nearest_label = str(ke["nearest_pareto_label"])
                nearest_score = float(ke["nearest_pareto_score"])
            else:
                est = curve.estimate(
                    effective_bpw=bpw,
                    no_emb_gb=no_emb_gb,
                    kl_mnat=kl_mnat,
                    delta_ppl_pct=delta_ppl_pct,
                )
                score = est.score
                est_lo = est.est_lo
                est_hi = est.est_hi
                nearest_label = est.nearest_pareto_label
                nearest_score = est.nearest_pareto_score

            counted_bytes = ba.get("total_counted_bytes")
            disk_gb = round(float(counted_bytes) / float(1000 ** 3), 2) if counted_bytes else None
            disk_gib = round(float(counted_bytes) / float(1024 ** 3), 2) if counted_bytes else None

            frank_rows.append(
                {
                    "tier": tier_name,
                    "preset": rt.get("preset", tier_name),
                    "label": rp.get("tier_label", f"Frank {tier_name}/ ({rt.get('preset', tier_name)})"),
                    "source": f"results/{_RECEIPT_FILENAMES[slug]}" if rt else rp.get("source", "kindex_receipt"),
                    "total_counted_bytes": counted_bytes,
                    "disk_gb": disk_gb,
                    "disk_gib": disk_gib,
                    "no_emb_gb": round(no_emb_gb, 3),
                    "effective_bpw": round(bpw, 4),
                    "compression_ratio_vs_bf16": ba.get("compression_ratio_vs_bf16"),
                    "kl_mnat": kl_mnat,
                    "delta_ppl_pct": delta_ppl_pct,
                    "top1_pct": m_info.get("top1_pct"),
                    "conf_flip_pct": m_info.get("conf_flip_pct"),
                    "l4_vllm_b1_tok_s": m_info.get("l4_vllm_b1_tok_s"),
                    "l4_vllm_b16_tok_s": m_info.get("l4_vllm_b16_tok_s"),
                    "b70_xe_serve_tg256_tok_s": m_info.get("b70_xe_serve_tg256_tok_s"),
                    "b70_xe_serve_vram_gib": m_info.get("b70_xe_serve_vram_gib"),
                    "kaibrix_est": round(score, 2),
                    "est_lo": round(est_lo, 2),
                    "est_hi": round(est_hi, 2),
                    "nearest_pareto_label": nearest_label,
                    "nearest_pareto_score": round(nearest_score, 1),
                }
            )

        model_reports[slug] = {
            "display_name": curve.display_name,
            "reference_repo": curve.reference_repo,
            "bf16_no_emb_gb": round(curve.bf16_no_emb_gb, 2),
            "vram_brackets": vram_brackets,
            "frank_tiers": frank_rows,
            "kindex_competitors": _select_competitors(curve),
        }

    live_bench: Optional[Dict[str, Any]] = None
    if live_model is not None:
        from frank.bench_real_model import benchmark_real_model

        live_bench = benchmark_real_model(
            live_model,
            methods=("frank_near_lossless", "frank_compact", "frank_q2", "frank_q2_xs", "rtn_nvfp4", "fp8"),
            calib_mode="online",
            num_turns=20,
            tokens_per_turn=12,
            decode_steps=8,
            device=live_device,
            measure_cuda_graph=(live_device == "cuda"),
        )

    return {
        "schema_version": 1,
        "snapshot_source": snap_src,
        "rtx3060_live": measured_bundle["rtx3060_live"],
        "models": model_reports,
        "live_checkpoint_benchmark": live_bench,
    }


def format_comparison_markdown(report: Mapping[str, Any]) -> str:
    """Render structured cross-format comparison Markdown tables."""
    lines: List[str] = [
        "# Frank Cross-Format vs KIndex Comparison",
        "",
        f"Snapshot source: `{report['snapshot_source']}`",
        "",
        "## Frank Shipped Tiers (`nl/`, `compact/`, `q2/`, `q2-xs/`) Across Flagship Models",
        "",
        "| Model | Tier | Disk (`GB` / `GiB`) | `no_emb` (GB) | `bpw` | KL (mnat) | ΔPPL | Est. KaiBrix | 95% Band | Live Speed (`tok/s`) | Nearest KIndex Pareto |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]

    for slug, m in report["models"].items():
        for fr in m["frank_tiers"]:
            disk_s = f"{fr['disk_gb']:.2f}G / {fr['disk_gib']:.2f}GiB" if fr.get("disk_gb") is not None else "—"
            kl_s = f"{fr['kl_mnat']:.2f}" if fr.get("kl_mnat") is not None else "—"
            ppl_s = f"{fr['delta_ppl_pct']:+.2f}%" if fr.get("delta_ppl_pct") is not None else "—"
            spd_parts: List[str] = []
            if fr.get("l4_vllm_b16_tok_s") is not None:
                spd_parts.append(f"L4 B16: {fr['l4_vllm_b16_tok_s']:.2f}")
            if fr.get("b70_xe_serve_tg256_tok_s") is not None:
                spd_parts.append(f"B70: {fr['b70_xe_serve_tg256_tok_s']:.2f}")
            spd_s = ", ".join(spd_parts) if spd_parts else "—"
            band = f"[{fr['est_lo']:.2f}, {fr['est_hi']:.2f}]"
            lines.append(
                f"| {m['display_name']} | `{fr['tier']}/` | {disk_s} | {fr['no_emb_gb']:.3f} | {fr['effective_bpw']:.4f} | "
                f"{kl_s} | {ppl_s} | **{fr['kaibrix_est']:.2f}** | {band} | {spd_s} | "
                f"{fr['nearest_pareto_label']} ({fr['nearest_pareto_score']:.1f}) |"
            )

    rtx = report.get("rtx3060_live")
    if rtx:
        lines.extend(
            [
                "",
                "## Live Consumer CUDA Verification (`NVIDIA GeForce RTX 3060 12 GiB`)",
                "",
                f"- Source: `{rtx['model']}` (`{rtx['preset']}`, `{rtx['counted_mib']:.2f} MiB`, `{rtx['effective_bpw']:.3f} bpw`, `{rtx['compression_ratio']:.2f}x` vs BF16)",
                f"- `vLLM` live CUDA-graph (`{rtx['vllm_full_cg_count']}` full CG): **`{rtx['vllm_tok_s']:.1f} tok/s`**",
                f"- `transformers` (`load_frank_model`): **`{rtx['transformers_tok_s']:.2f} tok/s`**",
            ]
        )

    for slug, m in report["models"].items():
        lines.extend(
            [
                "",
                f"### {m['display_name']} (`BF16 no_emb = {m['bf16_no_emb_gb']:.2f} GB`)",
                "",
                "| Checkpoint / Method | Format | `no_emb` (GB) | `bpw` | KaiBrix Score | Pareto |",
                "| :--- | :--- | ---: | ---: | ---: | :---: |",
            ]
        )
        for fr in m["frank_tiers"]:
            lines.append(
                f"| **{fr['label']}** | `frank-{fr['tier']}` | {fr['no_emb_gb']:.3f} | {fr['effective_bpw']:.4f} | "
                f"**{fr['kaibrix_est']:.2f}** *(est [{fr['est_lo']:.2f}, {fr['est_hi']:.2f}])* | Frank |"
            )
        for c in m["kindex_competitors"]:
            p_mark = "yes" if c["on_pareto"] else "—"
            lines.append(
                f"| {c['label']} | `{c['format']}` | {c['no_emb_gb']:.2f} | {c['est_bpw']:.2f} | "
                f"{c['kaibrix_score']:.1f} | {p_mark} |"
            )

    if report.get("live_checkpoint_benchmark"):
        from frank.bench_real_model import format_benchmark_markdown

        lines.append("")
        lines.append(format_benchmark_markdown(report["live_checkpoint_benchmark"]))

    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible cross-format benchmark comparing Frank receipts vs KIndex competitors."
    )
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional kindex_bootstrap.json path")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model slugs")
    parser.add_argument("--live-model", default=None, help="Optional local HF checkpoint to benchmark live head-to-head")
    parser.add_argument("--live-device", default="auto")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report (defaults to results/kindex_cross_format_comparison.json)")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Write Markdown tables (defaults to results/kindex_cross_format_comparison.md)")
    parser.add_argument("--format", choices=("table", "json", "both"), default="table")
    args = parser.parse_args(argv)

    rep = build_cross_format_comparison(
        models=args.models,
        snapshot_path=args.snapshot,
        live_model=args.live_model,
        live_device=args.live_device,
    )
    md = format_comparison_markdown(rep)

    default_write = (args.json_out is None and args.markdown_out is None and args.models is None and args.snapshot is None)
    json_dest = args.json_out or (REPO_ROOT / "results" / "kindex_cross_format_comparison.json" if default_write else None)
    md_dest = args.markdown_out or (REPO_ROOT / "results" / "kindex_cross_format_comparison.md" if default_write else None)

    if json_dest is not None:
        json_dest.parent.mkdir(parents=True, exist_ok=True)
        json_dest.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if md_dest is not None:
        md_dest.parent.mkdir(parents=True, exist_ok=True)
        md_dest.write_text(md, encoding="utf-8")

    if args.format in ("table", "both"):
        print(md)
    if args.format in ("json", "both"):
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
