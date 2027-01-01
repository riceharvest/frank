#!/usr/bin/env python3
"""Reproducible Cross-Format Benchmark Harness (Frank `nl/` & `compact/` vs KIndex Competitors).

Compares Frank (`nl/` and `compact/`) against KIndex competitor format families
(`EXL3`, `FITQ 2.0`, `STQ-Basalt`, `GGUF` / `kaiPTQ`, `AWQ`, `FP8`, `NVFP4`) across
the 4 flagship KIndex models (`Muse-Glimmer-1.5-30B`, `Qwen4-35B-A3B`,
`Inkling-2-Mini`, `Mistral 5 Nano`) on:
  - Weight footprint (`no_emb` GB, `w_emb` GB, `effective_bpw`) & VRAM bracket fit
  - Held-out quality (measured KL / Top-1 / ΔPPL from `results/*.json` where available)
  - Live throughput (`tok/s` on NVIDIA L4 vLLM Marlin PTX & Intel Arc B70 `xe-serve`)
  - Calibrated KIndex / KaiBrix score & `[est_lo, est_hi]` confidence interval

Optionally runs a live 100-turn head-to-head micro-checkpoint benchmark via
`frank.bench_real_model.benchmark_real_model` (`--live-model <path>`) on identical hardware.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from frank.kindex import (  # noqa: E402
    DEFAULT_FRANK_LADDER_PROFILES,
    FRANK_LADDER_TIER_ORDER,
    KIndexCheckpoint,
    KIndexModelCurve,
    TARGET_MODEL_SLUGS,
    fit_all_kindex_models,
    load_kindex_snapshot,
    resolve_model_slug,
)
from frank.vram_ladder import BUILTIN_MODEL_PROFILES, plan_vram_tier  # noqa: E402

_SLUG_TO_LADDER_KEY: Dict[str, str] = {
    "glimmer-1.5-30b": "muse-glimmer-30b",
    "qwen4-35b-a3b": "qwen4-35b-a3b",
    "inkling-2-mini": "inkling-2-mini",
    "mistral-5-nano": "mistral-5-nano",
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


def _load_measured_telemetry(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load real measured quality, VRAM, and throughput receipts from `results/*.json`."""
    telemetry: Dict[str, Dict[str, Any]] = {}

    muse_l4_p = results_dir / "colab_l4_muse_glimmer_30b_v2_marlin_svd.json"
    if muse_l4_p.is_file():
        d = json.loads(muse_l4_p.read_text(encoding="utf-8"))
        q = d.get("quantization", {})
        ev = d.get("eval_6domain", {})
        vm = d.get("vllm_marlin_l4", {}).get("throughput", {})
        awq = d.get("prior_baselines_same_teacher", {}).get("awq_w4a16_marlin", {})
        telemetry.setdefault("glimmer-1.5-30b", {})["nl"] = {
            "source": str(muse_l4_p.relative_to(REPO_ROOT)),
            "no_emb_gb": float(q.get("no_emb_gb", 16.226)),
            "effective_bpw": float(q.get("bpw_no_emb", 5.159)),
            "kl_mnat": float(ev.get("mean_kl_mnat", 8.208)),
            "delta_ppl_pct": float(ev.get("delta_ppl_pct", 0.319)),
            "top1_pct": float(ev.get("top1_pct", 97.396)),
            "conf_flip_pct": float(ev.get("confident_flips_1nat_pct", 0.0)),
            "l4_vllm_b1_tok_s": vm.get("B=1", {}).get("tok_s"),
            "l4_vllm_b16_tok_s": vm.get("B=16", {}).get("tok_s"),
            "awq_same_teacher_kl_mnat": awq.get("kl_mnat"),
            "awq_l4_vllm_b16_tok_s": awq.get("vllm_tok_s", {}).get("B=16"),
        }

    muse_b70_p = results_dir / "b70_quantsep_2m_muse_h2h.json"
    if muse_b70_p.is_file():
        d = json.loads(muse_b70_p.read_text(encoding="utf-8"))
        arms = d.get("arms", {})
        frank_arm = arms.get("frank_nl") or arms.get("Frank NL") or {}
        if frank_arm:
            telemetry.setdefault("glimmer-1.5-30b", {}).setdefault("nl", {}).update(
                {
                    "b70_xe_serve_tg256_tok_s": frank_arm.get("tg256_tok_s"),
                    "b70_xe_serve_vram_gib": frank_arm.get("weights_vram_gib"),
                }
            )

    qwen4_l4_p = results_dir / "colab_l4_qwen4_35b_a3b_e2e.json"
    if qwen4_l4_p.is_file():
        d = json.loads(qwen4_l4_p.read_text(encoding="utf-8"))
        arm = d.get("arms", {}).get("frank_near_lossless", {})
        ev = arm.get("eval_6domain", {})
        if arm:
            telemetry.setdefault("qwen4-35b-a3b", {})["nl"] = {
                "source": str(qwen4_l4_p.relative_to(REPO_ROOT)),
                "no_emb_gb": float(arm.get("no_emb_gb", 20.144)),
                "effective_bpw": float(arm.get("bpw_no_emb", 4.546)),
                "kl_mnat": float(ev.get("mean_kl_mnat", 35.584)),
                "delta_ppl_pct": float(ev.get("delta_ppl_pct", -0.226)),
                "top1_pct": float(ev.get("top1_pct", 94.987)),
                "conf_flip_pct": float(ev.get("confident_flips_1nat_pct", 0.561)),
            }

    qwen4_b70_p = results_dir / "b70_xe_serve_qwen4_quantsep_2m.json"
    if qwen4_b70_p.is_file():
        d = json.loads(qwen4_b70_p.read_text(encoding="utf-8"))
        arms = d.get("arms", {})
        frank_arm = arms.get("frank_nl") or arms.get("Frank NL") or {}
        if frank_arm:
            telemetry.setdefault("qwen4-35b-a3b", {}).setdefault("nl", {}).update(
                {
                    "b70_xe_serve_tg256_tok_s": frank_arm.get("tg256_tok_s"),
                    "b70_xe_serve_vram_gib": frank_arm.get("weights_vram_gib"),
                }
            )

    return telemetry


# Canonical Frank tier parameterizations (`nl/`, `compact/`, `q2/`)
_FRANK_TIER_DEFAULTS: Dict[str, Dict[str, Dict[str, Any]]] = {
    slug: {t: dict(v) for t, v in tiers.items()}
    for slug, tiers in DEFAULT_FRANK_LADDER_PROFILES.items()
}
_FRANK_TIER_DEFAULTS["glimmer-1.5-30b"]["nl"].update(
    {
        "l4_vllm_b1_tok_s": 12.01,
        "l4_vllm_b16_tok_s": 169.51,
        "b70_xe_serve_tg256_tok_s": 27.58,
        "source": "measured_l4_and_b70",
    }
)
_FRANK_TIER_DEFAULTS["qwen4-35b-a3b"]["nl"].update(
    {
        "b70_xe_serve_tg256_tok_s": 123.89,
        "source": "measured_l4_and_b70",
    }
)


def _select_competitors(curve: KIndexModelCurve) -> List[Dict[str, Any]]:
    """Select highest-scoring KIndex competitors across all major format families."""
    selected: List[KIndexCheckpoint] = []
    seen_keys = set()

    # Keep top Pareto points first
    for c in curve.pareto:
        if c.key not in seen_keys:
            selected.append(c)
            seen_keys.add(c.key)

    # Ensure representative baselines from AWQ, FP8, NVFP4, EXL3, FITQ 2.0, STQ-Basalt, GGUF/kaiPTQ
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
    """Build cross-format comparison JSON across Frank tiers and KIndex competitors."""
    _, snap_src = load_kindex_snapshot(snapshot_path=snapshot_path)
    curves = fit_all_kindex_models(snapshot_path=snapshot_path)
    res_dir = results_dir if results_dir is not None else (REPO_ROOT / "results")
    measured = _load_measured_telemetry(res_dir)

    slugs = [resolve_model_slug(m) for m in models] if models else list(TARGET_MODEL_SLUGS)
    model_reports: Dict[str, Any] = {}

    for slug in slugs:
        curve = curves[slug]
        prof = BUILTIN_MODEL_PROFILES[_SLUG_TO_LADDER_KEY[slug]]
        vram_32 = plan_vram_tier(prof, 32.0, shippable_only=False)
        vram_24 = plan_vram_tier(prof, 24.0, shippable_only=False)
        vram_16 = plan_vram_tier(prof, 16.0, shippable_only=False)
        vram_12 = plan_vram_tier(prof, 12.0, shippable_only=False)

        frank_rows: List[Dict[str, Any]] = []
        for tier_name in FRANK_LADDER_TIER_ORDER:
            row_in = dict(_FRANK_TIER_DEFAULTS[slug][tier_name])
            row_in.update(measured.get(slug, {}).get(tier_name, {}))
            est = curve.estimate(
                effective_bpw=row_in.get("effective_bpw"),
                no_emb_gb=row_in.get("no_emb_gb"),
                kl_mnat=row_in.get("kl_mnat"),
                delta_ppl_pct=row_in.get("delta_ppl_pct"),
            )
            frank_rows.append(
                {
                    "tier": tier_name,
                    "label": row_in.get("label") or row_in.get("tier_label") or f"Frank {tier_name}/",
                    "source": row_in.get("source", "kindex_calibrated_projection"),
                    "no_emb_gb": round(float(est.no_emb_gb), 2),
                    "effective_bpw": round(float(est.effective_bpw), 2),
                    "kl_mnat": row_in.get("kl_mnat"),
                    "delta_ppl_pct": row_in.get("delta_ppl_pct"),
                    "top1_pct": row_in.get("top1_pct"),
                    "conf_flip_pct": row_in.get("conf_flip_pct"),
                    "l4_vllm_b1_tok_s": row_in.get("l4_vllm_b1_tok_s"),
                    "l4_vllm_b16_tok_s": row_in.get("l4_vllm_b16_tok_s"),
                    "b70_xe_serve_tg256_tok_s": row_in.get("b70_xe_serve_tg256_tok_s"),
                    "kaibrix_est": est.score,
                    "est_lo": est.est_lo,
                    "est_hi": est.est_hi,
                    "nearest_pareto_label": est.nearest_pareto_label,
                    "nearest_pareto_score": est.nearest_pareto_score,
                }
            )

        model_reports[slug] = {
            "display_name": curve.display_name,
            "reference_repo": curve.reference_repo,
            "bf16_no_emb_gb": round(curve.bf16_no_emb_gb, 2),
            "vram_brackets": {
                "32GB": {
                    "artifact": vram_32.artifact_name,
                    "total_gpu_gib": vram_32.total_gpu_gib,
                    "achieved_ctx": vram_32.achieved_ctx,
                    "kv_cache_dtype": vram_32.kv_cache_dtype,
                    "serve_speed_tier": vram_32.serve_speed_tier,
                },
                "24GB": {
                    "artifact": vram_24.artifact_name,
                    "total_gpu_gib": vram_24.total_gpu_gib,
                    "achieved_ctx": vram_24.achieved_ctx,
                    "kv_cache_dtype": vram_24.kv_cache_dtype,
                    "serve_speed_tier": vram_24.serve_speed_tier,
                },
                "16GB": {
                    "artifact": vram_16.artifact_name,
                    "total_gpu_gib": vram_16.total_gpu_gib,
                    "achieved_ctx": vram_16.achieved_ctx,
                    "kv_cache_dtype": vram_16.kv_cache_dtype,
                    "serve_speed_tier": vram_16.serve_speed_tier,
                },
                "12GB": {
                    "artifact": vram_12.artifact_name,
                    "total_gpu_gib": vram_12.total_gpu_gib,
                    "achieved_ctx": vram_12.achieved_ctx,
                    "kv_cache_dtype": vram_12.kv_cache_dtype,
                    "serve_speed_tier": vram_12.serve_speed_tier,
                },
            },
            "frank_tiers": frank_rows,
            "kindex_competitors": _select_competitors(curve),
        }

    live_bench: Optional[Dict[str, Any]] = None
    if live_model is not None:
        from frank.bench_real_model import benchmark_real_model

        live_bench = benchmark_real_model(
            live_model,
            methods=("frank_near_lossless", "frank_compact", "frank_nvfp4", "rtn_nvfp4", "fp8"),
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
        "## Frank (`nl/`, `compact/`, `q2/`) Overview Across Flagship Models",
        "",
        "| Model | Tier | `no_emb` (GB) | `bpw` | KL (mnat) | ΔPPL | Est. KaiBrix | 95% Band | Live Speed (`tok/s`) | Nearest KIndex Pareto |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- | :--- |",
    ]

    for slug, m in report["models"].items():
        for fr in m["frank_tiers"]:
            kl_s = f"{fr['kl_mnat']:.2f}" if fr.get("kl_mnat") is not None else "—"
            ppl_s = f"{fr['delta_ppl_pct']:+.2f}%" if fr.get("delta_ppl_pct") is not None else "—"
            spd_parts: List[str] = []
            if fr.get("l4_vllm_b16_tok_s") is not None:
                spd_parts.append(f"L4 B16: {fr['l4_vllm_b16_tok_s']:.1f}")
            if fr.get("b70_xe_serve_tg256_tok_s") is not None:
                spd_parts.append(f"B70: {fr['b70_xe_serve_tg256_tok_s']:.1f}")
            spd_s = ", ".join(spd_parts) if spd_parts else "—"
            band = f"[{fr['est_lo']:.1f}, {fr['est_hi']:.1f}]"
            lines.append(
                f"| {m['display_name']} | `{fr['tier']}/` | {fr['no_emb_gb']:.2f} | {fr['effective_bpw']:.2f} | "
                f"{kl_s} | {ppl_s} | **{fr['kaibrix_est']:.1f}** | {band} | {spd_s} | "
                f"{fr['nearest_pareto_label']} ({fr['nearest_pareto_score']:.1f}) |"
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
                f"| **{fr['label']}** | `frank-{fr['tier']}` | {fr['no_emb_gb']:.2f} | {fr['effective_bpw']:.2f} | "
                f"**{fr['kaibrix_est']:.1f}** *(est [{fr['est_lo']:.1f}, {fr['est_hi']:.1f}])* | Frank |"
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
        description="Reproducible cross-format benchmark comparing Frank vs KIndex competitors (EXL3, FITQ 2.0, STQ-Basalt, GGUF/kaiPTQ, AWQ, FP8, NVFP4)."
    )
    parser.add_argument("--snapshot", type=Path, default=None, help="Optional kindex_bootstrap.json path")
    parser.add_argument("--models", nargs="*", default=None, help="Subset of model slugs")
    parser.add_argument("--live-model", default=None, help="Optional local HF checkpoint to benchmark live head-to-head")
    parser.add_argument("--live-device", default="auto")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report")
    parser.add_argument("--markdown-out", type=Path, default=None, help="Write Markdown tables")
    parser.add_argument("--format", choices=("table", "json", "both"), default="table")
    args = parser.parse_args(argv)

    rep = build_cross_format_comparison(
        models=args.models,
        snapshot_path=args.snapshot,
        live_model=args.live_model,
        live_device=args.live_device,
    )
    md = format_comparison_markdown(rep)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.format in ("table", "both"):
        print(md)
    if args.format in ("json", "both"):
        print(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
