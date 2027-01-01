#!/usr/bin/env python3
"""Reproducible KIndex / KaiBrix estimator comparing Frank `nl/` and `compact/`
against KIndex Pareto leaders across the 4 target models:
  - Qwen4-35B-A3B (`qwen4-35b-a3b`)
  - Muse-Glimmer-1.5-30B (`glimmer-1.5-30b`)
  - Inkling-2-Mini (`inkling-2-mini`)
  - Mistral 5 Nano (`mistral-5-nano`)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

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


def _load_measured_frank_arms(results_dir: Path) -> Dict[str, Dict[str, Dict[str, Any]]]:
    """Load real measured Frank telemetry from `results/*.json` when available."""
    measured: Dict[str, Dict[str, Dict[str, Any]]] = {}

    muse_p = results_dir / "colab_l4_muse_glimmer_30b_v2_marlin_svd.json"
    if muse_p.is_file():
        d = json.loads(muse_p.read_text(encoding="utf-8"))
        q = d.get("quantization", {})
        ev = d.get("eval_6domain", {})
        measured.setdefault("glimmer-1.5-30b", {})["nl"] = {
            "source": str(muse_p),
            "no_emb_gb": float(q.get("no_emb_gb", 16.226)),
            "effective_bpw": float(q.get("bpw_no_emb", 5.159)),
            "kl_mnat": float(ev.get("mean_kl_mnat", 8.208)),
            "delta_ppl_pct": float(ev.get("delta_ppl_pct", 0.319)),
        }

    qwen4_p = results_dir / "colab_l4_qwen4_35b_a3b_e2e.json"
    if qwen4_p.is_file():
        d = json.loads(qwen4_p.read_text(encoding="utf-8"))
        arm = d.get("arms", {}).get("frank_near_lossless", {})
        ev = arm.get("eval_6domain", {})
        if arm:
            measured.setdefault("qwen4-35b-a3b", {})["nl"] = {
                "source": str(qwen4_p),
                "no_emb_gb": float(arm.get("no_emb_gb", 20.144)),
                "effective_bpw": float(arm.get("bpw_no_emb", 4.546)),
                "kl_mnat": float(ev.get("mean_kl_mnat", 35.584)),
                "delta_ppl_pct": float(ev.get("delta_ppl_pct", -0.226)),
            }

    return measured


# Canonical Frank `nl/`, `compact/`, and `q2/` profile points across all 4 models
_DEFAULT_FRANK_TIERS: Dict[str, Dict[str, Dict[str, Any]]] = DEFAULT_FRANK_LADDER_PROFILES


def _select_competitor_benchmarks(
    curve: KIndexModelCurve,
) -> Dict[str, List[Dict[str, Any]]]:
    """Select representative KIndex Pareto leaders and stock-vLLM baselines for comparison."""
    pareto_rows = [
        {
            "label": c.label,
            "format": c.format,
            "no_emb_gb": round(c.no_emb_gb, 2),
            "w_emb_gb": round(c.w_emb_gb, 2),
            "score": round(c.score, 1),
            "kv": c.kv,
        }
        for c in curve.pareto
    ]
    legacy_formats = {"awq", "gptq", "nvfp4", "mxfp4", "autoround", "fp8", "fractional_q4"}
    legacy_best: Dict[str, KIndexCheckpoint] = {}
    for c in curve.all_checkpoints:
        fmt_l = c.format.lower()
        if fmt_l in legacy_formats and c.kv in ("BF16", "FP8-MLA"):
            prev = legacy_best.get(fmt_l)
            if prev is None or c.score > prev.score:
                legacy_best[fmt_l] = c
    legacy_rows = [
        {
            "label": c.label,
            "format": c.format,
            "no_emb_gb": round(c.no_emb_gb, 2),
            "w_emb_gb": round(c.w_emb_gb, 2),
            "score": round(c.score, 1),
            "kv": c.kv,
        }
        for c in sorted(legacy_best.values(), key=lambda x: x.no_emb_gb)
    ]
    return {"pareto": pareto_rows, "stock_vllm_legacy": legacy_rows}


def build_kindex_report(
    *,
    models: Optional[List[str]] = None,
    snapshot_path: Optional[Path] = None,
    results_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Build complete calibrated KIndex report JSON across target models."""
    _, snap_src = load_kindex_snapshot(snapshot_path=snapshot_path)
    curves = fit_all_kindex_models(snapshot_path=snapshot_path)
    res_dir = results_dir if results_dir is not None else (REPO_ROOT / "results")
    measured = _load_measured_frank_arms(res_dir)

    slugs = (
        [resolve_model_slug(m) for m in models]
        if models
        else list(TARGET_MODEL_SLUGS)
    )

    report_models: Dict[str, Any] = {}
    for slug in slugs:
        curve = curves[slug]
        tier_specs = dict(_DEFAULT_FRANK_TIERS[slug])
        for tier_name, m_data in measured.get(slug, {}).items():
            merged = dict(tier_specs.get(tier_name, {}))
            merged.update(m_data)
            tier_specs[tier_name] = merged

        frank_estimates: Dict[str, Any] = {}
        for tier_name in FRANK_LADDER_TIER_ORDER:
            spec = tier_specs[tier_name]
            est = curve.estimate(
                effective_bpw=spec.get("effective_bpw"),
                no_emb_gb=spec.get("no_emb_gb"),
                kl_mnat=spec.get("kl_mnat"),
                delta_ppl_pct=spec.get("delta_ppl_pct"),
            )
            entry = est.to_dict()
            entry["tier"] = tier_name
            entry["tier_label"] = spec.get("tier_label", f"Frank {tier_name}/")
            entry["source"] = spec.get("source", "projection")
            frank_estimates[tier_name] = entry

        comp = _select_competitor_benchmarks(curve)
        report_models[slug] = {
            "display_name": curve.display_name,
            "reference_repo": curve.reference_repo,
            "bf16_no_emb_gb": round(curve.bf16_no_emb_gb, 2),
            "score_ceiling": curve.score_ceiling,
            "residual_sigma": curve.residual_sigma,
            "frank": frank_estimates,
            "pareto_frontier": comp["pareto"],
            "stock_vllm_legacy": comp["stock_vllm_legacy"],
        }

    return {
        "schema_version": 1,
        "snapshot_source": snap_src,
        "models": report_models,
    }


def format_markdown_summary(report: Dict[str, Any]) -> str:
    """Render concise Markdown summary table comparing Frank vs KIndex Pareto leaders."""
    lines: List[str] = [
        "# KIndex / KaiBrix Calibration Summary (Frank R1)",
        "",
        f"Snapshot source: `{report['snapshot_source']}`",
        "",
        "| Model | Tier | no_emb (GB) | bpw | KL (mnat) | dPPL (%) | Est. KaiBrix | 95% Band | Nearest Pareto Leader |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]
    for slug, m in report["models"].items():
        for tier_name in FRANK_LADDER_TIER_ORDER:
            f = m["frank"][tier_name]
            kl_s = f"{f['kl_mnat']:.1f}" if f.get("kl_mnat") is not None else "-"
            ppl_s = f"{f['delta_ppl_pct']:+.2f}%" if f.get("delta_ppl_pct") is not None else "-"
            band = f"[{f['est_lo']:.1f}, {f['est_hi']:.1f}]"
            leader = f"{f['nearest_pareto_label']} ({f['nearest_pareto_gb']:.2f}G -> {f['nearest_pareto_score']:.1f})"
            lines.append(
                f"| {m['display_name']} | `{tier_name}/` | {f['no_emb_gb']:.2f} | {f['effective_bpw']:.2f} | "
                f"{kl_s} | {ppl_s} | **{f['score']:.1f}** | {band} | {leader} |"
            )

    lines.extend(["", "## Key KIndex Pareto Anchors", ""])
    for slug, m in report["models"].items():
        anchors = ", ".join(
            f"{p['no_emb_gb']:.2f}G={p['score']:.1f} ({p['format']})"
            for p in m["pareto_frontier"][:6]
        )
        lines.append(f"- **{m['display_name']}**: {anchors}")
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Estimate calibrated KIndex/KaiBrix scores for Frank nl/ and compact/ tiers."
    )
    parser.add_argument(
        "--snapshot",
        type=Path,
        default=None,
        help="Optional path to kindex_bootstrap.json (defaults to scratch snapshot or embedded fallback).",
    )
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help="Optional subset of model slugs (qwen4-35b-a3b glimmer-1.5-30b inkling-2-mini mistral-5-nano).",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional path to write full JSON report.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write Markdown summary.",
    )
    parser.add_argument(
        "--format",
        choices=("table", "json", "both"),
        default="table",
        help="Stdout output format.",
    )
    args = parser.parse_args(argv)

    report = build_kindex_report(models=args.models, snapshot_path=args.snapshot)
    md = format_markdown_summary(report)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.format in ("table", "both"):
        print(md)
    if args.format in ("json", "both"):
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
