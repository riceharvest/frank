"""Tests for Milestone M1 KIndex / KaiBrix estimator and `scripts/estimate_kindex.py`."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from frank.kindex import (
    DEFAULT_KINDEX_SNAPSHOT_PATH,
    MonotonePCHIP,
    TARGET_MODEL_SLUGS,
    estimate_frank_ladder,
    estimate_kaibrix_score,
    fit_all_kindex_models,
    fit_kindex_model,
    load_kindex_snapshot,
)


def test_pareto_anchors_match_kindex_bootstrap_and_embedded_fallback(tmp_path: Path):
    # Verify both live snapshot (if present) and forced embedded fallback (missing path)
    missing_snap = tmp_path / "nonexistent_kindex.json"
    sources = [missing_snap]
    if DEFAULT_KINDEX_SNAPSHOT_PATH.is_file():
        sources.append(None)

    expected_anchors = {
        "glimmer-1.5-30b": [(10.48, 88.5), (12.05, 92.3), (13.32, 94.1), (13.61, 96.1), (14.74, 98.5)],
        "qwen4-35b-a3b": [(12.21, 78.6), (14.44, 87.9), (15.95, 89.9), (16.52, 90.2), (18.78, 94.0), (19.71, 95.0)],
        "inkling-2-mini": [(7.74, 88.6), (10.46, 96.1), (11.67, 97.1), (13.69, 97.9)],
        "mistral-5-nano": [(26.75, 83.2), (31.25, 88.1), (34.92, 88.6), (37.30, 94.5), (43.04, 97.4)],
    }

    for src in sources:
        curves = fit_all_kindex_models(snapshot_path=src)
        assert set(curves.keys()) == set(TARGET_MODEL_SLUGS)
        for slug, anchors in expected_anchors.items():
            curve = curves[slug]
            pareto_map = {round(c.no_emb_gb, 2): c.score for c in curve.pareto}
            for gb, sc in anchors:
                assert gb in pareto_map, f"{slug} missing anchor {gb}G"
                assert math.isclose(pareto_map[gb], sc, abs_tol=0.15)
                est = curve.estimate(no_emb_gb=gb)
                assert math.isclose(est.score, sc, abs_tol=0.2)
                assert 0.0 <= est.est_lo <= est.score <= est.est_hi <= 100.0


def test_pchip_and_distortion_monotonicity_and_bounds():
    pchip = MonotonePCHIP([5.0, 10.0, 15.0, 20.0], [50.0, 82.0, 94.0, 98.0], y_ceil=99.5)
    grid = [x * 0.5 for x in range(1, 50)]
    vals = [pchip(x) for x in grid]
    for a, b in zip(vals[:-1], vals[1:]):
        assert b >= a - 1e-12
    assert pchip(0.0) == 0.0
    assert pchip(100.0) <= 99.5

    curve = fit_kindex_model("muse-glimmer-30b")
    # Increasing bpw monotonically increases estimated score (with fixed distortion)
    bpws = [2.5, 3.0, 3.5, 4.0, 4.5, 5.5]
    scores_bpw = [curve.estimate(effective_bpw=b).score for b in bpws]
    for a, b in zip(scores_bpw[:-1], scores_bpw[1:]):
        assert b >= a

    # Increasing KL or delta_PPL monotonically decreases estimated score (with fixed bpw)
    kls = [5.0, 20.0, 60.0, 150.0]
    scores_kl = [curve.estimate(effective_bpw=4.0, kl_mnat=kl, delta_ppl_pct=0.5).score for kl in kls]
    for a, b in zip(scores_kl[:-1], scores_kl[1:]):
        assert b <= a

    ppls = [0.0, 1.0, 3.0, 8.0]
    scores_ppl = [curve.estimate(effective_bpw=4.0, kl_mnat=15.0, delta_ppl_pct=p).score for p in ppls]
    for a, b in zip(scores_ppl[:-1], scores_ppl[1:]):
        assert b <= a


def test_kindex_adversarial_inputs():
    with pytest.raises(KeyError):
        fit_kindex_model("unknown-model-xyz")
    with pytest.raises(ValueError):
        estimate_kaibrix_score("qwen4-35b-a3b")
    with pytest.raises(ValueError):
        estimate_kaibrix_score("qwen4-35b-a3b", no_emb_gb=-1.0)
    with pytest.raises(ValueError):
        estimate_kaibrix_score("qwen4-35b-a3b", effective_bpw=4.0, kl_mnat=float("nan"))
    with pytest.raises(ValueError):
        estimate_kaibrix_score("qwen4-35b-a3b", effective_bpw=4.0, delta_ppl_pct=float("inf"))


def test_estimate_kindex_cli_script_runs_and_emits_json_and_markdown(tmp_path: Path):
    from scripts.estimate_kindex import main as est_main

    json_out = tmp_path / "kindex_report.json"
    md_out = tmp_path / "kindex_report.md"
    rc = est_main(["--json-out", str(json_out), "--markdown-out", str(md_out), "--format", "table"])
    assert rc == 0
    assert json_out.is_file() and md_out.is_file()

    rep = json.loads(json_out.read_text(encoding="utf-8"))
    assert set(rep["models"].keys()) == set(TARGET_MODEL_SLUGS)
    expected_tiers = {
        "inkling-2-mini": ["nl", "compact", "q2", "q2-xs"],
        "glimmer-1.5-30b": ["nl", "compact", "q2", "q2-xs"],
        "qwen4-35b-a3b": ["nl", "compact", "q2", "q2-xs"],
        "mistral-5-nano": ["nl", "compact", "q2", "q2-xs"],
    }
    receipt_files = {
        "inkling-2-mini": "inkling2_mini_frank_receipt.json",
        "glimmer-1.5-30b": "muse_glimmer_30b_frank_receipt.json",
        "qwen4-35b-a3b": "qwen4_35b_a3b_frank_receipt.json",
        "mistral-5-nano": "mistral_5_nano_frank_receipt.json",
    }
    results_dir = Path(__file__).resolve().parents[1] / "results"
    for slug, m in rep["models"].items():
        tiers_present = list(m["frank"].keys())
        assert tiers_present == expected_tiers[slug]
        prev_score = 101.0
        prev_gb = float("inf")
        for tier in tiers_present:
            f = m["frank"][tier]
            assert 0.0 <= f["est_lo"] <= f["score"] <= f["est_hi"] <= 100.0
            assert f["no_emb_gb"] > 0.0 and f["effective_bpw"] > 0.0
            assert f["score"] <= prev_score + 1e-9
            assert f["no_emb_gb"] < prev_gb
            prev_score = f["score"]
            prev_gb = f["no_emb_gb"]

        rpath = results_dir / receipt_files[slug]
        if rpath.is_file():
            rec = json.loads(rpath.read_text(encoding="utf-8"))
            rec_by_tier = {t["tier"]: t for t in rec["tiers"]}
            assert set(tiers_present) == set(rec_by_tier.keys())
            for tier in tiers_present:
                ke = rec_by_tier[tier]["kindex_estimate"]
                f = m["frank"][tier]
                assert math.isclose(f["effective_bpw"], ke["effective_bpw"], abs_tol=1e-4)
                assert math.isclose(f["no_emb_gb"], ke["no_emb_gb"], abs_tol=1e-3)
                assert math.isclose(f["score"], ke["score"], abs_tol=0.02)
                assert f["kl_mnat"] == ke["kl_mnat"]
                assert f["delta_ppl_pct"] == ke["delta_ppl_pct"]

    md_txt = md_out.read_text(encoding="utf-8")
    assert "`q2/`" in md_txt
    assert "`q2-xs/`" in md_txt
    assert "Qwen4-35B-A3B" in md_txt
    assert "Muse-Glimmer-1.5-30B" in md_txt
    assert "Inkling-2-Mini" in md_txt
    assert "Mistral 5 Nano" in md_txt
    forbidden_tok = "qwen" + "3"
    assert forbidden_tok not in md_txt.lower()

    # Verify estimate_frank_ladder prefers receipt profiles & supports q2 + q2-xs cleanly
    qwen_ladder = estimate_frank_ladder("qwen4-35b-a3b", tiers=("nl", "compact", "q2", "q2-xs"))
    assert list(qwen_ladder.keys()) == ["nl", "compact", "q2", "q2-xs"]
    assert math.isclose(qwen_ladder["q2"].no_emb_gb, 12.023, abs_tol=1e-3)
    assert math.isclose(qwen_ladder["q2-xs"].no_emb_gb, 8.577, abs_tol=1e-3)
    glimmer_ladder = estimate_frank_ladder("glimmer-1.5-30b", tiers=("nl", "compact", "q2", "q2-xs"))
    assert list(glimmer_ladder.keys()) == ["nl", "compact", "q2", "q2-xs"]
    assert math.isclose(glimmer_ladder["q2"].no_emb_gb, 10.399, abs_tol=1e-3)
