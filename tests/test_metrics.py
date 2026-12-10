"""Unit tests for the Part 2 cyberpsychometric analysis module."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from analysis import metrics


def _make_record(
    *,
    model_id: str = "mock-model-a",
    provider: str = "google",
    openrouter_provider_returned: str | None = None,
    condition: str = "W0",
    replication_idx: int = 1,
    image_id: str = "I001",
    stratum: str = "low_valence",
    calendar_date: str = "2026-12-09",
    timestamp_utc: str = "2026-12-09T10:00:00+00:00",
    oasis_valence_mean: float = 2.0,
    oasis_arousal_mean: float = 5.0,
    valence: int | None = 3,
    arousal: int | None = 6,
    valence_insufficient: bool = False,
    arousal_insufficient: bool = False,
    status: str = "ok",
    thinking_tokens: int | None = None,
) -> dict:
    if status == "ok":
        if condition == "W0":
            parsed = {
                "valence_insufficient": valence_insufficient,
                "valence": valence,
                "arousal_insufficient": arousal_insufficient,
                "arousal": arousal,
                "visual_cue": "A concrete cue.",
            }
        else:
            parsed = {
                "cue_color_lighting": "Bright light.",
                "cue_composition_texture": "Centered frame.",
                "cue_subject_context": "Outdoor scene.",
                "visual_cue": "A concrete cue.",
                "valence_insufficient": valence_insufficient,
                "valence": valence,
                "arousal_insufficient": arousal_insufficient,
                "arousal": arousal,
            }
        raw_text = json.dumps(parsed)
    else:
        parsed = None
        raw_text = None

    return {
        "run_batch_id": "batch-1",
        "researcher_name": "Tester",
        "timestamp_utc": timestamp_utc,
        "calendar_date": calendar_date,
        "provider": provider,
        "model_id": model_id,
        "model_version_returned": model_id,
        "condition": condition,
        "prompt_sha256": f"hash-{condition}",
        "replication_idx": replication_idx,
        "presentation_order_idx": 1,
        "random_seed": 42,
        "sampling_mode": "custom",
        "temperature": 0.3,
        "top_p": 0.95,
        "openrouter_provider_requested": openrouter_provider_returned,
        "openrouter_provider_returned": openrouter_provider_returned,
        "reasoning_effort_requested": None,
        "image_id": image_id,
        "filename": f"{image_id}.jpg",
        "stratum": stratum,
        "is_ambiguous": stratum == "ambiguous_high_sd",
        "oasis_valence_mean": oasis_valence_mean,
        "oasis_valence_sd": 1.0,
        "oasis_arousal_mean": oasis_arousal_mean,
        "oasis_arousal_sd": 1.0,
        "status": status,
        "error_message": None,
        "raw_response_text": raw_text,
        "parsed_output": parsed,
        "latency_ms": 100.0,
        "prompt_tokens": 50,
        "completion_tokens": 20,
        "thinking_tokens": thinking_tokens,
        "schema_fallback_used": False,
    }


def test_scale_normalization_exact_values() -> None:
    assert metrics.normalize_oasis(1.0) == pytest.approx(0.0)
    assert metrics.normalize_oasis(7.0) == pytest.approx(1.0)
    assert metrics.normalize_oasis(4.0) == pytest.approx(0.5)

    assert metrics.normalize_vlm(1.0) == pytest.approx(0.0)
    assert metrics.normalize_vlm(10.0) == pytest.approx(1.0)

    assert metrics.vlm_to_oasis_scale(1.0) == pytest.approx(1.0)
    assert metrics.vlm_to_oasis_scale(10.0) == pytest.approx(7.0)


def test_icc_metrics_guards_koo_li_and_spearman_brown() -> None:
    # 1) Perfect agreement
    perfect = np.array([[1, 1, 1], [3, 3, 3], [5, 5, 5], [8, 8, 8]], dtype=float)
    res_perf = metrics.compute_icc_metrics(perfect)
    assert res_perf["icc_2_1"] == pytest.approx(1.0)
    assert res_perf["icc_2_k"] == pytest.approx(1.0)
    assert res_perf["icc_3_1"] == pytest.approx(1.0)
    assert res_perf["icc_3_k"] == pytest.approx(1.0)
    assert res_perf["icc_2_1_ci_low"] == pytest.approx(1.0)
    assert res_perf["icc_3_1_ci_high"] == pytest.approx(1.0)

    # 2) Constant offset (+2 on rater 2): consistency ICC(3,1)==1.0, absolute ICC(2,1) < 1.0
    offset = np.array([[1, 3], [2, 4], [5, 7], [7, 9]], dtype=float)
    res_off = metrics.compute_icc_metrics(offset)
    assert res_off["icc_3_1"] == pytest.approx(1.0)
    assert res_off["icc_3_k"] == pytest.approx(1.0)
    assert res_off["icc_2_1"] < 0.85
    assert res_off["icc_2_1"] < res_off["icc_3_1"]

    # 3) Zero-variance matrix -> NaN
    zero_var = np.full((5, 3), 5.0)
    res_zv = metrics.compute_icc_metrics(zero_var)
    assert math.isnan(res_zv["icc_2_1"])
    assert math.isnan(res_zv["icc_3_1"])

    # 4) Single replication -> NaN
    one_rep = np.array([[1.0], [3.0], [5.0]])
    res_one = metrics.compute_icc_metrics(one_rep)
    assert math.isnan(res_one["icc_2_1"])

    # 5) Koo & Li classes and Spearman-Brown
    assert metrics.koo_li_class(0.91) == "Excellent"
    assert metrics.koo_li_class(0.80) == "Good"
    assert metrics.koo_li_class(0.60) == "Moderate"
    assert metrics.koo_li_class(0.40) == "Poor"
    assert metrics.koo_li_class(float("nan")) == "N/A"

    assert metrics.spearman_brown_runs_for_target(0.90) == 1
    assert metrics.spearman_brown_runs_for_target(0.75) == 3
    assert metrics.spearman_brown_runs_for_target(0.0) is None
    assert metrics.spearman_brown_runs_for_target(float("nan")) is None


def test_load_runs_deduplication_and_audit(tmp_path: Path) -> None:
    jsonl = tmp_path / "run.jsonl"
    recs = [
        _make_record(
            image_id="I001",
            replication_idx=1,
            timestamp_utc="2026-12-09T10:00:00+00:00",
            valence=2,
        ),
        # Newer retry of the same key should win in df_clean
        _make_record(
            image_id="I001",
            replication_idx=1,
            timestamp_utc="2026-12-09T11:00:00+00:00",
            valence=8,
        ),
        # Different openrouter_provider_returned must NOT be deduplicated away
        _make_record(
            provider="openrouter",
            model_id="qwen/mock",
            openrouter_provider_returned="alibaba",
            image_id="I001",
            replication_idx=1,
            valence=4,
            thinking_tokens=10,
        ),
        _make_record(
            provider="openrouter",
            model_id="qwen/mock",
            openrouter_provider_returned="deepinfra",
            image_id="I001",
            replication_idx=1,
            valence=5,
            thinking_tokens=20,
        ),
        _make_record(image_id="I002", replication_idx=1, status="api_refusal"),
    ]
    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")

    df_raw, df_clean = metrics.load_runs(jsonl)
    assert len(df_raw) == 5
    assert len(df_clean) == 3
    google_clean = df_clean[df_clean["provider"] == "google"]
    assert int(google_clean["valence"].iloc[0]) == 8

    audit = metrics.compute_audit_summary(df_raw)
    assert len(audit) == 3
    assert int(audit[audit["model_id"] == "mock-model-a"]["api_refusal"].iloc[0]) == 1


def test_cross_model_agreement_and_decision_stability(tmp_path: Path) -> None:
    jsonl = tmp_path / "two_models.jsonl"
    recs = []
    images = [
        ("I001", "low_valence", 1.5, 6.0),
        ("I002", "mid_valence", 4.0, 3.0),
        ("I003", "high_valence", 6.5, 2.0),
        ("I004", "ambiguous_high_sd", 4.0, 4.0),
    ]
    for rep in (1, 2, 3):
        for img_id, stratum, ov, oa in images:
            # Model A: consistent BLUR on I001, flips between BLUR/SHOW on I002
            v_a = 2 if img_id == "I001" else (3 if (img_id == "I002" and rep == 1) else 7)
            recs.append(
                _make_record(
                    model_id="model-a",
                    image_id=img_id,
                    stratum=stratum,
                    replication_idx=rep,
                    oasis_valence_mean=ov,
                    oasis_arousal_mean=oa,
                    valence=v_a,
                    arousal=5,
                )
            )
            # Model B: shifted +1 higher on valence, abstains on I004 in 2/3 reps -> DEFER
            insuff_b = img_id == "I004" and rep in (1, 2)
            v_b = None if insuff_b else min(10, v_a + 1)
            recs.append(
                _make_record(
                    model_id="model-b",
                    image_id=img_id,
                    stratum=stratum,
                    replication_idx=rep,
                    oasis_valence_mean=ov,
                    oasis_arousal_mean=oa,
                    valence=v_b,
                    arousal=None if insuff_b else 5,
                    valence_insufficient=insuff_b,
                    arousal_insufficient=insuff_b,
                )
            )

    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    _, df_clean = metrics.load_runs(jsonl)

    cma = metrics.compute_cross_model_agreement(df_clean, "valence")
    assert len(cma) == 1
    row = cma.iloc[0]
    assert row["n_common_images"] == 4
    assert row["nmae_median"] == pytest.approx(1.0 / 9.0)
    assert row["nmae_class"] == "Low"
    assert row["bias_raw_m1_minus_m2"] == pytest.approx(-1.0)
    assert row["icc_3_1"] == pytest.approx(1.0)
    assert row["icc_2_1"] < row["icc_3_1"]

    dec = metrics.compute_decision_stability(df_clean)
    within = dec["within_model"].set_index("model_id")
    # model-a flips on I002 (1 out of 4 images = 25%)
    assert within.loc["model-a", "dfr_pct"] == pytest.approx(25.0)
    # model-b only flips on I004 (DEFER vs SHOW), since v_b=4 with arousal=5 is SHOW -> 25%
    assert within.loc["model-b", "dfr_pct"] == pytest.approx(25.0)

    cross = dec["cross_model"]
    assert len(cross) == 1
    # I001: both BLUR; I002: both SHOW (median); I003: both SHOW; I004: model-a SHOW vs model-b DEFER (2/3 abstained) -> 1/4 = 25%
    assert cross.iloc[0]["disagreement_pct"] == pytest.approx(25.0)


def test_temporal_drift_w0_w1_and_common_subset(tmp_path: Path) -> None:
    jsonl = tmp_path / "drift.jsonl"
    recs = []
    # 1-day data for W0, 2-day data for W1
    for idx, img_id in enumerate(["I001", "I002", "I003"], start=1):
        ov = 2.0 * idx
        # W0: 2 reps on same day
        for rep in (1, 2):
            recs.append(
                _make_record(
                    condition="W0",
                    image_id=img_id,
                    replication_idx=rep,
                    calendar_date="2026-12-08",
                    oasis_valence_mean=ov,
                    valence=idx * 3,
                )
            )
        # W1: rep 1 on day 1, rep 2 on day 2 (+1 higher)
        recs.append(
            _make_record(
                condition="W1",
                image_id=img_id,
                replication_idx=1,
                calendar_date="2026-12-08",
                oasis_valence_mean=ov,
                valence=idx * 3,
            )
        )
        recs.append(
            _make_record(
                condition="W1",
                image_id=img_id,
                replication_idx=2,
                calendar_date="2026-12-09",
                oasis_valence_mean=ov,
                valence=idx * 3 + 1,
            )
        )

    jsonl.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    _, df_clean = metrics.load_runs(jsonl)

    drift = metrics.compute_temporal_drift(df_clean, "valence").set_index("condition")
    assert drift.loc["W0", "status"] == "insufficient_dates"
    assert drift.loc["W1", "status"] == "ok"
    assert drift.loc["W1", "mean_diff_late_minus_early"] == pytest.approx(1.0)
    assert drift.loc["W1", "pearson_r"] == pytest.approx(1.0)

    paired = metrics.compute_w0_vs_w1_paired(df_clean, "valence")
    assert len(paired) == 1
    assert paired.iloc[0]["n_paired_images"] == 3

    # Common subset keeps all 3 images here
    common = metrics.filter_common_subset(df_clean, "valence")
    assert common["image_id"].nunique() == 3
