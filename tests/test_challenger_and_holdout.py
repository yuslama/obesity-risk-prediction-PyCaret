"""Tests and failure cases for 11B tuning, ablations, 1-SE selection, and sealed holdout."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from obesity_audit.challenger import (
    CandidateScore,
    HoldoutAlreadyEvaluatedError,
    HoldoutIntegrityError,
    SealedHoldoutEvaluator,
    analyze_adjacent_errors,
    build_spec_logistic_pipeline,
    select_model_by_one_se_rule,
)
from obesity_audit.cli import run_11b_pipeline
from obesity_audit.features import FEATURE_SPECS, BMIFeatureAdder
from obesity_audit.provenance import assign_feature_groups, quarantine_conflicting_groups
from obesity_audit.schema import LABEL_ORDER
from obesity_audit.splitting import create_locked_group_split


def test_failure_case_holdout_cannot_be_evaluated_twice(synthetic_sources) -> None:
    """Single-use guard failure case: calling evaluate_once twice must raise an error."""
    df_comp, df_orig = synthetic_sources
    df_clean, _ = quarantine_conflicting_groups(
        assign_feature_groups(pd.concat([df_comp, df_orig], ignore_index=True))
    )
    plan = create_locked_group_split(df_clean, n_test_splits=4, n_cv_splits=3, random_state=42)
    df_dev = df_clean.iloc[plan.dev_indices].reset_index(drop=True)
    df_test = df_clean.iloc[plan.test_indices].reset_index(drop=True)

    guard = SealedHoldoutEvaluator(df_dev, df_test)
    spec = FEATURE_SPECS["full_raw"]

    first_res = guard.evaluate_once(
        "logistic_full_raw", spec, build_spec_logistic_pipeline(spec, random_state=42)
    )
    assert first_res["held_out_rows_locked_test"] == len(df_test)
    assert guard.has_been_evaluated is True

    with pytest.raises(HoldoutAlreadyEvaluatedError, match="already been evaluated once"):
        guard.evaluate_once(
            "logistic_full_raw", spec, build_spec_logistic_pipeline(spec, random_state=42)
        )


def test_failure_case_holdout_checksum_mismatch_rejected(synthetic_sources) -> None:
    """Integrity failure case: mismatched 11A manifest SHA-256 must fail loudly."""
    df_comp, df_orig = synthetic_sources
    df_clean, _ = quarantine_conflicting_groups(
        assign_feature_groups(pd.concat([df_comp, df_orig], ignore_index=True))
    )
    plan = create_locked_group_split(df_clean, n_test_splits=4, n_cv_splits=3, random_state=42)
    df_dev = df_clean.iloc[plan.dev_indices].reset_index(drop=True)
    df_test = df_clean.iloc[plan.test_indices].reset_index(drop=True)

    with pytest.raises(HoldoutIntegrityError, match="checksum mismatch"):
        SealedHoldoutEvaluator(df_dev, df_test, expected_test_sha256="0" * 64)


def test_failure_case_bmi_adder_missing_columns_and_ablation_exclusion() -> None:
    """R4 check: without_weight_height excludes body measurements; BMI adder guards missing cols."""
    spec_no_wh = FEATURE_SPECS["without_weight_height"]
    assert "Weight" not in spec_no_wh.input_cols
    assert "Height" not in spec_no_wh.input_cols
    assert spec_no_wh.add_bmi is False
    assert spec_no_wh.includes_weight_height is False

    df_missing = pd.DataFrame({"Age": [25.0], "Gender": ["Female"]})
    with pytest.raises(ValueError, match="requires 'Weight' and 'Height'"):
        BMIFeatureAdder(enabled=True).transform(df_missing)


def test_one_se_model_selection_prefers_simpler_within_one_se() -> None:
    """1-SE rule picks simpler model within 1 SE of best, and complex model when >1 SE ahead."""
    close_candidates = [
        CandidateScore("majority", "majority", "full_raw", 1, 0.05, 0.001, 0.14, 0.19),
        CandidateScore("logistic_full_raw", "logistic", "full_raw", 2, 0.900, 0.004, 0.90, 0.90),
        CandidateScore("tuned_xgb_full_raw", "xgboost", "full_raw", 4, 0.903, 0.005, 0.90, 0.90),
    ]
    sel_close = select_model_by_one_se_rule(close_candidates)
    assert sel_close["strongest_candidate"] == "tuned_xgb_full_raw"
    assert sel_close["selected_candidate"] == "logistic_full_raw"

    far_candidates = [
        CandidateScore("majority", "majority", "full_raw", 1, 0.05, 0.001, 0.14, 0.19),
        CandidateScore("logistic_full_raw", "logistic", "full_raw", 2, 0.855, 0.002, 0.85, 0.86),
        CandidateScore("tuned_xgb_full_raw", "xgboost", "full_raw", 4, 0.905, 0.003, 0.90, 0.91),
    ]
    sel_far = select_model_by_one_se_rule(far_candidates)
    assert sel_far["selected_candidate"] == "tuned_xgb_full_raw"


def test_adjacent_class_error_breakdown_exact_counts() -> None:
    """Adjacent-class analyzer accurately separates |delta|=1 vs |delta|>=2 errors."""
    cm = np.diag([10, 10, 10, 10, 10, 10, 10])
    cm[2, 3] = 5  # Overweight_Level_I -> Overweight_Level_II (adjacent, dist=1)
    cm[3, 2] = 3  # Overweight_Level_II -> Overweight_Level_I (adjacent, dist=1)
    cm[0, 4] = 2  # Insufficient_Weight -> Obesity_Type_I (non-adjacent, dist=4)

    summary = analyze_adjacent_errors(cm, label_order=LABEL_ORDER)
    assert summary["total_samples"] == 80
    assert summary["total_errors"] == 10
    assert summary["adjacent_errors"] == 8
    assert summary["non_adjacent_errors"] == 2
    assert summary["adjacent_share_of_errors_pct"] == 80.0
    assert summary["top_confused_pairs"][0]["true_class"] == "Overweight_Level_I"
    assert summary["top_confused_pairs"][0]["predicted_class"] == "Overweight_Level_II"


def test_synthetic_end_to_end_11b_pipeline_and_model_card(tmp_path: Path) -> None:
    """Offline synthetic 11B run writes JSON, model card, ablations, and single holdout eval."""
    fast_grid = (
        {"max_depth": 3, "learning_rate": 0.1, "min_child_weight": 1, "n_estimators": 20},
        {"max_depth": 4, "learning_rate": 0.15, "min_child_weight": 2, "n_estimators": 20},
    )
    res = run_11b_pipeline(
        competition_train_path=None,
        original_path=None,
        unlabeled_test_path=None,
        output_dir=tmp_path,
        synthetic_demo=True,
        random_state=42,
        n_test_splits=3,
        n_cv_splits=3,
        inner_splits=2,
        tuning_grid=fast_grid,
        repeated_seeds=(42, 142),
        repeated_n_splits=3,
    )

    assert (tmp_path / "11b_results.json").exists()
    assert (tmp_path / "MODEL_CARD.md").exists()
    assert res["metadata"]["source_mode"] == "synthetic_offline_fixture"

    # Verify all 4 feature sets x 2 model families = 8 ablation entries ran.
    assert len(res["feature_ablations"]) == 8
    by_key = {(e["model_name"], e["feature_set"]): e for e in res["feature_ablations"]}
    xgb_full_bmi = by_key[("tuned_xgboost", "full_plus_bmi")]["cv_fold_summary"]["macro_f1"][
        "mean"
    ]
    xgb_no_wh = by_key[("tuned_xgboost", "without_weight_height")]["cv_fold_summary"]["macro_f1"][
        "mean"
    ]
    # On BMI-driven synthetic classes, removing Weight & Height must drop macro-F1 substantially.
    assert xgb_full_bmi > xgb_no_wh + 0.40

    # Verify single locked test result has a valid 7x7 confusion matrix summing to held-out count.
    ho = res["locked_test_evaluation"]
    assert ho["evaluation_scope"] == "single_final_locked_test_evaluation"
    assert ho["combined"]["confusion_matrix"]["total"] == ho["held_out_rows_locked_test"]
    assert len(ho["combined"]["confusion_matrix"]["matrix"]) == 7

    card_text = (tmp_path / "MODEL_CARD.md").read_text(encoding="utf-8")
    assert "Educational ML audit benchmark only" in card_text
    assert "Single Held-Out Locked Test Result" in card_text
