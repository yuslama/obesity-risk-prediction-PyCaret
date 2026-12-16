"""Failure-case and invariance tests for group split isolation, leakage, and T1-T3 checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from obesity_audit.baselines import (
    build_logistic_pipeline,
    evaluate_cv_baseline,
    validate_confusion_matrix,
)
from obesity_audit.provenance import assign_feature_groups, quarantine_conflicting_groups
from obesity_audit.schema import (
    FEATURE_COLS,
    FEATURE_GROUP_ID_COL,
    LABEL_ORDER,
    SOURCE_COL,
    SOURCE_UNLABELED_TEST,
    TARGET_COL,
    load_labeled_sources,
)
from obesity_audit.splitting import (
    LabelConflictError,
    LeakageError,
    assert_fold_local_preprocessing_invariance,
    assert_no_group_leakage,
    assert_no_unlabeled_test_in_modeling,
    create_locked_group_split,
)


def test_failure_case_duplicate_across_cv_folds_raises_leakage_error(synthetic_sources) -> None:
    """T1 failure case: placing identical feature vectors across train/val folds must fail."""
    df_comp, df_orig = synthetic_sources
    df_grouped = assign_feature_groups(pd.concat([df_comp, df_orig], ignore_index=True))
    df_clean, _ = quarantine_conflicting_groups(df_grouped)

    plan = create_locked_group_split(df_clean, n_test_splits=4, n_cv_splits=4, random_state=42)

    # Locate a multi-row duplicate group inside dev, or construct one explicitly in dev.
    df_work = df_clean.copy()
    dev_df = df_work.iloc[plan.dev_indices].reset_index(drop=True)
    tr0, va0 = plan.cv_splits[0]
    # Copy a training feature vector onto a validation row while giving it a fake distinct group ID
    # to verify raw feature-vector checking catches leakage even if group IDs are tampered with.
    tr_global_idx = plan.dev_indices[tr0[0]]
    va_global_idx = plan.dev_indices[va0[0]]
    df_work.loc[va_global_idx, list(FEATURE_COLS)] = df_work.loc[tr_global_idx, list(FEATURE_COLS)]
    df_work.loc[va_global_idx, FEATURE_GROUP_ID_COL] = "fg_tampered_fake_id"

    assert len(dev_df) == len(plan.dev_indices)
    with pytest.raises(LeakageError, match="identical feature vector"):
        assert_no_group_leakage(df_work, plan.dev_indices, plan.test_indices, plan.cv_splits)


def test_failure_case_duplicate_across_dev_and_locked_test_raises_leakage_error(
    synthetic_sources,
) -> None:
    """T1 failure case: identical feature vector crossing dev and locked_test must fail."""
    df_comp, df_orig = synthetic_sources
    df_grouped = assign_feature_groups(pd.concat([df_comp, df_orig], ignore_index=True))
    df_clean, _ = quarantine_conflicting_groups(df_grouped)
    plan = create_locked_group_split(df_clean, n_test_splits=4, n_cv_splits=4, random_state=42)

    df_leaked = df_clean.copy()
    df_leaked.loc[plan.test_indices[0], list(FEATURE_COLS)] = df_leaked.loc[
        plan.dev_indices[0], list(FEATURE_COLS)
    ]
    df_leaked.loc[plan.test_indices[0], FEATURE_GROUP_ID_COL] = "fg_tampered_test_id"

    with pytest.raises(LeakageError, match="dev and locked_test"):
        assert_no_group_leakage(df_leaked, plan.dev_indices, plan.test_indices, plan.cv_splits)


def test_failure_case_conflicting_labels_blocked_before_splitting(synthetic_sources) -> None:
    """R1 failure case: unquarantined contradictory-label feature groups cannot enter splits."""
    df_comp, df_orig = synthetic_sources
    df_with_conflict = pd.concat([df_comp, df_orig], ignore_index=True)

    with pytest.raises(LabelConflictError, match="conflicting-label feature group"):
        create_locked_group_split(df_with_conflict, n_test_splits=4, n_cv_splits=4, random_state=42)


def test_t2_fold_local_preprocessing_invariance_and_leaky_failure_case(synthetic_sources) -> None:
    """T2: fold-local pipeline is invariant to holdout mutations; global-fit leaky runner fails."""
    df_comp, df_orig = synthetic_sources
    df_clean, _ = quarantine_conflicting_groups(
        assign_feature_groups(pd.concat([df_comp, df_orig], ignore_index=True))
    )
    plan = create_locked_group_split(df_clean, n_test_splits=4, n_cv_splits=4, random_state=42)
    df_dev = df_clean.iloc[plan.dev_indices].reset_index(drop=True)
    tr0, va0 = plan.cv_splits[0]

    x_tr = df_dev.iloc[tr0][list(FEATURE_COLS)]
    y_tr = df_dev.iloc[tr0][TARGET_COL]
    x_va = df_dev.iloc[va0][list(FEATURE_COLS)]

    # 1. Valid fold-local pipeline passes T2 invariance & unseen-category check.
    result = assert_fold_local_preprocessing_invariance(
        lambda: build_logistic_pipeline(random_state=42),
        x_tr,
        y_tr,
        x_va,
    )
    assert result["training_scaler_invariant"] is True
    assert result["training_encoder_invariant"] is True
    assert result["unseen_categories_encoded_to_zero"] is True

    # 2. Failure case: deliberately leaky runner fits preprocessor on train + holdout together.
    def leaky_fit_fn(pipe, x_train, y_train, x_holdout):
        x_combined = pd.concat([x_train, x_holdout], ignore_index=True)
        pipe.named_steps["preprocess"].fit(x_combined)
        x_tr_t = pipe.named_steps["preprocess"].transform(x_train)
        pipe.named_steps["model"].fit(x_tr_t, y_train)
        return pipe

    with pytest.raises(LeakageError, match="changed under holdout perturbation"):
        assert_fold_local_preprocessing_invariance(
            lambda: build_logistic_pipeline(random_state=42),
            x_tr,
            y_tr,
            x_va,
            fit_fn=leaky_fit_fn,
        )


def test_failure_case_unlabeled_test_rows_rejected_from_modeling(
    synthetic_frame_factory,
) -> None:
    """Modeling guard rejects rows tagged as unlabeled test or containing null targets."""
    df = synthetic_frame_factory(n_per_class=4, seed=11)
    df_bad_target = df.copy()
    df_bad_target.loc[0, TARGET_COL] = np.nan
    with pytest.raises(LeakageError, match="unlabeled"):
        assert_no_unlabeled_test_in_modeling(df_bad_target)

    df_bad_source = df.copy()
    df_bad_source.loc[0, SOURCE_COL] = SOURCE_UNLABELED_TEST
    with pytest.raises(LeakageError, match="unlabeled test set"):
        assert_no_unlabeled_test_in_modeling(df_bad_source)


def test_t3_confusion_matrix_validation_and_missing_support_visibility(
    synthetic_frame_factory,
) -> None:
    """T3: confusion matrix validator enforces 7x7 shape & sum; missing support is surfaced."""
    with pytest.raises(ValueError, match="shape"):
        validate_confusion_matrix(np.zeros((6, 6), dtype=int), expected_total=0)

    with pytest.raises(ValueError, match="does not match evaluated count"):
        validate_confusion_matrix(np.eye(7, dtype=int), expected_total=10)

    # Create a 6-class synthetic frame (deliberately omitting Obesity_Type_III) and verify
    # the 7x7 confusion matrix still sums to total rows and flags missing support explicitly.
    six_labels = tuple(lbl for lbl in LABEL_ORDER if lbl != "Obesity_Type_III")
    df_six = assign_feature_groups(
        synthetic_frame_factory(n_per_class=10, labels=six_labels, seed=33)
    )
    plan = create_locked_group_split(df_six, n_test_splits=3, n_cv_splits=3, random_state=42)
    df_dev = df_six.iloc[plan.dev_indices].reset_index(drop=True)

    res = evaluate_cv_baseline(
        "logistic_six_class_fixture",
        lambda: build_logistic_pipeline(random_state=42),
        df_dev,
        plan.cv_splits,
    )
    oof = res["oof_combined"]
    assert oof["confusion_matrix"]["labels"] == list(LABEL_ORDER)
    assert len(oof["confusion_matrix"]["matrix"]) == 7
    assert oof["confusion_matrix"]["total"] == len(df_dev)
    assert "Obesity_Type_III" in oof["missing_support_labels"]
    assert oof["per_class"]["Obesity_Type_III"]["support"] == 0


@pytest.mark.skipif(
    not (Path("train.csv").exists() and Path("obesity.csv").exists()),
    reason="Raw repository CSV inputs not present in working directory.",
)
def test_real_dataset_locked_split_passes_all_leakage_assertions() -> None:
    """Real dataset locked test + 10-fold grouped CV has zero duplicate group leakage."""
    df_comp, df_orig, _ = load_labeled_sources("train.csv", "obesity.csv")
    df_grouped = assign_feature_groups(pd.concat([df_comp, df_orig], ignore_index=True))
    df_clean, df_quarantined = quarantine_conflicting_groups(df_grouped)

    assert len(df_quarantined) == 4
    plan = create_locked_group_split(df_clean, n_test_splits=5, n_cv_splits=10, random_state=42)
    assert len(plan.dev_indices) + len(plan.test_indices) == 22_865
    assert plan.test_sealed is True

    # Double-check all 9 multi-row original_uci duplicate groups stayed intact inside one partition.
    multi_gids = set(df_clean.loc[df_clean["feature_group_size"] > 1, FEATURE_GROUP_ID_COL])
    assert len(multi_gids) == 9
    dev_gids = set(df_clean.iloc[plan.dev_indices][FEATURE_GROUP_ID_COL])
    test_gids = set(df_clean.iloc[plan.test_indices][FEATURE_GROUP_ID_COL])
    assert len(dev_gids & test_gids) == 0
    assert multi_gids.issubset(dev_gids | test_gids)
