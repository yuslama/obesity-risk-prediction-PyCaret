"""End-to-end synthetic baseline tests (runs independently of raw CSV availability)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from obesity_audit.baselines import (
    build_logistic_pipeline,
    build_majority_pipeline,
    evaluate_cv_baseline,
)
from obesity_audit.provenance import assign_feature_groups, quarantine_conflicting_groups
from obesity_audit.schema import LABEL_ORDER
from obesity_audit.splitting import create_locked_group_split


def test_synthetic_end_to_end_majority_and_logistic_baselines(synthetic_sources) -> None:
    """Synthetic pipeline runs fold-local imputation, unknown categories, and 7-class metrics."""
    df_comp, df_orig = synthetic_sources
    df_all = pd.concat([df_comp, df_orig], ignore_index=True)

    # Inject a few synthetic missing values to verify fold-local imputation.
    df_all.loc[5, "Age"] = np.nan
    df_all.loc[6, "MTRANS"] = np.nan

    df_clean, _ = quarantine_conflicting_groups(assign_feature_groups(df_all))
    plan = create_locked_group_split(df_clean, n_test_splits=4, n_cv_splits=4, random_state=42)
    df_dev = df_clean.iloc[plan.dev_indices].reset_index(drop=True)

    maj = evaluate_cv_baseline("majority", build_majority_pipeline, df_dev, plan.cv_splits)
    log = evaluate_cv_baseline(
        "logistic",
        lambda: build_logistic_pipeline(random_state=42),
        df_dev,
        plan.cv_splits,
    )

    assert maj["evaluation_scope"] == "dev_grouped_cv_only_locked_test_sealed"
    assert log["evaluation_scope"] == "dev_grouped_cv_only_locked_test_sealed"
    assert maj["oof_combined"]["confusion_matrix"]["labels"] == list(LABEL_ORDER)
    assert log["oof_combined"]["confusion_matrix"]["total"] == len(df_dev)
    assert (
        log["cv_fold_summary"]["macro_f1"]["mean"]
        > maj["cv_fold_summary"]["macro_f1"]["mean"] + 0.30
    )
    assert log["oof_combined"]["balanced_accuracy"] > 0.45
    assert abs(maj["oof_combined"]["balanced_accuracy"] - (1.0 / 7.0)) < 0.01
