"""Fold-local preprocessing and majority / multinomial logistic baseline evaluation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    LABEL_ORDER,
    NUMERIC_COLS,
    SOURCE_COL,
    TARGET_COL,
)


def build_preprocessor(
    numeric_cols: tuple[str, ...] = NUMERIC_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
) -> ColumnTransformer:
    """Build a strictly fold-local preprocessing transformer.

    - Numeric features: median imputation + z-score standardization.
    - Categorical features: most-frequent imputation + OneHotEncoder(handle_unknown='ignore').
    """
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(numeric_cols)),
            ("cat", cat_pipe, list(categorical_cols)),
        ],
        remainder="drop",
    )


def build_majority_pipeline(
    numeric_cols: tuple[str, ...] = NUMERIC_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
) -> Pipeline:
    """Majority-class baseline wrapped with the standard fold-local preprocessor."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_cols, categorical_cols)),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    )


def build_logistic_pipeline(
    *,
    random_state: int = 42,
    max_iter: int = 1000,
    numeric_cols: tuple[str, ...] = NUMERIC_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
) -> Pipeline:
    """Multinomial logistic regression baseline with fold-local preprocessing."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor(numeric_cols, categorical_cols)),
            (
                "model",
                LogisticRegression(
                    max_iter=max_iter,
                    random_state=random_state,
                ),
            ),
        ]
    )


def validate_confusion_matrix(
    cm: np.ndarray,
    expected_total: int,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> None:
    """Verify T3: 7x7 matrix aligned to label_order summing to the evaluated record count."""
    n_classes = len(label_order)
    if cm.shape != (n_classes, n_classes):
        raise ValueError(
            f"Confusion matrix shape {cm.shape} does not match expected ({n_classes}, {n_classes})."
        )
    if np.any(cm < 0):
        raise ValueError("Confusion matrix contains negative entries.")
    total = int(cm.sum())
    if total != int(expected_total):
        raise ValueError(
            f"Confusion matrix total {total} does not match evaluated count {expected_total}."
        )


def _compute_metrics_block(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=list(label_order))
    validate_confusion_matrix(cm, expected_total=len(y_true), label_order=label_order)

    prec, rec, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=list(label_order),
        average=None,
        zero_division=0,
    )
    per_class: dict[str, dict[str, Any]] = {}
    missing_support_labels: list[str] = []
    for idx, label in enumerate(label_order):
        sup = int(support[idx])
        if sup == 0:
            missing_support_labels.append(str(label))
        per_class[str(label)] = {
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": sup,
        }

    return {
        "n_samples": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "macro_f1": round(
            float(
                f1_score(
                    y_true, y_pred, labels=list(label_order), average="macro", zero_division=0
                )
            ),
            6,
        ),
        "weighted_f1": round(
            float(
                f1_score(
                    y_true, y_pred, labels=list(label_order), average="weighted", zero_division=0
                )
            ),
            6,
        ),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 6),
        "missing_support_labels": missing_support_labels,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(label_order),
            "matrix": cm.astype(int).tolist(),
            "total": int(cm.sum()),
        },
    }


def _summarize_series(values: list[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=float)
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se = float(std / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {
        "mean": round(float(np.mean(arr)), 6),
        "std": round(std, 6),
        "se": round(se, 6),
        "min": round(float(np.min(arr)), 6),
        "max": round(float(np.max(arr)), 6),
    }


def evaluate_cv_baseline(
    model_name: str,
    pipeline_factory: Callable[[], Pipeline],
    df_dev: pd.DataFrame,
    cv_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | list[tuple[np.ndarray, np.ndarray]],
    *,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> dict[str, Any]:
    """Fit and evaluate a baseline strictly inside dev CV folds (locked test stays sealed)."""
    x_dev = df_dev[list(feature_cols)]
    y_dev = df_dev[TARGET_COL].to_numpy()
    oof_preds = np.empty(len(df_dev), dtype=object)

    fold_results: list[dict[str, Any]] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        pipe = pipeline_factory()
        pipe.fit(x_dev.iloc[tr_idx], y_dev[tr_idx])
        preds = pipe.predict(x_dev.iloc[va_idx])
        oof_preds[va_idx] = preds

        fold_metrics = _compute_metrics_block(y_dev[va_idx], preds, label_order=label_order)
        # Track if any validation rows had unseen categories relative to this training fold.
        prep = pipe.named_steps["preprocess"]
        cat_encoder = prep.named_transformers_["cat"].named_steps["encoder"]
        unseen_cat_events: dict[str, list[str]] = {}
        for col, known_cats in zip(CATEGORICAL_COLS, cat_encoder.categories_, strict=True):
            if col not in x_dev.columns:
                continue
            val_vals = set(x_dev.iloc[va_idx][col].dropna().astype(str).unique().tolist())
            known_set = set(str(c) for c in known_cats.tolist())
            unseen = sorted(val_vals - known_set)
            if unseen:
                unseen_cat_events[col] = unseen

        fold_results.append(
            {
                "fold": fold_idx,
                "train_rows": int(len(tr_idx)),
                "val_rows": int(len(va_idx)),
                "unseen_val_categories": unseen_cat_events,
                "accuracy": fold_metrics["accuracy"],
                "macro_f1": fold_metrics["macro_f1"],
                "weighted_f1": fold_metrics["weighted_f1"],
                "balanced_accuracy": fold_metrics["balanced_accuracy"],
                "missing_support_labels": fold_metrics["missing_support_labels"],
            }
        )

    oof_metrics = _compute_metrics_block(y_dev, oof_preds, label_order=label_order)

    per_source_oof: dict[str, Any] = {}
    if SOURCE_COL in df_dev.columns:
        for src in sorted(df_dev[SOURCE_COL].unique().tolist()):
            mask = (df_dev[SOURCE_COL] == src).to_numpy()
            per_source_oof[str(src)] = _compute_metrics_block(
                y_dev[mask], oof_preds[mask], label_order=label_order
            )

    return {
        "model_name": model_name,
        "evaluation_scope": "dev_grouped_cv_only_locked_test_sealed",
        "n_folds": len(cv_splits),
        "cv_fold_summary": {
            "accuracy": _summarize_series([r["accuracy"] for r in fold_results]),
            "macro_f1": _summarize_series([r["macro_f1"] for r in fold_results]),
            "weighted_f1": _summarize_series([r["weighted_f1"] for r in fold_results]),
            "balanced_accuracy": _summarize_series([r["balanced_accuracy"] for r in fold_results]),
        },
        "fold_results": fold_results,
        "oof_combined": oof_metrics,
        "oof_by_source": per_source_oof,
    }
