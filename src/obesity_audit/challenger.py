"""Bounded fold-local tree tuning, R4 feature ablations, source-shift audit, and sealed holdout."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .baselines import _compute_metrics_block, _summarize_series
from .features import FEATURE_SPECS, FeatureSpec, build_spec_preprocessor
from .schema import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    FEATURE_GROUP_ID_COL,
    LABEL_ORDER,
    NUMERIC_COLS,
    SOURCE_COL,
    SOURCE_COMPETITION,
    SOURCE_ORIGINAL,
    SOURCE_ROW_ID_COL,
    TARGET_COL,
)


class HoldoutAlreadyEvaluatedError(RuntimeError):
    """Raised when code attempts to score the sealed locked test partition more than once."""


class HoldoutIntegrityError(ValueError):
    """Raised when the locked test partition does not match its sealed 11A manifest checksum."""


DEFAULT_XGB_TUNING_GRID: tuple[dict[str, Any], ...] = (
    {"max_depth": 4, "learning_rate": 0.08, "min_child_weight": 1, "n_estimators": 150},
    {"max_depth": 4, "learning_rate": 0.12, "min_child_weight": 5, "n_estimators": 150},
    {"max_depth": 5, "learning_rate": 0.08, "min_child_weight": 1, "n_estimators": 150},
    {"max_depth": 5, "learning_rate": 0.12, "min_child_weight": 3, "n_estimators": 150},
    {"max_depth": 6, "learning_rate": 0.06, "min_child_weight": 1, "n_estimators": 180},
    {"max_depth": 6, "learning_rate": 0.10, "min_child_weight": 5, "n_estimators": 150},
)


class OrdinalXGBClassifier(BaseEstimator, ClassifierMixin):
    """XGBoost multiclass classifier with deterministic ordinal string-label mapping."""

    def __init__(
        self,
        *,
        max_depth: int = 5,
        learning_rate: float = 0.08,
        min_child_weight: float = 1.0,
        n_estimators: int = 150,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
        n_jobs: int = -1,
        label_order: tuple[str, ...] = LABEL_ORDER,
    ) -> None:
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_weight = min_child_weight
        self.n_estimators = n_estimators
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.label_order = label_order

    def fit(self, X: np.ndarray, y: np.ndarray | pd.Series) -> OrdinalXGBClassifier:  # noqa: N803
        y_arr = np.asarray(y, dtype=object)
        present = [lbl for lbl in self.label_order if lbl in set(y_arr.tolist())]
        self.classes_ = np.asarray(present, dtype=object)
        self._label_to_idx_ = {lbl: idx for idx, lbl in enumerate(present)}
        y_enc = np.asarray([self._label_to_idx_[lbl] for lbl in y_arr], dtype=int)

        objective = "multi:softprob" if len(present) > 2 else "binary:logistic"
        eval_metric = "mlogloss" if len(present) > 2 else "logloss"
        self.estimator_ = XGBClassifier(
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_weight=self.min_child_weight,
            n_estimators=self.n_estimators,
            subsample=self.subsample,
            colsample_bytree=self.colsample_bytree,
            tree_method="hist",
            objective=objective,
            eval_metric=eval_metric,
            random_state=self.random_state,
            n_jobs=self.n_jobs,
        )
        self.estimator_.fit(X, y_enc)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:  # noqa: N803
        pred_idx = np.asarray(self.estimator_.predict(X), dtype=int).ravel()
        return self.classes_[pred_idx]


def build_spec_majority_pipeline(spec: FeatureSpec) -> Pipeline:
    """Majority-class baseline for a given FeatureSpec."""
    return Pipeline(
        steps=[
            ("preprocess", build_spec_preprocessor(spec)),
            ("model", DummyClassifier(strategy="most_frequent")),
        ]
    )


def build_spec_logistic_pipeline(
    spec: FeatureSpec,
    *,
    random_state: int = 42,
    max_iter: int = 1000,
) -> Pipeline:
    """Fold-local multinomial logistic regression for a given FeatureSpec."""
    return Pipeline(
        steps=[
            ("preprocess", build_spec_preprocessor(spec)),
            ("model", LogisticRegression(max_iter=max_iter, random_state=random_state)),
        ]
    )


def build_spec_xgb_pipeline(
    spec: FeatureSpec,
    *,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Fold-local XGBoost classifier for a given FeatureSpec."""
    cfg = dict(params or {})
    return Pipeline(
        steps=[
            ("preprocess", build_spec_preprocessor(spec)),
            (
                "model",
                OrdinalXGBClassifier(
                    max_depth=int(cfg.get("max_depth", 5)),
                    learning_rate=float(cfg.get("learning_rate", 0.08)),
                    min_child_weight=float(cfg.get("min_child_weight", 1.0)),
                    n_estimators=int(cfg.get("n_estimators", 150)),
                    subsample=float(cfg.get("subsample", 0.8)),
                    colsample_bytree=float(cfg.get("colsample_bytree", 0.8)),
                    random_state=random_state,
                ),
            ),
        ]
    )


def _detect_unseen_categories(
    pipe: Pipeline,
    x_eval: pd.DataFrame,
    spec: FeatureSpec,
) -> dict[str, list[str]]:
    if not spec.categorical_cols:
        return {}
    col_tx = pipe.named_steps["preprocess"].named_steps["columns"]
    cat_encoder = col_tx.named_transformers_["cat"].named_steps["encoder"]
    unseen_events: dict[str, list[str]] = {}
    for col, known_cats in zip(spec.categorical_cols, cat_encoder.categories_, strict=True):
        eval_vals = set(x_eval[col].dropna().astype(str).unique().tolist())
        known_set = set(str(c) for c in known_cats.tolist())
        unseen = sorted(eval_vals - known_set)
        if unseen:
            unseen_events[col] = unseen
    return unseen_events


def analyze_adjacent_errors(
    cm_matrix: list[list[int]] | np.ndarray,
    label_order: tuple[str, ...] = LABEL_ORDER,
    *,
    top_k: int = 8,
) -> dict[str, Any]:
    """Break down 7-class ordinal confusion matrix errors into adjacent vs non-adjacent mistakes."""
    cm = np.asarray(cm_matrix, dtype=int)
    total_samples = int(cm.sum())
    correct = int(np.trace(cm))
    total_errors = total_samples - correct

    adjacent_errors = 0
    non_adjacent_errors = 0
    pairs: list[dict[str, Any]] = []

    n_classes = len(label_order)
    for i in range(n_classes):
        for j in range(n_classes):
            if i == j:
                continue
            count = int(cm[i, j])
            if count == 0:
                continue
            dist = abs(i - j)
            is_adj = dist == 1
            if is_adj:
                adjacent_errors += count
            else:
                non_adjacent_errors += count
            pairs.append(
                {
                    "true_class": str(label_order[i]),
                    "predicted_class": str(label_order[j]),
                    "count": count,
                    "share_of_errors_pct": round(count / total_errors * 100.0, 2)
                    if total_errors > 0
                    else 0.0,
                    "ordinal_distance": int(dist),
                    "is_adjacent": bool(is_adj),
                }
            )

    pairs.sort(key=lambda item: (-item["count"], item["true_class"], item["predicted_class"]))
    return {
        "total_samples": total_samples,
        "total_errors": total_errors,
        "error_rate": round(total_errors / total_samples, 6) if total_samples > 0 else 0.0,
        "adjacent_errors": adjacent_errors,
        "non_adjacent_errors": non_adjacent_errors,
        "adjacent_share_of_errors_pct": round(adjacent_errors / total_errors * 100.0, 2)
        if total_errors > 0
        else 0.0,
        "top_confused_pairs": pairs[:top_k],
    }


def summarize_top_error_pair_bmi(
    df_eval: pd.DataFrame,
    y_pred: np.ndarray,
    true_class: str,
    predicted_class: str,
) -> dict[str, Any]:
    """Produce a sanitized aggregate BMI explanation for a specific confused class pair."""
    bmi = df_eval["Weight"].astype(float) / (df_eval["Height"].astype(float) ** 2)
    y_true = df_eval[TARGET_COL].to_numpy()

    def _stats(mask: np.ndarray) -> dict[str, Any]:
        vals = bmi.loc[mask].dropna()
        if len(vals) == 0:
            return {"count": 0}
        return {
            "count": int(len(vals)),
            "bmi_mean": round(float(vals.mean()), 2),
            "bmi_std": round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 2),
            "bmi_median": round(float(vals.median()), 2),
            "bmi_p10": round(float(vals.quantile(0.10)), 2),
            "bmi_p90": round(float(vals.quantile(0.90)), 2),
        }

    err_mask = (y_true == true_class) & (y_pred == predicted_class)
    true_correct_mask = (y_true == true_class) & (y_pred == true_class)
    pred_correct_mask = (y_true == predicted_class) & (y_pred == predicted_class)

    err_sources = {
        str(k): int(v)
        for k, v in df_eval.loc[err_mask, SOURCE_COL].value_counts().items()
    }
    return {
        "pair": f"{true_class} -> {predicted_class}",
        "misclassified_rows": _stats(err_mask),
        "misclassified_by_source": err_sources,
        "true_class_correctly_classified": _stats(true_correct_mask),
        "predicted_class_correctly_classified": _stats(pred_correct_mask),
    }


def tune_xgb_within_training_fold(
    df_train: pd.DataFrame,
    spec: FeatureSpec,
    *,
    tuning_grid: tuple[dict[str, Any], ...] = DEFAULT_XGB_TUNING_GRID,
    inner_splits: int = 3,
    random_state: int = 42,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Select the best XGBoost config strictly inside a training fold via inner grouped CV."""
    x_tr = df_train[list(spec.input_cols)]
    y_tr = df_train[TARGET_COL].to_numpy()
    groups_tr = df_train[FEATURE_GROUP_ID_COL].to_numpy()

    inner_cv = StratifiedGroupKFold(
        n_splits=inner_splits, shuffle=True, random_state=random_state
    )
    inner_folds = list(inner_cv.split(x_tr, y_tr, groups_tr))

    leaderboard: list[dict[str, Any]] = []
    best_score = -1.0
    best_params: dict[str, Any] = dict(tuning_grid[0])

    for cand_idx, cand in enumerate(tuning_grid):
        fold_scores: list[float] = []
        for in_tr, in_va in inner_folds:
            pipe = build_spec_xgb_pipeline(spec, params=cand, random_state=random_state)
            pipe.fit(x_tr.iloc[in_tr], y_tr[in_tr])
            preds = pipe.predict(x_tr.iloc[in_va])
            score = float(
                f1_score(
                    y_tr[in_va],
                    preds,
                    labels=list(label_order),
                    average="macro",
                    zero_division=0,
                )
            )
            fold_scores.append(score)

        mean_score = float(np.mean(fold_scores))
        leaderboard.append(
            {
                "candidate_id": cand_idx,
                "params": dict(cand),
                "inner_macro_f1_mean": round(mean_score, 6),
                "inner_macro_f1_std": round(
                    float(np.std(fold_scores, ddof=1)) if len(fold_scores) > 1 else 0.0, 6
                ),
            }
        )
        if mean_score > best_score:
            best_score = mean_score
            best_params = dict(cand)

    return best_params, leaderboard


def evaluate_spec_cv(
    model_name: str,
    spec: FeatureSpec,
    pipeline_factory: Callable[[], Pipeline],
    df_dev: pd.DataFrame,
    cv_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | list[tuple[np.ndarray, np.ndarray]],
    *,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> tuple[dict[str, Any], np.ndarray]:
    """Evaluate a fixed-config model across dev CV folds (locked test stays sealed)."""
    x_dev = df_dev[list(spec.input_cols)]
    y_dev = df_dev[TARGET_COL].to_numpy()
    oof_preds = np.empty(len(df_dev), dtype=object)
    fold_results: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        pipe = pipeline_factory()
        pipe.fit(x_dev.iloc[tr_idx], y_dev[tr_idx])
        preds = pipe.predict(x_dev.iloc[va_idx])
        oof_preds[va_idx] = preds

        fm = _compute_metrics_block(y_dev[va_idx], preds, label_order=label_order)
        fold_results.append(
            {
                "fold": fold_idx,
                "train_rows": int(len(tr_idx)),
                "val_rows": int(len(va_idx)),
                "unseen_val_categories": _detect_unseen_categories(pipe, x_dev.iloc[va_idx], spec),
                "accuracy": fm["accuracy"],
                "macro_f1": fm["macro_f1"],
                "weighted_f1": fm["weighted_f1"],
                "balanced_accuracy": fm["balanced_accuracy"],
                "missing_support_labels": fm["missing_support_labels"],
            }
        )

    oof_metrics = _compute_metrics_block(y_dev, oof_preds, label_order=label_order)
    adj_summary = analyze_adjacent_errors(
        oof_metrics["confusion_matrix"]["matrix"], label_order=label_order
    )

    per_source_oof: dict[str, Any] = {}
    if SOURCE_COL in df_dev.columns:
        for src in sorted(df_dev[SOURCE_COL].unique().tolist()):
            mask = (df_dev[SOURCE_COL] == src).to_numpy()
            per_source_oof[str(src)] = _compute_metrics_block(
                y_dev[mask], oof_preds[mask], label_order=label_order
            )

    report = {
        "model_name": model_name,
        "feature_set": spec.name,
        "feature_description": spec.description,
        "includes_weight_height": spec.includes_weight_height,
        "includes_derived_bmi": spec.add_bmi,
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
        "oof_adjacent_errors": adj_summary,
        "oof_by_source": per_source_oof,
    }
    return report, oof_preds


def evaluate_nested_tuned_xgb_cv(
    model_name: str,
    spec: FeatureSpec,
    df_dev: pd.DataFrame,
    cv_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | list[tuple[np.ndarray, np.ndarray]],
    *,
    tuning_grid: tuple[dict[str, Any], ...] = DEFAULT_XGB_TUNING_GRID,
    inner_splits: int = 3,
    random_state: int = 42,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> tuple[dict[str, Any], np.ndarray]:
    """Tune XGBoost strictly inside each outer training fold via inner grouped CV."""
    x_dev = df_dev[list(spec.input_cols)]
    y_dev = df_dev[TARGET_COL].to_numpy()
    oof_preds = np.empty(len(df_dev), dtype=object)
    fold_results: list[dict[str, Any]] = []
    chosen_param_keys: list[str] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        df_tr = df_dev.iloc[tr_idx].reset_index(drop=True)
        best_params, _inner_lb = tune_xgb_within_training_fold(
            df_tr,
            spec,
            tuning_grid=tuning_grid,
            inner_splits=inner_splits,
            random_state=random_state + fold_idx,
            label_order=label_order,
        )
        pipe = build_spec_xgb_pipeline(spec, params=best_params, random_state=random_state)
        pipe.fit(x_dev.iloc[tr_idx], y_dev[tr_idx])
        preds = pipe.predict(x_dev.iloc[va_idx])
        oof_preds[va_idx] = preds

        fm = _compute_metrics_block(y_dev[va_idx], preds, label_order=label_order)
        param_sig = (
            f"d={best_params['max_depth']},lr={best_params['learning_rate']},"
            f"mcw={best_params['min_child_weight']},n={best_params['n_estimators']}"
        )
        chosen_param_keys.append(param_sig)
        fold_results.append(
            {
                "fold": fold_idx,
                "train_rows": int(len(tr_idx)),
                "val_rows": int(len(va_idx)),
                "selected_inner_params": best_params,
                "unseen_val_categories": _detect_unseen_categories(pipe, x_dev.iloc[va_idx], spec),
                "accuracy": fm["accuracy"],
                "macro_f1": fm["macro_f1"],
                "weighted_f1": fm["weighted_f1"],
                "balanced_accuracy": fm["balanced_accuracy"],
                "missing_support_labels": fm["missing_support_labels"],
            }
        )

    oof_metrics = _compute_metrics_block(y_dev, oof_preds, label_order=label_order)
    adj_summary = analyze_adjacent_errors(
        oof_metrics["confusion_matrix"]["matrix"], label_order=label_order
    )

    per_source_oof: dict[str, Any] = {}
    if SOURCE_COL in df_dev.columns:
        for src in sorted(df_dev[SOURCE_COL].unique().tolist()):
            mask = (df_dev[SOURCE_COL] == src).to_numpy()
            per_source_oof[str(src)] = _compute_metrics_block(
                y_dev[mask], oof_preds[mask], label_order=label_order
            )

    param_counts = dict(Counter(chosen_param_keys))
    report = {
        "model_name": model_name,
        "feature_set": spec.name,
        "feature_description": spec.description,
        "includes_weight_height": spec.includes_weight_height,
        "includes_derived_bmi": spec.add_bmi,
        "evaluation_scope": "dev_nested_grouped_cv_only_locked_test_sealed",
        "tuning_budget": {
            "candidate_count": len(tuning_grid),
            "inner_grouped_folds": inner_splits,
            "inner_fits_per_outer_fold": len(tuning_grid) * inner_splits,
            "total_fits_across_outer_cv": (len(tuning_grid) * inner_splits + 1) * len(cv_splits),
            "candidates": [dict(c) for c in tuning_grid],
            "outer_fold_selected_param_counts": param_counts,
        },
        "n_folds": len(cv_splits),
        "cv_fold_summary": {
            "accuracy": _summarize_series([r["accuracy"] for r in fold_results]),
            "macro_f1": _summarize_series([r["macro_f1"] for r in fold_results]),
            "weighted_f1": _summarize_series([r["weighted_f1"] for r in fold_results]),
            "balanced_accuracy": _summarize_series([r["balanced_accuracy"] for r in fold_results]),
        },
        "fold_results": fold_results,
        "oof_combined": oof_metrics,
        "oof_adjacent_errors": adj_summary,
        "oof_by_source": per_source_oof,
    }
    return report, oof_preds


@dataclass(frozen=True)
class CandidateScore:
    """Candidate summary used by the 1-SE model-selection rule."""

    name: str
    model_family: str
    feature_set: str
    complexity_rank: int
    macro_f1_mean: float
    macro_f1_se: float
    balanced_accuracy_mean: float
    accuracy_mean: float


def select_model_by_one_se_rule(candidates: list[CandidateScore]) -> dict[str, Any]:
    """Select the simplest model within one validation SE of the strongest macro-F1."""
    if not candidates:
        raise ValueError("Cannot select a model from an empty candidate list.")

    strongest = max(candidates, key=lambda c: (c.macro_f1_mean, -c.complexity_rank))
    threshold = strongest.macro_f1_mean - strongest.macro_f1_se
    qualifying = [c for c in candidates if c.macro_f1_mean >= threshold]
    selected = min(qualifying, key=lambda c: (c.complexity_rank, -c.macro_f1_mean))

    return {
        "decision_rule": "simplest_model_within_one_validation_se_of_strongest_macro_f1",
        "strongest_candidate": strongest.name,
        "strongest_macro_f1_mean": round(strongest.macro_f1_mean, 6),
        "strongest_macro_f1_se": round(strongest.macro_f1_se, 6),
        "one_se_threshold": round(threshold, 6),
        "qualifying_candidates": [
            c.name for c in sorted(qualifying, key=lambda x: x.complexity_rank)
        ],
        "selected_candidate": selected.name,
        "selected_model_family": selected.model_family,
        "selected_feature_set": selected.feature_set,
        "selected_complexity_rank": selected.complexity_rank,
        "candidates": [
            {
                "name": c.name,
                "model_family": c.model_family,
                "feature_set": c.feature_set,
                "complexity_rank": c.complexity_rank,
                "macro_f1_mean": round(c.macro_f1_mean, 6),
                "macro_f1_se": round(c.macro_f1_se, 6),
                "balanced_accuracy_mean": round(c.balanced_accuracy_mean, 6),
                "accuracy_mean": round(c.accuracy_mean, 6),
                "within_one_se": bool(c.macro_f1_mean >= threshold),
            }
            for c in sorted(candidates, key=lambda x: x.complexity_rank)
        ],
    }


def evaluate_repeated_grouped_cv(
    df_dev: pd.DataFrame,
    model_specs: list[tuple[str, FeatureSpec, Callable[[], Pipeline]]],
    *,
    seeds: tuple[int, ...] = (42, 142, 242),
    n_splits: int = 5,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> dict[str, Any]:
    """Run repeated StratifiedGroupKFold validation on dev only to assess split stability."""
    y_dev = df_dev[TARGET_COL].to_numpy()
    groups_dev = df_dev[FEATURE_GROUP_ID_COL].to_numpy()

    all_splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for seed in seeds:
        sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_idx, (tr_idx, va_idx) in enumerate(
            sgkf.split(df_dev[list(FEATURE_COLS)], y_dev, groups_dev)
        ):
            all_splits.append((seed, fold_idx, np.asarray(tr_idx), np.asarray(va_idx)))

    results: dict[str, Any] = {}
    for name, spec, factory in model_specs:
        x_dev = df_dev[list(spec.input_cols)]
        accs: list[float] = []
        macro_f1s: list[float] = []
        bal_accs: list[float] = []
        for _seed, _fold_idx, tr_idx, va_idx in all_splits:
            pipe = factory()
            pipe.fit(x_dev.iloc[tr_idx], y_dev[tr_idx])
            preds = pipe.predict(x_dev.iloc[va_idx])
            fm = _compute_metrics_block(y_dev[va_idx], preds, label_order=label_order)
            accs.append(fm["accuracy"])
            macro_f1s.append(fm["macro_f1"])
            bal_accs.append(fm["balanced_accuracy"])
        results[name] = {
            "feature_set": spec.name,
            "n_repeats": len(seeds),
            "n_splits_per_repeat": n_splits,
            "total_folds": len(all_splits),
            "accuracy": _summarize_series(accs),
            "macro_f1": _summarize_series(macro_f1s),
            "balanced_accuracy": _summarize_series(bal_accs),
        }

    return {
        "evaluation_scope": "dev_repeated_grouped_cv_only_locked_test_sealed",
        "seeds": list(seeds),
        "n_splits": n_splits,
        "models": results,
    }


def evaluate_source_shift_and_proximity(
    df_dev: pd.DataFrame,
    spec: FeatureSpec,
    *,
    xgb_params: dict[str, Any],
    oof_preds_by_model: dict[str, np.ndarray],
    random_state: int = 42,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> dict[str, Any]:
    """Assess cross-source generalization shift and synthetic proximity sensitivity on dev only."""
    df_comp = df_dev.loc[df_dev[SOURCE_COL] == SOURCE_COMPETITION].reset_index(drop=True)
    df_orig = df_dev.loc[df_dev[SOURCE_COL] == SOURCE_ORIGINAL].reset_index(drop=True)

    factories: dict[str, Callable[[], Pipeline]] = {
        "logistic": lambda: build_spec_logistic_pipeline(spec, random_state=random_state),
        "tuned_xgb": lambda: build_spec_xgb_pipeline(
            spec, params=xgb_params, random_state=random_state
        ),
    }

    cross_source: dict[str, Any] = {}
    for m_name, factory in factories.items():
        # Train on competition -> evaluate on original
        p_co = factory()
        p_co.fit(df_comp[list(spec.input_cols)], df_comp[TARGET_COL].to_numpy())
        pred_co = p_co.predict(df_orig[list(spec.input_cols)])
        m_co = _compute_metrics_block(
            df_orig[TARGET_COL].to_numpy(), pred_co, label_order=label_order
        )

        # Train on original -> evaluate on competition
        p_oc = factory()
        p_oc.fit(df_orig[list(spec.input_cols)], df_orig[TARGET_COL].to_numpy())
        pred_oc = p_oc.predict(df_comp[list(spec.input_cols)])
        m_oc = _compute_metrics_block(
            df_comp[TARGET_COL].to_numpy(), pred_oc, label_order=label_order
        )

        cross_source[m_name] = {
            "train_competition_eval_original": {
                "train_rows": int(len(df_comp)),
                "eval_rows": int(len(df_orig)),
                "accuracy": m_co["accuracy"],
                "macro_f1": m_co["macro_f1"],
                "balanced_accuracy": m_co["balanced_accuracy"],
            },
            "train_original_eval_competition": {
                "train_rows": int(len(df_orig)),
                "eval_rows": int(len(df_comp)),
                "accuracy": m_oc["accuracy"],
                "macro_f1": m_oc["macro_f1"],
                "balanced_accuracy": m_oc["balanced_accuracy"],
            },
        }

    # Synthetic proximity audit on dev[original_uci] rows relative to dev[competition_s4e2]
    orig_mask = (df_dev[SOURCE_COL] == SOURCE_ORIGINAL).to_numpy()
    orig_positions = np.flatnonzero(orig_mask)
    scaler = StandardScaler().fit(df_dev[list(NUMERIC_COLS)])
    x_orig_num = scaler.transform(df_orig[list(NUMERIC_COLS)])
    x_comp_num = scaler.transform(df_comp[list(NUMERIC_COLS)])

    orig_cat = df_orig[list(CATEGORICAL_COLS)].apply(tuple, axis=1)
    comp_cat = df_comp[list(CATEGORICAL_COLS)].apply(tuple, axis=1)
    comp_by_cat: dict[tuple[Any, ...], np.ndarray] = {
        k: np.asarray(v, dtype=int) for k, v in comp_cat.groupby(comp_cat).groups.items()
    }

    min_dists = np.full(len(df_orig), np.inf, dtype=float)
    for cat_key, o_idxs in orig_cat.groupby(orig_cat).groups.items():
        c_arr = comp_by_cat.get(cat_key)
        if c_arr is None or len(c_arr) == 0:
            continue
        o_arr = np.asarray(o_idxs, dtype=int)
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_comp_num[c_arr])
        dists, _ = nn.kneighbors(x_orig_num[o_arr])
        min_dists[o_arr] = dists[:, 0]

    buckets = [
        ("close_l2_le_0.10", min_dists <= 0.10),
        ("mid_0.10_to_0.25", (min_dists > 0.10) & (min_dists <= 0.25)),
        ("far_gt_0.25_or_diff_cat", min_dists > 0.25),
    ]
    proximity_sensitivity: dict[str, Any] = {}
    y_orig = df_orig[TARGET_COL].to_numpy()
    for m_name, full_oof_preds in oof_preds_by_model.items():
        orig_oof_preds = full_oof_preds[orig_positions]
        bucket_rows: list[dict[str, Any]] = []
        for b_name, b_mask in buckets:
            n_b = int(b_mask.sum())
            if n_b == 0:
                bucket_rows.append({"bucket": b_name, "n_samples": 0})
                continue
            bm = _compute_metrics_block(
                y_orig[b_mask], orig_oof_preds[b_mask], label_order=label_order
            )
            bucket_rows.append(
                {
                    "bucket": b_name,
                    "n_samples": n_b,
                    "accuracy": bm["accuracy"],
                    "macro_f1": bm["macro_f1"],
                    "balanced_accuracy": bm["balanced_accuracy"],
                }
            )
        proximity_sensitivity[m_name] = bucket_rows

    return {
        "evaluation_scope": "dev_only_locked_test_sealed",
        "feature_set": spec.name,
        "cross_source_transfer": cross_source,
        "original_uci_proximity_sensitivity": proximity_sensitivity,
    }


class SealedHoldoutEvaluator:
    """Single-use evaluator enforcing that the locked test partition is scored at most once."""

    def __init__(
        self,
        df_dev: pd.DataFrame,
        df_locked_test: pd.DataFrame,
        *,
        expected_test_sha256: str | None = None,
        label_order: tuple[str, ...] = LABEL_ORDER,
    ) -> None:
        self._df_dev = df_dev.reset_index(drop=True)
        self._df_test = df_locked_test.reset_index(drop=True)
        self._label_order = label_order
        self._evaluated = False

        actual_sha = hashlib.sha256(
            "\n".join(sorted(self._df_test[SOURCE_ROW_ID_COL].astype(str).tolist())).encode(
                "utf-8"
            )
        ).hexdigest()
        self.locked_test_row_ids_sha256 = actual_sha

        if expected_test_sha256 is not None and actual_sha != expected_test_sha256:
            raise HoldoutIntegrityError(
                f"Locked test checksum mismatch: expected {expected_test_sha256}, got {actual_sha}."
            )

    @property
    def has_been_evaluated(self) -> bool:
        return self._evaluated

    def evaluate_once(
        self,
        selected_model_name: str,
        spec: FeatureSpec,
        pipeline: Pipeline,
    ) -> dict[str, Any]:
        """Refit the single selected pipeline on dev and score locked_test exactly once."""
        if self._evaluated:
            raise HoldoutAlreadyEvaluatedError(
                "Locked test partition has already been evaluated once. "
                "Re-evaluating violates the single-use holdout protocol."
            )
        self._evaluated = True

        x_dev = self._df_dev[list(spec.input_cols)]
        y_dev = self._df_dev[TARGET_COL].to_numpy()
        x_test = self._df_test[list(spec.input_cols)]
        y_test = self._df_test[TARGET_COL].to_numpy()

        pipeline.fit(x_dev, y_dev)
        preds = pipeline.predict(x_test)

        unseen_holdout_cats = _detect_unseen_categories(pipeline, x_test, spec)
        combined = _compute_metrics_block(y_test, preds, label_order=self._label_order)
        adj = analyze_adjacent_errors(
            combined["confusion_matrix"]["matrix"], label_order=self._label_order
        )

        top_error_explanation: dict[str, Any] | None = None
        if adj["top_confused_pairs"]:
            top_pair = adj["top_confused_pairs"][0]
            top_error_explanation = summarize_top_error_pair_bmi(
                self._df_test,
                preds,
                top_pair["true_class"],
                top_pair["predicted_class"],
            )

        by_source: dict[str, Any] = {}
        if SOURCE_COL in self._df_test.columns:
            for src in sorted(self._df_test[SOURCE_COL].unique().tolist()):
                mask = (self._df_test[SOURCE_COL] == src).to_numpy()
                by_source[str(src)] = _compute_metrics_block(
                    y_test[mask], preds[mask], label_order=self._label_order
                )

        return {
            "evaluation_scope": "single_final_locked_test_evaluation",
            "selected_model_name": selected_model_name,
            "feature_set": spec.name,
            "train_rows_dev": int(len(self._df_dev)),
            "held_out_rows_locked_test": int(len(self._df_test)),
            "locked_test_row_ids_sha256": self.locked_test_row_ids_sha256,
            "unseen_holdout_categories_handled": unseen_holdout_cats,
            "combined": combined,
            "adjacent_errors": adj,
            "top_error_bmi_explanation": top_error_explanation,
            "by_source": by_source,
        }


__all__ = [
    "DEFAULT_XGB_TUNING_GRID",
    "FEATURE_SPECS",
    "CandidateScore",
    "HoldoutAlreadyEvaluatedError",
    "HoldoutIntegrityError",
    "OrdinalXGBClassifier",
    "SealedHoldoutEvaluator",
    "analyze_adjacent_errors",
    "build_spec_logistic_pipeline",
    "build_spec_majority_pipeline",
    "build_spec_xgb_pipeline",
    "evaluate_nested_tuned_xgb_cv",
    "evaluate_repeated_grouped_cv",
    "evaluate_source_shift_and_proximity",
    "evaluate_spec_cv",
    "select_model_by_one_se_rule",
    "summarize_top_error_pair_bmi",
    "tune_xgb_within_training_fold",
]
