"""Group-aware locked test splitting and strict leakage / invariance assertions."""

from __future__ import annotations

import hashlib
import platform
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from .provenance import assign_feature_groups, compute_feature_group_ids
from .schema import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    FEATURE_GROUP_ID_COL,
    LABEL_ORDER,
    NUMERIC_COLS,
    SOURCE_COL,
    SOURCE_ROW_ID_COL,
    SOURCE_UNLABELED_TEST,
    TARGET_COL,
)


class LeakageError(AssertionError):
    """Raised when identical feature vectors or group IDs cross split boundaries."""


class LabelConflictError(ValueError):
    """Raised when contradictory-label feature groups remain unquarantined before splitting."""


@dataclass(frozen=True)
class LockedSplitPlan:
    """Immutable record of the locked group-aware test partition and dev CV folds."""

    random_state: int
    n_test_splits: int
    test_fold_index: int
    n_cv_splits: int
    dev_indices: np.ndarray
    test_indices: np.ndarray
    cv_splits: tuple[tuple[np.ndarray, np.ndarray], ...]
    label_order: tuple[str, ...] = LABEL_ORDER
    test_sealed: bool = True

    def to_manifest(self, df_modeling: pd.DataFrame) -> dict[str, Any]:
        """Build a sanitized, reproducible split manifest for downstream evaluation (11B)."""
        dev_df = df_modeling.iloc[self.dev_indices]
        test_df = df_modeling.iloc[self.test_indices]

        dev_row_ids = dev_df[SOURCE_ROW_ID_COL].astype(str).tolist()
        test_row_ids = test_df[SOURCE_ROW_ID_COL].astype(str).tolist()

        dev_hash = hashlib.sha256("\n".join(sorted(dev_row_ids)).encode("utf-8")).hexdigest()
        test_hash = hashlib.sha256("\n".join(sorted(test_row_ids)).encode("utf-8")).hexdigest()

        # Assign each row to either 'locked_test' or 'cv_fold_k' (using validation fold assignment).
        row_assignments: dict[str, str] = {}
        for row_id in test_row_ids:
            row_assignments[row_id] = "locked_test"

        cv_fold_summary: list[dict[str, Any]] = []
        for fold_idx, (tr_idx, va_idx) in enumerate(self.cv_splits):
            val_rows = dev_df.iloc[va_idx]
            for row_id in val_rows[SOURCE_ROW_ID_COL].astype(str).tolist():
                row_assignments[row_id] = f"cv_fold_{fold_idx}"
            cv_fold_summary.append(
                {
                    "fold": fold_idx,
                    "train_rows": int(len(tr_idx)),
                    "val_rows": int(len(va_idx)),
                    "train_groups": int(dev_df.iloc[tr_idx][FEATURE_GROUP_ID_COL].nunique()),
                    "val_groups": int(val_rows[FEATURE_GROUP_ID_COL].nunique()),
                    "val_source_counts": {
                        str(k): int(v) for k, v in val_rows[SOURCE_COL].value_counts().items()
                    },
                }
            )

        return {
            "protocol": "grouped_locked_test_plus_stratified_group_kfold_cv",
            "test_partition_sealed": self.test_sealed,
            "random_state": self.random_state,
            "n_test_splits": self.n_test_splits,
            "test_fold_index": self.test_fold_index,
            "n_cv_splits": self.n_cv_splits,
            "group_key": FEATURE_GROUP_ID_COL,
            "label_order": list(self.label_order),
            "library_versions": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "scikit_learn": sklearn.__version__,
            },
            "partition_summary": {
                "total_modeling_rows": int(len(df_modeling)),
                "total_modeling_groups": int(df_modeling[FEATURE_GROUP_ID_COL].nunique()),
                "dev_rows": int(len(dev_df)),
                "dev_groups": int(dev_df[FEATURE_GROUP_ID_COL].nunique()),
                "locked_test_rows": int(len(test_df)),
                "locked_test_groups": int(test_df[FEATURE_GROUP_ID_COL].nunique()),
                "dev_row_ids_sha256": dev_hash,
                "locked_test_row_ids_sha256": test_hash,
                "dev_source_counts": {
                    str(k): int(v) for k, v in dev_df[SOURCE_COL].value_counts().items()
                },
                "locked_test_source_counts": {
                    str(k): int(v) for k, v in test_df[SOURCE_COL].value_counts().items()
                },
                "dev_class_counts": {
                    str(lbl): int((dev_df[TARGET_COL] == lbl).sum()) for lbl in self.label_order
                },
                "locked_test_class_counts": {
                    str(lbl): int((test_df[TARGET_COL] == lbl).sum()) for lbl in self.label_order
                },
            },
            "cv_folds": cv_fold_summary,
            "row_assignments": row_assignments,
        }


def assert_no_unlabeled_test_in_modeling(df: pd.DataFrame) -> None:
    """Assert that unlabeled competition test rows and missing targets are absent from modeling."""
    if TARGET_COL not in df.columns:
        raise LeakageError(f"Modeling frame is missing target column '{TARGET_COL}'.")
    if df[TARGET_COL].isna().any():
        n_null = int(df[TARGET_COL].isna().sum())
        raise LeakageError(f"Modeling frame contains {n_null} unlabeled (null target) rows.")
    if SOURCE_COL in df.columns:
        bad_mask = df[SOURCE_COL] == SOURCE_UNLABELED_TEST
        if bad_mask.any():
            raise LeakageError(
                f"Modeling frame contains {int(bad_mask.sum())} rows tagged as unlabeled test set."
            )


def assert_no_conflicting_labels(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
    target_col: str = TARGET_COL,
) -> None:
    """Fail loudly if any exact feature vector carries contradictory class labels."""
    raw_gids = compute_feature_group_ids(df, feature_cols=feature_cols)
    label_nunique = df[target_col].groupby(raw_gids).nunique()
    conflicts = label_nunique[label_nunique > 1]
    if len(conflicts) > 0:
        raise LabelConflictError(
            f"Found {len(conflicts)} conflicting-label feature group(s) in modeling data. "
            "Quarantine contradictory groups before splitting."
        )


def assert_no_group_leakage(
    df: pd.DataFrame,
    dev_indices: np.ndarray,
    test_indices: np.ndarray,
    cv_splits: tuple[tuple[np.ndarray, np.ndarray], ...] | list[tuple[np.ndarray, np.ndarray]],
    *,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
    group_col: str = FEATURE_GROUP_ID_COL,
) -> None:
    """Verify strict index, group-ID, and recomputed raw feature-vector isolation across splits."""
    n_rows = len(df)
    dev_idx = np.asarray(dev_indices, dtype=int)
    test_idx = np.asarray(test_indices, dtype=int)

    # 1. Partition completeness and index disjointness
    if len(np.intersect1d(dev_idx, test_idx)) > 0:
        raise LeakageError("Row index overlap detected between dev and locked_test partitions.")
    combined_idx = np.sort(np.concatenate([dev_idx, test_idx]))
    if len(combined_idx) != n_rows or not np.array_equal(combined_idx, np.arange(n_rows)):
        raise LeakageError("dev and locked_test partitions do not form a complete disjoint cover.")

    # 2. Group-ID column isolation (dev vs locked_test)
    if group_col in df.columns:
        dev_gids_col = set(df.iloc[dev_idx][group_col].tolist())
        test_gids_col = set(df.iloc[test_idx][group_col].tolist())
        overlap_col = dev_gids_col & test_gids_col
        if overlap_col:
            raise LeakageError(
                f"Group column '{group_col}' leaks {len(overlap_col)} group(s) "
                "between dev and locked_test."
            )

    # 3. Independent raw feature-vector isolation (catches tampered or stale group_col)
    raw_gids = compute_feature_group_ids(df, feature_cols=feature_cols).to_numpy()
    dev_raw_set = set(raw_gids[dev_idx].tolist())
    test_raw_set = set(raw_gids[test_idx].tolist())
    raw_test_overlap = dev_raw_set & test_raw_set
    if raw_test_overlap:
        raise LeakageError(
            f"Identical raw feature vector(s) ({len(raw_test_overlap)}) "
            "cross between dev and locked_test."
        )

    # 4. CV fold isolation within dev
    dev_raw_gids = raw_gids[dev_idx]
    dev_col_gids = df.iloc[dev_idx][group_col].to_numpy() if group_col in df.columns else None
    seen_val_indices: list[np.ndarray] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(cv_splits):
        tr = np.asarray(tr_idx, dtype=int)
        va = np.asarray(va_idx, dtype=int)
        if len(np.intersect1d(tr, va)) > 0:
            raise LeakageError(f"Fold {fold_idx}: row index overlap between train and val.")
        fold_cover = np.sort(np.concatenate([tr, va]))
        if len(fold_cover) != len(dev_idx) or not np.array_equal(
            fold_cover, np.arange(len(dev_idx))
        ):
            raise LeakageError(f"Fold {fold_idx}: train and val do not cover dev partition.")

        if dev_col_gids is not None:
            col_overlap = set(dev_col_gids[tr].tolist()) & set(dev_col_gids[va].tolist())
            if col_overlap:
                raise LeakageError(
                    f"Fold {fold_idx}: group col '{group_col}' leaks {len(col_overlap)} group(s)."
                )

        raw_overlap = set(dev_raw_gids[tr].tolist()) & set(dev_raw_gids[va].tolist())
        if raw_overlap:
            raise LeakageError(
                f"Fold {fold_idx}: {len(raw_overlap)} identical feature vector(s) cross train/val."
            )
        seen_val_indices.append(va)

    if seen_val_indices:
        all_val = np.sort(np.concatenate(seen_val_indices))
        if len(all_val) != len(dev_idx) or not np.array_equal(all_val, np.arange(len(dev_idx))):
            raise LeakageError("CV validation folds do not partition dev rows exactly once each.")


def create_locked_group_split(
    df_modeling: pd.DataFrame,
    *,
    n_test_splits: int = 5,
    test_fold_index: int = 0,
    n_cv_splits: int = 10,
    random_state: int = 42,
    label_order: tuple[str, ...] = LABEL_ORDER,
) -> LockedSplitPlan:
    """Create a locked group-aware test partition and dev CV splits with full leakage checks."""
    df_work = df_modeling.reset_index(drop=True)
    assert_no_unlabeled_test_in_modeling(df_work)
    assert_no_conflicting_labels(df_work)

    if FEATURE_GROUP_ID_COL not in df_work.columns:
        df_work = assign_feature_groups(df_work)

    y = df_work[TARGET_COL].to_numpy()
    groups = df_work[FEATURE_GROUP_ID_COL].to_numpy()

    outer = StratifiedGroupKFold(
        n_splits=n_test_splits, shuffle=True, random_state=random_state
    )
    outer_folds = list(outer.split(df_work[list(FEATURE_COLS)], y, groups))
    if not (0 <= test_fold_index < len(outer_folds)):
        raise ValueError(
            f"test_fold_index={test_fold_index} out of range for {n_test_splits} splits."
        )
    dev_indices, test_indices = outer_folds[test_fold_index]

    df_dev = df_work.iloc[dev_indices].reset_index(drop=True)
    inner = StratifiedGroupKFold(
        n_splits=n_cv_splits, shuffle=True, random_state=random_state
    )
    cv_splits = tuple(
        (np.asarray(tr, dtype=int), np.asarray(va, dtype=int))
        for tr, va in inner.split(
            df_dev[list(FEATURE_COLS)],
            df_dev[TARGET_COL].to_numpy(),
            df_dev[FEATURE_GROUP_ID_COL].to_numpy(),
        )
    )

    assert_no_group_leakage(df_work, dev_indices, test_indices, cv_splits)

    return LockedSplitPlan(
        random_state=random_state,
        n_test_splits=n_test_splits,
        test_fold_index=test_fold_index,
        n_cv_splits=n_cv_splits,
        dev_indices=np.asarray(dev_indices, dtype=int),
        test_indices=np.asarray(test_indices, dtype=int),
        cv_splits=cv_splits,
        label_order=label_order,
        test_sealed=True,
    )


def assert_fold_local_preprocessing_invariance(
    pipeline_factory: Callable[[], Pipeline],
    x_train: pd.DataFrame,
    y_train: pd.Series | np.ndarray,
    x_holdout: pd.DataFrame,
    *,
    numeric_cols: tuple[str, ...] = NUMERIC_COLS,
    categorical_cols: tuple[str, ...] = CATEGORICAL_COLS,
    fit_fn: Callable[[Pipeline, pd.DataFrame, pd.Series | np.ndarray, pd.DataFrame], Pipeline]
    | None = None,
) -> dict[str, Any]:
    """Verify T2: holdout numeric mutations and unseen categories cannot alter training transforms.

    Pass a custom ``fit_fn(pipe, x_train, y_train, x_holdout)`` to audit a candidate training
    routine (including deliberately leaky routines that fit on ``x_train`` + ``x_holdout``).
    """
    x_holdout_mutated = x_holdout.copy()
    for col in numeric_cols:
        x_holdout_mutated[col] = x_holdout_mutated[col].astype(float) * 1000.0 + 99999.0
    for col in categorical_cols:
        x_holdout_mutated[col] = "UNSEEN_HOLDOUT_CATEGORY"

    def _default_fit(
        pipe: Pipeline,
        x_tr: pd.DataFrame,
        y_tr: pd.Series | np.ndarray,
        _x_ho: pd.DataFrame,
    ) -> Pipeline:
        return pipe.fit(x_tr, y_tr)

    runner = fit_fn if fit_fn is not None else _default_fit

    pipe_a = runner(pipeline_factory(), x_train.copy(), y_train, x_holdout.copy())
    pipe_b = runner(pipeline_factory(), x_train.copy(), y_train, x_holdout_mutated.copy())

    prep_a = pipe_a.named_steps["preprocess"]
    prep_b = pipe_b.named_steps["preprocess"]

    num_a = prep_a.named_transformers_["num"]
    num_b = prep_b.named_transformers_["num"]
    cat_a = prep_a.named_transformers_["cat"]
    cat_b = prep_b.named_transformers_["cat"]

    if not np.array_equal(
        num_a.named_steps["imputer"].statistics_, num_b.named_steps["imputer"].statistics_
    ):
        raise LeakageError("Training imputer statistics changed under holdout perturbation.")
    if not np.array_equal(num_a.named_steps["scaler"].mean_, num_b.named_steps["scaler"].mean_):
        raise LeakageError("Training scaler means changed under holdout perturbation.")
    if not np.array_equal(num_a.named_steps["scaler"].scale_, num_b.named_steps["scaler"].scale_):
        raise LeakageError("Training scaler scales changed under holdout perturbation.")

    cats_a = cat_a.named_steps["encoder"].categories_
    cats_b = cat_b.named_steps["encoder"].categories_
    if len(cats_a) != len(cats_b) or any(
        not np.array_equal(ca, cb) for ca, cb in zip(cats_a, cats_b, strict=True)
    ):
        raise LeakageError("Training OHE categories changed under holdout perturbation.")

    # Verify unknown-category handling on mutated holdout produces finite, zeroed OHE columns.
    transformed_mutated = prep_b.transform(x_holdout_mutated)
    if not np.all(np.isfinite(transformed_mutated)):
        raise LeakageError("Transformed mutated holdout contains non-finite values.")

    n_num = len(numeric_cols)
    ohe_block = transformed_mutated[:, n_num:]
    if not np.all(ohe_block == 0.0):
        raise LeakageError(
            "Expected unseen holdout categories to encode as all-zero one-hot indicators."
        )

    preds_mutated = pipe_b.predict(x_holdout_mutated)
    if len(preds_mutated) != len(x_holdout_mutated):
        raise LeakageError("Prediction count mismatch on mutated holdout with unseen categories.")

    return {
        "training_scaler_invariant": True,
        "training_encoder_invariant": True,
        "unseen_categories_encoded_to_zero": True,
        "mutated_holdout_rows_scored": int(len(preds_mutated)),
    }
