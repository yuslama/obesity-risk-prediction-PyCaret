"""Provenance tagging, exact/near-duplicate auditing, and conflicting-label quarantine."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .schema import (
    CATEGORICAL_COLS,
    FEATURE_COLS,
    FEATURE_GROUP_ID_COL,
    NUMERIC_COLS,
    SOURCE_COL,
    SOURCE_COMPETITION,
    SOURCE_ORIGINAL,
    TARGET_COL,
)


def _canonical_value(value: Any) -> str:
    if pd.isna(value):
        return "<NA>"
    if isinstance(value, (bool, np.bool_)):
        return f"bool:{bool(value)}"
    if isinstance(value, (int, np.integer)):
        return f"num:{float(int(value))!r}"
    if isinstance(value, (float, np.floating)):
        # Normalize -0.0 to 0.0 for deterministic hashing.
        fval = float(value)
        if fval == 0.0:
            fval = 0.0
        return f"num:{fval!r}"
    return f"str:{str(value)}"


def compute_feature_group_ids(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
) -> pd.Series:
    """Compute a deterministic SHA-256 group ID for each exact feature vector."""
    ids: list[str] = []
    for row in df[list(feature_cols)].itertuples(index=False, name=None):
        key = "\x1f".join(_canonical_value(v) for v in row)
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
        ids.append(f"fg_{digest}")
    return pd.Series(ids, index=df.index, name=FEATURE_GROUP_ID_COL)


def assign_feature_groups(
    df: pd.DataFrame,
    feature_cols: tuple[str, ...] = FEATURE_COLS,
    target_col: str | None = TARGET_COL,
    source_col: str | None = SOURCE_COL,
) -> pd.DataFrame:
    """Annotate a DataFrame with deterministic exact feature-vector group metadata."""
    out = df.copy()
    group_ids = compute_feature_group_ids(out, feature_cols=feature_cols)
    out[FEATURE_GROUP_ID_COL] = group_ids

    group_sizes = out.groupby(FEATURE_GROUP_ID_COL)[FEATURE_GROUP_ID_COL].transform("size")
    out["feature_group_size"] = group_sizes.astype(int)

    if target_col and target_col in out.columns:
        label_nunique = out.groupby(FEATURE_GROUP_ID_COL)[target_col].transform("nunique")
        out["has_label_conflict"] = (label_nunique > 1).astype(bool)
    else:
        out["has_label_conflict"] = False

    if source_col and source_col in out.columns:
        source_nunique = out.groupby(FEATURE_GROUP_ID_COL)[source_col].transform("nunique")
        out["is_cross_source_group"] = (source_nunique > 1).astype(bool)
    else:
        out["is_cross_source_group"] = False

    return out


def quarantine_conflicting_groups(
    df_grouped: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate rows in contradictory-label feature groups instead of silently picking one."""
    if "has_label_conflict" not in df_grouped.columns:
        df_grouped = assign_feature_groups(df_grouped)

    conflict_mask = df_grouped["has_label_conflict"].astype(bool)
    df_clean = df_grouped.loc[~conflict_mask].copy().reset_index(drop=True)
    df_quarantined = df_grouped.loc[conflict_mask].copy().reset_index(drop=True)
    return df_clean, df_quarantined


def _count_integer_like_survey_rows(df: pd.DataFrame) -> dict[str, int]:
    survey_int_cols = ["Age", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
    mask = pd.Series(True, index=df.index)
    for col in survey_int_cols:
        mask &= df[col].notna() & (df[col] == df[col].round(0))
    int_count = int(mask.sum())
    return {
        "integer_like_rows": int_count,
        "interpolated_or_decimal_rows": int(len(df) - int_count),
    }


def _audit_near_matches_cross_source(
    df_orig: pd.DataFrame,
    df_comp: pd.DataFrame,
    thresholds: tuple[float, ...] = (0.0, 0.05, 0.1, 0.25, 0.5),
) -> list[dict[str, Any]]:
    """Measure nearest cross-source neighbors sharing exact categoricals using standardized L2."""
    combined_num = pd.concat(
        [df_comp[list(NUMERIC_COLS)], df_orig[list(NUMERIC_COLS)]], ignore_index=True
    )
    scaler = StandardScaler().fit(combined_num)
    x_orig = scaler.transform(df_orig[list(NUMERIC_COLS)])
    x_comp = scaler.transform(df_comp[list(NUMERIC_COLS)])

    orig_cat = df_orig[list(CATEGORICAL_COLS)].apply(tuple, axis=1)
    comp_cat = df_comp[list(CATEGORICAL_COLS)].apply(tuple, axis=1)

    comp_groups: dict[tuple[Any, ...], np.ndarray] = {}
    for cat_key, idxs in comp_cat.groupby(comp_cat).groups.items():
        comp_groups[cat_key] = np.asarray(idxs, dtype=int)

    min_dists = np.full(len(df_orig), np.inf, dtype=float)
    nearest_comp_idx = np.full(len(df_orig), -1, dtype=int)

    for cat_key, o_idxs in orig_cat.groupby(orig_cat).groups.items():
        c_arr = comp_groups.get(cat_key)
        if c_arr is None or len(c_arr) == 0:
            continue
        o_arr = np.asarray(o_idxs, dtype=int)
        nn = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(x_comp[c_arr])
        dists, locs = nn.kneighbors(x_orig[o_arr])
        min_dists[o_arr] = dists[:, 0]
        nearest_comp_idx[o_arr] = c_arr[locs[:, 0]]

    orig_labels = df_orig[TARGET_COL].to_numpy()
    comp_labels = df_comp[TARGET_COL].to_numpy()

    results: list[dict[str, Any]] = []
    for thresh in thresholds:
        mask = min_dists <= thresh
        matched = int(mask.sum())
        if matched > 0:
            disagree = int((orig_labels[mask] != comp_labels[nearest_comp_idx[mask]]).sum())
        else:
            disagree = 0
        results.append(
            {
                "standardized_l2_threshold": float(thresh),
                "matched_original_rows": matched,
                "matched_original_pct": round(matched / len(df_orig) * 100.0, 2)
                if len(df_orig)
                else 0.0,
                "label_disagreements": disagree,
            }
        )
    return results


def _audit_rounded_matches(
    df_all: pd.DataFrame,
    decimals_list: tuple[int, ...] = (4, 3, 2, 1),
) -> list[dict[str, Any]]:
    """Audit feature-vector collisions after rounding numeric features."""
    rows: list[dict[str, Any]] = []
    for dec in decimals_list:
        rounded = df_all[list(FEATURE_COLS) + [TARGET_COL, SOURCE_COL]].copy()
        for col in NUMERIC_COLS:
            rounded[col] = rounded[col].round(dec)
        grp = rounded.groupby(list(FEATURE_COLS), dropna=False, sort=False)
        sizes = grp.size()
        cross = grp[SOURCE_COL].nunique() > 1
        conflict = grp[TARGET_COL].nunique() > 1
        rows.append(
            {
                "decimals": int(dec),
                "multi_row_groups": int((sizes > 1).sum()),
                "rows_in_multi_row_groups": int(sizes[sizes > 1].sum()),
                "cross_source_groups": int(cross.sum()),
                "conflicting_label_groups": int(conflict.sum()),
                "cross_source_conflicting_groups": int((cross & conflict).sum()),
            }
        )
    return rows


def audit_provenance(
    df_comp: pd.DataFrame,
    df_orig: pd.DataFrame,
    df_test: pd.DataFrame | None = None,
    *,
    near_match_thresholds: tuple[float, ...] = (0.0, 0.05, 0.1, 0.25, 0.5),
    include_near_match_audit: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full provenance, duplicate, near-match, and label-conflict audit before splitting."""
    df_all = pd.concat([df_comp, df_orig], ignore_index=True)
    df_grouped = assign_feature_groups(df_all)

    # Full-row exact duplicates (16 features + target)
    full_cols = list(FEATURE_COLS) + [TARGET_COL]
    full_dup_orig = int(df_orig.duplicated(subset=full_cols).sum())
    full_dup_comp = int(df_comp.duplicated(subset=full_cols).sum())
    full_dup_combined = int(df_all.duplicated(subset=full_cols).sum())

    # Feature-vector exact duplicates (16 features only)
    feat_dup_orig = int(df_orig.duplicated(subset=list(FEATURE_COLS)).sum())
    feat_dup_comp = int(df_comp.duplicated(subset=list(FEATURE_COLS)).sum())
    feat_dup_combined = int(df_all.duplicated(subset=list(FEATURE_COLS)).sum())

    grp = df_grouped.groupby(FEATURE_GROUP_ID_COL, sort=False)
    group_sizes = grp.size()
    multi_groups = group_sizes[group_sizes > 1]
    cross_source_groups = grp[SOURCE_COL].nunique()
    cross_source_ids = cross_source_groups[cross_source_groups > 1].index.tolist()

    conflict_series = grp[TARGET_COL].nunique()
    conflict_ids = conflict_series[conflict_series > 1].index.tolist()

    # Sanitized summaries for each conflicting feature group (no raw personal rows).
    conflict_summaries: list[dict[str, Any]] = []
    for gid in conflict_ids:
        sub = df_grouped.loc[df_grouped[FEATURE_GROUP_ID_COL] == gid]
        height = float(sub["Height"].iloc[0])
        weight = float(sub["Weight"].iloc[0])
        bmi = round(weight / (height**2), 2) if height > 0 else None
        source_labels = [
            {"data_source": str(src), "label": str(lbl)}
            for src, lbl in zip(sub[SOURCE_COL], sub[TARGET_COL], strict=True)
        ]
        conflict_summaries.append(
            {
                "feature_group_id": str(gid),
                "row_count": int(len(sub)),
                "bmi_summary": bmi,
                "source_labels": source_labels,
            }
        )

    # Original UCI duplicate group breakdown (explains the historical 24 duplicates).
    orig_grouped = assign_feature_groups(df_orig)
    orig_sizes = orig_grouped.groupby(FEATURE_GROUP_ID_COL).size()
    orig_multi = orig_sizes[orig_sizes > 1]
    orig_dup_size_dist = {
        str(k): int(v) for k, v in orig_multi.value_counts().sort_index().items()
    }

    # Category inventory across sources (captures CALC='Always' edge case).
    category_differences: dict[str, dict[str, Any]] = {}
    for col in CATEGORICAL_COLS:
        s_comp = sorted(df_comp[col].dropna().astype(str).unique().tolist())
        s_orig = sorted(df_orig[col].dropna().astype(str).unique().tolist())
        s_test = (
            sorted(df_test[col].dropna().astype(str).unique().tolist())
            if df_test is not None
            else None
        )
        if s_comp != s_orig or (s_test is not None and (s_test != s_comp or s_test != s_orig)):
            entry: dict[str, Any] = {
                SOURCE_COMPETITION: {
                    str(k): int(v) for k, v in df_comp[col].value_counts().items()
                },
                SOURCE_ORIGINAL: {str(k): int(v) for k, v in df_orig[col].value_counts().items()},
            }
            if df_test is not None:
                entry["unlabeled_test"] = {
                    str(k): int(v) for k, v in df_test[col].value_counts().items()
                }
            category_differences[col] = entry

    # Unlabeled test set read-only overlap check (never fitted on).
    unlabeled_test_audit: dict[str, Any] | None = None
    if df_test is not None:
        test_gids = set(compute_feature_group_ids(df_test))
        orig_gids = set(compute_feature_group_ids(df_orig))
        comp_gids = set(compute_feature_group_ids(df_comp))
        unlabeled_test_audit = {
            "row_count": int(len(df_test)),
            "null_values": int(df_test[list(FEATURE_COLS)].isna().sum().sum()),
            "internal_exact_feature_duplicates": int(
                df_test.duplicated(subset=list(FEATURE_COLS)).sum()
            ),
            "exact_feature_overlap_with_original_uci": int(len(test_gids & orig_gids)),
            "exact_feature_overlap_with_competition_train": int(len(test_gids & comp_gids)),
            "used_for_fitting": False,
        }

    # Class counts by source
    class_counts_by_source: dict[str, dict[str, int]] = {}
    for label in sorted(df_all[TARGET_COL].dropna().unique().tolist()):
        class_counts_by_source[str(label)] = {
            SOURCE_COMPETITION: int((df_comp[TARGET_COL] == label).sum()),
            SOURCE_ORIGINAL: int((df_orig[TARGET_COL] == label).sum()),
            "combined": int((df_all[TARGET_COL] == label).sum()),
        }

    df_clean, df_quarantined = quarantine_conflicting_groups(df_grouped)

    report: dict[str, Any] = {
        "input_accounting": {
            "competition_s4e2_rows": int(len(df_comp)),
            "original_uci_rows": int(len(df_orig)),
            "combined_labeled_rows_before_exclusions": int(len(df_all)),
            "missing_values_competition": int(
                df_comp[list(FEATURE_COLS) + [TARGET_COL]].isna().sum().sum()
            ),
            "missing_values_original": int(
                df_orig[list(FEATURE_COLS) + [TARGET_COL]].isna().sum().sum()
            ),
            "unique_exact_feature_groups_before_exclusions": int(len(group_sizes)),
            "quarantined_conflicting_label_groups": int(len(conflict_ids)),
            "quarantined_conflicting_label_rows": int(len(df_quarantined)),
            "modeling_rows_after_conflict_exclusion": int(len(df_clean)),
            "modeling_unique_feature_groups": int(df_clean[FEATURE_GROUP_ID_COL].nunique()),
        },
        "exact_full_row_duplicates": {
            "within_original_uci": full_dup_orig,
            "within_competition_s4e2": full_dup_comp,
            "combined_all_labeled": full_dup_combined,
            "historical_notebook_reported_duplicates": 24,
            "reconciles_historical_duplicate_count": bool(
                full_dup_orig == 24 and full_dup_combined == 24
            ),
            "original_uci_duplicate_group_size_distribution": orig_dup_size_dist,
        },
        "exact_feature_vector_duplicates": {
            "within_original_uci": feat_dup_orig,
            "within_competition_s4e2": feat_dup_comp,
            "combined_extra_duplicate_rows": feat_dup_combined,
            "multi_row_feature_groups": int(len(multi_groups)),
            "rows_in_multi_row_feature_groups": int(multi_groups.sum()),
            "cross_source_exact_feature_groups": int(len(cross_source_ids)),
            "conflicting_label_feature_groups": int(len(conflict_ids)),
            "conflicting_groups_detail": conflict_summaries,
        },
        "source_provenance_structure": {
            SOURCE_ORIGINAL: _count_integer_like_survey_rows(df_orig),
            SOURCE_COMPETITION: _count_integer_like_survey_rows(df_comp),
            "note": (
                "Both original_uci (~77% Weka SMOTE) and competition_s4e2 (deep-learning "
                "synthetic) contain synthetic records; samples are not independent clinical rows."
            ),
        },
        "category_differences_across_sources": category_differences,
        "class_counts_by_source": class_counts_by_source,
        "unlabeled_test_audit": unlabeled_test_audit,
    }

    if include_near_match_audit and len(df_orig) > 0 and len(df_comp) > 0:
        report["rounded_feature_matches"] = _audit_rounded_matches(df_all)
        report["cross_source_near_matches"] = _audit_near_matches_cross_source(
            df_orig, df_comp, thresholds=near_match_thresholds
        )

    return df_grouped, report
