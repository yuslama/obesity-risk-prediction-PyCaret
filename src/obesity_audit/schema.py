"""Canonical schema and source-tagged data loading for the obesity classification audit."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

NUMERIC_COLS: tuple[str, ...] = (
    "Age",
    "Height",
    "Weight",
    "FCVC",
    "NCP",
    "CH2O",
    "FAF",
    "TUE",
)

CATEGORICAL_COLS: tuple[str, ...] = (
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS",
)

FEATURE_COLS: tuple[str, ...] = (
    "Gender",
    "Age",
    "Height",
    "Weight",
    "family_history_with_overweight",
    "FAVC",
    "FCVC",
    "NCP",
    "CAEC",
    "SMOKE",
    "CH2O",
    "SCC",
    "FAF",
    "TUE",
    "CALC",
    "MTRANS",
)

TARGET_COL = "NObeyesdad"
SOURCE_COL = "data_source"
SOURCE_ROW_ID_COL = "source_row_id"
FEATURE_GROUP_ID_COL = "feature_group_id"

SOURCE_COMPETITION = "competition_s4e2"
SOURCE_ORIGINAL = "original_uci"
SOURCE_UNLABELED_TEST = "competition_s4e2_test"

# Ordinal clinical-adjacent ordering for adjacent-class confusion inspection.
# Note: Historical PyCaret LabelEncoder used alphabetical order.
LABEL_ORDER: tuple[str, ...] = (
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
)

PYCARET_HISTORICAL_LABEL_ORDER: tuple[str, ...] = tuple(sorted(LABEL_ORDER))


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_columns(df: pd.DataFrame, required: tuple[str, ...], dataset_name: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{dataset_name} is missing required columns: {missing}")


def tag_source_frame(
    df: pd.DataFrame,
    source_name: str,
    *,
    require_target: bool = True,
    id_column: str | None = "id",
) -> pd.DataFrame:
    """Standardize column order and tag provenance before any concatenation."""
    required = FEATURE_COLS + ((TARGET_COL,) if require_target else ())
    _validate_columns(df, required, source_name)

    cols = list(FEATURE_COLS)
    if require_target:
        cols.append(TARGET_COL)

    out = df[cols].copy()
    if id_column and id_column in df.columns:
        row_ids = [f"{source_name}:{val}" for val in df[id_column].tolist()]
    else:
        row_ids = [f"{source_name}:row_{idx}" for idx in range(len(df))]

    out.insert(0, SOURCE_ROW_ID_COL, row_ids)
    out.insert(1, SOURCE_COL, source_name)
    return out


def load_labeled_sources(
    competition_train_path: str | Path,
    original_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load competition and original labeled CSVs, tagging provenance before merging."""
    comp_path = Path(competition_train_path)
    orig_path = Path(original_path)

    raw_comp = pd.read_csv(comp_path)
    raw_orig = pd.read_csv(orig_path)

    df_comp = tag_source_frame(raw_comp, SOURCE_COMPETITION, require_target=True, id_column="id")
    df_orig = tag_source_frame(raw_orig, SOURCE_ORIGINAL, require_target=True, id_column=None)

    df_combined = pd.concat([df_comp, df_orig], ignore_index=True)
    return df_comp, df_orig, df_combined


def load_unlabeled_test(test_path: str | Path) -> pd.DataFrame:
    """Load the unlabeled competition test set for read-only provenance checks only.

    Never concatenate or fit preprocessing/models on this DataFrame.
    """
    raw_test = pd.read_csv(Path(test_path))
    if TARGET_COL in raw_test.columns:
        raise ValueError(
            f"Unlabeled test dataset unexpectedly contains target column '{TARGET_COL}'."
        )
    return tag_source_frame(
        raw_test, SOURCE_UNLABELED_TEST, require_target=False, id_column="id"
    )
