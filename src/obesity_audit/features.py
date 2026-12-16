"""Feature-set specifications and stateless fold-safe derived body-measurement transforms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .schema import CATEGORICAL_COLS, NUMERIC_COLS

DERIVED_BMI_COL = "BMI_derived"


@dataclass(frozen=True)
class FeatureSpec:
    """Named feature subset configuration for R4 measurement-coupling ablations."""

    name: str
    description: str
    numeric_cols: tuple[str, ...]
    categorical_cols: tuple[str, ...]
    add_bmi: bool = False
    includes_weight_height: bool = True

    @property
    def input_cols(self) -> tuple[str, ...]:
        cols: list[str] = []
        for col in self.numeric_cols + self.categorical_cols:
            if col != DERIVED_BMI_COL and col not in cols:
                cols.append(col)
        if self.add_bmi:
            for req in ("Weight", "Height"):
                if req not in cols:
                    cols.append(req)
        return tuple(cols)


FEATURE_SPECS: dict[str, FeatureSpec] = {
    "full_raw": FeatureSpec(
        name="full_raw",
        description="All 16 raw features (8 numeric + 8 categorical, no derived BMI).",
        numeric_cols=NUMERIC_COLS,
        categorical_cols=CATEGORICAL_COLS,
        add_bmi=False,
        includes_weight_height=True,
    ),
    "full_plus_bmi": FeatureSpec(
        name="full_plus_bmi",
        description="All 16 raw features plus fold-local derived BMI = Weight / Height^2.",
        numeric_cols=NUMERIC_COLS + (DERIVED_BMI_COL,),
        categorical_cols=CATEGORICAL_COLS,
        add_bmi=True,
        includes_weight_height=True,
    ),
    "without_weight_height": FeatureSpec(
        name="without_weight_height",
        description=(
            "14 lifestyle and demographic features with Weight, Height, and BMI removed."
        ),
        numeric_cols=tuple(c for c in NUMERIC_COLS if c not in ("Weight", "Height")),
        categorical_cols=CATEGORICAL_COLS,
        add_bmi=False,
        includes_weight_height=False,
    ),
    "measurements_only": FeatureSpec(
        name="measurements_only",
        description="Body measurements only (Height, Weight, and derived BMI = Weight / Height^2).",
        numeric_cols=("Height", "Weight", DERIVED_BMI_COL),
        categorical_cols=(),
        add_bmi=True,
        includes_weight_height=True,
    ),
}


class BMIFeatureAdder(BaseEstimator, TransformerMixin):
    """Stateless transformer adding BMI_derived = Weight / Height^2 inside a fold pipeline."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y: object = None) -> BMIFeatureAdder:  # noqa: N803
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        out = X.copy()
        if not self.enabled:
            return out
        if "Weight" not in out.columns or "Height" not in out.columns:
            raise ValueError("BMIFeatureAdder requires 'Weight' and 'Height' columns.")
        height = pd.to_numeric(out["Height"], errors="coerce").to_numpy(dtype=float)
        weight = pd.to_numeric(out["Weight"], errors="coerce").to_numpy(dtype=float)
        with np.errstate(divide="ignore", invalid="ignore"):
            bmi = np.where(height > 0.0, weight / (height**2), np.nan)
        out[DERIVED_BMI_COL] = bmi
        return out


def build_spec_preprocessor(spec: FeatureSpec) -> Pipeline:
    """Build a strictly fold-local preprocessor for any FeatureSpec."""
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if spec.numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, list(spec.numeric_cols)))
    if spec.categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, list(spec.categorical_cols)))

    col_tx = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        steps=[
            ("derive", BMIFeatureAdder(enabled=spec.add_bmi)),
            ("columns", col_tx),
        ]
    )
