"""Deterministic synthetic schema fixture generator for offline tests and demos."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .schema import (
    LABEL_ORDER,
    SOURCE_COMPETITION,
    SOURCE_ORIGINAL,
    tag_source_frame,
)


def make_synthetic_frame(
    n_per_class: int = 20,
    *,
    source_name: str = SOURCE_COMPETITION,
    seed: int = 7,
    labels: tuple[str, ...] = LABEL_ORDER,
) -> pd.DataFrame:
    """Create a deterministic synthetic dataset conforming to the 16-feature obesity schema."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    bmi_centers = {
        "Insufficient_Weight": 17.0,
        "Normal_Weight": 22.0,
        "Overweight_Level_I": 26.0,
        "Overweight_Level_II": 28.5,
        "Obesity_Type_I": 32.0,
        "Obesity_Type_II": 36.5,
        "Obesity_Type_III": 42.0,
    }
    row_id = 0
    for label in labels:
        center = bmi_centers[label]
        for _ in range(n_per_class):
            height = float(rng.uniform(1.55, 1.90))
            bmi = float(rng.normal(center, 0.7))
            weight = max(35.0, bmi * (height**2))
            rows.append(
                {
                    "id": row_id,
                    "Gender": str(rng.choice(["Female", "Male"])),
                    "Age": float(rng.uniform(18.0, 55.0)),
                    "Height": round(height, 6),
                    "Weight": round(weight, 6),
                    "family_history_with_overweight": str(rng.choice(["yes", "no"])),
                    "FAVC": str(rng.choice(["yes", "no"])),
                    "FCVC": float(rng.uniform(1.0, 3.0)),
                    "NCP": float(rng.uniform(1.0, 4.0)),
                    "CAEC": str(rng.choice(["no", "Sometimes", "Frequently", "Always"])),
                    "SMOKE": str(rng.choice(["yes", "no"])),
                    "CH2O": float(rng.uniform(1.0, 3.0)),
                    "SCC": str(rng.choice(["yes", "no"])),
                    "FAF": float(rng.uniform(0.0, 3.0)),
                    "TUE": float(rng.uniform(0.0, 2.0)),
                    "CALC": str(rng.choice(["no", "Sometimes", "Frequently"])),
                    "MTRANS": str(
                        rng.choice(
                            [
                                "Public_Transportation",
                                "Automobile",
                                "Walking",
                                "Motorbike",
                                "Bike",
                            ]
                        )
                    ),
                    "NObeyesdad": label,
                }
            )
            row_id += 1
    raw = pd.DataFrame(rows)
    return tag_source_frame(
        raw,
        source_name,
        require_target=True,
        id_column="id" if source_name == SOURCE_COMPETITION else None,
    )


def make_synthetic_sources_with_edge_cases(
    *,
    n_comp_per_class: int = 36,
    n_orig_per_class: int = 16,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create synthetic competition + original frames with duplicates, 1 conflict, CALC='Always'."""
    df_comp = make_synthetic_frame(
        n_per_class=n_comp_per_class, source_name=SOURCE_COMPETITION, seed=101
    )
    df_orig = make_synthetic_frame(
        n_per_class=n_orig_per_class, source_name=SOURCE_ORIGINAL, seed=202
    )

    dup_template = df_orig.iloc[[0]].copy()
    dup_copies = pd.concat([dup_template] * 3, ignore_index=True)
    dup_copies["source_row_id"] = [f"{SOURCE_ORIGINAL}:dup_{i}" for i in range(3)]
    df_orig = pd.concat([df_orig, dup_copies], ignore_index=True)

    conflict_row = df_comp.iloc[[0]].copy()
    conflict_row["source_row_id"] = f"{SOURCE_ORIGINAL}:conflict_0"
    conflict_row["data_source"] = SOURCE_ORIGINAL
    conflict_row["NObeyesdad"] = (
        "Normal_Weight"
        if conflict_row["NObeyesdad"].iloc[0] != "Normal_Weight"
        else "Overweight_Level_I"
    )
    df_orig = pd.concat([df_orig, conflict_row], ignore_index=True)

    df_orig.loc[df_orig.index[1], "CALC"] = "Always"
    return df_comp, df_orig
