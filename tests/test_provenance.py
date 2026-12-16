"""Tests for provenance tagging, duplicate reconciliation, and conflict quarantine."""

from __future__ import annotations

from pathlib import Path

import pytest

from obesity_audit.provenance import audit_provenance, quarantine_conflicting_groups
from obesity_audit.schema import (
    SOURCE_COL,
    SOURCE_COMPETITION,
    SOURCE_ORIGINAL,
    load_labeled_sources,
    load_unlabeled_test,
)


def test_synthetic_provenance_and_conflict_quarantine(synthetic_sources) -> None:
    df_comp, df_orig = synthetic_sources
    df_grouped, report = audit_provenance(df_comp, df_orig, include_near_match_audit=True)

    acc = report["input_accounting"]
    assert acc["competition_s4e2_rows"] == len(df_comp)
    assert acc["original_uci_rows"] == len(df_orig)
    assert acc["combined_labeled_rows_before_exclusions"] == len(df_comp) + len(df_orig)
    assert acc["quarantined_conflicting_label_groups"] == 1
    assert acc["quarantined_conflicting_label_rows"] == 2
    assert acc["modeling_rows_after_conflict_exclusion"] == len(df_comp) + len(df_orig) - 2

    # Source provenance must be preserved before and after quarantine.
    df_clean, df_quarantined = quarantine_conflicting_groups(df_grouped)
    assert len(df_quarantined) == 2
    assert set(df_quarantined[SOURCE_COL]) == {SOURCE_COMPETITION, SOURCE_ORIGINAL}
    assert df_clean["has_label_conflict"].sum() == 0

    # Rare category CALC='Always' is captured in category differences.
    assert "CALC" in report["category_differences_across_sources"]
    assert report["category_differences_across_sources"]["CALC"][SOURCE_ORIGINAL]["Always"] == 1


@pytest.mark.skipif(
    not (Path("train.csv").exists() and Path("obesity.csv").exists()),
    reason="Raw repository CSV inputs not present in working directory.",
)
def test_real_dataset_t1_input_accounting_reconciliation() -> None:
    """T1: Input accounting reconciles to 20,758 + 2,111 = 22,869 rows before exclusions."""
    df_comp, df_orig, df_combined = load_labeled_sources("train.csv", "obesity.csv")
    df_test = load_unlabeled_test("test.csv") if Path("test.csv").exists() else None

    assert len(df_comp) == 20_758
    assert len(df_orig) == 2_111
    assert len(df_combined) == 22_869

    df_grouped, report = audit_provenance(
        df_comp, df_orig, df_test, include_near_match_audit=False
    )
    acc = report["input_accounting"]
    assert acc["combined_labeled_rows_before_exclusions"] == 22_869
    assert report["exact_full_row_duplicates"]["within_original_uci"] == 24
    assert report["exact_full_row_duplicates"]["within_competition_s4e2"] == 0
    assert report["exact_full_row_duplicates"]["reconciles_historical_duplicate_count"] is True
    assert report["exact_feature_vector_duplicates"]["conflicting_label_feature_groups"] == 2
    assert acc["quarantined_conflicting_label_rows"] == 4
    assert acc["modeling_rows_after_conflict_exclusion"] == 22_865

    df_clean, df_quarantined = quarantine_conflicting_groups(df_grouped)
    assert len(df_quarantined) == 4
    assert len(df_clean) == 22_865
    if df_test is not None:
        assert report["unlabeled_test_audit"]["row_count"] == 13_840
        assert report["unlabeled_test_audit"]["used_for_fitting"] is False
