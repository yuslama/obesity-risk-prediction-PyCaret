"""Synthetic schema fixtures for offline and failure-case testing."""

from __future__ import annotations

import pandas as pd
import pytest

from obesity_audit.synthetic import (
    make_synthetic_frame,
    make_synthetic_sources_with_edge_cases,
)


@pytest.fixture()
def synthetic_frame_factory():
    """Provide the synthetic schema frame factory for custom test scenarios."""
    return make_synthetic_frame


@pytest.fixture()
def synthetic_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return synthetic competition + original frames with duplicates and one label conflict."""
    return make_synthetic_sources_with_edge_cases()
