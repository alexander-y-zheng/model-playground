"""Tests for the shared decision boundary (docs/PROJECT_PLAN.md, Section 6, A part 2)."""

import pytest

from src.database import create_data_tables, get_feature_kinds


def test_get_feature_kinds(seeded_db):
    """Each feature's kind comes back from the features table, in request order."""
    kinds = get_feature_kinds(["BMI", "Age", "HighBP", "MentHlth"])

    assert kinds == {
        "BMI": "continuous",
        "Age": "ordinal",
        "HighBP": "binary",
        "MentHlth": "count",
    }
    assert list(kinds) == ["BMI", "Age", "HighBP", "MentHlth"]


def test_get_feature_kinds_without_metadata(test_db_path):
    """An empty features table gives a clear error instead of a silent empty result."""
    create_data_tables()

    with pytest.raises(ValueError, match="load_data"):
        get_feature_kinds(["BMI"])