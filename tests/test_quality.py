"""Tests for :mod:`modules.quality_scorer`.

Validates that the five quality dimensions and the weighted overall score are
computed, bounded to the 0-100 range, and respond sensibly to data quality.
All inputs are produced by running the real analysis modules so the test also
acts as an integration check.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.consistency_checker import ConsistencyChecker
from modules.datatype_validator import DataTypeValidator
from modules.duplicate_detector import DuplicateDetector
from modules.missing_analyzer import MissingAnalyzer
from modules.outlier_detector import OutlierDetector
from modules.quality_scorer import QualityScorer, QualityScores
from modules.schema_detector import SchemaDetector


def _score_frame(df: pd.DataFrame) -> QualityScores:
    """Run the full analysis pipeline and return the quality scores."""
    schema = SchemaDetector().detect(df)
    missing = MissingAnalyzer().analyze(df)
    duplicates = DuplicateDetector().detect(df)
    outliers = OutlierDetector().detect(df, schema)
    validation = DataTypeValidator().validate(df, schema)
    consistency = ConsistencyChecker().check(df, schema)
    return QualityScorer().score(
        schema=schema,
        missing=missing,
        duplicates=duplicates,
        validation=validation,
        outliers=outliers,
        consistency=consistency,
    )


@pytest.fixture()
def clean_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": list(range(1, 21)),
            "value": [float(i) for i in range(1, 21)],
            "group": (["alpha", "beta"] * 10),
        }
    )


@pytest.fixture()
def dirty_frame() -> pd.DataFrame:
    # Row index 8 is an exact duplicate of row index 7, so the exact-duplicate
    # percentage (and therefore uniqueness) must be non-trivial.
    return pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8, 8, 10],
            "value": [10, np.nan, np.nan, np.nan, 13, 14, 99999, 17, 17, np.nan],
            "group": ["A", "a", "B", "b", "A", None, "a", "B", "B", None],
        }
    )


def test_score_returns_quality_scores(clean_frame: pd.DataFrame) -> None:
    scores = _score_frame(clean_frame)

    assert isinstance(scores, QualityScores)


def test_all_dimensions_within_bounds(dirty_frame: pd.DataFrame) -> None:
    scores = _score_frame(dirty_frame)

    for dimension in (
        scores.completeness,
        scores.accuracy,
        scores.consistency,
        scores.validity,
        scores.uniqueness,
        scores.overall,
    ):
        assert 0.0 <= dimension <= 100.0


def test_clean_data_scores_higher_than_dirty(
    clean_frame: pd.DataFrame, dirty_frame: pd.DataFrame
) -> None:
    clean = _score_frame(clean_frame)
    dirty = _score_frame(dirty_frame)

    assert clean.overall > dirty.overall


def test_clean_data_has_high_completeness(clean_frame: pd.DataFrame) -> None:
    scores = _score_frame(clean_frame)

    assert scores.completeness == pytest.approx(100.0, abs=1e-6)


def test_missing_data_reduces_completeness(dirty_frame: pd.DataFrame) -> None:
    scores = _score_frame(dirty_frame)

    assert scores.completeness < 100.0


def test_duplicates_reduce_uniqueness(dirty_frame: pd.DataFrame) -> None:
    scores = _score_frame(dirty_frame)

    assert scores.uniqueness < 100.0


def test_overall_is_weighted_average_of_dimensions(clean_frame: pd.DataFrame) -> None:
    scores = _score_frame(clean_frame)
    dims = [
        scores.completeness,
        scores.accuracy,
        scores.consistency,
        scores.validity,
        scores.uniqueness,
    ]

    # The overall must sit within the range spanned by the individual
    # dimensions, since it is a convex (weighted) combination of them.
    assert min(dims) - 1e-6 <= scores.overall <= max(dims) + 1e-6


def test_scores_are_json_serializable(clean_frame: pd.DataFrame) -> None:
    import json

    scores = _score_frame(clean_frame)
    payload = json.dumps(scores.to_dict())

    assert "overall" in payload
