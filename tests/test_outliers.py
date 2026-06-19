"""Tests for :mod:`modules.outlier_detector`.

Confirms that numeric outliers are flagged via Z-score and IQR methods and that
the Isolation Forest summary is produced. Column names are generic.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.outlier_detector import OutlierDetector, OutlierResult
from modules.schema_detector import SchemaDetector


@pytest.fixture()
def detector() -> OutlierDetector:
    return OutlierDetector()


@pytest.fixture()
def schema_detector() -> SchemaDetector:
    return SchemaDetector()


@pytest.fixture()
def frame_with_outlier() -> pd.DataFrame:
    # A large, tight cluster around 10 with a single extreme value. The cluster
    # is big enough that one extreme point does not inflate the standard
    # deviation past the point of masking its own Z-score.
    rng = np.random.default_rng(0)
    inliers = (10 + rng.normal(0, 1, size=199)).tolist()
    values = inliers + [10_000.0]
    labels = ["a"] * 100 + ["b"] * 100
    return pd.DataFrame({"measure": values, "label": labels})


def test_detect_returns_result(
    detector: OutlierDetector,
    schema_detector: SchemaDetector,
    frame_with_outlier: pd.DataFrame,
) -> None:
    schema = schema_detector.detect(frame_with_outlier)
    result = detector.detect(frame_with_outlier, schema)

    assert isinstance(result, OutlierResult)
    assert len(result.columns) >= 1


def test_zscore_flags_extreme_value(
    detector: OutlierDetector,
    schema_detector: SchemaDetector,
    frame_with_outlier: pd.DataFrame,
) -> None:
    schema = schema_detector.detect(frame_with_outlier)
    result = detector.detect(frame_with_outlier, schema)
    report = next(c for c in result.columns if c.column == "measure")

    assert report.zscore_outliers >= 1


def test_iqr_flags_extreme_value(
    detector: OutlierDetector,
    schema_detector: SchemaDetector,
    frame_with_outlier: pd.DataFrame,
) -> None:
    schema = schema_detector.detect(frame_with_outlier)
    result = detector.detect(frame_with_outlier, schema)
    report = next(c for c in result.columns if c.column == "measure")

    assert report.iqr_outliers >= 1
    assert report.upper_bound > report.lower_bound


def test_no_outliers_in_uniform_data(
    detector: OutlierDetector, schema_detector: SchemaDetector
) -> None:
    df = pd.DataFrame({"steady": [5, 5, 5, 5, 5, 5, 5, 5]})
    schema = schema_detector.detect(df)
    result = detector.detect(df, schema)

    if result.columns:
        report = result.columns[0]
        assert report.zscore_outliers == 0
        assert report.iqr_outliers == 0


def test_isolation_forest_summary_present(
    detector: OutlierDetector,
    schema_detector: SchemaDetector,
    frame_with_outlier: pd.DataFrame,
) -> None:
    schema = schema_detector.detect(frame_with_outlier)
    result = detector.detect(frame_with_outlier, schema)

    assert result.isolation_forest_anomalies >= 0
    assert 0.0 <= result.isolation_forest_percentage <= 100.0


def test_non_numeric_columns_ignored(
    detector: OutlierDetector, schema_detector: SchemaDetector
) -> None:
    df = pd.DataFrame({"only_text": ["a", "b", "c", "d"]})
    schema = schema_detector.detect(df)
    result = detector.detect(df, schema)

    column_names = {c.column for c in result.columns}
    assert "only_text" not in column_names


def test_result_is_json_serializable(
    detector: OutlierDetector,
    schema_detector: SchemaDetector,
    frame_with_outlier: pd.DataFrame,
) -> None:
    import json

    schema = schema_detector.detect(frame_with_outlier)
    result = detector.detect(frame_with_outlier, schema)

    assert isinstance(json.dumps(result.to_dict()), str)
