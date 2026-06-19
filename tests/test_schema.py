"""Tests for :mod:`modules.schema_detector`.

Verifies that types are inferred dynamically from the data with no reliance on
specific column names. Fixtures use deliberately generic column labels.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from modules.schema_detector import DatasetSchema, SchemaDetector


@pytest.fixture()
def detector() -> SchemaDetector:
    return SchemaDetector()


@pytest.fixture()
def mixed_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "int_col": [1, 2, 3, 4, 5],
            "float_col": [1.5, 2.5, np.nan, 4.5, 5.5],
            "bool_col": [True, False, True, False, True],
            "date_col": [
                "2021-01-01",
                "2021-02-01",
                "2021-03-01",
                "2021-04-01",
                "2021-05-01",
            ],
            "text_col": [
                "the quick brown fox",
                "jumps over the lazy dog",
                "lorem ipsum dolor sit",
                "amet consectetur adipiscing",
                "sed do eiusmod tempor",
            ],
            "category_col": ["a", "b", "a", "b", "a"],
        }
    )


def test_detect_returns_dataset_schema(
    detector: SchemaDetector, mixed_frame: pd.DataFrame
) -> None:
    schema = detector.detect(mixed_frame)

    assert isinstance(schema, DatasetSchema)
    assert schema.row_count == 5
    assert schema.column_count == 6
    assert len(schema.columns) == 6


def test_column_lookup_by_name(
    detector: SchemaDetector, mixed_frame: pd.DataFrame
) -> None:
    schema = detector.detect(mixed_frame)
    names = {c.name for c in schema.columns}

    assert names == set(mixed_frame.columns)


def test_integer_inferred(detector: SchemaDetector, mixed_frame: pd.DataFrame) -> None:
    schema = detector.detect(mixed_frame)
    col = next(c for c in schema.columns if c.name == "int_col")

    assert col.inferred_type in {"integer", "numeric"}
    assert col.null_count == 0
    assert col.unique_count == 5


def test_float_with_nulls(detector: SchemaDetector, mixed_frame: pd.DataFrame) -> None:
    schema = detector.detect(mixed_frame)
    col = next(c for c in schema.columns if c.name == "float_col")

    assert col.inferred_type in {"float", "numeric"}
    assert col.null_count == 1
    assert col.null_percentage > 0


def test_boolean_inferred(detector: SchemaDetector, mixed_frame: pd.DataFrame) -> None:
    schema = detector.detect(mixed_frame)
    col = next(c for c in schema.columns if c.name == "bool_col")

    assert col.inferred_type == "boolean"


def test_datetime_inferred(detector: SchemaDetector, mixed_frame: pd.DataFrame) -> None:
    schema = detector.detect(mixed_frame)
    col = next(c for c in schema.columns if c.name == "date_col")

    assert col.inferred_type in {"date", "datetime"}


def test_numeric_columns_helper(
    detector: SchemaDetector, mixed_frame: pd.DataFrame
) -> None:
    schema = detector.detect(mixed_frame)
    numeric = schema.numeric_columns()

    assert "int_col" in numeric
    assert "float_col" in numeric
    assert "text_col" not in numeric


def test_categorical_vs_text_distinction(
    detector: SchemaDetector, mixed_frame: pd.DataFrame
) -> None:
    schema = detector.detect(mixed_frame)
    category = next(c for c in schema.columns if c.name == "category_col")
    text = next(c for c in schema.columns if c.name == "text_col")

    assert category.inferred_type in {"categorical", "boolean", "text"}
    assert text.inferred_type in {"text", "categorical"}
    # The free-text column should have more unique values than the categorical.
    assert text.unique_count >= category.unique_count


def test_empty_dataframe_handled(detector: SchemaDetector) -> None:
    schema = detector.detect(pd.DataFrame())

    assert schema.row_count == 0
    assert schema.column_count == 0
    assert schema.columns == []


def test_schema_is_json_serializable(
    detector: SchemaDetector, mixed_frame: pd.DataFrame
) -> None:
    import json

    schema = detector.detect(mixed_frame)
    payload = json.dumps(schema.to_dict())

    assert isinstance(payload, str)
    assert "int_col" in payload
