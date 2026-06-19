"""
Schema discovery module.

Dynamically infers the structure of any dataset: per-column data types,
unique/null counts, and a heuristic semantic meaning. Absolutely no column
names are hardcoded; all inference is data-driven.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import logger, settings


@dataclass
class ColumnSchema:
    """Inferred schema for a single column."""

    name: str
    inferred_type: str
    pandas_dtype: str
    non_null_count: int
    null_count: int
    null_percentage: float
    unique_count: int
    unique_percentage: float
    sample_values: List[Any] = field(default_factory=list)
    semantic_meaning: str = "unknown"

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "name": self.name,
            "inferred_type": self.inferred_type,
            "pandas_dtype": self.pandas_dtype,
            "non_null_count": int(self.non_null_count),
            "null_count": int(self.null_count),
            "null_percentage": round(float(self.null_percentage), 2),
            "unique_count": int(self.unique_count),
            "unique_percentage": round(float(self.unique_percentage), 2),
            "sample_values": _make_serializable(self.sample_values),
            "semantic_meaning": self.semantic_meaning,
        }


@dataclass
class DatasetSchema:
    """Inferred schema for an entire dataset."""

    row_count: int
    column_count: int
    columns: List[ColumnSchema]

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable representation."""
        return {
            "row_count": int(self.row_count),
            "column_count": int(self.column_count),
            "columns": [col.to_dict() for col in self.columns],
        }

    def numeric_columns(self) -> List[str]:
        """Return names of columns inferred as integer or float."""
        return [
            c.name for c in self.columns if c.inferred_type in {"integer", "float"}
        ]

    def text_columns(self) -> List[str]:
        """Return names of columns inferred as text or categorical."""
        return [
            c.name
            for c in self.columns
            if c.inferred_type in {"text", "categorical"}
        ]

    def datetime_columns(self) -> List[str]:
        """Return names of columns inferred as date or datetime."""
        return [
            c.name for c in self.columns if c.inferred_type in {"date", "datetime"}
        ]


def _make_serializable(values: List[Any]) -> List[Any]:
    """Convert numpy/pandas scalar types to native Python for JSON output."""
    result: List[Any] = []
    for value in values:
        if isinstance(value, (np.integer,)):
            result.append(int(value))
        elif isinstance(value, (np.floating,)):
            result.append(float(value))
        elif isinstance(value, (np.bool_,)):
            result.append(bool(value))
        elif isinstance(value, (pd.Timestamp,)):
            result.append(value.isoformat())
        elif value is None or (isinstance(value, float) and np.isnan(value)):
            result.append(None)
        else:
            result.append(str(value))
    return result


class SchemaDetector:
    """Infers dataset schema and semantic meaning from data alone."""

    # Token sets used only as soft signals for semantic naming hints. These
    # never drive type inference and are not domain rules.
    _SEMANTIC_HINTS: Dict[str, List[str]] = {
        "identifier": ["id", "uuid", "key", "code", "number", "no"],
        "email": ["email", "mail"],
        "phone": ["phone", "mobile", "tel", "contact"],
        "date_like": ["date", "time", "day", "year", "month", "timestamp"],
        "name_like": ["name", "title", "label"],
        "location": ["country", "city", "state", "address", "zip", "postal", "region"],
        "monetary": ["price", "salary", "cost", "amount", "revenue", "income", "pay"],
    }

    def __init__(self) -> None:
        self._logger = logger

    def detect(self, df: pd.DataFrame) -> DatasetSchema:
        """Infer the schema for a DataFrame.

        Args:
            df: The dataset to analyze.

        Returns:
            A :class:`DatasetSchema` describing every column.
        """
        self._logger.info("Detecting schema for dataset shape=%s", df.shape)
        columns: List[ColumnSchema] = []
        row_count = len(df)

        for col in df.columns:
            series = df[col]
            non_null = series.dropna()
            null_count = int(series.isna().sum())
            unique_count = int(non_null.nunique())

            inferred_type = self._infer_type(non_null)
            null_pct = (null_count / row_count * 100) if row_count else 0.0
            unique_pct = (
                (unique_count / len(non_null) * 100) if len(non_null) else 0.0
            )

            sample = non_null.head(5).tolist()
            semantic = self._infer_semantic(str(col), inferred_type, non_null)

            columns.append(
                ColumnSchema(
                    name=str(col),
                    inferred_type=inferred_type,
                    pandas_dtype=str(series.dtype),
                    non_null_count=int(series.notna().sum()),
                    null_count=null_count,
                    null_percentage=null_pct,
                    unique_count=unique_count,
                    unique_percentage=unique_pct,
                    sample_values=sample,
                    semantic_meaning=semantic,
                )
            )

        return DatasetSchema(
            row_count=row_count,
            column_count=df.shape[1],
            columns=columns,
        )

    def _infer_type(self, non_null: pd.Series) -> str:
        """Infer a column's logical type from its non-null values."""
        if len(non_null) == 0:
            return "empty"

        # Boolean detection.
        if self._is_boolean(non_null):
            return "boolean"

        # Datetime detection (only if not purely numeric).
        if self._is_datetime(non_null):
            # Distinguish date-only from datetime by checking time components.
            return self._datetime_granularity(non_null)

        # Numeric detection.
        numeric = pd.to_numeric(non_null, errors="coerce")
        numeric_ratio = numeric.notna().mean()
        if numeric_ratio >= 0.95:
            # Integer vs float.
            valid = numeric.dropna()
            if (valid == valid.round()).all():
                return "integer"
            return "float"
        if 0.5 <= numeric_ratio < 0.95:
            return "mixed"

        # Categorical vs free text based on cardinality.
        unique_ratio = non_null.nunique() / len(non_null)
        if (
            unique_ratio <= settings.categorical_unique_ratio
            and non_null.nunique() <= settings.categorical_max_unique
        ):
            return "categorical"
        return "text"

    @staticmethod
    def _is_boolean(non_null: pd.Series) -> bool:
        """Return True if the column looks boolean."""
        if non_null.dtype == bool:
            return True
        values = {str(v).strip().lower() for v in non_null.unique()}
        boolean_sets = [
            {"true", "false"},
            {"yes", "no"},
            {"0", "1"},
            {"y", "n"},
            {"t", "f"},
        ]
        return any(values.issubset(bset) for bset in boolean_sets) and len(values) <= 2

    @staticmethod
    def _is_datetime(non_null: pd.Series) -> bool:
        """Return True if values parse as dates without being plain numbers."""
        if pd.api.types.is_datetime64_any_dtype(non_null):
            return True
        # Avoid treating pure numbers (e.g. 2020) as dates.
        numeric = pd.to_numeric(non_null, errors="coerce")
        if numeric.notna().mean() >= 0.95:
            return False
        sample = non_null.head(50).astype(str)
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        return parsed.notna().mean() >= 0.8

    @staticmethod
    def _datetime_granularity(non_null: pd.Series) -> str:
        """Distinguish 'date' from 'datetime' based on time components."""
        sample = non_null.head(100).astype(str)
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
        parsed = parsed.dropna()
        if parsed.empty:
            return "date"
        has_time = ((parsed.dt.hour != 0) | (parsed.dt.minute != 0) | (
            parsed.dt.second != 0
        )).any()
        return "datetime" if has_time else "date"

    def _infer_semantic(
        self, name: str, inferred_type: str, non_null: pd.Series
    ) -> str:
        """Infer a soft semantic label combining name hints and value shape."""
        lowered = name.lower().replace("_", " ").replace("-", " ")
        tokens = set(lowered.split())

        for label, hints in self._SEMANTIC_HINTS.items():
            if any(hint in tokens or hint in lowered for hint in hints):
                # Confirm identifier guesses with high uniqueness.
                if label == "identifier":
                    if len(non_null) and non_null.nunique() / len(non_null) > 0.9:
                        return "identifier"
                    continue
                return label

        # Value-shape based fallback for high-cardinality unique columns.
        if len(non_null) and non_null.nunique() / len(non_null) > 0.95:
            if inferred_type in {"integer", "text"}:
                return "identifier"

        return inferred_type
