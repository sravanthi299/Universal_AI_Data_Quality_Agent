"""
Data type validation module.

Validates each column against its inferred type, surfacing mixed types,
invalid numerics, invalid dates, malformed values, and type inconsistencies.
Driven entirely by the inferred schema; no domain assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

from config import logger
from modules.schema_detector import DatasetSchema


@dataclass
class ColumnValidation:
    """Validation findings for a single column."""

    column: str
    inferred_type: str
    invalid_count: int
    invalid_percentage: float
    issues: List[str] = field(default_factory=list)
    invalid_examples: List[Any] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "inferred_type": self.inferred_type,
            "invalid_count": int(self.invalid_count),
            "invalid_percentage": round(float(self.invalid_percentage), 2),
            "issues": self.issues,
            "invalid_examples": [str(v) for v in self.invalid_examples],
        }


@dataclass
class ValidationResult:
    """Aggregate data type validation result."""

    columns: List[ColumnValidation] = field(default_factory=list)

    def total_invalid(self) -> int:
        return sum(c.invalid_count for c in self.columns)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_invalid": int(self.total_invalid()),
            "columns": [c.to_dict() for c in self.columns],
        }


class DataTypeValidator:
    """Validates column values against their inferred logical types."""

    def __init__(self) -> None:
        self._logger = logger

    def validate(
        self, df: pd.DataFrame, schema: DatasetSchema
    ) -> ValidationResult:
        """Validate all columns using the inferred schema.

        Args:
            df: The dataset.
            schema: The previously inferred dataset schema.

        Returns:
            A :class:`ValidationResult` with per-column findings.
        """
        self._logger.info("Validating data types for shape=%s", df.shape)
        results: List[ColumnValidation] = []

        for col_schema in schema.columns:
            col = col_schema.name
            if col not in df.columns:
                continue
            series = df[col]
            non_null = series.dropna()
            issues: List[str] = []
            invalid_mask = pd.Series(False, index=non_null.index)

            if col_schema.inferred_type in {"integer", "float"}:
                coerced = pd.to_numeric(non_null, errors="coerce")
                invalid_mask = coerced.isna()
                if invalid_mask.any():
                    issues.append("Contains non-numeric values")
                if col_schema.inferred_type == "integer":
                    valid_numeric = coerced.dropna()
                    non_int = valid_numeric[valid_numeric != valid_numeric.round()]
                    if not non_int.empty:
                        issues.append("Integer column contains fractional values")

            elif col_schema.inferred_type in {"date", "datetime"}:
                coerced = pd.to_datetime(
                    non_null.astype(str), errors="coerce", format="mixed"
                )
                invalid_mask = coerced.isna()
                if invalid_mask.any():
                    issues.append("Contains unparseable date values")

            elif col_schema.inferred_type == "boolean":
                valid_tokens = {
                    "true", "false", "yes", "no", "0", "1", "y", "n", "t", "f",
                }
                normalized = non_null.astype(str).str.strip().str.lower()
                invalid_mask = ~normalized.isin(valid_tokens)
                if invalid_mask.any():
                    issues.append("Contains non-boolean values")

            elif col_schema.inferred_type == "mixed":
                issues.append("Column contains mixed data types")
                coerced = pd.to_numeric(non_null, errors="coerce")
                # Treat the minority representation as 'invalid' for reporting.
                numeric_ratio = coerced.notna().mean()
                if numeric_ratio >= 0.5:
                    invalid_mask = coerced.isna()
                else:
                    invalid_mask = coerced.notna()

            invalid_count = int(invalid_mask.sum())
            invalid_pct = (
                (invalid_count / len(non_null) * 100) if len(non_null) else 0.0
            )
            examples = non_null[invalid_mask].head(5).tolist()

            results.append(
                ColumnValidation(
                    column=col,
                    inferred_type=col_schema.inferred_type,
                    invalid_count=invalid_count,
                    invalid_percentage=invalid_pct,
                    issues=issues,
                    invalid_examples=examples,
                )
            )

        return ValidationResult(columns=results)
