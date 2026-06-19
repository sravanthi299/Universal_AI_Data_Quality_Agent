"""
Statistical analysis module.

Computes descriptive statistics for numeric columns (min, max, mean, median,
mode, std, variance, skewness, kurtosis, quantiles) and returns fully
JSON-serializable results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from scipy import stats

from config import logger
from modules.schema_detector import DatasetSchema


@dataclass
class ColumnStatistics:
    """Descriptive statistics for a single numeric column."""

    column: str
    count: int
    minimum: Optional[float]
    maximum: Optional[float]
    mean: Optional[float]
    median: Optional[float]
    mode: Optional[float]
    std_dev: Optional[float]
    variance: Optional[float]
    skewness: Optional[float]
    kurtosis: Optional[float]
    q1: Optional[float]
    q3: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "count": int(self.count),
            "minimum": _opt(self.minimum),
            "maximum": _opt(self.maximum),
            "mean": _opt(self.mean),
            "median": _opt(self.median),
            "mode": _opt(self.mode),
            "std_dev": _opt(self.std_dev),
            "variance": _opt(self.variance),
            "skewness": _opt(self.skewness),
            "kurtosis": _opt(self.kurtosis),
            "q1": _opt(self.q1),
            "q3": _opt(self.q3),
        }


@dataclass
class StatisticsResult:
    """Aggregate statistics across numeric columns."""

    columns: List[ColumnStatistics] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"columns": [c.to_dict() for c in self.columns]}


def _opt(value: Optional[float]) -> Optional[float]:
    """Round optional floats and guard against NaN/inf for JSON safety."""
    if value is None:
        return None
    if isinstance(value, (int, float, np.floating, np.integer)):
        fval = float(value)
        if np.isnan(fval) or np.isinf(fval):
            return None
        return round(fval, 4)
    return None


class StatisticsEngine:
    """Computes descriptive statistics for numeric data."""

    def __init__(self) -> None:
        self._logger = logger

    def compute(self, df: pd.DataFrame, schema: DatasetSchema) -> StatisticsResult:
        """Compute statistics for all numeric columns.

        Args:
            df: The dataset.
            schema: The inferred schema (used to select numeric columns).

        Returns:
            A :class:`StatisticsResult`.
        """
        numeric_cols = schema.numeric_columns()
        self._logger.info("Computing statistics for %d columns", len(numeric_cols))
        results: List[ColumnStatistics] = []

        for col in numeric_cols:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if series.empty:
                continue

            mode_values = series.mode()
            mode_val = float(mode_values.iloc[0]) if not mode_values.empty else None

            # Skewness and kurtosis require at least 3 points.
            skew_val = (
                float(stats.skew(series)) if len(series) >= 3 else None
            )
            kurt_val = (
                float(stats.kurtosis(series)) if len(series) >= 4 else None
            )

            results.append(
                ColumnStatistics(
                    column=col,
                    count=int(len(series)),
                    minimum=float(series.min()),
                    maximum=float(series.max()),
                    mean=float(series.mean()),
                    median=float(series.median()),
                    mode=mode_val,
                    std_dev=float(series.std(ddof=1)) if len(series) > 1 else 0.0,
                    variance=float(series.var(ddof=1)) if len(series) > 1 else 0.0,
                    skewness=skew_val,
                    kurtosis=kurt_val,
                    q1=float(series.quantile(0.25)),
                    q3=float(series.quantile(0.75)),
                )
            )

        return StatisticsResult(columns=results)

    def correlation_matrix(
        self, df: pd.DataFrame, schema: DatasetSchema
    ) -> pd.DataFrame:
        """Return a Pearson correlation matrix for numeric columns."""
        numeric_cols = schema.numeric_columns()
        if len(numeric_cols) < 2:
            return pd.DataFrame()
        numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        return numeric_df.corr(method="pearson")
