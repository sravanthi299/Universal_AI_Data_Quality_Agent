"""
Outlier detection module.

Detects numerical outliers using Z-score, IQR, and Isolation Forest. Produces
per-column counts/percentages plus dataset-level anomaly scores, and builds
box plots, scatter plots, and histograms with Plotly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
from sklearn.ensemble import IsolationForest

from config import logger, settings
from modules.schema_detector import DatasetSchema


@dataclass
class ColumnOutlierReport:
    """Outlier findings for a single numeric column."""

    column: str
    zscore_outliers: int
    iqr_outliers: int
    total_count: int
    outlier_percentage: float
    lower_bound: Optional[float]
    upper_bound: Optional[float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "zscore_outliers": int(self.zscore_outliers),
            "iqr_outliers": int(self.iqr_outliers),
            "total_count": int(self.total_count),
            "outlier_percentage": round(float(self.outlier_percentage), 2),
            "lower_bound": _opt_round(self.lower_bound),
            "upper_bound": _opt_round(self.upper_bound),
        }


@dataclass
class OutlierResult:
    """Aggregate outlier detection result."""

    columns: List[ColumnOutlierReport] = field(default_factory=list)
    isolation_forest_anomalies: int = 0
    isolation_forest_percentage: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "columns": [c.to_dict() for c in self.columns],
            "isolation_forest_anomalies": int(self.isolation_forest_anomalies),
            "isolation_forest_percentage": round(
                float(self.isolation_forest_percentage), 2
            ),
        }


def _opt_round(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 4)


class OutlierDetector:
    """Detects outliers across numeric columns."""

    def __init__(self) -> None:
        self._logger = logger
        self._z_threshold = settings.outlier_zscore_threshold
        self._iqr_mult = settings.iqr_multiplier
        self._contamination = settings.isolation_forest_contamination

    def detect(self, df: pd.DataFrame, schema: DatasetSchema) -> OutlierResult:
        """Detect outliers in all numeric columns.

        Args:
            df: The dataset.
            schema: The inferred dataset schema.

        Returns:
            An :class:`OutlierResult`.
        """
        numeric_cols = schema.numeric_columns()
        self._logger.info("Detecting outliers in %d numeric columns", len(numeric_cols))
        reports: List[ColumnOutlierReport] = []

        for col in numeric_cols:
            series = pd.to_numeric(df[col], errors="coerce").dropna()
            if series.empty:
                continue

            z_outliers = self._zscore_outliers(series)
            iqr_outliers, lower, upper = self._iqr_outliers(series)
            combined = max(z_outliers, iqr_outliers)
            pct = (combined / len(series) * 100) if len(series) else 0.0

            reports.append(
                ColumnOutlierReport(
                    column=col,
                    zscore_outliers=z_outliers,
                    iqr_outliers=iqr_outliers,
                    total_count=int(len(series)),
                    outlier_percentage=pct,
                    lower_bound=lower,
                    upper_bound=upper,
                )
            )

        iso_count, iso_pct = self._isolation_forest(df, numeric_cols)

        return OutlierResult(
            columns=reports,
            isolation_forest_anomalies=iso_count,
            isolation_forest_percentage=iso_pct,
        )

    def _zscore_outliers(self, series: pd.Series) -> int:
        """Count values whose absolute Z-score exceeds the threshold."""
        if series.std(ddof=0) == 0 or len(series) < 2:
            return 0
        z = np.abs(stats.zscore(series.to_numpy()))
        return int((z > self._z_threshold).sum())

    def _iqr_outliers(self, series: pd.Series) -> tuple[int, float, float]:
        """Count IQR-based outliers and return the fence bounds."""
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - self._iqr_mult * iqr
        upper = q3 + self._iqr_mult * iqr
        count = int(((series < lower) | (series > upper)).sum())
        return count, lower, upper

    def _isolation_forest(
        self, df: pd.DataFrame, numeric_cols: List[str]
    ) -> tuple[int, float]:
        """Run Isolation Forest over all numeric columns jointly."""
        if len(numeric_cols) == 0:
            return 0, 0.0

        numeric_df = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        numeric_df = numeric_df.dropna()
        if len(numeric_df) < 10:
            return 0, 0.0

        try:
            model = IsolationForest(
                contamination=self._contamination,
                random_state=42,
                n_estimators=100,
            )
            predictions = model.fit_predict(numeric_df.to_numpy())
        except Exception as exc:  # noqa: BLE001
            self._logger.warning("Isolation Forest failed: %s", exc)
            return 0, 0.0

        anomalies = int((predictions == -1).sum())
        pct = (anomalies / len(numeric_df) * 100) if len(numeric_df) else 0.0
        return anomalies, pct

    # ----- Visualizations -------------------------------------------------

    def build_box_plot(self, df: pd.DataFrame, column: str) -> go.Figure:
        """Build a box plot for a numeric column."""
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        fig = px.box(series, y=series.values, points="outliers", title=f"Box Plot: {column}")
        fig.update_layout(
            yaxis_title=column, template="plotly_white", height=400
        )
        return fig

    def build_histogram(self, df: pd.DataFrame, column: str) -> go.Figure:
        """Build a histogram for a numeric column."""
        series = pd.to_numeric(df[column], errors="coerce").dropna()
        fig = px.histogram(
            series, x=series.values, nbins=40, title=f"Histogram: {column}"
        )
        fig.update_layout(
            xaxis_title=column, yaxis_title="Frequency",
            template="plotly_white", height=400,
        )
        return fig

    def build_scatter(
        self, df: pd.DataFrame, x_col: str, y_col: str
    ) -> go.Figure:
        """Build a scatter plot between two numeric columns."""
        x = pd.to_numeric(df[x_col], errors="coerce")
        y = pd.to_numeric(df[y_col], errors="coerce")
        plot_df = pd.DataFrame({x_col: x, y_col: y}).dropna()
        fig = px.scatter(
            plot_df, x=x_col, y=y_col, title=f"Scatter: {x_col} vs {y_col}"
        )
        fig.update_layout(template="plotly_white", height=400)
        return fig
