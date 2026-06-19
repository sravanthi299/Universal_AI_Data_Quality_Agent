"""
Data drift analysis module.

Compares a current dataset against a reference dataset to detect schema drift,
distribution drift (KS test), category drift, and missing-value drift. Uses
the Population Stability Index (PSI) for numeric distributions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from config import logger, settings


@dataclass
class ColumnDriftReport:
    """Drift findings for a single shared column."""

    column: str
    psi: Optional[float]
    ks_statistic: Optional[float]
    ks_pvalue: Optional[float]
    drift_detected: bool
    drift_type: str
    missing_drift: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "psi": _opt(self.psi),
            "ks_statistic": _opt(self.ks_statistic),
            "ks_pvalue": _opt(self.ks_pvalue),
            "drift_detected": bool(self.drift_detected),
            "drift_type": self.drift_type,
            "missing_drift": round(float(self.missing_drift), 2),
        }


@dataclass
class DriftResult:
    """Aggregate drift analysis result."""

    added_columns: List[str] = field(default_factory=list)
    removed_columns: List[str] = field(default_factory=list)
    columns: List[ColumnDriftReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_drift": {
                "added_columns": self.added_columns,
                "removed_columns": self.removed_columns,
            },
            "columns": [c.to_dict() for c in self.columns],
        }


def _opt(value: Optional[float]) -> Optional[float]:
    if value is None:
        return None
    fval = float(value)
    if np.isnan(fval) or np.isinf(fval):
        return None
    return round(fval, 4)


class DriftDetector:
    """Detects drift between a current and reference dataset."""

    def __init__(self) -> None:
        self._logger = logger
        self._psi_minor = settings.psi_minor_threshold
        self._psi_major = settings.psi_major_threshold
        self._ks_threshold = settings.ks_pvalue_threshold

    def detect(
        self, current: pd.DataFrame, reference: pd.DataFrame
    ) -> DriftResult:
        """Detect drift between two datasets.

        Args:
            current: The newly uploaded dataset.
            reference: The previously uploaded (baseline) dataset.

        Returns:
            A :class:`DriftResult`.
        """
        self._logger.info(
            "Detecting drift current=%s reference=%s",
            current.shape,
            reference.shape,
        )
        cur_cols = set(current.columns)
        ref_cols = set(reference.columns)
        added = sorted(cur_cols - ref_cols)
        removed = sorted(ref_cols - cur_cols)
        shared = sorted(cur_cols & ref_cols)

        reports: List[ColumnDriftReport] = []
        rows_cur = len(current)
        rows_ref = len(reference)

        for col in shared:
            cur_series = current[col]
            ref_series = reference[col]

            cur_missing = (
                cur_series.isna().mean() * 100 if rows_cur else 0.0
            )
            ref_missing = (
                ref_series.isna().mean() * 100 if rows_ref else 0.0
            )
            missing_drift = abs(cur_missing - ref_missing)

            cur_numeric = pd.to_numeric(cur_series, errors="coerce").dropna()
            ref_numeric = pd.to_numeric(ref_series, errors="coerce").dropna()

            numeric_ok = (
                len(cur_numeric) >= 10
                and len(ref_numeric) >= 10
                and cur_numeric.notna().mean() >= 0.8
            )

            psi: Optional[float] = None
            ks_stat: Optional[float] = None
            ks_p: Optional[float] = None
            drift_detected = False
            drift_type = "none"

            if numeric_ok:
                psi = self._psi(ref_numeric.to_numpy(), cur_numeric.to_numpy())
                ks_stat, ks_p = stats.ks_2samp(
                    ref_numeric.to_numpy(), cur_numeric.to_numpy()
                )
                if psi >= self._psi_major or ks_p < self._ks_threshold:
                    drift_detected = True
                    drift_type = "distribution"
            else:
                # Categorical drift via distribution of category proportions.
                cat_drift = self._category_drift(ref_series, cur_series)
                if cat_drift:
                    drift_detected = True
                    drift_type = "category"

            if missing_drift >= 10.0:
                drift_detected = True
                drift_type = (
                    "missing" if drift_type == "none" else drift_type + "+missing"
                )

            reports.append(
                ColumnDriftReport(
                    column=col,
                    psi=psi,
                    ks_statistic=ks_stat,
                    ks_pvalue=ks_p,
                    drift_detected=drift_detected,
                    drift_type=drift_type,
                    missing_drift=missing_drift,
                )
            )

        return DriftResult(
            added_columns=added,
            removed_columns=removed,
            columns=reports,
        )

    def _psi(
        self, expected: np.ndarray, actual: np.ndarray, bins: int = 10
    ) -> float:
        """Compute the Population Stability Index between two samples."""
        # Define bin edges from the expected (reference) distribution.
        quantiles = np.linspace(0, 1, bins + 1)
        edges = np.unique(np.quantile(expected, quantiles))
        if len(edges) < 2:
            return 0.0

        expected_counts, _ = np.histogram(expected, bins=edges)
        actual_counts, _ = np.histogram(actual, bins=edges)

        expected_pct = expected_counts / max(expected_counts.sum(), 1)
        actual_pct = actual_counts / max(actual_counts.sum(), 1)

        # Replace zeros to avoid division/log issues.
        epsilon = 1e-6
        expected_pct = np.where(expected_pct == 0, epsilon, expected_pct)
        actual_pct = np.where(actual_pct == 0, epsilon, actual_pct)

        psi = np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct))
        return float(psi)

    def _category_drift(
        self, reference: pd.Series, current: pd.Series
    ) -> bool:
        """Detect categorical drift via total variation of proportions."""
        ref_counts = reference.dropna().astype(str).value_counts(normalize=True)
        cur_counts = current.dropna().astype(str).value_counts(normalize=True)
        categories = set(ref_counts.index) | set(cur_counts.index)
        if not categories:
            return False
        total_variation = 0.0
        for cat in categories:
            total_variation += abs(
                float(ref_counts.get(cat, 0.0)) - float(cur_counts.get(cat, 0.0))
            )
        # Total variation distance ranges 0..2; threshold at 0.2 (10% mass shift).
        return (total_variation / 2.0) >= 0.2

    def build_drift_chart(
        self, current: pd.DataFrame, reference: pd.DataFrame, column: str
    ) -> go.Figure:
        """Build an overlaid histogram comparing distributions for a column."""
        cur = pd.to_numeric(current[column], errors="coerce").dropna()
        ref = pd.to_numeric(reference[column], errors="coerce").dropna()

        fig = go.Figure()
        if not ref.empty:
            fig.add_trace(
                go.Histogram(x=ref, name="Reference", opacity=0.6, nbinsx=30)
            )
        if not cur.empty:
            fig.add_trace(
                go.Histogram(x=cur, name="Current", opacity=0.6, nbinsx=30)
            )
        fig.update_layout(
            barmode="overlay",
            title=f"Distribution Drift: {column}",
            xaxis_title=column,
            yaxis_title="Count",
            template="plotly_white",
            height=400,
        )
        return fig
