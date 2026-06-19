"""
Missing value analysis module.

Computes dataset-wide and column-wise missing value statistics, assigns
severity levels, and builds a Plotly missing-value heatmap.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from config import logger, settings


@dataclass
class ColumnMissingReport:
    """Missing value report for a single column."""

    column: str
    missing_count: int
    missing_percentage: float
    severity: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "missing_count": int(self.missing_count),
            "missing_percentage": round(float(self.missing_percentage), 2),
            "severity": self.severity,
        }


@dataclass
class MissingAnalysisResult:
    """Aggregate missing value analysis for a dataset."""

    total_missing: int
    total_cells: int
    overall_percentage: float
    columns: List[ColumnMissingReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_missing": int(self.total_missing),
            "total_cells": int(self.total_cells),
            "overall_percentage": round(float(self.overall_percentage), 2),
            "columns": [c.to_dict() for c in self.columns],
        }


class MissingAnalyzer:
    """Analyzes missing values across a dataset."""

    def __init__(self) -> None:
        self._logger = logger

    def analyze(self, df: pd.DataFrame) -> MissingAnalysisResult:
        """Compute missing value statistics.

        Args:
            df: The dataset to analyze.

        Returns:
            A :class:`MissingAnalysisResult` with per-column detail.
        """
        self._logger.info("Analyzing missing values for shape=%s", df.shape)
        total_cells = int(df.size)
        total_missing = int(df.isna().sum().sum())
        overall_pct = (total_missing / total_cells * 100) if total_cells else 0.0

        rows = len(df)
        columns: List[ColumnMissingReport] = []
        for col in df.columns:
            miss = int(df[col].isna().sum())
            pct = (miss / rows * 100) if rows else 0.0
            columns.append(
                ColumnMissingReport(
                    column=str(col),
                    missing_count=miss,
                    missing_percentage=pct,
                    severity=self._severity(pct),
                )
            )

        return MissingAnalysisResult(
            total_missing=total_missing,
            total_cells=total_cells,
            overall_percentage=overall_pct,
            columns=columns,
        )

    @staticmethod
    def _severity(percentage: float) -> str:
        """Map a missing percentage to a severity bucket."""
        if percentage <= settings.missing_low_threshold:
            return "Low"
        if percentage <= settings.missing_medium_threshold:
            return "Medium"
        return "High"

    def build_heatmap(self, df: pd.DataFrame, max_rows: int = 500) -> go.Figure:
        """Build a Plotly heatmap visualizing missing cells.

        Args:
            df: The dataset to visualize.
            max_rows: Maximum number of rows to render for performance.

        Returns:
            A Plotly Figure. If the dataset is empty, an annotated empty figure.
        """
        if df.empty:
            fig = go.Figure()
            fig.add_annotation(
                text="No data available", showarrow=False, font=dict(size=16)
            )
            return fig

        sample = df.head(max_rows)
        # 1 indicates missing, 0 indicates present.
        matrix = sample.isna().astype(int).to_numpy()

        fig = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=[str(c) for c in sample.columns],
                y=list(range(len(sample))),
                colorscale=[[0, "#2ca02c"], [1, "#d62728"]],
                showscale=True,
                colorbar=dict(
                    title="Missing",
                    tickvals=[0, 1],
                    ticktext=["Present", "Missing"],
                ),
            )
        )
        fig.update_layout(
            title="Missing Value Heatmap",
            xaxis_title="Columns",
            yaxis_title="Row Index",
            height=500,
            template="plotly_white",
        )
        return fig
