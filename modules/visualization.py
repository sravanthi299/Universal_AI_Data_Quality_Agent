"""
Visualization helpers.

Centralizes reusable Plotly figure builders (correlation matrix, severity
distributions, score bars) used across the dashboard. Individual modules
build their own domain-specific charts; this module covers shared ones.
"""

from __future__ import annotations

from typing import List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from config import logger


class VisualizationEngine:
    """Builds shared Plotly visualizations."""

    def __init__(self) -> None:
        self._logger = logger

    def correlation_heatmap(self, corr: pd.DataFrame) -> go.Figure:
        """Build a correlation matrix heatmap.

        Args:
            corr: A square correlation DataFrame.

        Returns:
            A Plotly Figure. Returns an annotated empty figure when there are
            fewer than two numeric columns.
        """
        if corr.empty or corr.shape[0] < 2:
            fig = go.Figure()
            fig.add_annotation(
                text="Not enough numeric columns for correlation",
                showarrow=False,
                font=dict(size=14),
            )
            return fig

        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title="Correlation Matrix",
        )
        fig.update_layout(height=500, template="plotly_white")
        return fig

    def missing_severity_bar(
        self, columns: List[str], percentages: List[float], severities: List[str]
    ) -> go.Figure:
        """Build a colored bar chart of missing percentages by column."""
        color_map = {"Low": "#2ca02c", "Medium": "#ff7f0e", "High": "#d62728"}
        colors = [color_map.get(sev, "#7f7f7f") for sev in severities]

        fig = go.Figure(
            go.Bar(
                x=columns,
                y=percentages,
                marker_color=colors,
                text=[f"{p:.1f}%" for p in percentages],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Missing Values by Column",
            xaxis_title="Column",
            yaxis_title="Missing %",
            template="plotly_white",
            height=400,
        )
        return fig

    def score_bar(self, labels: List[str], values: List[float]) -> go.Figure:
        """Build a bar chart of quality dimension scores."""
        colors = [
            "#d62728" if v < 50 else "#ff7f0e" if v < 75 else "#2ca02c"
            for v in values
        ]
        fig = go.Figure(
            go.Bar(
                x=labels,
                y=values,
                marker_color=colors,
                text=[f"{v:.1f}" for v in values],
                textposition="outside",
            )
        )
        fig.update_layout(
            title="Quality Dimension Scores",
            yaxis_title="Score (0-100)",
            yaxis_range=[0, 105],
            template="plotly_white",
            height=400,
        )
        return fig

    def duplicate_pie(self, duplicate_pct: float) -> go.Figure:
        """Build a pie chart of duplicate vs unique proportions."""
        unique_pct = max(0.0, 100.0 - duplicate_pct)
        fig = go.Figure(
            go.Pie(
                labels=["Unique", "Duplicate"],
                values=[unique_pct, duplicate_pct],
                marker=dict(colors=["#2ca02c", "#d62728"]),
                hole=0.4,
            )
        )
        fig.update_layout(
            title="Duplicate Proportion", template="plotly_white", height=350
        )
        return fig
