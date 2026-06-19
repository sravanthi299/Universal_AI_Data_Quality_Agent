"""
Data quality scoring module.

Aggregates findings from the other modules into five dimension scores
(completeness, accuracy, consistency, validity, uniqueness) and a weighted
overall score, and builds gauge and radar visualizations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

import plotly.graph_objects as go

from config import logger, settings
from modules.consistency_checker import ConsistencyResult
from modules.datatype_validator import ValidationResult
from modules.duplicate_detector import DuplicateResult
from modules.missing_analyzer import MissingAnalysisResult
from modules.outlier_detector import OutlierResult
from modules.schema_detector import DatasetSchema


@dataclass
class QualityScores:
    """Computed quality scores across all dimensions (0-100)."""

    completeness: float
    accuracy: float
    consistency: float
    validity: float
    uniqueness: float
    overall: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "completeness": round(self.completeness, 2),
            "accuracy": round(self.accuracy, 2),
            "consistency": round(self.consistency, 2),
            "validity": round(self.validity, 2),
            "uniqueness": round(self.uniqueness, 2),
            "overall": round(self.overall, 2),
        }


class QualityScorer:
    """Computes composite data quality scores."""

    def __init__(self) -> None:
        self._logger = logger
        self._weights = settings.weights.normalized()

    def score(
        self,
        schema: DatasetSchema,
        missing: MissingAnalysisResult,
        duplicates: DuplicateResult,
        validation: ValidationResult,
        outliers: OutlierResult,
        consistency: ConsistencyResult,
    ) -> QualityScores:
        """Compute all quality dimension scores and the overall score.

        Args:
            schema: Inferred dataset schema.
            missing: Missing value analysis result.
            duplicates: Duplicate detection result.
            validation: Data type validation result.
            outliers: Outlier detection result.
            consistency: Consistency check result.

        Returns:
            A :class:`QualityScores` instance.
        """
        self._logger.info("Computing quality scores")

        completeness = self._completeness(missing)
        uniqueness = self._uniqueness(duplicates)
        validity = self._validity(validation, schema)
        accuracy = self._accuracy(outliers)
        consistency_score = self._consistency(consistency, schema)

        weights = self._weights
        overall = (
            completeness * weights.completeness
            + accuracy * weights.accuracy
            + consistency_score * weights.consistency
            + validity * weights.validity
            + uniqueness * weights.uniqueness
        )

        return QualityScores(
            completeness=completeness,
            accuracy=accuracy,
            consistency=consistency_score,
            validity=validity,
            uniqueness=uniqueness,
            overall=overall,
        )

    @staticmethod
    def _completeness(missing: MissingAnalysisResult) -> float:
        """Completeness is the inverse of overall missing percentage."""
        return max(0.0, 100.0 - missing.overall_percentage)

    @staticmethod
    def _uniqueness(duplicates: DuplicateResult) -> float:
        """Uniqueness is the inverse of the exact duplicate percentage."""
        return max(0.0, 100.0 - duplicates.exact_duplicate_percentage)

    @staticmethod
    def _validity(validation: ValidationResult, schema: DatasetSchema) -> float:
        """Validity is the share of values that conform to inferred types."""
        if not validation.columns:
            return 100.0
        invalid_pcts = [c.invalid_percentage for c in validation.columns]
        avg_invalid = sum(invalid_pcts) / len(invalid_pcts)
        return max(0.0, 100.0 - avg_invalid)

    @staticmethod
    def _accuracy(outliers: OutlierResult) -> float:
        """Accuracy proxied by the inverse of average outlier percentage."""
        if not outliers.columns:
            return 100.0
        pcts = [c.outlier_percentage for c in outliers.columns]
        avg = sum(pcts) / len(pcts)
        # Dampen the penalty: outliers are not always errors.
        return max(0.0, 100.0 - avg * 0.5)

    @staticmethod
    def _consistency(consistency: ConsistencyResult, schema: DatasetSchema) -> float:
        """Consistency penalized by the share of columns with issues."""
        text_total = len(schema.text_columns())
        if text_total == 0:
            return 100.0
        affected = len(consistency.columns)
        penalty = (affected / text_total) * 100.0
        return max(0.0, 100.0 - penalty)

    # ----- Visualizations -------------------------------------------------

    def build_gauge(self, score: float) -> go.Figure:
        """Build a gauge chart for the overall score."""
        color = "#d62728" if score < 50 else "#ff7f0e" if score < 75 else "#2ca02c"
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                title={"text": "Overall Quality Score"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, 50], "color": "#f8d7da"},
                        {"range": [50, 75], "color": "#fff3cd"},
                        {"range": [75, 100], "color": "#d4edda"},
                    ],
                },
            )
        )
        fig.update_layout(height=350, template="plotly_white")
        return fig

    def build_radar(self, scores: QualityScores) -> go.Figure:
        """Build a radar chart across the five quality dimensions."""
        categories = [
            "Completeness",
            "Accuracy",
            "Consistency",
            "Validity",
            "Uniqueness",
        ]
        values = [
            scores.completeness,
            scores.accuracy,
            scores.consistency,
            scores.validity,
            scores.uniqueness,
        ]
        # Close the loop for the radar polygon.
        categories_closed = categories + [categories[0]]
        values_closed = values + [values[0]]

        fig = go.Figure(
            go.Scatterpolar(
                r=values_closed,
                theta=categories_closed,
                fill="toself",
                name="Quality",
                line=dict(color="#1f77b4"),
            )
        )
        fig.update_layout(
            polar={"radialaxis": {"visible": True, "range": [0, 100]}},
            title="Quality Dimensions",
            height=400,
            template="plotly_white",
        )
        return fig
