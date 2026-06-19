"""
AI recommendation engine.

Generates cleaning suggestions, transformations, business insights, and an
executive summary from the full set of analysis results. Uses Gemini when
available and falls back to deterministic recommendations otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from ai_engine.gemini_client import GeminiClient
from config import logger
from modules.quality_scorer import QualityScores


@dataclass
class RecommendationResult:
    """Recommendations and an executive summary."""

    recommendations: List[str] = field(default_factory=list)
    executive_summary: str = ""
    source: str = "heuristic"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "recommendations": self.recommendations,
            "executive_summary": self.executive_summary,
        }


class RecommendationEngine:
    """Builds actionable recommendations and an executive summary."""

    def __init__(self, client: GeminiClient) -> None:
        self._client = client
        self._logger = logger

    def recommend(
        self,
        scores: QualityScores,
        analysis_summary: Dict[str, Any],
    ) -> RecommendationResult:
        """Generate recommendations and an executive summary.

        Args:
            scores: The computed quality scores.
            analysis_summary: A dict summarizing all module findings.

        Returns:
            A :class:`RecommendationResult`.
        """
        if self._client.enabled:
            ai = self._recommend_with_ai(scores, analysis_summary)
            if ai.recommendations or ai.executive_summary:
                return ai
        return self._heuristic_recommendations(scores, analysis_summary)

    def _recommend_with_ai(
        self, scores: QualityScores, analysis_summary: Dict[str, Any]
    ) -> RecommendationResult:
        """Ask Gemini for recommendations and a summary."""
        prompt = (
            "You are a senior data quality consultant. Based on the quality "
            "scores and findings below, write:\n"
            "1. A bulleted list of 5-8 specific, actionable cleaning and "
            "improvement recommendations.\n"
            "2. A concise executive summary (3-5 sentences) suitable for a "
            "non-technical stakeholder.\n\n"
            "Separate the two sections with a line containing exactly "
            "'=== SUMMARY ==='.\n\n"
            f"Quality scores: {scores.to_dict()}\n\n"
            f"Findings: {analysis_summary}\n"
        )
        response = self._client.generate(prompt)
        if not response.success:
            self._logger.info("AI recommendations unavailable: %s", response.error)
            return RecommendationResult(source="heuristic")

        text = response.text
        recommendations: List[str] = []
        summary = ""
        if "=== SUMMARY ===" in text:
            rec_part, summary_part = text.split("=== SUMMARY ===", 1)
            summary = summary_part.strip()
        else:
            rec_part = text

        for line in rec_part.splitlines():
            stripped = line.strip().lstrip("-•*0123456789. ").strip()
            if stripped:
                recommendations.append(stripped)

        return RecommendationResult(
            recommendations=recommendations[:10],
            executive_summary=summary,
            source="ai",
        )

    def _heuristic_recommendations(
        self, scores: QualityScores, analysis_summary: Dict[str, Any]
    ) -> RecommendationResult:
        """Deterministic recommendations derived from the scores."""
        recommendations: List[str] = []

        if scores.completeness < 95:
            recommendations.append(
                "Address missing values: impute numeric gaps with median/mean "
                "and categorical gaps with the mode, or collect missing data."
            )
        if scores.uniqueness < 100:
            recommendations.append(
                "Remove or investigate duplicate rows to restore uniqueness."
            )
        if scores.validity < 95:
            recommendations.append(
                "Fix type violations by standardizing formats and coercing "
                "values to their intended types."
            )
        if scores.consistency < 95:
            recommendations.append(
                "Normalize categorical values: unify letter case, trim "
                "whitespace, and standardize units of measure."
            )
        if scores.accuracy < 95:
            recommendations.append(
                "Review flagged outliers to distinguish genuine extremes from "
                "data entry errors."
            )

        recommendations.append(
            "Establish automated validation rules to prevent regressions in "
            "future data loads."
        )

        summary = (
            f"The dataset achieved an overall quality score of "
            f"{scores.overall:.1f}/100. Completeness stands at "
            f"{scores.completeness:.1f}, validity at {scores.validity:.1f}, and "
            f"consistency at {scores.consistency:.1f}. "
            + (
                "Quality is strong with only minor remediation needed."
                if scores.overall >= 85
                else "Targeted cleaning is recommended before downstream use."
            )
        )

        return RecommendationResult(
            recommendations=recommendations,
            executive_summary=summary,
            source="heuristic",
        )
