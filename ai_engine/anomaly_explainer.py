"""
AI anomaly explainer.

Generates natural-language explanations and root-cause hypotheses for
detected anomalies (outliers, drift, validation failures) using Gemini, with
a deterministic fallback when AI is unavailable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from ai_engine.gemini_client import GeminiClient
from config import logger
from modules.outlier_detector import OutlierResult
from modules.datatype_validator import ValidationResult


@dataclass
class AnomalyExplanation:
    """An explanation for a single anomaly category."""

    title: str
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {"title": self.title, "explanation": self.explanation}


class AnomalyExplainer:
    """Explains anomalies in plain language."""

    def __init__(self, client: GeminiClient) -> None:
        self._client = client
        self._logger = logger

    def explain(
        self, outliers: OutlierResult, validation: ValidationResult
    ) -> List[AnomalyExplanation]:
        """Produce explanations for outliers and validation issues.

        Args:
            outliers: Outlier detection result.
            validation: Data type validation result.

        Returns:
            A list of :class:`AnomalyExplanation`.
        """
        findings = self._summarize_findings(outliers, validation)
        if not findings:
            return [
                AnomalyExplanation(
                    title="No significant anomalies",
                    explanation="No notable outliers or type violations were detected.",
                )
            ]

        if self._client.enabled:
            ai = self._explain_with_ai(findings)
            if ai:
                return ai
        return self._heuristic_explanations(outliers, validation)

    def _summarize_findings(
        self, outliers: OutlierResult, validation: ValidationResult
    ) -> List[str]:
        """Build a compact textual list of notable findings."""
        findings: List[str] = []
        for col in outliers.columns:
            if col.outlier_percentage > 1.0:
                findings.append(
                    f"Column '{col.column}' has {col.outlier_percentage:.1f}% outliers."
                )
        for col in validation.columns:
            if col.invalid_count > 0:
                findings.append(
                    f"Column '{col.column}' has {col.invalid_count} invalid values "
                    f"({'; '.join(col.issues)})."
                )
        return findings

    def _explain_with_ai(self, findings: List[str]) -> List[AnomalyExplanation]:
        """Ask Gemini to explain the findings."""
        bullet_findings = "\n".join(f"- {f}" for f in findings)
        prompt = (
            "You are a data quality analyst. For each of the following data "
            "anomalies, provide a concise explanation of likely root causes and "
            "what they imply. Keep each explanation to 2-3 sentences.\n\n"
            f"Anomalies:\n{bullet_findings}\n\n"
            "Respond in plain text, one short paragraph per anomaly, each "
            "prefixed with the column name in square brackets."
        )
        response = self._client.generate(prompt)
        if not response.success:
            self._logger.info("AI anomaly explanation unavailable: %s", response.error)
            return []
        # Split the response into paragraphs as individual explanations.
        paragraphs = [p.strip() for p in response.text.split("\n") if p.strip()]
        explanations = [
            AnomalyExplanation(title="AI Insight", explanation=para)
            for para in paragraphs
        ]
        return explanations

    def _heuristic_explanations(
        self, outliers: OutlierResult, validation: ValidationResult
    ) -> List[AnomalyExplanation]:
        """Deterministic explanations used when AI is unavailable."""
        explanations: List[AnomalyExplanation] = []
        for col in outliers.columns:
            if col.outlier_percentage > 1.0:
                explanations.append(
                    AnomalyExplanation(
                        title=f"Outliers in '{col.column}'",
                        explanation=(
                            f"{col.outlier_percentage:.1f}% of values fall outside "
                            f"expected ranges (IQR bounds {col.lower_bound} to "
                            f"{col.upper_bound}). These may be data entry errors, "
                            "legitimate extremes, or unit mismatches."
                        ),
                    )
                )
        for col in validation.columns:
            if col.invalid_count > 0:
                explanations.append(
                    AnomalyExplanation(
                        title=f"Type issues in '{col.column}'",
                        explanation=(
                            f"{col.invalid_count} values do not match the inferred "
                            f"type ({col.inferred_type}). Likely causes: mixed "
                            "formats, placeholder text, or inconsistent encoding."
                        ),
                    )
                )
        return explanations
