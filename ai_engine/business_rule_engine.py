"""
AI business rule discovery engine.

Uses Gemini to infer plausible business rules from the dataset schema and
sample statistics. Rules are produced dynamically; nothing is hardcoded. When
AI is unavailable, a small set of generic, data-driven heuristic rules is
returned so the feature degrades gracefully.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

from ai_engine.gemini_client import GeminiClient
from config import logger
from modules.schema_detector import DatasetSchema


@dataclass
class BusinessRule:
    """A single inferred business rule."""

    column: str
    rule: str
    rationale: str
    severity: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "rule": self.rule,
            "rationale": self.rationale,
            "severity": self.severity,
        }


@dataclass
class BusinessRuleResult:
    """Collection of inferred business rules."""

    rules: List[BusinessRule] = field(default_factory=list)
    source: str = "heuristic"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "rules": [r.to_dict() for r in self.rules],
        }


class BusinessRuleEngine:
    """Infers business rules using Gemini with a heuristic fallback."""

    def __init__(self, client: GeminiClient) -> None:
        self._client = client
        self._logger = logger

    def discover(
        self, df: pd.DataFrame, schema: DatasetSchema
    ) -> BusinessRuleResult:
        """Discover business rules for a dataset.

        Args:
            df: The dataset.
            schema: The inferred schema.

        Returns:
            A :class:`BusinessRuleResult`.
        """
        if self._client.enabled:
            ai_result = self._discover_with_ai(df, schema)
            if ai_result.rules:
                return ai_result
        return self._heuristic_rules(df, schema)

    def _discover_with_ai(
        self, df: pd.DataFrame, schema: DatasetSchema
    ) -> BusinessRuleResult:
        """Ask Gemini to infer rules from a compact schema summary."""
        prompt = self._build_prompt(df, schema)
        response = self._client.generate(prompt)
        if not response.success:
            self._logger.info("AI rule discovery unavailable: %s", response.error)
            return BusinessRuleResult(rules=[], source="heuristic")

        rules = self._parse_rules(response.text)
        if rules:
            return BusinessRuleResult(rules=rules, source="ai")
        return BusinessRuleResult(rules=[], source="heuristic")

    def _build_prompt(self, df: pd.DataFrame, schema: DatasetSchema) -> str:
        """Build a prompt instructing Gemini to return JSON rules."""
        column_summaries = []
        for col in schema.columns:
            summary = {
                "name": col.name,
                "type": col.inferred_type,
                "semantic": col.semantic_meaning,
                "unique": col.unique_count,
                "nulls": col.null_count,
                "samples": col.sample_values[:3],
            }
            column_summaries.append(summary)

        schema_json = json.dumps(column_summaries, default=str, indent=2)

        return (
            "You are a data quality expert. Given the dataset schema below, "
            "infer plausible business rules and constraints that the data "
            "should satisfy. Base every rule ONLY on the provided columns; do "
            "not invent columns. For each rule, give the column name, the rule "
            "in plain language, a short rationale, and a severity of 'low', "
            "'medium', or 'high'.\n\n"
            "Return ONLY valid JSON, no markdown fences, with this exact shape:\n"
            '{"rules": [{"column": "...", "rule": "...", "rationale": "...", '
            '"severity": "low|medium|high"}]}\n\n'
            f"Schema:\n{schema_json}\n"
        )

    def _parse_rules(self, text: str) -> List[BusinessRule]:
        """Parse the model's JSON response into rule objects."""
        cleaned = text.strip()
        # Strip accidental markdown fences.
        if cleaned.startswith("```"):
            cleaned = cleaned.split("```")
            cleaned = max(cleaned, key=len)
            cleaned = cleaned.replace("json", "", 1).strip()

        try:
            data = json.loads(cleaned)
        except json.JSONDecodeError:
            self._logger.warning("Could not parse AI rules JSON.")
            return []

        rules: List[BusinessRule] = []
        for item in data.get("rules", []):
            try:
                rules.append(
                    BusinessRule(
                        column=str(item.get("column", "")),
                        rule=str(item.get("rule", "")),
                        rationale=str(item.get("rationale", "")),
                        severity=str(item.get("severity", "medium")).lower(),
                    )
                )
            except (TypeError, ValueError):
                continue
        return rules

    def _heuristic_rules(
        self, df: pd.DataFrame, schema: DatasetSchema
    ) -> BusinessRuleResult:
        """Generate generic, data-driven rules without AI.

        These rules are derived purely from observed data characteristics
        (e.g. an all-non-negative numeric column suggests a non-negativity
        constraint). No column names are assumed.
        """
        rules: List[BusinessRule] = []

        for col in schema.columns:
            name = col.name
            if col.inferred_type in {"integer", "float"}:
                series = pd.to_numeric(df[name], errors="coerce").dropna()
                if series.empty:
                    continue
                if (series >= 0).all():
                    rules.append(
                        BusinessRule(
                            column=name,
                            rule=f"'{name}' should be greater than or equal to 0.",
                            rationale="All observed values are non-negative.",
                            severity="medium",
                        )
                    )
                if col.unique_percentage > 95 and col.semantic_meaning == "identifier":
                    rules.append(
                        BusinessRule(
                            column=name,
                            rule=f"'{name}' should contain unique values.",
                            rationale="Column behaves like a unique identifier.",
                            severity="high",
                        )
                    )

            if col.null_percentage == 0:
                rules.append(
                    BusinessRule(
                        column=name,
                        rule=f"'{name}' should never be null.",
                        rationale="No missing values observed in this column.",
                        severity="low",
                    )
                )

        # Pairwise date ordering heuristic across detected date columns.
        date_cols = schema.datetime_columns()
        if len(date_cols) >= 2:
            rules.append(
                BusinessRule(
                    column=", ".join(date_cols[:2]),
                    rule=(
                        f"Chronological ordering should hold between "
                        f"'{date_cols[0]}' and '{date_cols[1]}'."
                    ),
                    rationale="Multiple date columns often have a start/end relationship.",
                    severity="medium",
                )
            )

        return BusinessRuleResult(rules=rules, source="heuristic")
