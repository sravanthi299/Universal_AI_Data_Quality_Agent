"""
Consistency checking module.

Detects case inconsistencies, naming/format inconsistencies, category
mismatches, and unit inconsistencies within categorical/text columns, and
recommends normalization. All checks are data-driven.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

import pandas as pd

from config import logger
from modules.schema_detector import DatasetSchema


@dataclass
class ColumnConsistencyReport:
    """Consistency findings for a single column."""

    column: str
    case_variants: int
    whitespace_variants: int
    unit_inconsistency: bool
    issues: List[str] = field(default_factory=list)
    examples: List[List[str]] = field(default_factory=list)
    recommendation: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "case_variants": int(self.case_variants),
            "whitespace_variants": int(self.whitespace_variants),
            "unit_inconsistency": bool(self.unit_inconsistency),
            "issues": self.issues,
            "examples": self.examples,
            "recommendation": self.recommendation,
        }


@dataclass
class ConsistencyResult:
    """Aggregate consistency check result."""

    columns: List[ColumnConsistencyReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"columns": [c.to_dict() for c in self.columns]}


class ConsistencyChecker:
    """Checks categorical columns for representational inconsistencies."""

    # Common unit token families used only to flag mixed-unit columns.
    _UNIT_FAMILIES: List[set[str]] = [
        {"kg", "kgs", "kilogram", "kilograms", "g", "gram", "grams", "lb", "lbs", "pound", "pounds"},
        {"cm", "centimeter", "centimeters", "m", "meter", "meters", "mm", "inch", "inches", "ft", "feet"},
        {"usd", "eur", "gbp", "$", "€", "£", "dollar", "dollars", "euro", "euros"},
        {"c", "celsius", "f", "fahrenheit", "k", "kelvin"},
    ]

    def __init__(self) -> None:
        self._logger = logger

    def check(self, df: pd.DataFrame, schema: DatasetSchema) -> ConsistencyResult:
        """Check consistency across categorical/text columns.

        Args:
            df: The dataset.
            schema: The inferred schema.

        Returns:
            A :class:`ConsistencyResult`.
        """
        text_cols = schema.text_columns()
        self._logger.info("Checking consistency for %d columns", len(text_cols))
        results: List[ColumnConsistencyReport] = []

        for col in text_cols:
            series = df[col].dropna().astype(str)
            if series.empty:
                continue

            issues: List[str] = []
            examples: List[List[str]] = []

            # Case inconsistency: same value differing only by case.
            case_groups: Dict[str, set[str]] = {}
            for value in series.unique():
                key = value.strip().lower()
                case_groups.setdefault(key, set()).add(value)
            case_variants = sum(1 for v in case_groups.values() if len(v) > 1)
            if case_variants:
                issues.append("Case inconsistencies detected")
                examples.extend(
                    [sorted(v) for v in case_groups.values() if len(v) > 1][:3]
                )

            # Whitespace/format inconsistency: same trimmed value differing by spacing.
            ws_groups: Dict[str, set[str]] = {}
            for value in series.unique():
                key = re.sub(r"\s+", " ", value.strip()).lower()
                ws_groups.setdefault(key, set()).add(value)
            ws_variants = sum(1 for v in ws_groups.values() if len(v) > 1)
            if ws_variants:
                issues.append("Whitespace/format inconsistencies detected")

            # Unit inconsistency: multiple unit tokens from one family present.
            unit_inconsistent = self._has_unit_inconsistency(series)
            if unit_inconsistent:
                issues.append("Mixed units detected")

            recommendation = self._recommend(
                case_variants, ws_variants, unit_inconsistent
            )

            if issues:
                results.append(
                    ColumnConsistencyReport(
                        column=col,
                        case_variants=case_variants,
                        whitespace_variants=ws_variants,
                        unit_inconsistency=unit_inconsistent,
                        issues=issues,
                        examples=examples,
                        recommendation=recommendation,
                    )
                )

        return ConsistencyResult(columns=results)

    def _has_unit_inconsistency(self, series: pd.Series) -> bool:
        """Return True if a column mixes units from a single unit family."""
        tokens: set[str] = set()
        for value in series.head(500).unique():
            for tok in re.findall(r"[a-zA-Z$€£]+", str(value).lower()):
                tokens.add(tok)
        for family in self._UNIT_FAMILIES:
            present = tokens.intersection(family)
            if len(present) >= 2:
                return True
        return False

    @staticmethod
    def _recommend(case_variants: int, ws_variants: int, unit: bool) -> str:
        """Build a normalization recommendation string."""
        parts: List[str] = []
        if case_variants:
            parts.append("standardize letter case (e.g. lowercase)")
        if ws_variants:
            parts.append("trim and collapse internal whitespace")
        if unit:
            parts.append("convert all values to a single unit of measure")
        if not parts:
            return "No normalization required."
        return "Recommended: " + "; ".join(parts) + "."
