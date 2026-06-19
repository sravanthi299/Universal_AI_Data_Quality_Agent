"""
Semantic validators.

Validates values against detected semantic patterns (email, URL, phone, etc.)
and returns per-column conformance ratios. These build on the generic regex
library and are free of domain-specific business rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Pattern

import pandas as pd

from validators.regex_rules import REGEX_PATTERNS


@dataclass
class SemanticValidationReport:
    """Conformance of a column to a named semantic pattern."""

    column: str
    pattern: str
    conformance: float
    valid_count: int
    total_count: int


class SemanticValidator:
    """Validates column values against named semantic patterns."""

    def __init__(self) -> None:
        self._compiled: Dict[str, Pattern[str]] = {
            name: re.compile(rx, flags=re.IGNORECASE)
            for name, rx in REGEX_PATTERNS.items()
        }

    def validate_column(
        self, series: pd.Series, pattern_name: str
    ) -> SemanticValidationReport:
        """Validate a column against a named pattern.

        Args:
            series: The column to validate.
            pattern_name: The pattern key from the regex library.

        Returns:
            A :class:`SemanticValidationReport`.

        Raises:
            KeyError: If ``pattern_name`` is unknown.
        """
        pattern = self._compiled[pattern_name]
        non_null = series.dropna().astype(str)
        total = len(non_null)
        if total == 0:
            return SemanticValidationReport(
                column=str(series.name),
                pattern=pattern_name,
                conformance=0.0,
                valid_count=0,
                total_count=0,
            )

        valid = int(non_null.apply(lambda s: bool(pattern.fullmatch(s.strip()))).sum())
        conformance = valid / total if total else 0.0
        return SemanticValidationReport(
            column=str(series.name),
            pattern=pattern_name,
            conformance=conformance,
            valid_count=valid,
            total_count=total,
        )

    def available_patterns(self) -> list[str]:
        """Return the list of available pattern names."""
        return sorted(self._compiled.keys())
