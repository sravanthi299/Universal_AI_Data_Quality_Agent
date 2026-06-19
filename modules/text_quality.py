"""
Text quality analysis module.

Inspects text/categorical columns for leading/trailing/multiple spaces,
special characters, encoding issues, empty strings, and unusual lengths.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config import logger
from modules.schema_detector import DatasetSchema


@dataclass
class ColumnTextReport:
    """Text quality findings for a single column."""

    column: str
    leading_space_count: int
    trailing_space_count: int
    multiple_space_count: int
    special_char_count: int
    encoding_issue_count: int
    empty_string_count: int
    unusual_length_count: int
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "leading_space_count": int(self.leading_space_count),
            "trailing_space_count": int(self.trailing_space_count),
            "multiple_space_count": int(self.multiple_space_count),
            "special_char_count": int(self.special_char_count),
            "encoding_issue_count": int(self.encoding_issue_count),
            "empty_string_count": int(self.empty_string_count),
            "unusual_length_count": int(self.unusual_length_count),
            "issues": self.issues,
        }


@dataclass
class TextQualityResult:
    """Aggregate text quality result."""

    columns: List[ColumnTextReport] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"columns": [c.to_dict() for c in self.columns]}


class TextQualityAnalyzer:
    """Analyzes text quality in string columns."""

    _SPECIAL_CHARS = re.compile(r"[^\w\s.,@:/\-#&()']", flags=re.UNICODE)
    _ENCODING_ARTIFACTS = ("�", "Ã", "â€", "Â", "\ufffd")
    _MULTI_SPACE = re.compile(r"\s{2,}")

    def __init__(self) -> None:
        self._logger = logger

    def analyze(self, df: pd.DataFrame, schema: DatasetSchema) -> TextQualityResult:
        """Analyze text quality across text and categorical columns.

        Args:
            df: The dataset.
            schema: The inferred schema.

        Returns:
            A :class:`TextQualityResult`.
        """
        text_cols = schema.text_columns()
        self._logger.info("Analyzing text quality for %d columns", len(text_cols))
        results: List[ColumnTextReport] = []

        for col in text_cols:
            series = df[col].dropna().astype(str)
            if series.empty:
                continue

            leading = int(series.str.match(r"^\s").sum())
            trailing = int(series.str.contains(r"\s$").sum())
            multiple = int(series.apply(lambda s: bool(self._MULTI_SPACE.search(s))).sum())
            special = int(
                series.apply(lambda s: bool(self._SPECIAL_CHARS.search(s))).sum()
            )
            encoding = int(
                series.apply(
                    lambda s: any(art in s for art in self._ENCODING_ARTIFACTS)
                ).sum()
            )
            empty = int((series.str.strip() == "").sum())

            lengths = series.str.len()
            unusual = self._unusual_lengths(lengths)

            issues: List[str] = []
            if leading:
                issues.append("Leading whitespace present")
            if trailing:
                issues.append("Trailing whitespace present")
            if multiple:
                issues.append("Multiple consecutive spaces")
            if special:
                issues.append("Unexpected special characters")
            if encoding:
                issues.append("Possible encoding artifacts")
            if empty:
                issues.append("Empty strings present")
            if unusual:
                issues.append("Unusual value lengths (statistical outliers)")

            results.append(
                ColumnTextReport(
                    column=col,
                    leading_space_count=leading,
                    trailing_space_count=trailing,
                    multiple_space_count=multiple,
                    special_char_count=special,
                    encoding_issue_count=encoding,
                    empty_string_count=empty,
                    unusual_length_count=unusual,
                    issues=issues,
                )
            )

        return TextQualityResult(columns=results)

    @staticmethod
    def _unusual_lengths(lengths: pd.Series) -> int:
        """Count length values more than 3 standard deviations from the mean."""
        if len(lengths) < 5 or lengths.std(ddof=0) == 0:
            return 0
        mean = lengths.mean()
        std = lengths.std(ddof=0)
        z = (lengths - mean).abs() / std
        return int((z > 3).sum())
