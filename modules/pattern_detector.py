"""
Pattern recognition module.

Automatically detects common value patterns (email, phone, postal code, URL,
ID fields, country names, currency values, dates) using regular expressions
plus light semantic inference, and assigns a confidence score per column.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Pattern

import pandas as pd

from config import logger
from modules.schema_detector import DatasetSchema
from validators.regex_rules import REGEX_PATTERNS


@dataclass
class ColumnPattern:
    """Detected pattern for a single column."""

    column: str
    detected_pattern: str
    confidence: float
    match_count: int
    sample_size: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "column": self.column,
            "detected_pattern": self.detected_pattern,
            "confidence": round(float(self.confidence), 2),
            "match_count": int(self.match_count),
            "sample_size": int(self.sample_size),
        }


@dataclass
class PatternResult:
    """Aggregate pattern detection result."""

    columns: List[ColumnPattern] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {"columns": [c.to_dict() for c in self.columns]}


# A small, well-known set of country names/codes for semantic detection.
_COUNTRY_TOKENS = {
    "usa", "united states", "uk", "united kingdom", "canada", "australia",
    "germany", "france", "india", "china", "japan", "brazil", "mexico",
    "italy", "spain", "russia", "south africa", "nigeria", "egypt", "kenya",
    "netherlands", "sweden", "norway", "denmark", "ireland", "switzerland",
    "singapore", "new zealand", "argentina", "chile", "colombia", "peru",
    "us", "ca", "gb", "de", "fr", "in", "cn", "jp", "br", "au",
}


class PatternDetector:
    """Detects semantic value patterns in columns."""

    def __init__(self) -> None:
        self._logger = logger
        self._patterns: Dict[str, Pattern[str]] = {
            name: re.compile(rx, flags=re.IGNORECASE)
            for name, rx in REGEX_PATTERNS.items()
        }

    def detect(self, df: pd.DataFrame, schema: DatasetSchema) -> PatternResult:
        """Detect value patterns in all columns.

        Args:
            df: The dataset.
            schema: The inferred schema.

        Returns:
            A :class:`PatternResult`.
        """
        self._logger.info("Detecting value patterns for shape=%s", df.shape)
        results: List[ColumnPattern] = []

        for col in df.columns:
            series = df[col].dropna().astype(str)
            if series.empty:
                continue

            sample = series.head(500)
            sample_size = len(sample)

            best_pattern = "generic"
            best_confidence = 0.0
            best_matches = 0

            # Regex-based pattern matching.
            for name, pattern in self._patterns.items():
                matches = int(sample.apply(lambda s: bool(pattern.fullmatch(s.strip()))).sum())
                confidence = matches / sample_size if sample_size else 0.0
                if confidence > best_confidence:
                    best_confidence = confidence
                    best_pattern = name
                    best_matches = matches

            # Semantic country detection (overrides only if stronger).
            country_matches = int(
                sample.apply(lambda s: s.strip().lower() in _COUNTRY_TOKENS).sum()
            )
            country_conf = country_matches / sample_size if sample_size else 0.0
            if country_conf > best_confidence:
                best_confidence = country_conf
                best_pattern = "country"
                best_matches = country_matches

            # Only report patterns with at least moderate confidence.
            if best_confidence >= 0.5 and best_pattern != "generic":
                results.append(
                    ColumnPattern(
                        column=str(col),
                        detected_pattern=best_pattern,
                        confidence=best_confidence,
                        match_count=best_matches,
                        sample_size=sample_size,
                    )
                )

        return PatternResult(columns=results)
