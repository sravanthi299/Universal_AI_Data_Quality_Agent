"""
Type coercion and checking rules.

Reusable helpers for testing whether values conform to logical types. These
are generic primitives used by validators and the auto-fixer.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

# Tokens accepted as boolean representations.
BOOLEAN_TRUE = {"true", "yes", "1", "y", "t"}
BOOLEAN_FALSE = {"false", "no", "0", "n", "f"}


def is_numeric(value: Any) -> bool:
    """Return True if a single value can be parsed as a number."""
    if value is None:
        return False
    try:
        float(str(value).replace(",", "").strip())
        return True
    except (ValueError, TypeError):
        return False


def is_integer(value: Any) -> bool:
    """Return True if a value parses to a whole number."""
    if not is_numeric(value):
        return False
    try:
        number = float(str(value).replace(",", "").strip())
        return number == round(number)
    except (ValueError, TypeError):
        return False


def is_boolean(value: Any) -> bool:
    """Return True if a value is a recognizable boolean token."""
    token = str(value).strip().lower()
    return token in BOOLEAN_TRUE or token in BOOLEAN_FALSE


def to_boolean(value: Any) -> bool:
    """Convert a recognized boolean token to a Python bool.

    Raises:
        ValueError: If the value is not a recognized boolean token.
    """
    token = str(value).strip().lower()
    if token in BOOLEAN_TRUE:
        return True
    if token in BOOLEAN_FALSE:
        return False
    raise ValueError(f"Cannot convert {value!r} to boolean")


def is_date(value: Any) -> bool:
    """Return True if a value can be parsed as a date/datetime."""
    if value is None:
        return False
    try:
        parsed = pd.to_datetime(str(value), errors="coerce", format="mixed")
        return not pd.isna(parsed)
    except (ValueError, TypeError):
        return False


def numeric_series_ratio(series: pd.Series) -> float:
    """Return the fraction of non-null values in a series that are numeric."""
    non_null = series.dropna()
    if non_null.empty:
        return 0.0
    coerced = pd.to_numeric(non_null, errors="coerce")
    return float(coerced.notna().mean())
