"""
One-click auto-fix module.

Produces a cleaned copy of a dataset by removing duplicates, filling missing
values, trimming text, normalizing categories/case, inferring/converting
types, and converting dates. The original dataset is never mutated.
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
class AutoFixResult:
    """Result of an auto-fix run."""

    cleaned_df: pd.DataFrame
    actions: List[str] = field(default_factory=list)
    rows_before: int = 0
    rows_after: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "actions": self.actions,
            "rows_before": int(self.rows_before),
            "rows_after": int(self.rows_after),
            "rows_removed": int(self.rows_before - self.rows_after),
        }


class AutoFixer:
    """Applies safe, reversible cleaning operations to a copy of the data."""

    def __init__(self) -> None:
        self._logger = logger

    def fix(self, df: pd.DataFrame, schema: DatasetSchema) -> AutoFixResult:
        """Return a cleaned copy of the dataset and a list of actions taken.

        Args:
            df: The original dataset (never modified).
            schema: The inferred schema guiding type-aware fixes.

        Returns:
            An :class:`AutoFixResult` containing the cleaned DataFrame.
        """
        self._logger.info("Running auto-fix for shape=%s", df.shape)
        cleaned = df.copy(deep=True)
        actions: List[str] = []
        rows_before = len(cleaned)

        type_map = {c.name: c.inferred_type for c in schema.columns}

        # 1. Trim and collapse whitespace in object columns.
        for col in cleaned.columns:
            if cleaned[col].dtype == object:
                before_non_null = cleaned[col].notna().sum()
                cleaned[col] = cleaned[col].apply(self._trim_value)
                if before_non_null:
                    actions.append(f"Trimmed whitespace in column '{col}'")

        # 2. Normalize categorical case (lowercase canonical form).
        for col, inferred in type_map.items():
            if col in cleaned.columns and inferred == "categorical":
                cleaned[col] = cleaned[col].apply(
                    lambda v: v.lower() if isinstance(v, str) else v
                )
                actions.append(f"Normalized case for categorical column '{col}'")

        # 3. Convert date/datetime columns.
        for col, inferred in type_map.items():
            if col in cleaned.columns and inferred in {"date", "datetime"}:
                converted = pd.to_datetime(
                    cleaned[col].astype(str), errors="coerce", format="mixed"
                )
                if converted.notna().any():
                    cleaned[col] = converted
                    actions.append(f"Converted column '{col}' to datetime")

        # 4. Coerce numeric columns and fix invalid values.
        for col, inferred in type_map.items():
            if col in cleaned.columns and inferred in {"integer", "float"}:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                actions.append(f"Coerced column '{col}' to numeric")

        # 5. Fill missing values using type-appropriate strategy.
        for col in cleaned.columns:
            missing = int(cleaned[col].isna().sum())
            if missing == 0:
                continue
            inferred = type_map.get(col, "text")
            if inferred in {"integer", "float"}:
                fill_value = cleaned[col].median()
                cleaned[col] = cleaned[col].fillna(fill_value)
                actions.append(
                    f"Filled {missing} missing values in '{col}' with median"
                )
            elif inferred in {"date", "datetime"}:
                # Forward/backward fill for temporal continuity.
                cleaned[col] = cleaned[col].ffill().bfill()
                actions.append(
                    f"Filled {missing} missing dates in '{col}' via ffill/bfill"
                )
            else:
                mode = cleaned[col].mode()
                fill_value = mode.iloc[0] if not mode.empty else "unknown"
                cleaned[col] = cleaned[col].fillna(fill_value)
                actions.append(
                    f"Filled {missing} missing values in '{col}' with mode"
                )

        # 6. Convert integer-inferred columns back to nullable integers.
        for col, inferred in type_map.items():
            if col in cleaned.columns and inferred == "integer":
                try:
                    rounded = cleaned[col].round()
                    cleaned[col] = rounded.astype("Int64")
                except (ValueError, TypeError):
                    pass

        # 7. Remove exact duplicate rows last.
        dupes = int(cleaned.duplicated().sum())
        if dupes:
            cleaned = cleaned.drop_duplicates().reset_index(drop=True)
            actions.append(f"Removed {dupes} exact duplicate rows")

        rows_after = len(cleaned)

        return AutoFixResult(
            cleaned_df=cleaned,
            actions=actions,
            rows_before=rows_before,
            rows_after=rows_after,
        )

    @staticmethod
    def _trim_value(value: Any) -> Any:
        """Trim and collapse whitespace for string values; pass others through."""
        if isinstance(value, str):
            return re.sub(r"\s+", " ", value).strip()
        return value
