"""
Configuration module for Universal AI Data Quality Agent.

Centralizes all application settings using pydantic for validation and
python-dotenv for environment variable loading. No hardcoded domain logic.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

# Load environment variables from .env if present.
load_dotenv()

# Base directories.
BASE_DIR: Path = Path(__file__).resolve().parent
OUTPUTS_DIR: Path = BASE_DIR / "outputs"
SAMPLE_DATA_DIR: Path = BASE_DIR / "sample_data"

# Ensure the outputs directory exists at import time.
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


class QualityWeights(BaseModel):
    """Weights applied to each dimension when computing the overall score.

    The weights are normalized internally, so they need not sum to 1.0.
    """

    completeness: float = Field(default=0.25, ge=0.0)
    accuracy: float = Field(default=0.20, ge=0.0)
    consistency: float = Field(default=0.20, ge=0.0)
    validity: float = Field(default=0.20, ge=0.0)
    uniqueness: float = Field(default=0.15, ge=0.0)

    def normalized(self) -> "QualityWeights":
        """Return a copy with weights normalized to sum to 1.0."""
        total = (
            self.completeness
            + self.accuracy
            + self.consistency
            + self.validity
            + self.uniqueness
        )
        if total <= 0:
            # Avoid division by zero; fall back to equal weighting.
            return QualityWeights(
                completeness=0.2,
                accuracy=0.2,
                consistency=0.2,
                validity=0.2,
                uniqueness=0.2,
            )
        return QualityWeights(
            completeness=self.completeness / total,
            accuracy=self.accuracy / total,
            consistency=self.consistency / total,
            validity=self.validity / total,
            uniqueness=self.uniqueness / total,
        )


class Settings(BaseModel):
    """Global application settings."""

    # AI configuration.
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-1.5-flash")
    )
    gemini_timeout_seconds: int = Field(default=60, ge=1)
    gemini_max_retries: int = Field(default=2, ge=0)

    # Data handling.
    max_rows_for_heavy_ops: int = Field(default=50_000, ge=1)
    near_duplicate_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    outlier_zscore_threshold: float = Field(default=3.0, gt=0.0)
    iqr_multiplier: float = Field(default=1.5, gt=0.0)
    isolation_forest_contamination: float = Field(default=0.05, gt=0.0, le=0.5)
    categorical_unique_ratio: float = Field(default=0.5, gt=0.0, le=1.0)
    categorical_max_unique: int = Field(default=50, ge=1)

    # Missing value severity thresholds (as percentages 0-100).
    missing_low_threshold: float = Field(default=5.0, ge=0.0, le=100.0)
    missing_medium_threshold: float = Field(default=20.0, ge=0.0, le=100.0)

    # Drift thresholds.
    psi_minor_threshold: float = Field(default=0.1, ge=0.0)
    psi_major_threshold: float = Field(default=0.25, ge=0.0)
    ks_pvalue_threshold: float = Field(default=0.05, ge=0.0, le=1.0)

    # Scoring weights.
    weights: QualityWeights = Field(default_factory=QualityWeights)

    # Paths.
    outputs_dir: Path = Field(default=OUTPUTS_DIR)
    sample_data_dir: Path = Field(default=SAMPLE_DATA_DIR)

    # Supported file extensions.
    supported_extensions: List[str] = Field(
        default_factory=lambda: [".csv", ".tsv", ".xlsx", ".xls", ".json"]
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @property
    def gemini_enabled(self) -> bool:
        """Whether a Gemini API key has been configured."""
        return bool(self.gemini_api_key and self.gemini_api_key.strip())


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure and return the application-wide logger.

    Args:
        level: Logging level. Defaults to ``logging.INFO``.

    Returns:
        The configured root logger for the application namespace.
    """
    logger = logging.getLogger("dq_agent")
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s | %(name)s | %(levelname)s | %(message)s"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


# A single shared settings instance and logger.
settings = Settings()
logger = configure_logging()
