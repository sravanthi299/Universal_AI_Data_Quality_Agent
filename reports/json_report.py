"""
JSON report generation.

Serializes the full analysis result dictionary to a JSON file in the outputs
directory. All inputs are expected to already be JSON-serializable.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from config import logger, settings


class JSONReportGenerator:
    """Writes the analysis results to a JSON file."""

    def __init__(self) -> None:
        self._logger = logger

    def generate(self, results: Dict[str, Any], filename: str = "") -> Path:
        """Write results to a JSON file.

        Args:
            results: The complete analysis results dictionary.
            filename: Optional filename. A timestamped name is used if omitted.

        Returns:
            The path to the written JSON file.
        """
        if not filename:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"quality_report_{stamp}.json"

        output_path = settings.outputs_dir / filename
        with open(output_path, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, default=str)

        self._logger.info("JSON report written to %s", output_path)
        return output_path
