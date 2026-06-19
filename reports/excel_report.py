"""
Excel report generation.

Builds a multi-sheet Excel workbook summarizing the analysis using OpenPyXL,
with light formatting (header styling, column widths). Each analysis area is
written to its own sheet.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

from config import logger, settings


class ExcelReportGenerator:
    """Generates a multi-sheet Excel report."""

    _HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
    _HEADER_FONT = Font(color="FFFFFF", bold=True)

    def __init__(self) -> None:
        self._logger = logger

    def generate(self, results: Dict[str, Any], filename: str = "") -> Path:
        """Write the analysis results to an Excel workbook.

        Args:
            results: The complete analysis results dictionary.
            filename: Optional filename. A timestamped name is used if omitted.

        Returns:
            The path to the written workbook.
        """
        if not filename:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"quality_report_{stamp}.xlsx"
        output_path = settings.outputs_dir / filename

        workbook = Workbook()
        # Remove the default sheet; we add named sheets explicitly.
        default_sheet = workbook.active
        workbook.remove(default_sheet)

        self._write_overview(workbook, results)
        self._write_scores(workbook, results)
        self._write_schema(workbook, results)
        self._write_missing(workbook, results)
        self._write_outliers(workbook, results)
        self._write_statistics(workbook, results)
        self._write_rules(workbook, results)

        # Ensure at least one sheet exists.
        if not workbook.sheetnames:
            workbook.create_sheet("Report")

        workbook.save(output_path)
        self._logger.info("Excel report written to %s", output_path)
        return output_path

    def _style_header(self, worksheet, ncols: int) -> None:
        """Apply header styling to the first row."""
        for col_idx in range(1, ncols + 1):
            cell = worksheet.cell(row=1, column=col_idx)
            cell.fill = self._HEADER_FILL
            cell.font = self._HEADER_FONT
            cell.alignment = Alignment(horizontal="center")

    def _autosize(self, worksheet, df: pd.DataFrame) -> None:
        """Roughly size columns based on content length."""
        for idx, col in enumerate(df.columns, start=1):
            max_len = max(
                [len(str(col))]
                + [len(str(v)) for v in df[col].head(100).tolist()]
            )
            worksheet.column_dimensions[get_column_letter(idx)].width = min(
                max_len + 2, 50
            )

    def _write_df(self, workbook: Workbook, sheet_name: str, df: pd.DataFrame) -> None:
        """Write a DataFrame to a new sheet with header styling."""
        worksheet = workbook.create_sheet(sheet_name[:31])
        if df.empty:
            worksheet["A1"] = "No data available."
            return
        for row in dataframe_to_rows(df, index=False, header=True):
            worksheet.append(row)
        self._style_header(worksheet, df.shape[1])
        self._autosize(worksheet, df)

    def _write_overview(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        """Write a top-level overview sheet."""
        schema = results.get("schema", {})
        scores = results.get("scores", {})
        overview = pd.DataFrame(
            {
                "Metric": [
                    "Generated At",
                    "Rows",
                    "Columns",
                    "Overall Quality Score",
                ],
                "Value": [
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    schema.get("row_count", "N/A"),
                    schema.get("column_count", "N/A"),
                    scores.get("overall", "N/A"),
                ],
            }
        )
        self._write_df(workbook, "Overview", overview)

    def _write_scores(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        scores = results.get("scores", {})
        if not scores:
            return
        df = pd.DataFrame(
            {"Dimension": list(scores.keys()), "Score": list(scores.values())}
        )
        self._write_df(workbook, "Quality Scores", df)

    def _write_schema(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        columns: List[Dict[str, Any]] = results.get("schema", {}).get("columns", [])
        if not columns:
            return
        df = pd.DataFrame(columns)
        if "sample_values" in df.columns:
            df["sample_values"] = df["sample_values"].apply(
                lambda v: ", ".join(str(x) for x in v) if isinstance(v, list) else v
            )
        self._write_df(workbook, "Schema", df)

    def _write_missing(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        cols = results.get("missing", {}).get("columns", [])
        if not cols:
            return
        self._write_df(workbook, "Missing Values", pd.DataFrame(cols))

    def _write_outliers(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        cols = results.get("outliers", {}).get("columns", [])
        if not cols:
            return
        self._write_df(workbook, "Outliers", pd.DataFrame(cols))

    def _write_statistics(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        cols = results.get("statistics", {}).get("columns", [])
        if not cols:
            return
        self._write_df(workbook, "Statistics", pd.DataFrame(cols))

    def _write_rules(self, workbook: Workbook, results: Dict[str, Any]) -> None:
        rules = results.get("business_rules", {}).get("rules", [])
        if not rules:
            return
        self._write_df(workbook, "Business Rules", pd.DataFrame(rules))
