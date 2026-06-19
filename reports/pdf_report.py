"""
PDF report generation.

Builds a professional, multi-section PDF using ReportLab summarizing the
analysis: overview, quality scores, schema, missing values, outliers,
business rules, recommendations, and an executive summary.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import logger, settings


class PDFReportGenerator:
    """Generates a styled PDF report."""

    def __init__(self) -> None:
        self._logger = logger
        self._styles = getSampleStyleSheet()
        self._styles.add(
            ParagraphStyle(
                name="SectionHeader",
                parent=self._styles["Heading2"],
                textColor=colors.HexColor("#1F4E78"),
                spaceBefore=12,
                spaceAfter=6,
            )
        )

    def generate(self, results: Dict[str, Any], filename: str = "") -> Path:
        """Write the analysis results to a PDF file.

        Args:
            results: The complete analysis results dictionary.
            filename: Optional filename. A timestamped name is used if omitted.

        Returns:
            The path to the written PDF.
        """
        if not filename:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"quality_report_{stamp}.pdf"
        output_path = settings.outputs_dir / filename

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            leftMargin=2 * cm,
            rightMargin=2 * cm,
            topMargin=2 * cm,
            bottomMargin=2 * cm,
        )
        elements: List[Any] = []

        self._add_title(elements)
        self._add_overview(elements, results)
        self._add_scores(elements, results)
        self._add_schema(elements, results)
        self._add_missing(elements, results)
        self._add_outliers(elements, results)
        self._add_rules(elements, results)
        self._add_recommendations(elements, results)

        doc.build(elements)
        self._logger.info("PDF report written to %s", output_path)
        return output_path

    def _add_title(self, elements: List[Any]) -> None:
        elements.append(
            Paragraph("Universal AI Data Quality Report", self._styles["Title"])
        )
        elements.append(
            Paragraph(
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
                self._styles["Normal"],
            )
        )
        elements.append(Spacer(1, 0.5 * cm))

    def _add_section(self, elements: List[Any], title: str) -> None:
        elements.append(Paragraph(title, self._styles["SectionHeader"]))

    def _table(self, data: List[List[Any]]) -> Table:
        """Build a styled table from rows (first row is the header)."""
        table = Table(data, hAlign="LEFT")
        table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F4E78")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#EAF1F8")]),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 3),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
                ]
            )
        )
        return table

    def _add_overview(self, elements: List[Any], results: Dict[str, Any]) -> None:
        self._add_section(elements, "1. Dataset Overview")
        schema = results.get("schema", {})
        data = [
            ["Metric", "Value"],
            ["Rows", str(schema.get("row_count", "N/A"))],
            ["Columns", str(schema.get("column_count", "N/A"))],
        ]
        elements.append(self._table(data))
        elements.append(Spacer(1, 0.4 * cm))

    def _add_scores(self, elements: List[Any], results: Dict[str, Any]) -> None:
        scores = results.get("scores", {})
        if not scores:
            return
        self._add_section(elements, "2. Quality Scores")
        data = [["Dimension", "Score (0-100)"]]
        for key, value in scores.items():
            data.append([key.capitalize(), str(value)])
        elements.append(self._table(data))
        elements.append(Spacer(1, 0.4 * cm))

    def _add_schema(self, elements: List[Any], results: Dict[str, Any]) -> None:
        columns = results.get("schema", {}).get("columns", [])
        if not columns:
            return
        self._add_section(elements, "3. Schema Summary")
        data = [["Column", "Type", "Nulls", "Unique", "Semantic"]]
        for col in columns[:40]:
            data.append(
                [
                    str(col.get("name", ""))[:25],
                    str(col.get("inferred_type", "")),
                    str(col.get("null_count", "")),
                    str(col.get("unique_count", "")),
                    str(col.get("semantic_meaning", "")),
                ]
            )
        elements.append(self._table(data))
        elements.append(Spacer(1, 0.4 * cm))

    def _add_missing(self, elements: List[Any], results: Dict[str, Any]) -> None:
        cols = results.get("missing", {}).get("columns", [])
        flagged = [c for c in cols if c.get("missing_count", 0) > 0]
        if not flagged:
            return
        self._add_section(elements, "4. Missing Values")
        data = [["Column", "Missing", "Missing %", "Severity"]]
        for col in flagged[:40]:
            data.append(
                [
                    str(col.get("column", ""))[:25],
                    str(col.get("missing_count", "")),
                    f"{col.get('missing_percentage', 0)}%",
                    str(col.get("severity", "")),
                ]
            )
        elements.append(self._table(data))
        elements.append(Spacer(1, 0.4 * cm))

    def _add_outliers(self, elements: List[Any], results: Dict[str, Any]) -> None:
        cols = results.get("outliers", {}).get("columns", [])
        flagged = [c for c in cols if c.get("outlier_percentage", 0) > 0]
        if not flagged:
            return
        self._add_section(elements, "5. Outliers")
        data = [["Column", "Z-score", "IQR", "Outlier %"]]
        for col in flagged[:40]:
            data.append(
                [
                    str(col.get("column", ""))[:25],
                    str(col.get("zscore_outliers", "")),
                    str(col.get("iqr_outliers", "")),
                    f"{col.get('outlier_percentage', 0)}%",
                ]
            )
        elements.append(self._table(data))
        elements.append(Spacer(1, 0.4 * cm))

    def _add_rules(self, elements: List[Any], results: Dict[str, Any]) -> None:
        rules = results.get("business_rules", {}).get("rules", [])
        if not rules:
            return
        self._add_section(elements, "6. Inferred Business Rules")
        for rule in rules[:25]:
            text = (
                f"<b>[{rule.get('severity', '').upper()}] "
                f"{rule.get('column', '')}:</b> {rule.get('rule', '')} "
                f"<i>({rule.get('rationale', '')})</i>"
            )
            elements.append(Paragraph(text, self._styles["Normal"]))
            elements.append(Spacer(1, 0.15 * cm))
        elements.append(Spacer(1, 0.3 * cm))

    def _add_recommendations(
        self, elements: List[Any], results: Dict[str, Any]
    ) -> None:
        rec = results.get("recommendations", {})
        recommendations = rec.get("recommendations", [])
        summary = rec.get("executive_summary", "")

        if summary:
            self._add_section(elements, "7. Executive Summary")
            elements.append(Paragraph(summary, self._styles["Normal"]))
            elements.append(Spacer(1, 0.3 * cm))

        if recommendations:
            self._add_section(elements, "8. Recommendations")
            for idx, item in enumerate(recommendations, start=1):
                elements.append(
                    Paragraph(f"{idx}. {item}", self._styles["Normal"])
                )
                elements.append(Spacer(1, 0.1 * cm))
