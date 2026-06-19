"""
Universal AI Data Quality Agent — Streamlit application.

Entry point orchestrating dataset upload, the full analysis pipeline, AI
insights, visualizations, and report downloads. Run with:

    streamlit run app.py
"""

from __future__ import annotations

import io
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from ai_engine.anomaly_explainer import AnomalyExplainer
from ai_engine.business_rule_engine import BusinessRuleEngine
from ai_engine.gemini_client import GeminiClient
from ai_engine.recommendation_engine import RecommendationEngine
from config import logger, settings
from modules.auto_fixer import AutoFixer
from modules.consistency_checker import ConsistencyChecker
from modules.data_loader import DataLoader, DataLoadError
from modules.datatype_validator import DataTypeValidator
from modules.drift_detector import DriftDetector
from modules.duplicate_detector import DuplicateDetector
from modules.missing_analyzer import MissingAnalyzer
from modules.outlier_detector import OutlierDetector
from modules.pattern_detector import PatternDetector
from modules.quality_scorer import QualityScorer
from modules.schema_detector import SchemaDetector
from modules.statistics_engine import StatisticsEngine
from modules.visualization import VisualizationEngine
from reports.excel_report import ExcelReportGenerator
from reports.json_report import JSONReportGenerator
from reports.pdf_report import PDFReportGenerator


st.set_page_config(
    page_title="Universal AI Data Quality Agent",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _init_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults = {
        "analyzed": False,
        "results": {},
        "df": None,
        "reference_df": None,
        "cleaned_df": None,
        "figures": {},
        "drift_result": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def run_pipeline(
    df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame],
    api_key: str,
) -> Dict[str, Any]:
    """Run the full analysis pipeline and store figures in session state.

    Args:
        df: The primary dataset.
        reference_df: Optional reference dataset for drift analysis.
        api_key: Gemini API key (may be empty).

    Returns:
        A JSON-serializable results dictionary.
    """
    logger.info("Starting analysis pipeline.")
    schema_detector = SchemaDetector()
    missing_analyzer = MissingAnalyzer()
    duplicate_detector = DuplicateDetector()
    type_validator = DataTypeValidator()
    outlier_detector = OutlierDetector()
    stats_engine = StatisticsEngine()
    text_analyzer = __import__(
        "modules.text_quality", fromlist=["TextQualityAnalyzer"]
    ).TextQualityAnalyzer()
    pattern_detector = PatternDetector()
    consistency_checker = ConsistencyChecker()
    scorer = QualityScorer()
    viz = VisualizationEngine()

    # Core analyses.
    schema = schema_detector.detect(df)
    missing = missing_analyzer.analyze(df)
    duplicates = duplicate_detector.detect(df)
    validation = type_validator.validate(df, schema)
    outliers = outlier_detector.detect(df, schema)
    statistics = stats_engine.compute(df, schema)
    text_quality = text_analyzer.analyze(df, schema)
    patterns = pattern_detector.detect(df, schema)
    consistency = consistency_checker.check(df, schema)

    scores = scorer.score(
        schema, missing, duplicates, validation, outliers, consistency
    )

    # AI layer.
    client = GeminiClient(api_key=api_key)
    rule_engine = BusinessRuleEngine(client)
    explainer = AnomalyExplainer(client)
    rec_engine = RecommendationEngine(client)

    business_rules = rule_engine.discover(df, schema)
    anomaly_explanations = explainer.explain(outliers, validation)

    analysis_summary = {
        "missing": missing.to_dict(),
        "duplicates": duplicates.to_dict(),
        "validation": validation.to_dict(),
        "outliers": outliers.to_dict(),
        "consistency": consistency.to_dict(),
        "patterns": patterns.to_dict(),
    }
    recommendations = rec_engine.recommend(scores, analysis_summary)

    # Drift (optional).
    drift_dict: Dict[str, Any] = {}
    if reference_df is not None:
        drift_detector = DriftDetector()
        drift_result = drift_detector.detect(df, reference_df)
        st.session_state["drift_result"] = drift_result
        drift_dict = drift_result.to_dict()

    # Build and cache figures for the dashboard.
    figures: Dict[str, Any] = {
        "missing_heatmap": missing_analyzer.build_heatmap(df),
        "missing_bar": viz.missing_severity_bar(
            [c.column for c in missing.columns],
            [c.missing_percentage for c in missing.columns],
            [c.severity for c in missing.columns],
        ),
        "gauge": scorer.build_gauge(scores.overall),
        "radar": scorer.build_radar(scores),
        "score_bar": viz.score_bar(
            ["Completeness", "Accuracy", "Consistency", "Validity", "Uniqueness"],
            [
                scores.completeness,
                scores.accuracy,
                scores.consistency,
                scores.validity,
                scores.uniqueness,
            ],
        ),
        "duplicate_pie": viz.duplicate_pie(duplicates.exact_duplicate_percentage),
        "correlation": viz.correlation_heatmap(
            stats_engine.correlation_matrix(df, schema)
        ),
    }
    st.session_state["figures"] = figures
    st.session_state["schema_obj"] = schema
    st.session_state["outliers_obj"] = outliers
    st.session_state["anomaly_explanations"] = anomaly_explanations
    st.session_state["ai_enabled"] = client.enabled

    results: Dict[str, Any] = {
        "schema": schema.to_dict(),
        "missing": missing.to_dict(),
        "duplicates": duplicates.to_dict(),
        "validation": validation.to_dict(),
        "outliers": outliers.to_dict(),
        "statistics": statistics.to_dict(),
        "text_quality": text_quality.to_dict(),
        "patterns": patterns.to_dict(),
        "consistency": consistency.to_dict(),
        "scores": scores.to_dict(),
        "business_rules": business_rules.to_dict(),
        "anomaly_explanations": [a.to_dict() for a in anomaly_explanations],
        "recommendations": recommendations.to_dict(),
        "drift": drift_dict,
    }
    logger.info("Analysis pipeline complete.")
    return results


def render_sidebar() -> None:
    """Render the sidebar controls and trigger analysis."""
    st.sidebar.title("🧪 Data Quality Agent")
    st.sidebar.markdown("Upload any dataset for automatic quality analysis.")

    uploaded = st.sidebar.file_uploader(
        "Upload dataset",
        type=["csv", "tsv", "xlsx", "xls", "json"],
        key="primary_upload",
    )
    reference = st.sidebar.file_uploader(
        "Upload reference dataset (optional, for drift)",
        type=["csv", "tsv", "xlsx", "xls", "json"],
        key="reference_upload",
    )

    default_key = settings.gemini_api_key
    api_key = st.sidebar.text_input(
        "Gemini API key (optional)",
        value=default_key,
        type="password",
        help="Provide a key to enable AI insights. Leave blank for heuristics.",
    )

    run = st.sidebar.button("Run analysis", type="primary", use_container_width=True)

    if run:
        if uploaded is None:
            st.sidebar.error("Please upload a dataset first.")
            return
        loader = DataLoader()
        try:
            df = loader.load(uploaded, filename=uploaded.name)
        except DataLoadError as exc:
            st.sidebar.error(f"Failed to load dataset: {exc}")
            return

        reference_df = None
        if reference is not None:
            try:
                reference_df = loader.load(reference, filename=reference.name)
            except DataLoadError as exc:
                st.sidebar.warning(f"Reference dataset ignored: {exc}")

        with st.spinner("Running full quality analysis..."):
            results = run_pipeline(df, reference_df, api_key)

        st.session_state["analyzed"] = True
        st.session_state["results"] = results
        st.session_state["df"] = df
        st.session_state["reference_df"] = reference_df
        st.sidebar.success("Analysis complete!")


def render_preview_tab() -> None:
    """Render the dataset preview tab."""
    df: Optional[pd.DataFrame] = st.session_state.get("df")
    results = st.session_state.get("results", {})
    if df is None:
        st.info("Upload a dataset and click 'Run analysis' to begin.")
        return

    st.subheader("Dataset Preview")
    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{df.shape[0]:,}")
    col2.metric("Columns", f"{df.shape[1]:,}")
    ai_enabled = st.session_state.get("ai_enabled", False)
    col3.metric("AI Insights", "Enabled" if ai_enabled else "Heuristic")

    st.markdown("**First rows**")
    st.dataframe(df.head(20), use_container_width=True)

    st.markdown("**Inferred Schema**")
    schema_cols = results.get("schema", {}).get("columns", [])
    if schema_cols:
        schema_df = pd.DataFrame(schema_cols)[
            [
                "name",
                "inferred_type",
                "pandas_dtype",
                "null_count",
                "unique_count",
                "semantic_meaning",
            ]
        ]
        st.dataframe(schema_df, use_container_width=True)


def render_quality_tab() -> None:
    """Render the quality dashboard tab."""
    results = st.session_state.get("results", {})
    figures = st.session_state.get("figures", {})
    if not results:
        st.info("Run an analysis to see the quality dashboard.")
        return

    scores = results.get("scores", {})
    st.subheader("Quality Scorecards")
    cols = st.columns(6)
    labels = ["Overall", "Completeness", "Accuracy", "Consistency", "Validity", "Uniqueness"]
    keys = ["overall", "completeness", "accuracy", "consistency", "validity", "uniqueness"]
    for col, label, key in zip(cols, labels, keys):
        col.metric(label, f"{scores.get(key, 0):.1f}")

    left, right = st.columns(2)
    if "gauge" in figures:
        left.plotly_chart(figures["gauge"], use_container_width=True)
    if "radar" in figures:
        right.plotly_chart(figures["radar"], use_container_width=True)

    st.subheader("Missing Values")
    missing = results.get("missing", {})
    st.write(
        f"Total missing: {missing.get('total_missing', 0):,} "
        f"({missing.get('overall_percentage', 0)}% of all cells)"
    )
    if "missing_bar" in figures:
        st.plotly_chart(figures["missing_bar"], use_container_width=True)

    st.subheader("Duplicates")
    dup = results.get("duplicates", {})
    dcol1, dcol2 = st.columns(2)
    dcol1.metric("Exact duplicates", dup.get("exact_duplicate_count", 0))
    dcol2.metric("Duplicate %", f"{dup.get('exact_duplicate_percentage', 0)}%")
    if "duplicate_pie" in figures:
        st.plotly_chart(figures["duplicate_pie"], use_container_width=True)

    st.subheader("Outliers")
    outlier_cols = results.get("outliers", {}).get("columns", [])
    if outlier_cols:
        st.dataframe(pd.DataFrame(outlier_cols), use_container_width=True)
    else:
        st.write("No numeric columns available for outlier detection.")


def render_visualizations_tab() -> None:
    """Render the visualizations tab."""
    results = st.session_state.get("results", {})
    figures = st.session_state.get("figures", {})
    df = st.session_state.get("df")
    if not results or df is None:
        st.info("Run an analysis to see visualizations.")
        return

    st.subheader("Missing Value Heatmap")
    if "missing_heatmap" in figures:
        st.plotly_chart(figures["missing_heatmap"], use_container_width=True)

    st.subheader("Correlation Matrix")
    if "correlation" in figures:
        st.plotly_chart(figures["correlation"], use_container_width=True)

    schema = st.session_state.get("schema_obj")
    outlier_detector = OutlierDetector()
    if schema is not None:
        numeric_cols = schema.numeric_columns()
        if numeric_cols:
            st.subheader("Distribution Explorer")
            selected = st.selectbox("Select a numeric column", numeric_cols)
            if selected:
                c1, c2 = st.columns(2)
                c1.plotly_chart(
                    outlier_detector.build_histogram(df, selected),
                    use_container_width=True,
                )
                c2.plotly_chart(
                    outlier_detector.build_box_plot(df, selected),
                    use_container_width=True,
                )

            if len(numeric_cols) >= 2:
                st.subheader("Scatter Explorer")
                sc1, sc2 = st.columns(2)
                x_col = sc1.selectbox("X axis", numeric_cols, key="scatter_x")
                y_col = sc2.selectbox(
                    "Y axis", numeric_cols, index=min(1, len(numeric_cols) - 1), key="scatter_y"
                )
                st.plotly_chart(
                    outlier_detector.build_scatter(df, x_col, y_col),
                    use_container_width=True,
                )

    # Drift charts.
    drift_result = st.session_state.get("drift_result")
    reference_df = st.session_state.get("reference_df")
    if drift_result is not None and reference_df is not None:
        st.subheader("Data Drift")
        drift_detector = DriftDetector()
        drifted = [c.column for c in drift_result.columns if c.drift_detected]
        st.write(
            f"Columns with detected drift: "
            f"{', '.join(drifted) if drifted else 'None'}"
        )
        if schema is not None:
            shared_numeric = [
                c for c in schema.numeric_columns() if c in reference_df.columns
            ]
            if shared_numeric:
                drift_col = st.selectbox(
                    "Inspect drift for column", shared_numeric, key="drift_col"
                )
                st.plotly_chart(
                    drift_detector.build_drift_chart(df, reference_df, drift_col),
                    use_container_width=True,
                )
        st.dataframe(
            pd.DataFrame([c.to_dict() for c in drift_result.columns]),
            use_container_width=True,
        )


def render_ai_tab() -> None:
    """Render the AI insights tab."""
    results = st.session_state.get("results", {})
    if not results:
        st.info("Run an analysis to see AI insights.")
        return

    ai_enabled = st.session_state.get("ai_enabled", False)
    if not ai_enabled:
        st.warning(
            "AI engine is running in heuristic mode (no valid Gemini key). "
            "Insights below are generated by deterministic rules."
        )

    st.subheader("Inferred Business Rules")
    rules = results.get("business_rules", {}).get("rules", [])
    if rules:
        st.dataframe(pd.DataFrame(rules), use_container_width=True)
    else:
        st.write("No business rules inferred.")

    st.subheader("Anomaly Explanations")
    explanations = results.get("anomaly_explanations", [])
    for item in explanations:
        st.markdown(f"**{item.get('title', '')}**")
        st.write(item.get("explanation", ""))

    st.subheader("Recommendations")
    rec = results.get("recommendations", {})
    for idx, item in enumerate(rec.get("recommendations", []), start=1):
        st.markdown(f"{idx}. {item}")

    st.subheader("Executive Summary")
    st.write(rec.get("executive_summary", "No summary available."))


def render_downloads_tab() -> None:
    """Render the downloads tab with report generation."""
    results = st.session_state.get("results", {})
    df = st.session_state.get("df")
    schema = st.session_state.get("schema_obj")
    if not results or df is None:
        st.info("Run an analysis to generate downloadable reports.")
        return

    st.subheader("Generate Reports")

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Build PDF report", use_container_width=True):
            path = PDFReportGenerator().generate(results)
            with open(path, "rb") as handle:
                st.download_button(
                    "Download PDF",
                    handle.read(),
                    file_name=path.name,
                    mime="application/pdf",
                    use_container_width=True,
                )

    with col2:
        if st.button("Build Excel report", use_container_width=True):
            path = ExcelReportGenerator().generate(results)
            with open(path, "rb") as handle:
                st.download_button(
                    "Download Excel",
                    handle.read(),
                    file_name=path.name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    with col3:
        if st.button("Build JSON report", use_container_width=True):
            path = JSONReportGenerator().generate(results)
            with open(path, "rb") as handle:
                st.download_button(
                    "Download JSON",
                    handle.read(),
                    file_name=path.name,
                    mime="application/json",
                    use_container_width=True,
                )

    st.subheader("Cleaned Dataset (One-Click Auto Fix)")
    st.caption("The original dataset is never modified.")
    if st.button("Run auto-fix and prepare cleaned dataset", use_container_width=True):
        if schema is None:
            st.error("Schema unavailable; re-run the analysis.")
        else:
            result = AutoFixer().fix(df, schema)
            st.session_state["cleaned_df"] = result.cleaned_df
            st.success(
                f"Auto-fix complete. Rows: {result.rows_before} -> {result.rows_after}."
            )
            with st.expander("Actions performed"):
                for action in result.actions:
                    st.write(f"- {action}")

    cleaned_df = st.session_state.get("cleaned_df")
    if cleaned_df is not None:
        csv_buffer = io.StringIO()
        cleaned_df.to_csv(csv_buffer, index=False)
        st.download_button(
            "Download cleaned dataset (CSV)",
            csv_buffer.getvalue(),
            file_name="cleaned_dataset.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.dataframe(cleaned_df.head(20), use_container_width=True)

    st.subheader("Validation Summary")
    validation_cols = results.get("validation", {}).get("columns", [])
    if validation_cols:
        st.dataframe(pd.DataFrame(validation_cols), use_container_width=True)


def main() -> None:
    """Application entry point."""
    _init_state()
    st.title("Universal AI Data Quality Agent")
    st.markdown(
        "Automatic, schema-agnostic data quality analysis for any dataset."
    )

    render_sidebar()

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Dataset Preview",
            "Quality Dashboard",
            "Visualizations",
            "AI Insights",
            "Downloads",
        ]
    )
    with tab1:
        render_preview_tab()
    with tab2:
        render_quality_tab()
    with tab3:
        render_visualizations_tab()
    with tab4:
        render_ai_tab()
    with tab5:
        render_downloads_tab()


if __name__ == "__main__":
    main()
