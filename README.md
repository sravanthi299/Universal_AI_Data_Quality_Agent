# Universal AI Data Quality Agent

An enterprise-grade, **schema-agnostic** data quality platform built with Streamlit.
Upload any dataset (CSV, TSV, XLSX, XLS, or JSON) and the agent automatically
infers its structure and runs a comprehensive quality assessment — no predefined
columns, no domain-specific rules, no hardcoded logic. Optional Google Gemini
integration adds AI-discovered business rules, anomaly explanations, and an
executive summary; everything degrades gracefully to deterministic heuristics
when no API key is supplied.

---

## Key Capabilities

The agent performs fifteen analyses, all driven by dynamically inferred schema:

1. **Automatic schema discovery** — infers integer, float, boolean, date,
   datetime, text, categorical, and mixed types with unique/null counts and a
   semantic hint for each column.
2. **Missing value analysis** — per-column counts and percentages, Low/Medium/High
   severity, and a Plotly heatmap.
3. **Duplicate detection** — exact duplicates plus near-duplicate clustering via
   TF-IDF + cosine similarity (with optional RapidFuzz refinement).
4. **Data type validation** — flags values that do not conform to the inferred
   type for each column.
5. **Outlier detection** — Z-score, IQR, and Isolation Forest, with box plots,
   histograms, and scatter plots.
6. **Statistical analysis** — min, max, mean, median, mode, std, variance,
   skewness, kurtosis, and quantiles (JSON-serializable).
7. **Text quality analysis** — leading/trailing/multiple whitespace, special
   characters, encoding anomalies, empty strings, and unusual length.
8. **Pattern recognition** — email, phone, postal code, URL, ID, country,
   currency, and date detection via regex + semantic inference, with confidence
   scores.
9. **Consistency checks** — case, category, format, and unit inconsistencies with
   normalization recommendations.
10. **AI business rule discovery** — Gemini infers candidate constraints (e.g.
    non-negativity, ordering, uniqueness) directly from the data; a heuristic
    engine provides the same class of rules without an API key.
11. **Data drift analysis** — compares the current dataset against a reference
    upload using PSI and the Kolmogorov–Smirnov test, plus categorical and
    missing-value drift.
12. **Data quality scoring** — completeness, accuracy, consistency, validity, and
    uniqueness, combined into a weighted overall score with gauge and radar
    charts.
13. **AI recommendations** — explanations, root causes, cleaning suggestions, and
    an executive summary.
14. **One-click auto-fix** — produces a cleaned **copy** (the original is never
    mutated): trims text, normalizes categories, standardizes case, converts
    types, fills missing values, and removes duplicates.
15. **Downloads** — PDF, Excel, and JSON reports, the cleaned dataset, and a
    validation summary, all written to `outputs/`.

---

## Project Structure

```
Universal_AI_Data_Quality_Agent/
├── app.py                      # Streamlit entry point and pipeline orchestration
├── requirements.txt
├── README.md
├── .env.example
├── config.py                   # pydantic settings, thresholds, logging
│
├── modules/                    # Core analysis engine (no AI required)
│   ├── data_loader.py
│   ├── schema_detector.py
│   ├── missing_analyzer.py
│   ├── duplicate_detector.py
│   ├── datatype_validator.py
│   ├── outlier_detector.py
│   ├── statistics_engine.py
│   ├── text_quality.py
│   ├── pattern_detector.py
│   ├── consistency_checker.py
│   ├── drift_detector.py
│   ├── quality_scorer.py
│   ├── auto_fixer.py
│   └── visualization.py
│
├── ai_engine/                  # Optional Gemini-powered layer
│   ├── gemini_client.py
│   ├── business_rule_engine.py
│   ├── anomaly_explainer.py
│   └── recommendation_engine.py
│
├── validators/                 # Reusable validation primitives
│   ├── regex_rules.py
│   ├── type_rules.py
│   └── semantic_validators.py
│
├── reports/                    # Report generators
│   ├── pdf_report.py
│   ├── excel_report.py
│   └── json_report.py
│
├── tests/                      # pytest suite
│   ├── test_loader.py
│   ├── test_schema.py
│   ├── test_quality.py
│   └── test_outliers.py
│
├── sample_data/                # Example datasets with built-in quality issues
│   ├── employee.csv
│   ├── sales.csv
│   └── ecommerce.json
│
└── outputs/                    # Generated reports and cleaned datasets
```

---

## Installation

Requires **Python 3.11+**.

```bash
# 1. (Recommended) create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt
```

---

## Setup

Gemini is **optional**. To enable the AI features, copy the example environment
file and add your key:

```bash
cp .env.example .env
```

Then edit `.env`:

```
GEMINI_API_KEY=your_actual_key_here
GEMINI_MODEL=gemini-1.5-flash
LOG_LEVEL=INFO
```

Get an API key from Google AI Studio: https://aistudio.google.com/app/apikey

You can also paste the key directly into the sidebar at runtime instead of using
a `.env` file. If no key is provided, every AI section falls back to deterministic
heuristics and the app remains fully functional.

---

## Usage

Launch the dashboard:

```bash
streamlit run app.py
```

Then, in the browser:

1. Use the **sidebar** to upload a dataset (and, optionally, a reference dataset
   for drift analysis), and optionally enter a Gemini API key.
2. Click **Run Analysis**.
3. Explore the results across the five tabs:
   - **Dataset Preview** — head, shape, and inferred schema.
   - **Quality Dashboard** — score cards, missing values, duplicates, outliers.
   - **Visualizations** — missing heatmap, histograms, correlation matrix, box
     plots, and drift charts.
   - **AI Insights** — business rules, recommendations, and the executive summary.
   - **Downloads** — one-click PDF, Excel, JSON, cleaned dataset, and validation
     summary.

To try it immediately, upload one of the files in `sample_data/` — each contains
deliberate quality issues (missing values, duplicates, outliers, inconsistent
casing and units, malformed emails/dates) so every analysis has something to find.

---

## Screenshots

_Placeholders — add your own captures after running the app locally:_

| View | Image |
| --- | --- |
| Quality Dashboard | `docs/screenshot_dashboard.png` |
| Visualizations | `docs/screenshot_visualizations.png` |
| AI Insights | `docs/screenshot_ai_insights.png` |
| Downloads | `docs/screenshot_downloads.png` |

---

## Architecture

The system is organized into four cleanly separated layers:

- **Loading & inference.** `DataLoader` auto-detects the file format and returns a
  pandas DataFrame. `SchemaDetector` infers a type and semantic hint for every
  column. No downstream module assumes any particular column name or domain.
- **Analysis modules.** Each module in `modules/` is a self-contained class that
  takes a DataFrame (and the inferred schema where relevant) and returns a typed,
  JSON-serializable result dataclass exposing `to_dict()`. These run entirely
  offline and require no AI.
- **AI engine.** `ai_engine/` wraps the Gemini API behind `GeminiClient`, which
  handles missing keys, timeouts, retries with exponential backoff, and empty
  responses. Each AI module pairs a Gemini prompt with a deterministic fallback,
  so the application behaves identically (minus the natural-language polish) when
  AI is unavailable.
- **Reporting & UI.** `reports/` renders the aggregated results to PDF (ReportLab),
  Excel (OpenPyXL), and JSON. `app.py` orchestrates the full pipeline, caches
  figures in Streamlit session state, and presents everything through the
  five-tab dashboard.

Cross-cutting concerns — configuration, thresholds, scoring weights, and logging —
are centralized in `config.py` using pydantic, and loaded from environment
variables via `python-dotenv`.

**Design guarantees**

- The original uploaded dataset is never modified; auto-fix always operates on a
  deep copy.
- No domain columns are hardcoded anywhere; all behavior is derived from the data.
- Every result object is JSON-serializable for reporting and downstream use.

---

## Running the Tests

```bash
pytest
```

The suite covers data loading across all supported formats, schema inference for
each data type, outlier detection (Z-score, IQR, and Isolation Forest), and
quality scoring across all five dimensions, including an end-to-end pipeline
integration check.

---

## Troubleshooting

**`ModuleNotFoundError` on launch.**
Ensure the virtual environment is active and `pip install -r requirements.txt`
completed without errors.

**AI Insights show heuristic results only.**
This is expected when no Gemini API key is configured, or when the key is invalid,
rate-limited, or unreachable. Add a valid key in `.env` or the sidebar to enable
AI-generated content. Check the application logs for the specific reason.

**`.xls` files fail to open.**
Legacy `.xls` support depends on `xlrd`, which is included in `requirements.txt`.
If you installed dependencies manually, install it with `pip install xlrd`.

**Excel export fails.**
The Excel report requires `openpyxl` (included in `requirements.txt`).

**Large files are slow.**
Near-duplicate detection is an O(n²) similarity computation and is automatically
capped at a configurable number of rows (see `max_rows_for_heavy_ops` and the
duplicate cap in `config.py`). Increase or decrease these thresholds to trade off
speed against thoroughness.

**Reports are not appearing.**
Generated files are written to the `outputs/` directory, which is created
automatically on first run. Verify the process has write permission to the project
directory.

---

## License

Provided as-is for evaluation and internal use.
