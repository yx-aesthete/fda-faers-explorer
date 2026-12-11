# FAERS Data Quality and Safety Signal Detection

A proof of concept that checks the quality of adverse drug event reports and looks for possible safety signals, using the public FDA Adverse Event Reporting System (FAERS) data.

Personal proof of concept, January 2026, built on the FAERS quarterly files for Q3 2025.

## What it does

An interactive Streamlit dashboard with four sections:

1. **Overview.** Key numbers, reporting trend over time, reporter countries, patient age and sex, serious outcomes.
2. **Data quality.** Completeness of critical fields (case id, dates, age, sex, country, report type), missing-data patterns, days with unusual report volume, and a quality score for individual case reports.
3. **Safety signals.** Disproportionality analysis with the Proportional Reporting Ratio (PRR) and a chi-square test for drug and reaction pairs, plus analysis of serious outcomes and the most reported drugs.
4. **About.** Method notes and a sketch of how the pipeline would run in production.

Two command-line scripts run the same analyses without the UI and print a report.

## How it works

- `data_loader.py` downloads the FAERS ASCII export for 2025 Q3 from the FDA site (about 73 MB) on first run and unpacks it into `data/`. Data files are not committed.
- The `$`-separated DEMO, DRUG, REAC and OUTC tables are read with pandas; the dashboard samples 50,000 cases to stay responsive.
- **Anomalies:** daily report counts are scored with a z-score; days beyond ±3 standard deviations are flagged.
- **Signals:** for each drug and reaction pair the PRR is computed from a 2×2 contingency table together with chi-square. The dashboard uses relaxed exploratory thresholds (PRR ≥ 1.3, χ² ≥ 1.5, at least 2 cases) and says so on screen; the CLI uses the common screening thresholds (PRR ≥ 2, χ² ≥ 4, at least 3 cases).
- **Risk model (CLI):** a scikit-learn random forest predicts a serious outcome from simple case features (age bands, sex, reporter type) and reports ROC AUC.

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, Plotly, Matplotlib, Streamlit.

## Run it locally

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

streamlit run app.py        # http://localhost:8501, downloads the data on first run
```

Command-line reports (after the data has been downloaded once):

```bash
python src/demo_data_quality.py
python src/demo_signal_detection.py
```

## Project structure

```
app.py                       Streamlit dashboard
data_loader.py               FAERS download and unpacking
src/demo_data_quality.py     data quality report (CLI)
src/demo_signal_detection.py signal detection and risk model (CLI)
```

## Status

Proof of concept on public data, not maintained. Results are exploratory and are not a medical or regulatory assessment.

---

More of my work: [madejski.ai](https://madejski.ai)
