# ChurnLens Analytics

End-to-end **SaaS Customer Churn Prediction & Cohort Retention Analytics Pipeline** featuring leak-free scikit-learn modeling, multi-model cross-validation, permutation feature importance, local risk-driver explanations, and self-contained HTML executive reports with embedded SVG charts.

## Pipeline Architecture

```mermaid
flowchart LR
    Gen["Synthetic SaaS Telemetry (2,000 rows)"] --> EDA["EDA & Cohort Retention Matrix"]
    Gen --> Split["Stratified Train/Test Split"]
    Split --> Pipe["ColumnTransformer + 3 ML Models"]
    Pipe --> Eval["ROC-AUC / PR-AUC / F1 / Brier"]
    Eval --> Report["Self-Contained HTML Report + SVG Charts"]
```

## Quick Start

```bash
python -m venv .venv
pip install -e ".[dev]"
churnlens --customers 2000 --seed 42 --out-dir reports
```

## Testing

```bash
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
