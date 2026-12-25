from churnlens.analytics import build_eda_summary, compute_cohort_retention
from churnlens.data_gen import generate_saas_dataset
from churnlens.modeling import train_and_benchmark
from churnlens.report import render_html_report


def test_dataset_reproducibility():
    d1 = generate_saas_dataset(n_customers=300, seed=7)
    d2 = generate_saas_dataset(n_customers=300, seed=7)
    assert d1.equals(d2)
    assert 0.05 < d1["churned"].mean() < 0.85


def test_pipeline_metrics_and_report():
    df = generate_saas_dataset(n_customers=500, seed=42)
    eda = build_eda_summary(df)
    cohorts = compute_cohort_retention(df)
    assert eda["row_count"] == 500
    assert len(cohorts) > 0

    bench = train_and_benchmark(df, seed=42, cv_folds=3)
    assert len(bench.metrics_table) == 3
    best_auc = bench.metrics_table[0]["test_roc_auc"]
    assert best_auc > 0.72
    assert len(bench.top_risk_accounts) == 10

    html = render_html_report(eda, cohorts, bench)
    assert "ChurnLens Analytics Report" in html
    assert "<svg" in html
