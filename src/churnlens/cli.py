"""CLI for ChurnLens Analytics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .analytics import build_eda_summary, compute_cohort_retention
from .data_gen import generate_saas_dataset
from .modeling import train_and_benchmark
from .report import render_html_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churnlens", description="SaaS Churn & Cohort Retention Analytics Pipeline")
    parser.add_argument("--customers", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    df = generate_saas_dataset(n_customers=args.customers, seed=args.seed)
    csv_path = args.out_dir / "saas_customers_sample.csv"
    df.to_csv(csv_path, index=False)

    eda = build_eda_summary(df)
    cohorts = compute_cohort_retention(df)
    bench = train_and_benchmark(df, seed=args.seed)

    report_html = render_html_report(eda, cohorts, bench)
    report_path = args.out_dir / "churn_executive_report.html"
    report_path.write_text(report_html, encoding="utf-8")

    summary = {"eda": eda, "best_model": bench.best_model_name, "metrics": bench.metrics_table}
    (args.out_dir / "metrics_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nGenerated report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
