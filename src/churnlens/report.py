"""Self-contained interactive HTML executive report renderer with inline SVG charts."""

from __future__ import annotations

import html
from typing import Any

import pandas as pd

from .modeling import ModelBenchmarkResult


def _svg_importance_bars(importances: list[dict[str, Any]]) -> str:
    top = importances[:8]
    max_val = max((max(0.0, float(item["importance"])) for item in top), default=0.01) or 0.01
    row_h = 28
    height = len(top) * row_h + 24
    bars = []
    for i, item in enumerate(top):
        val = max(0.0, float(item["importance"]))
        w = int((val / max_val) * 320)
        y = 12 + i * row_h
        bars.append(
            f'<text x="0" y="{y + 16}" fill="#cbd5e1" font-size="12" font-family="system-ui">{html.escape(item["feature"])}</text>'
            f'<rect x="170" y="{y + 4}" width="{w}" height="16" rx="4" fill="#38bdf8" />'
            f'<text x="{178 + w}" y="{y + 16}" fill="#94a3b8" font-size="11" font-family="system-ui">{val:.4f}</text>'
        )
    return f'<svg width="100%" viewBox="0 0 560 {height}" role="img" aria-label="Feature Importance Chart">{"".join(bars)}</svg>'


def render_html_report(eda: dict[str, Any], cohorts: pd.DataFrame, bench: ModelBenchmarkResult) -> str:
    model_rows = "".join(
        f"<tr><td><strong>{html.escape(m['model'])}</strong></td><td>{m['cv_roc_auc']:.4f}</td>"
        f"<td>{m['test_roc_auc']:.4f}</td><td>{m['test_pr_auc']:.4f}</td>"
        f"<td>{m['test_f1']:.4f}</td><td>{m['brier_score']:.4f}</td></tr>"
        for m in bench.metrics_table
    )
    risk_rows = "".join(
        f"<tr><td>{html.escape(r['customer_id'])}</td><td>{html.escape(r['plan'])}</td>"
        f"<td>${r['mrr_usd']:.2f}</td><td>{r['churn_prob'] * 100:.1f}%</td>"
        f"<td>{html.escape(', '.join(r['drivers']))}</td></tr>"
        for r in bench.top_risk_accounts
    )
    cohort_rows = []
    for _, row in cohorts.iterrows():
        cells = [f"<td>{html.escape(str(row['cohort_month']))}</td>", f"<td>{int(row['size'])}</td>"]
        for col in ("m1", "m3", "m6", "m9", "m12"):
            v = row[col]
            if pd.isna(v):
                cells.append("<td style='color:#64748b'>—</td>")
            else:
                alpha = max(0.12, min(0.7, (float(v) - 40) / 80))
                cells.append(f"<td style='background:rgba(52,211,153,{alpha:.2f})'>{float(v):.1f}%</td>")
        cohort_rows.append(f"<tr>{''.join(cells)}</tr>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>ChurnLens Executive Analytics Report</title>
  <style>
    body {{ margin:0; font-family:system-ui,-apple-system,sans-serif; background:#0b1120; color:#e2e8f0; padding:28px; }}
    .wrap {{ max-width:1060px; margin:0 auto; display:grid; gap:20px; }}
    .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; }}
    .card {{ background:#111a2e; border:1px solid #243354; border-radius:12px; padding:18px; }}
    .kpi-v {{ font-size:1.6rem; font-weight:800; color:#38bdf8; margin-top:4px; }}
    table {{ width:100%; border-collapse:collapse; font-size:0.86rem; }}
    th, td {{ text-align:left; padding:8px; border-bottom:1px solid #1e2d4a; }}
    th {{ color:#94a3b8; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div><h1 style="margin:0">ChurnLens Analytics Report</h1><p style="color:#94a3b8;margin:4px 0 0">Best Model: <strong>{html.escape(bench.best_model_name)}</strong></p></div>
    <div class="kpis">
      <div class="card"><div>Accounts Analyzed</div><div class="kpi-v">{eda['row_count']}</div></div>
      <div class="card"><div>Churn Rate</div><div class="kpi-v">{eda['churn_rate'] * 100:.1f}%</div></div>
      <div class="card"><div>Total MRR</div><div class="kpi-v">${eda['total_mrr_usd']:,.0f}</div></div>
      <div class="card"><div>Churned MRR</div><div class="kpi-v">${eda['churned_mrr_usd']:,.0f}</div></div>
    </div>
    <div class="card"><h2>Model Benchmark (Stratified 5-Fold CV + Holdout Test)</h2>
      <table><thead><tr><th>Model</th><th>CV ROC-AUC</th><th>Test ROC-AUC</th><th>PR-AUC</th><th>F1</th><th>Brier</th></tr></thead><tbody>{model_rows}</tbody></table>
    </div>
    <div class="card"><h2>Permutation Feature Importance ({html.escape(bench.best_model_name)})</h2>{_svg_importance_bars(bench.feature_importances)}</div>
    <div class="card"><h2>Cohort Retention Heatmap (%)</h2>
      <table><thead><tr><th>Cohort</th><th>Size</th><th>M1</th><th>M3</th><th>M6</th><th>M9</th><th>M12</th></tr></thead><tbody>{''.join(cohort_rows)}</tbody></table>
    </div>
    <div class="card"><h2>Top 10 High-Risk Accounts</h2>
      <table><thead><tr><th>Customer</th><th>Plan</th><th>MRR</th><th>Churn Prob</th><th>Key Drivers</th></tr></thead><tbody>{risk_rows}</tbody></table>
    </div>
  </div>
</body>
</html>"""
