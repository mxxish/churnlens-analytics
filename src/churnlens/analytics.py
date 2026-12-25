"""EDA summary statistics and cohort retention matrix."""

from __future__ import annotations

from typing import Any

import pandas as pd


def build_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    churn_rate = float(df["churned"].mean())
    mrr_total = float(df["mrr_usd"].sum())
    mrr_at_risk = float(df.loc[df["churned"] == 1, "mrr_usd"].sum())
    by_plan = (
        df.groupby("plan", as_index=False)
        .agg(customers=("customer_id", "count"), churn_rate=("churned", "mean"), avg_mrr=("mrr_usd", "mean"))
        .sort_values("churn_rate", ascending=False)
        .to_dict(orient="records")
    )
    by_billing = (
        df.groupby("billing_cycle", as_index=False)
        .agg(customers=("customer_id", "count"), churn_rate=("churned", "mean"))
        .to_dict(orient="records")
    )
    return {
        "row_count": int(len(df)),
        "churn_rate": round(churn_rate, 4),
        "total_mrr_usd": round(mrr_total, 2),
        "churned_mrr_usd": round(mrr_at_risk, 2),
        "by_plan": [{**r, "churn_rate": round(float(r["churn_rate"]), 4), "avg_mrr": round(float(r["avg_mrr"]), 2)} for r in by_plan],
        "by_billing": [{**r, "churn_rate": round(float(r["churn_rate"]), 4)} for r in by_billing],
    }


def compute_cohort_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Compute retained share per signup cohort bucket across tenure horizons."""
    horizons = [1, 3, 6, 9, 12]
    rows: list[dict[str, Any]] = []
    for cohort, group in sorted(df.groupby("cohort_month")):
        entry: dict[str, Any] = {"cohort_month": cohort, "size": int(len(group))}
        for h in horizons:
            eligible = group["tenure_months"] >= h
            if eligible.sum() == 0:
                entry[f"m{h}"] = None
            else:
                retained = 1.0 - float(group.loc[eligible, "churned"].mean())
                entry[f"m{h}"] = round(retained * 100.0, 1)
        rows.append(entry)
    return pd.DataFrame(rows)
