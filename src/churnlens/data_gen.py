"""Deterministic synthetic B2B SaaS telemetry dataset generator."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_saas_dataset(n_customers: int = 2000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic SaaS subscription telemetry with non-trivial churn signal."""
    if n_customers < 100:
        raise ValueError("n_customers must be >= 100.")

    rng = np.random.default_rng(seed)
    plans = rng.choice(["starter", "growth", "enterprise"], size=n_customers, p=[0.48, 0.36, 0.16])
    regions = rng.choice(["us-east", "us-west", "eu-central", "apac"], size=n_customers, p=[0.35, 0.25, 0.25, 0.15])
    billing_cycle = rng.choice(["monthly", "annual"], size=n_customers, p=[0.62, 0.38])
    cohort_offset = rng.integers(0, 12, size=n_customers)
    cohort_month = pd.to_datetime("2025-01-01") + pd.to_timedelta(cohort_offset * 30, unit="D")
    cohort_label = cohort_month.strftime("%Y-%m")

    plan_mrr_base = np.where(plans == "starter", 49.0, np.where(plans == "growth", 199.0, 899.0))
    mrr = np.round(plan_mrr_base * rng.uniform(0.85, 1.35, size=n_customers), 2)
    tenure_months = np.clip(rng.gamma(shape=2.6, scale=4.5, size=n_customers).astype(int) + 1, 1, 48)
    weekly_active_days = np.clip(rng.normal(loc=4.2, scale=1.8, size=n_customers), 0.1, 7.0).round(2)
    seats_used_ratio = np.clip(rng.beta(a=2.5, b=2.0, size=n_customers), 0.05, 1.0).round(3)
    support_tickets_90d = rng.poisson(lam=np.where(plans == "enterprise", 2.8, 1.6), size=n_customers)
    payment_failures_90d = rng.poisson(lam=np.where(billing_cycle == "monthly", 0.45, 0.1), size=n_customers)
    nps_score = np.clip(rng.normal(loc=6.8, scale=2.2, size=n_customers), 0, 10).round(1)
    days_since_login = np.clip(rng.exponential(scale=7.5, size=n_customers), 0, 90).round(1)
    api_calls_30d = np.clip(rng.lognormal(mean=np.where(plans == "enterprise", 10.0, 7.5), sigma=0.9, size=n_customers), 10, 500_000).astype(int)

    # Underlying churn log-odds model calibrated for realistic ~22-28% annual cohort churn
    logit = (
        2.35
        + 0.72 * (billing_cycle == "monthly")
        + 0.48 * (plans == "starter")
        - 0.65 * (plans == "enterprise")
        + 0.75 * payment_failures_90d
        + 0.42 * support_tickets_90d
        + 0.08 * days_since_login
        - 0.38 * weekly_active_days
        - 1.45 * seats_used_ratio
        - 0.30 * nps_score
        - 0.045 * np.minimum(tenure_months, 24)
        + rng.normal(0.0, 0.45, size=n_customers)
    )
    prob = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.uniform(0.0, 1.0, size=n_customers) < prob).astype(int)

    return pd.DataFrame(
        {
            "customer_id": [f"CUST-{i + 1:05d}" for i in range(n_customers)],
            "cohort_month": cohort_label,
            "plan": plans,
            "region": regions,
            "billing_cycle": billing_cycle,
            "tenure_months": tenure_months,
            "mrr_usd": mrr,
            "weekly_active_days": weekly_active_days,
            "seats_used_ratio": seats_used_ratio,
            "support_tickets_90d": support_tickets_90d,
            "payment_failures_90d": payment_failures_90d,
            "nps_score": nps_score,
            "days_since_login": days_since_login,
            "api_calls_30d": api_calls_30d,
            "churned": churned,
        }
    )
