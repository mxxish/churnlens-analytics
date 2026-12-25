"""Leak-free scikit-learn churn modeling benchmark and risk scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES = [
    "tenure_months",
    "mrr_usd",
    "weekly_active_days",
    "seats_used_ratio",
    "support_tickets_90d",
    "payment_failures_90d",
    "nps_score",
    "days_since_login",
    "api_calls_30d",
]
CATEGORICAL_FEATURES = ["plan", "region", "billing_cycle"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


@dataclass
class ModelBenchmarkResult:
    best_model_name: str
    metrics_table: list[dict[str, Any]]
    feature_importances: list[dict[str, Any]]
    top_risk_accounts: list[dict[str, Any]]


def _build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def train_and_benchmark(df: pd.DataFrame, seed: int = 42, cv_folds: int = 5) -> ModelBenchmarkResult:
    X = df[ALL_FEATURES].copy()
    y = df["churned"].astype(int).to_numpy()
    ids = df["customer_id"].to_numpy()
    mrr = df["mrr_usd"].to_numpy()

    X_train, X_test, y_train, y_test, id_train, id_test, mrr_train, mrr_test = train_test_split(
        X, y, ids, mrr, test_size=0.25, stratify=y, random_state=seed
    )

    candidates = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=seed),
        "RandomForest": RandomForestClassifier(n_estimators=180, max_depth=8, random_state=seed, n_jobs=1),
        "GradientBoosting": GradientBoostingClassifier(n_estimators=120, learning_rate=0.06, max_depth=3, random_state=seed),
    }

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    metrics_table: list[dict[str, Any]] = []
    fitted: dict[str, Pipeline] = {}

    for name, est in candidates.items():
        pipe = Pipeline([("prep", _build_preprocessor()), ("model", est)])
        cv_auc = float(cross_val_score(pipe, X_train, y_train, cv=skf, scoring="roc_auc").mean())
        pipe.fit(X_train, y_train)
        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        metrics_table.append(
            {
                "model": name,
                "cv_roc_auc": round(cv_auc, 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, probs)), 4),
                "test_f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
            }
        )
        fitted[name] = pipe

    metrics_table.sort(key=lambda r: r["test_roc_auc"], reverse=True)
    best_name = metrics_table[0]["model"]
    best_pipe = fitted[best_name]

    perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=6, random_state=seed, scoring="roc_auc")
    importances = sorted(
        [
            {"feature": feat, "importance": round(float(imp), 4)}
            for feat, imp in zip(ALL_FEATURES, perm.importances_mean)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    test_probs = best_pipe.predict_proba(X_test)[:, 1]
    risk_order = np.argsort(test_probs)[::-1][:10]
    top_risk = []
    for idx in risk_order:
        row = X_test.iloc[idx]
        reasons: list[str] = []
        if row["payment_failures_90d"] >= 1:
            reasons.append(f"{int(row['payment_failures_90d'])} payment failure(s)")
        if row["days_since_login"] >= 12:
            reasons.append(f"inactive {row['days_since_login']}d")
        if row["support_tickets_90d"] >= 3:
            reasons.append(f"{int(row['support_tickets_90d'])} support tickets")
        if row["nps_score"] <= 5:
            reasons.append(f"low NPS ({row['nps_score']})")
        if row["billing_cycle"] == "monthly":
            reasons.append("monthly billing")
        top_risk.append(
            {
                "customer_id": str(id_test[idx]),
                "plan": str(row["plan"]),
                "mrr_usd": round(float(mrr_test[idx]), 2),
                "churn_prob": round(float(test_probs[idx]), 3),
                "actual": int(y_test[idx]),
                "drivers": reasons or ["combined usage dip"],
            }
        )

    return ModelBenchmarkResult(
        best_model_name=best_name,
        metrics_table=metrics_table,
        feature_importances=importances,
        top_risk_accounts=top_risk,
    )
