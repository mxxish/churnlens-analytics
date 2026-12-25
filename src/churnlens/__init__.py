"""ChurnLens Analytics: Customer churn modeling, cohort retention & executive reports."""

from .data_gen import generate_saas_dataset
from .analytics import build_eda_summary, compute_cohort_retention
from .modeling import train_and_benchmark, ModelBenchmarkResult
from .report import render_html_report

__version__ = "1.0.0"

__all__ = [
    "generate_saas_dataset",
    "build_eda_summary",
    "compute_cohort_retention",
    "train_and_benchmark",
    "ModelBenchmarkResult",
    "render_html_report",
]
