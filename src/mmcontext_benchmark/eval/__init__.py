"""Two-track comparative evaluation (embedders + direct classifiers)."""

from mmcontext_benchmark.eval.classification import (
    compute_classification_metrics,
    metrics_from_predictions_table,
)
from mmcontext_benchmark.eval.pipeline import evaluate_one, run_eval

__all__ = [
    "run_eval",
    "evaluate_one",
    "compute_classification_metrics",
    "metrics_from_predictions_table",
]
