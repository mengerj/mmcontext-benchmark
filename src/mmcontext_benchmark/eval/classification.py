"""Classification metrics for direct-prediction models (the "classifier track").

Per the "keep two tracks" decision, direct classifiers (SCSA) do not go through
the embedding-retrieval evaluator (``LabelSimilarity``). Instead their cell-level
predictions are scored here. Crucially, the metric **keys** match those emitted
by ``LabelSimilarity`` (``"LabelSimilarity/accuracy"`` etc.) so the cross-model
collection step fuses both tracks into one table. Metrics that require a
similarity ranking (AUC, top-k, MRR) are reported as ``NaN`` for classifiers.

Ported from ``mmcontext.embed.scsa_utils.compute_metrics`` so the definitions
stay identical to what the paper used.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_classification_metrics(
    true_labels,
    predicted_labels,
    *,
    dataset_name: str,
    model_name: str,
    label: str,
    label_kind: str = "bio",
) -> list[dict]:
    """Compute classification metrics from cell-level predictions.

    Returns one row per metric in the schema consumed by the collection step:
    ``dataset, model, model_name, label, label_kind, metric, value``.
    """
    true_labels = np.asarray(true_labels)
    predicted_labels = np.asarray(predicted_labels)

    unique_labels = np.unique(true_labels)
    n_labels = len(unique_labels)

    accuracy = float(np.mean(true_labels == predicted_labels)) if len(true_labels) else 0.0

    per_class_recall = []
    for lab in unique_labels:
        mask = true_labels == lab
        if mask.sum() > 0:
            per_class_recall.append(float(np.mean(predicted_labels[mask] == lab)))
    balanced_accuracy = float(np.mean(per_class_recall)) if per_class_recall else 0.0

    f1_scores = []
    for lab in unique_labels:
        mask_true = true_labels == lab
        mask_pred = predicted_labels == lab
        tp = np.sum(mask_true & mask_pred)
        fp = np.sum(~mask_true & mask_pred)
        fn = np.sum(mask_true & ~mask_pred)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    random_baseline = 1.0 / n_labels if n_labels > 0 else 0.0
    accuracy_over_random = accuracy / random_baseline if random_baseline > 0 else 0.0

    metrics = {
        "LabelSimilarity/accuracy": accuracy,
        "LabelSimilarity/balanced_accuracy": balanced_accuracy,
        "LabelSimilarity/macro_f1": macro_f1,
        "LabelSimilarity/random_baseline_accuracy": random_baseline,
        "LabelSimilarity/accuracy_over_random": accuracy_over_random,
        "LabelSimilarity/n_labels": float(n_labels),
        # Ranking-based metrics are undefined for a hard classifier.
        "LabelSimilarity/mean_auc": float("nan"),
        "LabelSimilarity/std_auc": float("nan"),
        "LabelSimilarity/topk_accuracy@1": float("nan"),
        "LabelSimilarity/topk_accuracy@3": float("nan"),
        "LabelSimilarity/topk_accuracy@5": float("nan"),
        "LabelSimilarity/mrr": float("nan"),
    }
    return [
        {
            "dataset": dataset_name,
            "model": model_name,
            "model_name": model_name,
            "label": label,
            "label_kind": label_kind,
            "metric": name,
            "value": value,
        }
        for name, value in metrics.items()
    ]


def metrics_from_predictions_table(
    df: pd.DataFrame,
    *,
    dataset_name: str,
    model_name: str,
    label: str,
    true_col: str = "true_labels",
    pred_col: str = "predicted_labels",
) -> list[dict]:
    """Compute metrics from a predictions DataFrame, preferring mapped columns."""
    true = df[f"{true_col}_mapped"] if f"{true_col}_mapped" in df.columns else df[true_col]
    pred = df[f"{pred_col}_mapped"] if f"{pred_col}_mapped" in df.columns else df[pred_col]
    return compute_classification_metrics(
        true, pred, dataset_name=dataset_name, model_name=model_name, label=label
    )
