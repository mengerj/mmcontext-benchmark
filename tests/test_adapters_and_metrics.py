"""Tests for adapter resolution, classification metrics, and collection.

These avoid heavy deps (no torch): they exercise the registry's dispatch logic,
the spec parsing, the shared classification metrics, and the metric-collection
helpers.
"""

import numpy as np
import pandas as pd

from mmcontext_benchmark.adapters.base import DatasetSpec, ModelSpec
from mmcontext_benchmark.adapters.registry import available_kinds, resolve_kind
from mmcontext_benchmark.collect.metrics import base_model_name, group_repetitions, to_wide_table
from mmcontext_benchmark.eval.classification import compute_classification_metrics


def test_kind_dispatch_defaults_to_mmcontext():
    m = ModelSpec.from_cfg({"source": "jo-mengr/x", "name": "x", "layer_key": "X_pca"})
    assert resolve_kind(m) == "mmcontext"


def test_kind_dispatch_explicit_external():
    assert resolve_kind(ModelSpec.from_cfg({"source": "scsa", "name": "scsa", "kind": "scsa"})) == "scsa"
    assert "scsa" in available_kinds() and "cellwhisperer" in available_kinds()


def test_dataset_spec_parsing():
    d = DatasetSpec.from_cfg(
        {"name": "ds", "source": "s", "bio_label_list": ["celltype"], "batch_label_list": None}
    )
    assert d.bio_label_list == ["celltype"]
    assert d.batch_label_list == []
    assert d.index_col == "sample_idx"


def test_classification_metrics_keys_match_labelsimilarity():
    rows = compute_classification_metrics(
        ["B", "T", "B", "T"], ["B", "B", "B", "T"], dataset_name="ds", model_name="scsa", label="celltype"
    )
    keyed = {r["metric"]: r["value"] for r in rows}
    assert keyed["LabelSimilarity/accuracy"] == 0.75
    # ranking metrics are NaN for a hard classifier
    assert np.isnan(keyed["LabelSimilarity/mean_auc"])
    assert keyed["LabelSimilarity/random_baseline_accuracy"] == 0.5


def test_group_repetitions_and_wide_table():
    df = pd.DataFrame(
        [
            {"dataset": "d", "model": "a_v1", "model_name": "a_v1", "label": "celltype", "label_kind": "bio", "metric": "LabelSimilarity/accuracy", "value": 0.8},
            {"dataset": "d", "model": "a_v2", "model_name": "a_v2", "label": "celltype", "label_kind": "bio", "metric": "LabelSimilarity/accuracy", "value": 0.6},
            {"dataset": "d", "model": "scsa", "model_name": "scsa", "label": "celltype", "label_kind": "bio", "metric": "LabelSimilarity/accuracy", "value": 0.5},
        ]
    )
    assert base_model_name("a_v2") == "a"
    grouped = group_repetitions(df)
    a_row = grouped[grouped["model_name"] == "a"].iloc[0]
    assert abs(a_row["value"] - 0.7) < 1e-9
    wide = to_wide_table(grouped, metrics=["LabelSimilarity/accuracy"])
    assert set(wide.index) == {"a", "scsa"}
