"""Eval-layer dispatch tests that don't need torch/mmcontext.

Covers the classifier track end-to-end (predictions -> metrics) and the calmate
review gate (pending review -> metrics skipped).
"""

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")

from mmcontext_benchmark import artifacts as A  # noqa: E402
from mmcontext_benchmark.adapters.base import DatasetSpec, ModelSpec  # noqa: E402
from mmcontext_benchmark.eval.pipeline import evaluate_one  # noqa: E402


def _write_scsa_artifacts(root, dataset, *, harmonize_status="ok", mapped=True):
    ids = [f"c{i}" for i in range(6)]
    obs = pd.DataFrame({"celltype": ["B", "T", "B", "T", "B", "T"]}, index=ids)
    adata = ad.AnnData(X=np.zeros((6, 3), dtype="float32"), obs=obs)
    preds = pd.DataFrame(
        {
            "sample_idx": ids,
            "true_labels": ["B", "T", "B", "T", "B", "T"],
            "predicted_labels": ["B", "B", "B", "T", "B", "T"],
        }
    )
    if mapped:
        preds["true_labels_mapped"] = preds["true_labels"]
        preds["predicted_labels_mapped"] = preds["predicted_labels"]
    art = A.PredictionArtifacts(
        predictions={"celltype": preds}, adata=adata, meta={"harmonize_status": harmonize_status}
    )
    out = A.artifact_dir(root, dataset.name, "scsa")
    A.write_prediction_artifacts(out, art)


def test_classifier_track_scores_predictions(tmp_path):
    dataset = DatasetSpec.from_cfg({"name": "ds", "source": "s", "bio_label_list": ["celltype"]})
    model = ModelSpec.from_cfg({"source": "scsa", "name": "scsa", "kind": "scsa"})
    _write_scsa_artifacts(tmp_path, dataset, harmonize_status="ok")

    rows = evaluate_one(dataset, model, input_root=tmp_path)
    keyed = {r["metric"]: r["value"] for r in rows}
    assert keyed["LabelSimilarity/accuracy"] == pytest.approx(5 / 6)


def test_classifier_skipped_when_review_pending(tmp_path):
    dataset = DatasetSpec.from_cfg({"name": "ds", "source": "s", "bio_label_list": ["celltype"]})
    model = ModelSpec.from_cfg({"source": "scsa", "name": "scsa", "kind": "scsa"})
    _write_scsa_artifacts(tmp_path, dataset, harmonize_status="needs_review", mapped=False)

    rows = evaluate_one(dataset, model, input_root=tmp_path)
    assert rows == []
