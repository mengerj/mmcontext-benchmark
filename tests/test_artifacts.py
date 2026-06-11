"""Round-trip tests for the artifact contract (no torch needed)."""

import numpy as np
import pandas as pd
import pytest

ad = pytest.importorskip("anndata")

from mmcontext_benchmark import artifacts as A  # noqa: E402


def _toy_adata(ids, label="celltype"):
    obs = pd.DataFrame({label: ["T" if i % 2 else "B" for i in range(len(ids))]}, index=ids)
    return ad.AnnData(X=np.zeros((len(ids), 3), dtype="float32"), obs=obs)


def test_embed_roundtrip(tmp_path):
    ids = [f"c{i}" for i in range(5)]
    emb = pd.DataFrame({"sample_idx": ids, "embedding": [list(np.arange(4) + i) for i in range(5)]})
    adata = _toy_adata(ids)
    lab = pd.DataFrame({"sample_idx": [0, 1], "embedding": [[1.0, 0, 0, 0], [0, 1.0, 0, 0]]})
    art = A.EmbedArtifacts(
        embeddings=emb, adata=adata, label_embeddings={("bio", "celltype"): (lab, {"B": 0, "T": 1})}
    )
    out = tmp_path / "ds" / "model"
    A.write_embed_artifacts(out, art, fmt="parquet")

    assert A.is_complete(out)
    assert A.has_embeddings(out) and not A.has_predictions(out)
    matrix, df = A.read_embeddings(out)
    assert matrix.shape == (5, 4)
    le = A.read_label_embeddings(out, "bio", "celltype")
    assert le is not None and le[0].shape == (2, 4) and le[1] == {"B": 0, "T": 1}
    meta = A.read_meta(out)
    assert meta["rows"] == "5"


def test_prediction_roundtrip(tmp_path):
    ids = [f"c{i}" for i in range(4)]
    preds = pd.DataFrame(
        {"sample_idx": ids, "true_labels": ["B", "T", "B", "T"], "predicted_labels": ["B", "B", "B", "T"]}
    )
    art = A.PredictionArtifacts(predictions={"celltype": preds}, adata=_toy_adata(ids))
    out = tmp_path / "ds" / "scsa"
    A.write_prediction_artifacts(out, art)

    assert A.is_complete(out)
    assert A.has_predictions(out) and not A.has_embeddings(out)
    got = A.read_predictions(out, "celltype")
    assert list(got["predicted_labels"]) == ["B", "B", "B", "T"]


def test_model_dir_name():
    assert A.model_dir_name("jo-mengr/foo") == "foo"
    assert A.model_dir_name("foo", text_only=True) == "foo_text_only"
