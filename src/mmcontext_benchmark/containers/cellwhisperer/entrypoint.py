#!/usr/bin/env python
"""In-container entrypoint for CellWhisperer.

Runs *inside* the CellWhisperer image (which provides the cellwhisperer package,
its checkpoint, and its pinned torch/geneformer stack). Reads an input AnnData +
spec from the bind-mounted work dir and writes embeddings, label embeddings and
``logit_scale.json`` following the benchmark artifact contract.

This replaces the legacy ``cellwhisperer_utils.create_cellwhisperer_embeddings_venv``
subprocess-into-a-venv indirection: the container *is* the environment.

The CellWhisperer model API differs across releases, so the two calls that touch
the model — :func:`embed_cells` and :func:`embed_texts` — are isolated below and
are the only places to adjust when pinning a specific CellWhisperer commit in the
image. Everything else is plumbing around the fixed artifact contract.

Image conventions (override via env):
    CW_CHECKPOINT   path to the joint-embedding checkpoint (.ckpt)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("cellwhisperer-entrypoint")

CHECKPOINT = os.getenv("CW_CHECKPOINT", "/opt/cellwhisperer/cellwhisperer_jointemb_v1.ckpt")


def load_model():
    """Load the CellWhisperer joint-embedding model from the image checkpoint.

    Returns ``(model, logit_scale)`` where ``logit_scale = exp(temperature)``.
    Adjust the import to match the CellWhisperer version pinned in the image.
    """
    import torch

    # The exact import path is version-specific; pin it in the Dockerfile.
    from cellwhisperer.jointemb.model import CellWhispererModel  # type: ignore

    model = CellWhispererModel.load_from_checkpoint(CHECKPOINT, map_location="cpu")
    model.eval()

    logit_scale = None
    try:
        ckpt = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        for k, v in state.items():
            if "discriminator.temperature" in k:
                logit_scale = float(torch.exp(v).item())
                break
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not extract logit_scale: %s", exc)
    return model, logit_scale


def embed_cells(model, adata: ad.AnnData, batch_size: int) -> np.ndarray:
    """Return ``(n_cells, D)`` transcriptome embeddings. Version-specific."""
    return np.asarray(model.embed_transcriptomes(adata, batch_size=batch_size))  # type: ignore[attr-defined]


def embed_texts(model, texts: list[str], batch_size: int) -> np.ndarray:
    """Return ``(n_texts, D)`` text embeddings. Version-specific."""
    return np.asarray(model.embed_texts(texts, batch_size=batch_size))  # type: ignore[attr-defined]


def _write_table(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path, index=False, compression="zstd")
    except Exception:
        df.to_parquet(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text())
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    batch_size = int(spec.get("batch_size", 64))
    index_col = spec.get("index_col", "sample_idx")  # noqa: F841 (obs index is authoritative)

    adata = ad.read_h5ad(args.input)
    model, logit_scale = load_model()

    # 1) Cell embeddings.
    cell_emb = embed_cells(model, adata, batch_size)
    emb_df = pd.DataFrame.from_dict(
        {"sample_idx": list(adata.obs.index), "embedding": [r.tolist() for r in cell_emb]}
    )
    _write_table(emb_df, out / "embeddings.parquet")
    logger.info("Wrote embeddings.parquet (%d cells)", len(emb_df))

    # 2) Label embeddings per bio/batch label.
    for kind, cols in (("bio", spec.get("bio_label_list", [])), ("batch", spec.get("batch_label_list", []))):
        prefix = "bio_label_embeddings" if kind == "bio" else "batch_label_embeddings"
        for col in cols or []:
            if col not in adata.obs.columns:
                continue
            labels = adata.obs[col].astype(str).unique().tolist()
            mapping = {lab: i for i, lab in enumerate(labels)}
            lab_emb = embed_texts(model, labels, batch_size)
            lab_df = pd.DataFrame.from_dict(
                {"sample_idx": list(range(len(labels))), "embedding": [r.tolist() for r in lab_emb]}
            )
            _write_table(lab_df, out / f"{prefix}_{col}.parquet")
            (out / f"{prefix}_{col}_mapping.json").write_text(json.dumps(mapping, indent=2))

    # 3) logit_scale for the eval layer's dot+softmax scoring.
    if logit_scale is not None:
        (out / "logit_scale.json").write_text(json.dumps({"logit_scale": logit_scale}))
        logger.info("Wrote logit_scale=%s", logit_scale)


if __name__ == "__main__":
    main()
