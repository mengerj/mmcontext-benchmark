"""The standard benchmark artifact contract.

Every model adapter — whether it embeds cells (mmcontext, CellWhisperer) or
predicts labels directly (SCSA) — writes its results into one
per-``(dataset, model)`` directory using a *single* on-disk layout. The eval
layer reads exclusively from this layout, which is what lets old-approach
mmcontext models, new-approach mmcontext models, and external competitors be
compared on equal footing.

Directory layout (``<root>/<dataset>/<model_dir>/``)::

    embeddings.parquet                       # cell embeddings: [sample_idx, embedding]
    subset.h5ad                              # AnnData subset with obs label columns
    bio_label_embeddings_<label>.parquet     # one per bio label column (embedders)
    bio_label_embeddings_<label>_mapping.json
    batch_label_embeddings_<label>.parquet   # one per batch label column (embedders)
    batch_label_embeddings_<label>_mapping.json
    predictions_<label>.parquet              # classifiers (SCSA): [sample_idx, true, pred]
    meta.yaml                                # provenance: model, dataset, kind, rows, ...

Embedders populate ``embeddings.parquet`` + ``*_label_embeddings_*``.
Direct classifiers populate ``predictions_<label>.parquet`` instead. Both write
``subset.h5ad`` and ``meta.yaml``. The eval layer dispatches on which files are
present (see :mod:`mmcontext_benchmark.eval.pipeline`).

This module is the *only* place that knows these file names. Adapters and eval
call into it so the contract stays in one spot.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    import anndata as ad

logger = logging.getLogger(__name__)

EMBEDDINGS_STEM = "embeddings"
SUBSET_NAME = "subset.h5ad"
META_NAME = "meta.yaml"
BIO_LABEL_PREFIX = "bio_label_embeddings"
BATCH_LABEL_PREFIX = "batch_label_embeddings"
PREDICTIONS_PREFIX = "predictions"

LabelKindStr = Literal["bio", "batch"]


def model_dir_name(model_name: str, *, text_only: bool = False) -> str:
    """Return the on-disk directory name for a model.

    Mirrors the legacy convention: ``"/"`` in the name is flattened to ``"_"``
    and a ``_text_only`` suffix is appended when the model is run in text-only
    mode (so the same checkpoint can appear twice in one comparison).
    """
    name = Path(model_name).name.replace("/", "_")
    if text_only:
        name = f"{name}_text_only"
    return name


def artifact_dir(root: str | Path, dataset_name: str, model_dir: str) -> Path:
    """Resolve ``<root>/<dataset>/<model_dir>``."""
    return Path(root) / dataset_name / model_dir


# ---------------------------------------------------------------------------
# Result containers handed from adapters to the writer
# ---------------------------------------------------------------------------
@dataclass
class EmbedArtifacts:
    """In-memory results from an *embedder* adapter, ready to persist.

    Parameters
    ----------
    embeddings : pandas.DataFrame
        Columns ``["sample_idx", "embedding"]`` where ``embedding`` is a
        list/array of floats per row.
    adata : anndata.AnnData
        Subset AnnData carrying the obs label columns used downstream.
    label_embeddings : dict
        Maps ``(kind, label_col) -> (DataFrame, mapping)`` where ``DataFrame``
        has columns ``["sample_idx", "embedding"]`` (one row per unique label)
        and ``mapping`` is ``{label_str: row_index}``. May be empty.
    meta : dict
        Extra provenance written into ``meta.yaml`` (e.g. ``logit_scale``).
    """

    embeddings: pd.DataFrame
    adata: ad.AnnData
    label_embeddings: dict[tuple[LabelKindStr, str], tuple[pd.DataFrame, dict[str, int]]] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class PredictionArtifacts:
    """In-memory results from a *direct classifier* adapter (e.g. SCSA).

    Parameters
    ----------
    predictions : dict
        Maps ``label_col -> DataFrame`` with at least columns
        ``["sample_idx", "true_label", "predicted_label"]``. Extra columns
        (e.g. harmonised labels) are preserved.
    adata : anndata.AnnData
        Subset AnnData carrying the obs label columns.
    meta : dict
        Extra provenance written into ``meta.yaml``.
    """

    predictions: dict[str, pd.DataFrame]
    adata: ad.AnnData
    meta: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def _save_table(df: pd.DataFrame, stem: Path, fmt: str) -> Path:
    """Write *df* to ``stem.<fmt>`` (parquet/csv), creating parent dirs."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "parquet":
        out = stem.with_suffix(".parquet")
        try:
            df.to_parquet(out, index=False, compression="zstd")
        except Exception:  # pragma: no cover - compression fallback
            df.to_parquet(out, index=False)
    elif fmt == "csv":
        out = stem.with_suffix(".csv")
        df.to_csv(out, index=False)
    else:
        raise ValueError(f"Unsupported format '{fmt}'")
    return out


def write_meta(out_dir: Path, meta: dict[str, Any]) -> None:
    """Write ``meta.yaml`` (plain key: value lines, no yaml dep required)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"{k}: {v}" for k, v in meta.items()]
    (out_dir / META_NAME).write_text("\n".join(lines) + "\n")


def write_embed_artifacts(
    out_dir: str | Path,
    artifacts: EmbedArtifacts,
    *,
    fmt: str = "parquet",
) -> None:
    """Persist :class:`EmbedArtifacts` into the standard layout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    _save_table(artifacts.embeddings, out_dir / EMBEDDINGS_STEM, fmt)
    artifacts.adata.write_h5ad(out_dir / SUBSET_NAME)

    for (kind, label_col), (df, mapping) in artifacts.label_embeddings.items():
        prefix = BIO_LABEL_PREFIX if kind == "bio" else BATCH_LABEL_PREFIX
        _save_table(df, out_dir / f"{prefix}_{label_col}", fmt)
        (out_dir / f"{prefix}_{label_col}_mapping.json").write_text(json.dumps(mapping, indent=2))

    meta = {"rows": len(artifacts.embeddings), **artifacts.meta}
    write_meta(out_dir, meta)
    logger.info("Wrote embed artifacts → %s", out_dir)


def write_prediction_artifacts(
    out_dir: str | Path,
    artifacts: PredictionArtifacts,
    *,
    fmt: str = "parquet",
) -> None:
    """Persist :class:`PredictionArtifacts` into the standard layout."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for label_col, df in artifacts.predictions.items():
        _save_table(df, out_dir / f"{PREDICTIONS_PREFIX}_{label_col}", fmt)

    artifacts.adata.write_h5ad(out_dir / SUBSET_NAME)
    meta = {"kind_io": "predictions", **artifacts.meta}
    write_meta(out_dir, meta)
    logger.info("Wrote prediction artifacts → %s", out_dir)


# ---------------------------------------------------------------------------
# Reading (used by the eval layer)
# ---------------------------------------------------------------------------
def has_embeddings(out_dir: str | Path) -> bool:
    """True if an embeddings table exists in *out_dir*."""
    out_dir = Path(out_dir)
    return (out_dir / f"{EMBEDDINGS_STEM}.parquet").exists() or (out_dir / f"{EMBEDDINGS_STEM}.csv").exists()


def has_predictions(out_dir: str | Path) -> bool:
    """True if any predictions table exists in *out_dir*."""
    out_dir = Path(out_dir)
    return any(out_dir.glob(f"{PREDICTIONS_PREFIX}_*.parquet")) or any(out_dir.glob(f"{PREDICTIONS_PREFIX}_*.csv"))


def is_complete(out_dir: str | Path) -> bool:
    """True if *out_dir* holds a complete result (embeddings or predictions) + meta."""
    out_dir = Path(out_dir)
    if not (out_dir / META_NAME).exists():
        return False
    return has_embeddings(out_dir) or has_predictions(out_dir)


def read_meta(out_dir: str | Path) -> dict[str, str]:
    """Parse ``meta.yaml`` (simple ``key: value`` lines) into a dict of strings."""
    path = Path(out_dir) / META_NAME
    meta: dict[str, str] = {}
    if not path.exists():
        return meta
    for line in path.read_text().splitlines():
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    return meta


def _read_table(stem: Path) -> pd.DataFrame:
    pq, csv = stem.with_suffix(".parquet"), stem.with_suffix(".csv")
    if pq.exists():
        return pd.read_parquet(pq)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError(f"No table at {stem}.(parquet|csv)")


def read_embeddings(out_dir: str | Path) -> tuple[np.ndarray, pd.DataFrame]:
    """Load embeddings as a stacked ``(N, D)`` array plus the raw DataFrame."""
    df = _read_table(Path(out_dir) / EMBEDDINGS_STEM)
    matrix = np.vstack(df["embedding"].to_numpy())
    return matrix, df


def read_subset(out_dir: str | Path) -> ad.AnnData:
    """Load the subset AnnData."""
    import anndata as ad

    return ad.read_h5ad(Path(out_dir) / SUBSET_NAME)


def read_label_embeddings(
    out_dir: str | Path, kind: LabelKindStr, label_col: str
) -> tuple[np.ndarray, dict[str, int]] | None:
    """Load label embeddings + mapping for one label column, or None if absent."""
    out_dir = Path(out_dir)
    prefix = BIO_LABEL_PREFIX if kind == "bio" else BATCH_LABEL_PREFIX
    stem = out_dir / f"{prefix}_{label_col}"
    if not (stem.with_suffix(".parquet").exists() or stem.with_suffix(".csv").exists()):
        return None
    df = _read_table(stem)
    embeddings = np.vstack(df["embedding"].to_numpy())
    mapping_path = out_dir / f"{prefix}_{label_col}_mapping.json"
    mapping = json.loads(mapping_path.read_text()) if mapping_path.exists() else None
    return embeddings, mapping


def read_predictions(out_dir: str | Path, label_col: str) -> pd.DataFrame | None:
    """Load the predictions table for one label column, or None if absent."""
    stem = Path(out_dir) / f"{PREDICTIONS_PREFIX}_{label_col}"
    if not (stem.with_suffix(".parquet").exists() or stem.with_suffix(".csv").exists()):
        return None
    return _read_table(stem)
