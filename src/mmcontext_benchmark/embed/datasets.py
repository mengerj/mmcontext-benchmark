"""Dataset loading helpers shared across adapters and the orchestrator.

Thin wrappers over ``mmcontext`` loaders so the benchmark has one place that
knows how to turn a :class:`~mmcontext_benchmark.adapters.base.DatasetSpec` into
either a HuggingFace ``Dataset`` (for embedders) or a subset ``AnnData`` with
its label columns (for external tools that need raw expression).
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from mmcontext_benchmark.adapters.base import DatasetSpec, RunContext

if TYPE_CHECKING:
    import anndata as ad
    from datasets import Dataset

logger = logging.getLogger(__name__)


def load_hf_dataset(dataset: DatasetSpec, ctx: RunContext) -> Dataset:
    """Load the dataset split as a HuggingFace ``Dataset``."""
    from mmcontext.embed.dataset_utils import load_generic_dataset

    return load_generic_dataset(
        source=dataset.source,
        fmt=dataset.format,
        split=dataset.split,
        max_rows=ctx.n_rows,
        seed=ctx.seed,
        cache_dir=str(ctx.hf_cache) if ctx.hf_cache else None,
    )


def load_subset_adata(
    dataset: DatasetSpec,
    ctx: RunContext,
    *,
    layer_key: str | None = None,
    lean: bool = True,
    obs_columns: list[str] | None = None,
) -> ad.AnnData:
    """Download + subset the AnnData chunk referenced by *dataset* to its rows.

    Returns an AnnData whose ``obs`` carries the dataset's label columns.

    Parameters
    ----------
    lean : bool, default True
        When True, load only ``obs`` (+ ``obsm[layer_key]`` if given) — **no X**.
        External marker/embedding tools (SCSA, CellWhisperer) need raw expression
        and must pass ``lean=False`` to get the full matrix; lean is appropriate
        only for callers that need labels/obsm alone.
    obs_columns : list[str] | None
        With ``lean=True``, restrict the returned ``obs`` to these columns.
    """
    from mmcontext.file_utils import load_test_adata_from_hf_dataset, subset_dataset_by_chunk

    ds = load_hf_dataset(dataset, ctx)
    adata, _ = load_test_adata_from_hf_dataset(
        ds,
        save_dir=ctx.adata_cache / dataset.name,
        layer_key=layer_key,
        link_column=dataset.adata_link_col,
        zenodo_token=os.getenv("ZENODO_TOKEN"),
        lean=lean,
        obs_columns=obs_columns,
    )
    adata, _ = subset_dataset_by_chunk(adata, ds, sample_idx_col=dataset.index_col)
    return adata
