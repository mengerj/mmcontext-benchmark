"""Unified adapter for mmcontext SentenceTransformer models.

This single adapter handles **both** mmcontext training approaches and decides
which path to take by inspecting the *loaded* model's first module — so one
config entry works regardless of how the checkpoint was produced:

* **Old / "registered" approach** — the first module is the legacy
  ``mmcontext._legacy.mmcontextencoder.MMContextEncoder``. Numeric vectors are
  pulled from the dataset's ``adata_link``/``share_link`` columns, *registered*
  onto the model, prefixes applied, then ``cell_sentence_1`` is encoded. This
  reuses ``mmcontext.embed.prepare_model_and_embed``.

* **New / "VectorStore" approach** — the first module is
  ``mmcontext.modules.MMContextModule``. A memory-mapped
  :class:`~mmcontext.io.VectorStore` is built from the model's ``layer_key`` and
  *attached*; omics anchors (``"omics:<id>"``) are resolved at encode time. This
  reuses ``mmcontext.embed.prepare_inference``.

Text-only models (``text_only: true``) encode the text description column in
either case; the numeric path is skipped but a subset AnnData is still produced
so label columns are available downstream.

Label embeddings (the unique bio/batch label strings encoded as text) are built
the same way for every model via ``mmcontext.embed.embed_labels``.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import pandas as pd

from mmcontext_benchmark.adapters.base import DatasetSpec, EmbedderAdapter, ModelSpec, RunContext
from mmcontext_benchmark.adapters.registry import register
from mmcontext_benchmark.artifacts import EmbedArtifacts

logger = logging.getLogger(__name__)

TEXT_COL = "cell_sentence_2"
OMICS_TEXT_COL = "cell_sentence_1"


@register("mmcontext")
class MMContextAdapter(EmbedderAdapter):
    """Embedder for mmcontext models (auto-detects legacy vs VectorStore)."""

    def run(self, dataset: DatasetSpec, ctx: RunContext) -> EmbedArtifacts:
        from mmcontext.embed.dataset_utils import load_generic_dataset

        model = self.model
        raw_ds = load_generic_dataset(
            source=dataset.source,
            fmt=dataset.format,
            split=dataset.split,
            max_rows=ctx.n_rows,
            seed=ctx.seed,
            cache_dir=str(ctx.hf_cache) if ctx.hf_cache else None,
        )

        st_model = self._load_model()
        approach = self._detect_approach(st_model)
        logger.info("Model %s detected as approach=%s (text_only=%s)", model.name, approach, model.text_only)

        if model.text_only:
            emb_df, adata = self._embed_text_only(st_model, raw_ds, dataset, ctx)
        elif approach == "v2":
            emb_df, adata = self._embed_v2(st_model, raw_ds, dataset, ctx)
        else:
            emb_df, adata = self._embed_legacy(st_model, raw_ds, dataset, ctx)

        # Guarantee embeddings and AnnData are the same rows, in the same order
        # (the v2 path otherwise returns the *full* chunk AnnData — a memory
        # bomb and a row-misalignment vs. the encoded subset).
        emb_df, adata = _align(emb_df, adata)

        label_embeddings = self._build_label_embeddings(st_model, adata, dataset, ctx)

        # The subset AnnData only needs obs labels downstream (eval reads obs +
        # the separate embeddings.parquet; scIB is dropped). Dropping X/obsm/
        # layers slashes both peak RAM at write time and the on-disk subset.
        if ctx.options.get("slim_subset", True):
            adata = _slim_obs_only(adata)

        meta = {
            "model": model.dir_name,
            "dataset": dataset.name,
            "kind": "mmcontext",
            "approach": approach if not model.text_only else "text_only",
            "source": model.source,
        }
        if ctx.options.get("store_slurm_id") and os.getenv("SLURM_JOB_ID"):
            meta["slurm_job_id"] = os.getenv("SLURM_JOB_ID")

        return EmbedArtifacts(embeddings=emb_df, adata=adata, label_embeddings=label_embeddings, meta=meta)

    # ------------------------------------------------------------------
    # Model loading + approach detection
    # ------------------------------------------------------------------
    def _load_model(self):
        """Load the SentenceTransformer (kept-in-mmcontext encode helper)."""
        try:
            from mmcontext.embed.encode import load_st_model
        except ImportError:  # pre-split layout
            from mmcontext.embed.model_utils import load_st_model
        return load_st_model(self.model.source)

    @staticmethod
    def _detect_approach(st_model) -> str:
        """Return "v2" (VectorStore module) or "legacy" (registered encoder)."""
        first = st_model[0] if len(st_model) > 0 else st_model

        # New approach: MMContextModule exposes set_vector_store().
        try:
            from mmcontext.modules import MMContextModule

            if isinstance(first, MMContextModule):
                return "v2"
        except Exception:  # pragma: no cover
            pass
        if hasattr(first, "set_vector_store"):
            return "v2"

        # Old approach: legacy encoder exposes register_initial_embeddings().
        if hasattr(first, "register_initial_embeddings"):
            return "legacy"

        # Fallback: assume legacy (it is the more permissive path).
        logger.warning("Could not classify model module %s; defaulting to legacy path", type(first).__name__)
        return "legacy"

    # ------------------------------------------------------------------
    # Legacy (registered-embeddings) path
    # ------------------------------------------------------------------
    def _embed_legacy(self, st_model, raw_ds, dataset: DatasetSpec, ctx: RunContext):
        from mmcontext.embed.dataset_utils import collect_adata_subset
        from mmcontext.utils import truncate_cell_sentences

        try:
            from mmcontext.embed.encode import prepare_model_and_embed
        except ImportError:
            from mmcontext.embed.model_utils import prepare_model_and_embed

        layer_key = self.model.layer_key
        if layer_key is None:
            raise ValueError(f"Model {self.model.name!r} (legacy, bimodal) requires a layer_key in its config.")

        if dataset.cs_length is not None:
            raw_ds = truncate_cell_sentences(
                raw_ds, OMICS_TEXT_COL, dataset.cs_length, filter_strings=dataset.gene_filter_strings or None
            )

        adata_download_dir = ctx.adata_cache / dataset.name
        emb_df, path_map = prepare_model_and_embed(
            st_model,
            data=raw_ds,
            main_col=OMICS_TEXT_COL,
            index_col=dataset.index_col,
            batch_size=ctx.batch_size,
            num_workers=ctx.num_workers,
            layer_key=layer_key,
            text_only=False,
            adata_download_dir=adata_download_dir,
            overwrite=ctx.overwrite,
            zenodo_token=os.getenv("ZENODO_TOKEN"),
        )

        emb_df = _normalize_sample_idx(emb_df)
        sample_ids = emb_df["sample_idx"].tolist()
        # Lean subset: passing obsm_key/obs_columns triggers the memory-efficient
        # path in collect_adata_subset (zarr reads only the wanted rows of this
        # one obsm layer + obs; never the full X). We only need obs labels here.
        obs_columns = _label_columns(dataset)
        if path_map is not None:
            adata = collect_adata_subset(
                sample_ids=sample_ids, file_paths=list(path_map.values()),
                obsm_key=layer_key, obs_columns=obs_columns,
            )
        else:
            adata = collect_adata_subset(
                download_dir=adata_download_dir, sample_ids=sample_ids,
                obsm_key=layer_key, obs_columns=obs_columns,
            )
        return emb_df, adata

    # ------------------------------------------------------------------
    # New (VectorStore) path
    # ------------------------------------------------------------------
    def _embed_v2(self, st_model, raw_ds, dataset: DatasetSpec, ctx: RunContext):
        from mmcontext.embed.dataset_prep import prepare_inference

        obsm_key = self.model.layer_key or dataset.layer_key
        if obsm_key is None:
            raise ValueError(
                f"Model {self.model.name!r} (v2, bimodal) requires layer_key (model or dataset) "
                "to build the VectorStore."
            )

        # lean=True: the returned AnnData is obs(+obsm) only (no X); the
        # VectorStore is built separately and reads zarr lazily.
        bundle = prepare_inference(
            st_model,
            raw_ds,
            modality="bimodal",
            obsm_key=obsm_key,
            cache_dir=ctx.adata_cache / dataset.name,
            sample_id_col=dataset.index_col,
            adata_link_col=dataset.adata_link_col,
            zenodo_token=os.getenv("ZENODO_TOKEN"),
            truncate=dataset.cs_length is not None,
            truncate_kwargs=_truncate_kwargs(dataset),
            overwrite_store=ctx.overwrite,
            lean=ctx.options.get("slim_subset", True),
            obs_columns=_label_columns(dataset),
        )
        emb_df = _encode_dataset(st_model, bundle.dataset, dataset.index_col, ctx.batch_size)
        return emb_df, bundle.adata

    # ------------------------------------------------------------------
    # Text-only path (works for both approaches)
    # ------------------------------------------------------------------
    def _embed_text_only(self, st_model, raw_ds, dataset: DatasetSpec, ctx: RunContext):
        from mmcontext.utils import truncate_cell_sentences

        approach = self._detect_approach(st_model)
        if dataset.cs_length is not None:
            raw_ds = truncate_cell_sentences(
                raw_ds, TEXT_COL, dataset.cs_length, filter_strings=dataset.gene_filter_strings or None
            )

        if approach == "v2":
            # Use prepare_inference text modality to also obtain the subset AnnData.
            from mmcontext.embed.dataset_prep import prepare_inference

            bundle = prepare_inference(
                st_model,
                raw_ds,
                modality="text",
                cache_dir=ctx.adata_cache / dataset.name,
                sample_id_col=dataset.index_col,
                adata_link_col=dataset.adata_link_col,
                zenodo_token=os.getenv("ZENODO_TOKEN"),
                lean=ctx.options.get("slim_subset", True),
                obs_columns=_label_columns(dataset),
            )
            emb_df = _encode_dataset(st_model, bundle.dataset, dataset.index_col, ctx.batch_size, text_col=TEXT_COL)
            return emb_df, bundle.adata

        # Legacy text-only: encode the text column, collect adata via links.
        from mmcontext.embed.dataset_utils import collect_adata_subset

        try:
            from mmcontext.embed.encode import prepare_model_and_embed
        except ImportError:
            from mmcontext.embed.model_utils import prepare_model_and_embed

        emb_df, path_map = prepare_model_and_embed(
            st_model,
            data=raw_ds,
            main_col=TEXT_COL,
            index_col=dataset.index_col,
            batch_size=ctx.batch_size,
            num_workers=ctx.num_workers,
            text_only=True,
        )
        emb_df = _normalize_sample_idx(emb_df)
        sample_ids = emb_df["sample_idx"].tolist()
        adata_download_dir = ctx.adata_cache / dataset.name
        # Text-only models have no obsm of their own; use the dataset's numeric
        # layer_key (if configured) to trigger the lean read, else fall back to a
        # full read (only obs labels are needed here).
        obs_columns = _label_columns(dataset)
        obsm_key = dataset.layer_key
        if path_map is not None:
            adata = collect_adata_subset(
                sample_ids=sample_ids, file_paths=list(path_map.values()),
                obsm_key=obsm_key, obs_columns=obs_columns,
            )
        else:
            adata = collect_adata_subset(
                download_dir=adata_download_dir, sample_ids=sample_ids,
                obsm_key=obsm_key, obs_columns=obs_columns,
            )
        return emb_df, adata

    # ------------------------------------------------------------------
    # Label embeddings (shared)
    # ------------------------------------------------------------------
    def _build_label_embeddings(self, st_model, adata, dataset: DatasetSpec, ctx: RunContext):
        try:
            from mmcontext.embed.encode import embed_labels
        except ImportError:
            from mmcontext.embed.model_utils import embed_labels

        out: dict[tuple[str, str], tuple[pd.DataFrame, dict[str, int]]] = {}
        if adata is None:
            return out
        for kind, cols in (("bio", dataset.bio_label_list), ("batch", dataset.batch_label_list)):
            for col in cols or []:
                if col not in adata.obs.columns:
                    logger.warning("Label column %r not in adata.obs; skipping", col)
                    continue
                label_df, mapping = embed_labels(
                    st_model, adata, col, batch_size=ctx.batch_size, num_workers=ctx.num_workers
                )
                out[(kind, col)] = (_normalize_sample_idx(label_df), mapping)
        return out


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _label_columns(dataset: DatasetSpec) -> list[str]:
    """All obs label columns the subset AnnData must retain (bio + batch)."""
    return list(dataset.bio_label_list or []) + list(dataset.batch_label_list or [])


def _truncate_kwargs(dataset: DatasetSpec) -> dict | None:
    if dataset.cs_length is None:
        return None
    return {"cs_length": dataset.cs_length, "filter_strings": dataset.gene_filter_strings or None}


def _align(emb_df: pd.DataFrame, adata):
    """Intersect + reorder so emb_df row i corresponds to adata.obs row i.

    Keeps only sample ids present in both, in ``emb_df`` order, and subsets the
    AnnData to match. This both fixes row alignment for eval and avoids carrying
    a full-chunk AnnData when only a slice was embedded.
    """
    if "sample_idx" not in emb_df.columns or adata is None:
        return emb_df, adata
    names = set(map(str, adata.obs_names))
    mask = emb_df["sample_idx"].astype(str).isin(names)
    n_missing = int((~mask).sum())
    if n_missing:
        logger.warning("%d embedded ids absent from AnnData — dropping them from the artifact", n_missing)
    emb_df = emb_df[mask].reset_index(drop=True)
    ids = emb_df["sample_idx"].astype(str).tolist()
    adata = adata[ids].copy()
    return emb_df, adata


def _slim_obs_only(adata):
    """Return an AnnData carrying only ``obs`` (drop X/obsm/varm/layers/raw/uns)."""
    import anndata as ad

    return ad.AnnData(obs=adata.obs.copy())


def _normalize_sample_idx(emb_df: pd.DataFrame) -> pd.DataFrame:
    """Strip a leading ``"sample_idx:"`` prefix so ids match adata.obs index."""
    if "sample_idx" not in emb_df.columns:
        return emb_df
    first = emb_df["sample_idx"].iloc[0] if len(emb_df) else ""
    if isinstance(first, str) and first.startswith("sample_idx:"):
        emb_df = emb_df.copy()
        emb_df["sample_idx"] = emb_df["sample_idx"].str.split(":", n=1).str[1]
    return emb_df


def _encode_dataset(st_model, hf_dataset, index_col: str, batch_size: int, *, text_col: str = "anchor") -> pd.DataFrame:
    """Encode an anchor-ready HF dataset and return [sample_idx, embedding]."""
    anchors = list(hf_dataset[text_col]) if text_col in hf_dataset.column_names else list(hf_dataset["anchor"])
    ids = list(hf_dataset[index_col])
    embeddings = st_model.encode(anchors, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
    emb_df = pd.DataFrame.from_dict({"sample_idx": ids, "embedding": np.asarray(embeddings).tolist()})
    return _normalize_sample_idx(emb_df)
