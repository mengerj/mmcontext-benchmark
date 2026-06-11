"""Adapter interfaces for the benchmark.

An *adapter* turns one model entry from a YAML model list into benchmark
artifacts for a given dataset. Two flavours exist:

* :class:`EmbedderAdapter` — produces cell embeddings (+ label embeddings) and
  writes :class:`~mmcontext_benchmark.artifacts.EmbedArtifacts`. Used by all
  mmcontext models (old and new approaches) and by CellWhisperer.
* :class:`ClassifierAdapter` — produces label predictions directly and writes
  :class:`~mmcontext_benchmark.artifacts.PredictionArtifacts`. Used by SCSA.

The orchestrator only knows the base interface: it resolves an adapter from the
model config (see :mod:`mmcontext_benchmark.adapters.registry`), calls
:meth:`Adapter.run`, and persists whatever artifacts come back. Adapters never
talk to each other and never read each other's files except through the
artifact contract.

``DatasetSpec`` and ``ModelSpec`` are thin typed views over the Hydra/OmegaConf
dicts so adapters get attribute access with sensible defaults without depending
on OmegaConf directly.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from mmcontext_benchmark.artifacts import EmbedArtifacts, PredictionArtifacts

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Typed config views
# ---------------------------------------------------------------------------
@dataclass
class DatasetSpec:
    """Resolved dataset configuration (one entry of a datasets YAML list)."""

    name: str
    source: str
    split: str = "test"
    format: str = "hub"  # hub | hf_disk | csv
    index_col: str = "sample_idx"
    layer_key: str | None = None  # obsm key carrying numeric data, when needed
    bio_label_list: list[str] = field(default_factory=list)
    batch_label_list: list[str] = field(default_factory=list)
    cs_length: int | None = None
    gene_filter_strings: list[str] = field(default_factory=list)
    displayed_name: str | None = None
    adata_link_col: str = "adata_link"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_cfg(cls, cfg: Any) -> DatasetSpec:
        """Build from an OmegaConf/dict node, tolerating missing keys."""
        d = _to_plain_dict(cfg)
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(
            name=d["name"],
            source=d["source"],
            split=d.get("split", "test"),
            format=d.get("format", "hub"),
            index_col=d.get("index_col", "sample_idx"),
            layer_key=d.get("layer_key"),
            bio_label_list=list(d.get("bio_label_list") or []),
            batch_label_list=list(d.get("batch_label_list") or []),
            cs_length=d.get("cs_length"),
            gene_filter_strings=list(d.get("gene_filter_strings") or []),
            displayed_name=d.get("displayed_name"),
            adata_link_col=d.get("adata_link_col", "adata_link"),
            extra=extra,
        )


@dataclass
class ModelSpec:
    """Resolved model configuration (one entry of a models YAML list)."""

    source: str
    name: str
    kind: str | None = None  # explicit adapter kind; None => auto ("mmcontext")
    displayed_name: str | None = None
    text_only: bool = False
    layer_key: str | None = None  # obsm key the model consumes (e.g. X_scvi_fm)
    container: dict[str, Any] = field(default_factory=dict)  # per-model container overrides
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_cfg(cls, cfg: Any) -> ModelSpec:
        d = _to_plain_dict(cfg)
        known = {f for f in cls.__dataclass_fields__ if f != "extra"}
        extra = {k: v for k, v in d.items() if k not in known}
        return cls(
            source=d["source"],
            name=d.get("name", d["source"]),
            kind=d.get("kind"),
            displayed_name=d.get("displayed_name"),
            text_only=bool(d.get("text_only", False)),
            layer_key=d.get("layer_key"),
            container=dict(d.get("container") or {}),
            extra=extra,
        )

    @property
    def dir_name(self) -> str:
        """Directory name for this model's artifacts (see artifacts.model_dir_name)."""
        from mmcontext_benchmark.artifacts import model_dir_name

        return model_dir_name(self.name, text_only=self.text_only)


def _to_plain_dict(cfg: Any) -> dict[str, Any]:
    """Convert an OmegaConf node (or dict-like) to a plain ``dict``."""
    if isinstance(cfg, dict):
        return dict(cfg)
    try:
        from omegaconf import OmegaConf

        if OmegaConf.is_config(cfg):
            return OmegaConf.to_container(cfg, resolve=True)  # type: ignore[return-value]
    except ImportError:
        pass
    # last resort: attribute scrape
    return {k: getattr(cfg, k) for k in dir(cfg) if not k.startswith("_")}


# ---------------------------------------------------------------------------
# Run context
# ---------------------------------------------------------------------------
@dataclass
class RunContext:
    """Everything an adapter needs that isn't model/dataset specific.

    Parameters
    ----------
    work_dir : Path
        Per-``(dataset, model)`` scratch directory the adapter may use for
        downloads, intermediate files, and (for containers) bind mounts.
    adata_cache : Path
        Shared directory for cached AnnData/zarr downloads.
    hf_cache : Path | None
        HuggingFace cache directory.
    seed : int
    n_rows : int
        Max rows per dataset split.
    batch_size : int
    num_workers : int
    overwrite : bool
        Re-download / recompute even if cached.
    options : dict
        Free-form extra settings (e.g. container engine, scsa params).
    """

    work_dir: Path
    adata_cache: Path
    hf_cache: Path | None = None
    seed: int = 42
    n_rows: int = 100_000
    batch_size: int = 128
    num_workers: int = 0
    overwrite: bool = False
    options: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Adapter interfaces
# ---------------------------------------------------------------------------
class Adapter(ABC):
    """Base class for all model adapters."""

    #: registry key; set by subclasses / the ``@register`` decorator.
    kind: str = ""

    #: "embed" or "predict" — what flavour of artifacts :meth:`run` returns.
    io: str = "embed"

    def __init__(self, model: ModelSpec) -> None:
        self.model = model

    @abstractmethod
    def run(self, dataset: DatasetSpec, ctx: RunContext) -> EmbedArtifacts | PredictionArtifacts:
        """Produce artifacts for one ``(dataset, model)`` combination."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(kind={self.kind!r}, model={self.model.name!r})"


class EmbedderAdapter(Adapter):
    """Adapter that produces embeddings."""

    io = "embed"

    @abstractmethod
    def run(self, dataset: DatasetSpec, ctx: RunContext) -> EmbedArtifacts:  # noqa: D102
        ...


class ClassifierAdapter(Adapter):
    """Adapter that produces direct label predictions."""

    io = "predict"

    @abstractmethod
    def run(self, dataset: DatasetSpec, ctx: RunContext) -> PredictionArtifacts:  # noqa: D102
        ...
