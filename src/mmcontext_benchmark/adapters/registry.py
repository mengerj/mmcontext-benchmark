"""Adapter registry and resolution.

Adapters register themselves under a ``kind`` string. The orchestrator resolves
the right adapter for a model entry via :func:`resolve_adapter`.

Resolution rule (per the design decision "auto-detect from model"):

* If a model entry sets ``kind:`` explicitly (e.g. ``scsa``, ``cellwhisperer``),
  that adapter is used. External/competitor models *must* declare their kind
  because they can't be introspected as SentenceTransformers.
* Otherwise the model is assumed to be an mmcontext SentenceTransformer and the
  :data:`DEFAULT_KIND` (``"mmcontext"``) adapter is used. That adapter then
  *auto-detects* whether the checkpoint is the old (registered-embeddings)
  approach or the new (VectorStore) approach by inspecting the loaded model's
  first module — so a single config entry works for both.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mmcontext_benchmark.adapters.base import Adapter, ModelSpec

logger = logging.getLogger(__name__)

DEFAULT_KIND = "mmcontext"

_REGISTRY: dict[str, type[Adapter]] = {}


def register(kind: str):
    """Class decorator registering an :class:`Adapter` subclass under *kind*."""

    def _wrap(cls: type[Adapter]) -> type[Adapter]:
        cls.kind = kind
        if kind in _REGISTRY and _REGISTRY[kind] is not cls:
            logger.warning("Overriding adapter registered for kind %r", kind)
        _REGISTRY[kind] = cls
        return cls

    return _wrap


def get(kind: str) -> type[Adapter]:
    """Return the adapter class registered under *kind*."""
    _ensure_builtin_adapters_imported()
    try:
        return _REGISTRY[kind]
    except KeyError:
        raise KeyError(
            f"No adapter registered for kind {kind!r}. Known kinds: {sorted(_REGISTRY)}"
        ) from None


def available_kinds() -> list[str]:
    """List registered adapter kinds."""
    _ensure_builtin_adapters_imported()
    return sorted(_REGISTRY)


def resolve_kind(model: ModelSpec) -> str:
    """Resolve the adapter kind for *model* (explicit ``kind`` or the default)."""
    return model.kind or DEFAULT_KIND


def resolve_adapter(model: ModelSpec) -> Adapter:
    """Instantiate the adapter for *model*."""
    kind = resolve_kind(model)
    return get(kind)(model)


def _ensure_builtin_adapters_imported() -> None:
    """Import built-in adapter modules so their ``@register`` decorators run."""
    # Imported lazily to avoid importing torch/anndata at package import time.
    from importlib import import_module

    for mod in (
        "mmcontext_benchmark.adapters.mmcontext",
        "mmcontext_benchmark.adapters.cellwhisperer",
        "mmcontext_benchmark.adapters.scsa",
    ):
        try:
            import_module(mod)
        except Exception as exc:  # pragma: no cover - optional heavy deps
            logger.debug("Adapter module %s not importable yet: %s", mod, exc)
