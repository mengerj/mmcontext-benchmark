"""Model adapters: turn a model config entry into benchmark artifacts.

The base interfaces and registry are import-light; concrete adapters import
heavy deps (torch, anndata) lazily, so importing this package is cheap.
"""

from mmcontext_benchmark.adapters.base import (
    Adapter,
    ClassifierAdapter,
    DatasetSpec,
    EmbedderAdapter,
    ModelSpec,
    RunContext,
)
from mmcontext_benchmark.adapters.registry import available_kinds, register, resolve_adapter, resolve_kind

__all__ = [
    "Adapter",
    "EmbedderAdapter",
    "ClassifierAdapter",
    "DatasetSpec",
    "ModelSpec",
    "RunContext",
    "register",
    "resolve_adapter",
    "resolve_kind",
    "available_kinds",
]
