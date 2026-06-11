"""mmcontext-benchmark: multi-model comparison and benchmarking for mmcontext.

Architecture
------------
* :mod:`mmcontext_benchmark.artifacts` — the on-disk contract every model writes
  and eval reads.
* :mod:`mmcontext_benchmark.adapters` — per-model adapters + a registry that
  auto-detects mmcontext's old (registered-embeddings) vs new (VectorStore)
  approaches and dispatches external tools (SCSA, CellWhisperer) by ``kind``.
* :mod:`mmcontext_benchmark.containers` — container execution for external tools.
* :mod:`mmcontext_benchmark.embed` — the orchestrator over (dataset × model).
* :mod:`mmcontext_benchmark.eval` — two-track scoring (embedders + classifiers).
* :mod:`mmcontext_benchmark.collect` — cross-model comparison tables.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("mmcontext-benchmark")
except PackageNotFoundError:  # not installed
    __version__ = "0.0.0"

from . import adapters, artifacts, collect, embed, eval

__all__ = ["adapters", "artifacts", "embed", "eval", "collect"]
