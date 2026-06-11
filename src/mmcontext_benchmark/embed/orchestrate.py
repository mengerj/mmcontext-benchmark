"""Benchmark orchestrator.

Walks the cartesian product of the dataset list × model list, resolves an
adapter for each model (auto-detecting mmcontext old/new approaches; explicit
``kind`` for externals), runs it, and persists whatever artifacts come back into
the standard layout. Adapter-agnostic: it never special-cases a model type — the
adapter + artifact contract absorb all per-model differences.

Two output roots (mirroring the legacy pipeline):
* ``computation_root`` — fast/scratch storage where embeddings + subsets land,
* ``final_root`` — long-term storage where eval results are collected.

Embeddings can be large; by default they stay under ``computation_root`` and the
eval step reads from there, copying only metrics to ``final_root``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

from mmcontext_benchmark.adapters.base import DatasetSpec, ModelSpec, RunContext
from mmcontext_benchmark.adapters.registry import resolve_adapter, resolve_kind
from mmcontext_benchmark.artifacts import (
    EmbedArtifacts,
    PredictionArtifacts,
    artifact_dir,
    is_complete,
    write_embed_artifacts,
    write_prediction_artifacts,
)

logger = logging.getLogger(__name__)


@dataclass
class TaskResult:
    """Outcome of one (dataset, model) embedding/prediction task."""

    dataset: str
    model: str
    kind: str
    success: bool
    skipped: bool = False
    error: str | None = None
    seconds: float = 0.0


def run_one(
    dataset: DatasetSpec,
    model: ModelSpec,
    ctx: RunContext,
    *,
    output_root: Path,
    output_format: str = "parquet",
    overwrite: bool = False,
) -> TaskResult:
    """Run a single (dataset, model) combination and write its artifacts."""
    kind = resolve_kind(model)
    out_dir = artifact_dir(output_root, dataset.name, model.dir_name)
    t0 = time.time()

    if not overwrite and is_complete(out_dir):
        logger.info("↷ %s/%s already complete — skipping", dataset.name, model.dir_name)
        return TaskResult(dataset.name, model.dir_name, kind, True, skipped=True, seconds=time.time() - t0)

    try:
        adapter = resolve_adapter(model)
        artifacts = adapter.run(dataset, ctx)
        if isinstance(artifacts, EmbedArtifacts):
            write_embed_artifacts(out_dir, artifacts, fmt=output_format)
        elif isinstance(artifacts, PredictionArtifacts):
            write_prediction_artifacts(out_dir, artifacts, fmt=output_format)
        else:  # pragma: no cover
            raise TypeError(f"Adapter {adapter} returned unexpected {type(artifacts)}")
        logger.info("✓ %s/%s (%s) in %.1fs", dataset.name, model.dir_name, kind, time.time() - t0)
        return TaskResult(dataset.name, model.dir_name, kind, True, seconds=time.time() - t0)
    except Exception as exc:  # keep going across the grid
        logger.exception("✗ %s/%s (%s) failed", dataset.name, model.dir_name, kind)
        return TaskResult(dataset.name, model.dir_name, kind, False, error=str(exc), seconds=time.time() - t0)


def _base_run_context(settings: dict, embed: dict) -> RunContext:
    """Build a template :class:`RunContext` (work_dir set per task)."""
    return RunContext(
        work_dir=Path("."),
        adata_cache=Path(settings["adata_cache"]),
        hf_cache=Path(settings["hf_cache"]) if settings.get("hf_cache") else None,
        seed=embed.get("seed", 42),
        n_rows=embed.get("n_rows", 100_000),
        batch_size=embed.get("batch_size", 128),
        num_workers=embed.get("num_workers", 0),
        overwrite=embed.get("overwrite", False),
        options=dict(settings),
    )


def run_benchmark_embed(
    datasets: list[DatasetSpec],
    models: list[ModelSpec],
    *,
    settings: dict,
    embed: dict,
) -> list[TaskResult]:
    """Embed/predict every (dataset, model) combination.

    Sequential by design — most tasks are GPU- or container-bound, so a SLURM
    array job (one task per combo) is the right parallelism layer rather than
    in-process workers.
    """
    output_root = Path(settings["computation_root"])
    output_format = settings.get("output_format", "parquet")
    overwrite = embed.get("overwrite", False)
    base_ctx = _base_run_context(settings, embed)
    work_root = Path(settings.get("work_root", output_root / "_work"))

    results: list[TaskResult] = []
    combos = [(d, m) for d in datasets for m in models]
    logger.info("Running %d (dataset × model) combinations", len(combos))

    for i, (dataset, model) in enumerate(combos, 1):
        logger.info("[%d/%d] %s × %s", i, len(combos), dataset.name, model.name)
        work_dir = work_root / dataset.name / model.dir_name
        work_dir.mkdir(parents=True, exist_ok=True)
        ctx = RunContext(
            work_dir=work_dir,
            adata_cache=base_ctx.adata_cache,
            hf_cache=base_ctx.hf_cache,
            seed=base_ctx.seed,
            n_rows=base_ctx.n_rows,
            batch_size=base_ctx.batch_size,
            num_workers=base_ctx.num_workers,
            overwrite=base_ctx.overwrite,
            options=base_ctx.options,
        )
        results.append(
            run_one(
                dataset,
                model,
                ctx,
                output_root=output_root,
                output_format=output_format,
                overwrite=overwrite,
            )
        )

    _summarize(results)
    return results


def _summarize(results: list[TaskResult]) -> None:
    ok = sum(r.success and not r.skipped for r in results)
    skipped = sum(r.skipped for r in results)
    failed = sum(not r.success for r in results)
    logger.info("=== embed summary: %d ok, %d skipped, %d failed (of %d) ===", ok, skipped, failed, len(results))
    for r in results:
        if not r.success:
            logger.warning("  failed: %s/%s — %s", r.dataset, r.model, r.error)


def specs_from_cfg(cfg) -> tuple[list[DatasetSpec], list[ModelSpec]]:
    """Build dataset/model spec lists from a Hydra config node."""
    datasets = [DatasetSpec.from_cfg(d) for d in cfg.datasets]
    models = [ModelSpec.from_cfg(m) for m in cfg.models]
    return datasets, models
