"""Multi-model embedding orchestration."""

from mmcontext_benchmark.embed.orchestrate import (
    TaskResult,
    run_benchmark_embed,
    run_one,
    specs_from_cfg,
)

__all__ = ["run_benchmark_embed", "run_one", "specs_from_cfg", "TaskResult"]
