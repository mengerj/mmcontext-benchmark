"""Cross-model metric collection: fuse per-model metrics into tables and plots."""

from mmcontext_benchmark.collect.metrics import (
    collect_metrics,
    group_repetitions,
    load_all_metrics,
    to_latex_table,
    to_wide_table,
)

__all__ = [
    "load_all_metrics",
    "collect_metrics",
    "to_wide_table",
    "group_repetitions",
    "to_latex_table",
]
