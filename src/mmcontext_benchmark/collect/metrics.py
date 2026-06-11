"""Fuse per-model metrics into comparison tables (and optional plots).

Consumes the tidy metric rows produced by both eval tracks (schema:
``dataset, model, model_name, label, label_kind, metric, value``) and produces:

* a long/tidy concatenation across all models (``all_metrics.csv``),
* wide comparison tables (models × metrics, per dataset/label),
* repetition-grouped statistics (mean ± SEM over ``_v1/_v2/...`` repeats),
* LaTeX tables for the paper.

This is a compact re-implementation of the legacy
``scripts/collect_metrics.py`` focused on the classification metrics (scIB
dropped as legacy). Display names and model ordering come from the model config
list, so callers pass those through.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_REP_SUFFIX = re.compile(r"_v\d+$")


def load_all_metrics(eval_root: str | Path) -> pd.DataFrame:
    """Load and concatenate every ``eval/metrics.csv`` under *eval_root*."""
    eval_root = Path(eval_root)
    frames = []
    # Prefer a precomputed combined file if present.
    combined = eval_root / "all_metrics.csv"
    if combined.exists():
        return pd.read_csv(combined)
    for path in eval_root.rglob("eval/metrics.csv"):
        try:
            frames.append(pd.read_csv(path))
        except Exception as exc:  # pragma: no cover
            logger.warning("Could not read %s: %s", path, exc)
    if not frames:
        return pd.DataFrame(columns=["dataset", "model", "model_name", "label", "label_kind", "metric", "value"])
    return pd.concat(frames, ignore_index=True)


def base_model_name(name: str) -> str:
    """Strip a trailing ``_vN`` repetition suffix."""
    return _REP_SUFFIX.sub("", str(name))


def group_repetitions(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated runs (``_v1/_v2/...``) into mean + SEM per metric."""
    df = df.copy()
    df["base_model"] = df["model_name"].map(base_model_name)
    keys = ["dataset", "base_model", "label", "label_kind", "metric"]
    grouped = df.groupby(keys, dropna=False)["value"].agg(["mean", "sem", "count"]).reset_index()
    grouped = grouped.rename(columns={"mean": "value", "base_model": "model_name"})
    grouped["sem"] = grouped["sem"].fillna(0.0)
    return grouped


def to_wide_table(
    df: pd.DataFrame,
    *,
    metrics: list[str] | None = None,
    label_kind: str | None = "bio",
    model_order: list[str] | None = None,
    display_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Pivot tidy rows into a models × metrics table (averaged over datasets/labels)."""
    sub = df.copy()
    if label_kind is not None and "label_kind" in sub.columns:
        sub = sub[sub["label_kind"].astype(str).str.contains(label_kind, case=False, na=False)]
    if metrics is not None:
        sub = sub[sub["metric"].isin(metrics)]

    wide = sub.pivot_table(index="model_name", columns="metric", values="value", aggfunc="mean")

    if model_order:
        present = [m for m in model_order if m in wide.index]
        wide = wide.reindex(present + [m for m in wide.index if m not in present])
    if display_names:
        wide = wide.rename(index=display_names)
    return wide


def to_latex_table(
    wide: pd.DataFrame,
    *,
    decimal_places: int = 3,
    bold_best: bool = True,
    metric_display_names: dict[str, str] | None = None,
) -> str:
    """Render a wide table to LaTeX, optionally bolding the best per column."""
    tbl = wide.copy()
    if metric_display_names:
        tbl = tbl.rename(columns=metric_display_names)

    fmt = f"{{:.{decimal_places}f}}"
    best = {c: tbl[c].max(skipna=True) for c in tbl.columns}

    def cell(col, v):
        if pd.isna(v):
            return "--"
        s = fmt.format(v)
        if bold_best and np.isclose(v, best[col], equal_nan=False):
            s = f"\\textbf{{{s}}}"
        return s

    out = tbl.copy().astype(object)
    for c in tbl.columns:
        out[c] = [cell(c, v) for v in tbl[c]]
    return out.to_latex(escape=False)


def collect_metrics(
    eval_root: str | Path,
    output_dir: str | Path,
    *,
    metrics: list[str] | None = None,
    label_kind: str | None = "bio",
    model_order: list[str] | None = None,
    display_names: dict[str, str] | None = None,
    group_reps: bool = True,
    latex: bool = True,
    metric_display_names: dict[str, str] | None = None,
) -> pd.DataFrame:
    """End-to-end collection: load → (group) → wide table (+ LaTeX) → write."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tidy = load_all_metrics(eval_root)
    if tidy.empty:
        logger.warning("No metrics found under %s", eval_root)
        return tidy

    tidy.to_csv(output_dir / "all_metrics.csv", index=False)
    if group_reps:
        tidy = group_repetitions(tidy)
        tidy.to_csv(output_dir / "grouped_metrics.csv", index=False)

    wide = to_wide_table(
        tidy, metrics=metrics, label_kind=label_kind, model_order=model_order, display_names=display_names
    )
    wide.to_csv(output_dir / "comparison_table.csv")

    if latex and not wide.empty:
        tex = to_latex_table(wide, metric_display_names=metric_display_names)
        (output_dir / "comparison_table.tex").write_text(tex)

    logger.info("Collected metrics → %s", output_dir)
    return wide
