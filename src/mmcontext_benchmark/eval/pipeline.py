"""Two-track comparative evaluation.

Reads the standard per-``(dataset, model)`` artifacts and scores each model,
dispatching on what the adapter produced:

* **Embedder track** — when ``embeddings.parquet`` is present. Uses the kept-in-
  ``mmcontext`` ``LabelSimilarity`` evaluator (nearest-label retrieval over cell
  vs. label embeddings). CellWhisperer is handled here too: its ``meta.yaml``
  carries ``similarity=dot``, ``score_norm_method=softmax`` and ``logit_scale``,
  which are forwarded to the evaluator.
* **Classifier track** — when ``predictions_<label>.parquet`` is present (SCSA).
  Uses :mod:`mmcontext_benchmark.eval.classification`, which emits the *same*
  metric keys so both tracks fuse into one table.

scIB is intentionally omitted (legacy; the focus is classification). It can be
re-added as an optional embedder-track add-on if needed.

Each model's rows are written to ``<final_root>/<dataset>/<model>/eval/metrics.csv``
and the union is returned for the collection step.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from mmcontext_benchmark.adapters.base import DatasetSpec, ModelSpec
from mmcontext_benchmark.artifacts import (
    artifact_dir,
    has_embeddings,
    has_predictions,
    read_embeddings,
    read_label_embeddings,
    read_meta,
    read_predictions,
    read_subset,
)
from mmcontext_benchmark.eval.classification import metrics_from_predictions_table

logger = logging.getLogger(__name__)

DEFAULT_SUITE = ("LabelSimilarity",)


def evaluate_one(
    dataset: DatasetSpec,
    model: ModelSpec,
    *,
    input_root: Path,
    suite: tuple[str, ...] = DEFAULT_SUITE,
    eval_cfg: dict | None = None,
) -> list[dict]:
    """Evaluate one (dataset, model) artifact directory; return metric rows."""
    eval_cfg = dict(eval_cfg or {})
    in_dir = artifact_dir(input_root, dataset.name, model.dir_name)
    if not in_dir.exists():
        logger.warning("No artifacts at %s — skipping", in_dir)
        return []

    if has_predictions(in_dir):
        return _evaluate_classifier(dataset, model, in_dir)
    if has_embeddings(in_dir):
        return _evaluate_embedder(dataset, model, in_dir, suite=suite, eval_cfg=eval_cfg)
    logger.warning("Artifacts at %s have neither embeddings nor predictions", in_dir)
    return []


# ---------------------------------------------------------------------------
# Classifier track
# ---------------------------------------------------------------------------
def _evaluate_classifier(dataset: DatasetSpec, model: ModelSpec, in_dir: Path) -> list[dict]:
    # SCSA labels are only comparable after calmate harmonisation; if a one-time
    # review is still pending, the raw labels would give a misleading ~0 score,
    # so skip rather than report them.
    meta = read_meta(in_dir)
    if meta.get("harmonize_status") == "needs_review":
        logger.warning(
            "%s/%s: calmate review pending — skipping classifier metrics. "
            "Review the mappings then re-run with embed.overwrite=true.",
            dataset.name,
            model.dir_name,
        )
        return []

    rows: list[dict] = []
    for label in dataset.bio_label_list or []:
        df = read_predictions(in_dir, label)
        if df is None:
            continue
        rows.extend(
            metrics_from_predictions_table(
                df, dataset_name=dataset.name, model_name=model.dir_name, label=label
            )
        )
    logger.info("Classifier eval %s/%s → %d rows", dataset.name, model.dir_name, len(rows))
    return rows


# ---------------------------------------------------------------------------
# Embedder track
# ---------------------------------------------------------------------------
def _evaluate_embedder(
    dataset: DatasetSpec,
    model: ModelSpec,
    in_dir: Path,
    *,
    suite: tuple[str, ...],
    eval_cfg: dict,
) -> list[dict]:
    from mmcontext.eval.registry import get as get_evaluator
    from mmcontext.eval.utils import LabelKind, LabelSpec

    E1, _ = read_embeddings(in_dir)
    adata = read_subset(in_dir)
    meta = read_meta(in_dir)

    # CellWhisperer-style scoring is declared in meta; everything else is cosine.
    similarity = meta.get("similarity", "cosine")
    score_norm_method = meta.get("score_norm_method") or None
    logit_scale = float(meta["logit_scale"]) if "logit_scale" in meta else None

    label_specs = [LabelSpec(n, LabelKind.BIO) for n in (dataset.bio_label_list or [])]
    label_specs += [LabelSpec(n, LabelKind.BATCH) for n in (dataset.batch_label_list or [])]

    rows: list[dict] = []
    for spec in label_specs:
        if spec.name not in adata.obs.columns:
            continue
        kind = "bio" if spec.kind == LabelKind.BIO else "batch"
        loaded = read_label_embeddings(in_dir, kind, spec.name)
        E2 = loaded[0] if loaded else None
        y = adata.obs[spec.name].unique().tolist()

        for ev_name in suite:
            EvClass = get_evaluator(ev_name)
            ev_kwargs = {}
            if ev_name == "LabelSimilarity":
                ev_kwargs = {"similarity": similarity, "score_norm_method": score_norm_method, "logit_scale": logit_scale}
            ev = EvClass(**ev_kwargs)
            method_cfg = {k: v for k, v in eval_cfg.items() if k not in ("similarity", "score_norm_method", "logit_scale")}
            try:
                result = ev.compute(
                    omics_embeddings=E1,
                    label_embeddings=E2,
                    query_labels=y,
                    true_labels=adata.obs[spec.name],
                    label_key=spec.name,
                    out_dir=in_dir,
                    **method_cfg,
                )
            except Exception:
                logger.exception("Evaluator %s failed for %s/%s/%s", ev_name, dataset.name, model.dir_name, spec.name)
                continue
            for key, val in result.items():
                rows.append(
                    {
                        "dataset": dataset.name,
                        "model": model.source,
                        "model_name": model.dir_name,
                        "label": spec.name,
                        "label_kind": kind,
                        "metric": f"{ev_name}/{key}",
                        "value": val,
                    }
                )
    logger.info("Embedder eval %s/%s → %d rows", dataset.name, model.dir_name, len(rows))
    return rows


# ---------------------------------------------------------------------------
# Suite driver
# ---------------------------------------------------------------------------
def run_eval(
    datasets: list[DatasetSpec],
    models: list[ModelSpec],
    *,
    input_root: Path,
    final_root: Path,
    suite: tuple[str, ...] = DEFAULT_SUITE,
    eval_cfg: dict | None = None,
) -> pd.DataFrame:
    """Evaluate every (dataset, model), write per-model + combined metrics."""
    input_root = Path(input_root)
    final_root = Path(final_root)
    all_rows: list[dict] = []

    for dataset in datasets:
        for model in models:
            rows = evaluate_one(dataset, model, input_root=input_root, suite=suite, eval_cfg=eval_cfg)
            if not rows:
                continue
            all_rows.extend(rows)
            eval_dir = final_root / dataset.name / model.dir_name / "eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(eval_dir / "metrics.csv", index=False)

    combined = pd.DataFrame(all_rows)
    if not combined.empty:
        final_root.mkdir(parents=True, exist_ok=True)
        combined.to_csv(final_root / "all_metrics.csv", index=False)
        logger.info("Wrote combined metrics: %d rows → %s", len(combined), final_root / "all_metrics.csv")
    return combined
