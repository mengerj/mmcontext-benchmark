"""SCSA adapter (container-backed direct classifier).

SCSA is a marker-gene cell-type annotator: it clusters cells, finds
differentially expressed genes per cluster, and matches them against a curated
marker database to assign a cell-type label *directly* — it produces no
embeddings. It (and its calmate label-harmonisation helper) run inside a
dedicated container image (see ``containers/scsa/``).

This host-side adapter downloads + subsets the dataset AnnData, runs the SCSA
container, and reads back per-label prediction tables. Metrics are *not*
computed here: per the "keep two tracks" decision, the eval layer's classifier
track computes classification metrics from these predictions using
:mod:`mmcontext_benchmark.eval.classification`, which emits the same metric keys
as the embedder track.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from mmcontext_benchmark.adapters.base import ClassifierAdapter, DatasetSpec, RunContext
from mmcontext_benchmark.adapters.registry import register
from mmcontext_benchmark.artifacts import PredictionArtifacts, read_predictions

logger = logging.getLogger(__name__)

CONTAINER_WORK = "/work"
ENTRYPOINT = "/opt/scsa/entrypoint.py"

# SCSA parameters that are forwarded into the container (defaults mirror the
# legacy conf/eval/scsa_conf.yaml).
SCSA_PARAM_DEFAULTS = {
    "cluster_col": "louvain",
    "resolution": 1.0,
    "n_top_genes": 2000,
    "foldchange": 1.5,
    "pvalue": 0.01,
    "species": "Human",
    "tissue": "All",
    "gensymbol": True,
    "harmonize": True,  # run calmate label harmonisation if available
}


@register("scsa")
class ScsaAdapter(ClassifierAdapter):
    """Annotate cells with SCSA inside its container; emit predictions."""

    def run(self, dataset: DatasetSpec, ctx: RunContext) -> PredictionArtifacts:
        from mmcontext_benchmark.containers.runner import ContainerConfig, ContainerRunner
        from mmcontext_benchmark.embed.datasets import load_subset_adata

        work = ctx.work_dir
        in_dir = work / "in"
        out_dir = work / "out"
        in_dir.mkdir(parents=True, exist_ok=True)
        out_dir.mkdir(parents=True, exist_ok=True)

        # SCSA clusters cells and ranks marker genes → needs the full expression
        # matrix, so request a full (non-lean) read.
        adata = load_subset_adata(dataset, ctx, lean=False)
        adata.write_h5ad(in_dir / "input.h5ad")

        params = {**SCSA_PARAM_DEFAULTS, **(ctx.options.get("scsa") or {}), **self.model.extra.get("scsa", {})}
        spec = {
            "bio_label_list": dataset.bio_label_list,
            "index_col": dataset.index_col,
            "params": params,
        }
        (in_dir / "spec.json").write_text(json.dumps(spec, indent=2))

        cfg = ContainerConfig.from_cfg(ctx.options.get("container"))
        runner = ContainerRunner(cfg)
        runner.run(
            "scsa",
            [
                "python",
                ENTRYPOINT,
                "--input",
                f"{CONTAINER_WORK}/in/input.h5ad",
                "--spec",
                f"{CONTAINER_WORK}/in/spec.json",
                "--out",
                f"{CONTAINER_WORK}/out",
            ],
            binds={work: CONTAINER_WORK},
            timeout=ctx.options.get("task_timeout"),
        )

        # Optional calmate harmonisation (its own container; see _harmonize).
        harmonize_status = self._harmonize(dataset, ctx, runner, cfg, work, out_dir, params)

        predictions = {}
        for col in dataset.bio_label_list or []:
            df = read_predictions(out_dir, col)
            if df is not None:
                predictions[col] = df
            else:
                logger.warning("No SCSA predictions found for label %r", col)

        meta = {
            "model": self.model.dir_name,
            "dataset": dataset.name,
            "kind": "scsa",
            "source": self.model.source,
            "harmonize_status": harmonize_status,
        }
        return PredictionArtifacts(predictions=predictions, adata=adata, meta=meta)


def _read_status(path: Path) -> str:
    """Read the ``status`` field from a calmate status JSON (``failed`` if absent)."""
    if not path.exists():
        return "failed"
    try:
        return str(json.loads(path.read_text()).get("status", "failed"))
    except Exception:
        return "failed"

    def _harmonize(self, dataset, ctx, runner, cfg, work, out_dir, params) -> str:
        """Run calmate on each predictions file in-place. Returns a status string.

        ``ok`` — ``*_mapped`` columns written; ``needs_review`` — one-time manual
        review pending (run it, then re-run with overwrite); ``disabled`` —
        harmonisation off; ``unavailable`` — no calmate image configured;
        ``failed`` — calmate errored.
        """
        if not params.get("harmonize", True):
            return "disabled"
        if "calmate" not in cfg.images:
            logger.warning(
                "harmonize=true but no calmate image configured "
                "(settings.container.images.calmate) — skipping; SCSA labels stay un-harmonised."
            )
            return "unavailable"

        store_dir = Path(ctx.options.get("scsa", {}).get("calmate_store_dir", ctx.work_dir.parents[1] / "calmate"))
        store_dir.mkdir(parents=True, exist_ok=True)

        statuses: list[str] = []
        for col in dataset.bio_label_list or []:
            pred_rel = f"out/predictions_{col}.parquet"
            if not (out_dir / f"predictions_{col}.parquet").exists():
                continue
            status_rel = f"out/harmonize_{col}.json"
            runner.run(
                "calmate",
                [
                    "python", "/opt/calmate/entrypoint.py",
                    "--predictions", f"{CONTAINER_WORK}/{pred_rel}",
                    "--out", f"{CONTAINER_WORK}/{pred_rel}",
                    "--store", "/store/mappings.csv",
                    "--cache", "/store/cache",
                    "--dataset", dataset.name,
                    "--status", f"{CONTAINER_WORK}/{status_rel}",
                ],
                binds={work: CONTAINER_WORK, store_dir: "/store"},
                timeout=ctx.options.get("task_timeout"),
            )
            status = _read_status(out_dir / f"harmonize_{col}.json")
            statuses.append(status)
            if status == "needs_review":
                logger.warning(
                    "calmate needs review for %s/%s. Review once, then re-run with overwrite:\n"
                    "  docker run --rm -it -v %s:/store %s calmate --store /store/mappings.csv review",
                    dataset.name, col, store_dir, cfg.images["calmate"],
                )
        if not statuses:
            return "disabled"
        if all(s == "ok" for s in statuses):
            return "ok"
        if any(s == "needs_review" for s in statuses):
            return "needs_review"
        return "failed"
