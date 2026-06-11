"""CellWhisperer adapter (container-backed embedder).

CellWhisperer is a CLIP-style joint text/omics model with its own heavy,
conflicting dependency stack (its own torch + geneformer build). It runs inside
a dedicated container image (see ``containers/cellwhisperer/``). This host-side
adapter:

1. downloads + subsets the dataset AnnData (raw expression + label columns),
2. writes it plus a small JSON spec into a per-run work dir,
3. invokes the container entrypoint with that dir bind-mounted,
4. reads back the produced embeddings, label embeddings and ``logit_scale``.

The ``logit_scale`` is carried into ``meta.yaml`` so the eval layer can apply
CellWhisperer's dot-product + softmax scoring (see ``eval/pipeline.py``).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from mmcontext_benchmark.adapters.base import ClassifierAdapter  # noqa: F401  (kept for symmetry)
from mmcontext_benchmark.adapters.base import DatasetSpec, EmbedderAdapter, RunContext
from mmcontext_benchmark.adapters.registry import register
from mmcontext_benchmark.artifacts import EmbedArtifacts, read_embeddings, read_label_embeddings

logger = logging.getLogger(__name__)

CONTAINER_WORK = "/work"
ENTRYPOINT = "/opt/cellwhisperer/entrypoint.py"


@register("cellwhisperer")
class CellWhispererAdapter(EmbedderAdapter):
    """Embed cells with CellWhisperer inside its container."""

    def run(self, dataset: DatasetSpec, ctx: RunContext) -> EmbedArtifacts:
        from mmcontext_benchmark.containers.runner import ContainerConfig, ContainerRunner
        from mmcontext_benchmark.embed.datasets import load_subset_adata

        work = ctx.work_dir
        work.mkdir(parents=True, exist_ok=True)
        in_dir = work / "in"
        out_dir = work / "out"
        in_dir.mkdir(exist_ok=True)
        out_dir.mkdir(exist_ok=True)

        # 1) Prepare raw-expression AnnData with label columns for the tool.
        #    CellWhisperer tokenises raw expression (Geneformer) → needs full X.
        adata = load_subset_adata(dataset, ctx, lean=False)
        adata.write_h5ad(in_dir / "input.h5ad")

        spec = {
            "bio_label_list": dataset.bio_label_list,
            "batch_label_list": dataset.batch_label_list,
            "index_col": dataset.index_col,
            "batch_size": ctx.batch_size,
        }
        (in_dir / "spec.json").write_text(json.dumps(spec, indent=2))

        # 2) Run the container.
        runner = ContainerRunner(ContainerConfig.from_cfg(ctx.options.get("container")))
        runner.run(
            "cellwhisperer",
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

        # 3) Read artifacts produced inside the container.
        emb_matrix, emb_df = read_embeddings(out_dir)  # noqa: F841 (matrix validated implicitly)
        label_embeddings = {}
        for kind, cols in (("bio", dataset.bio_label_list), ("batch", dataset.batch_label_list)):
            for col in cols or []:
                res = read_label_embeddings(out_dir, kind, col)
                if res is not None:
                    import pandas as pd

                    embeddings, mapping = res
                    df = pd.DataFrame.from_dict(
                        {"sample_idx": list(range(len(embeddings))), "embedding": [r.tolist() for r in embeddings]}
                    )
                    label_embeddings[(kind, col)] = (df, mapping or {})

        logit_scale = _read_logit_scale(out_dir)
        meta = {
            "model": self.model.dir_name,
            "dataset": dataset.name,
            "kind": "cellwhisperer",
            "source": self.model.source,
        }
        if logit_scale is not None:
            meta["logit_scale"] = logit_scale
            meta["similarity"] = "dot"
            meta["score_norm_method"] = "softmax"

        return EmbedArtifacts(embeddings=emb_df, adata=adata, label_embeddings=label_embeddings, meta=meta)


def _read_logit_scale(out_dir: Path) -> float | None:
    path = out_dir / "logit_scale.json"
    if not path.exists():
        return None
    try:
        return float(json.loads(path.read_text())["logit_scale"])
    except Exception as exc:  # pragma: no cover
        logger.warning("Could not read logit_scale from %s: %s", path, exc)
        return None
