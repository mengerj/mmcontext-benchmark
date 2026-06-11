# CLAUDE.md — mmcontext-benchmark

## Project Overview

`mmcontext-benchmark` compares many cell-representation methods on the same
datasets and the same classification metrics. It depends on
[`mmcontext`](https://github.com/mengerj/mmcontext) (the model package) — the
edge is one-way; `mmcontext` never imports this repo.

**Maintainer**: Jonatan Menger · **Python**: >=3.11,<3.14

It compares, on equal footing:

- mmcontext checkpoints, **old approach** (numeric data *registered* on the
  legacy `MMContextEncoder`);
- mmcontext checkpoints, **new approach** (omics resolved via an attached
  memory-mapped `VectorStore` / `MMContextModule`);
- external baselines: **CellWhisperer** (embedder) and **SCSA** (direct
  marker-gene classifier), each in its **own container**.

## Core idea: the artifact contract

`mmcontext_benchmark/artifacts.py` defines one on-disk layout per
`(dataset, model)`: embedders write `embeddings.parquet` + `subset.h5ad` +
`*_label_embeddings_*`; classifiers write `predictions_<label>.parquet` +
`subset.h5ad`; both write `meta.yaml`. Everything else (adapters, eval) only
talks through this contract, which is what makes wholly different methods
comparable. Adding a model type = adding an adapter that writes the contract.

## Package map

```
src/mmcontext_benchmark/
├── artifacts.py        # the on-disk contract (read/write) — the single source of truth
├── adapters/
│   ├── base.py           # Adapter ABCs; DatasetSpec / ModelSpec / RunContext typed views
│   ├── registry.py       # @register + resolve_adapter; auto-detect vs explicit `kind`
│   ├── mmcontext.py      # unified old/new mmcontext embedder (the centerpiece)
│   ├── cellwhisperer.py  # container-backed embedder
│   └── scsa.py           # container-backed classifier (+ calmate post-step)
├── containers/
│   ├── runner.py         # ContainerRunner: docker | apptainer
│   ├── scsa/, cellwhisperer/, calmate/   # Dockerfile + self-contained entrypoint each
├── embed/orchestrate.py  # walks (dataset × model), dispatches, writes artifacts
├── eval/
│   ├── pipeline.py        # two-track scoring; reads artifacts, writes metrics
│   └── classification.py  # classifier-track metrics (same keys as LabelSimilarity)
└── collect/metrics.py    # fuse per-model metrics → comparison tables + LaTeX
conf/                     # Hydra: benchmark.yaml + datasets/ + models/
scripts/run_benchmark.py  # entrypoint: embed → eval → collect
```

## Key design decisions (and why)

- **Auto-detect mmcontext old vs new.** `MMContextAdapter` inspects the loaded
  model's first module (`register_initial_embeddings` ⇒ legacy path;
  `set_vector_store` ⇒ v2 path). One config entry works for both — never tag a
  checkpoint as old/new.
- **External tools = containers.** CellWhisperer (pinned torch/Geneformer) and
  SCSA (numpy<2) have conflicting deps, so each ships as an image with a
  self-contained entrypoint. The host adapter prepares inputs, runs the
  container (Docker locally, Apptainer on clusters), reads artifacts back. No
  per-tool venvs.
- **Two metric tracks, one key set.** Embedders → `mmcontext.eval.LabelSimilarity`;
  classifiers → `eval/classification.py`, which emits the **same**
  `LabelSimilarity/...` keys (ranking metrics `NaN`). They fuse in `collect`.
  scIB is dropped (legacy; focus is classification).
- **calmate harmonisation** maps SCSA + ground-truth labels to Cell Ontology in
  its own container, using a **host-persistent store** (`calmate_store_dir`).
  New labels need a one-time `calmate review`; until then SCSA metrics are
  skipped (raw labels would score ~0 and mislead).

## Conventions

- **Formatter/linter**: ruff, line-length=120, numpy docstrings (matches
  `mmcontext`). `from __future__ import annotations` everywhere.
- **Tests** live in `tests/`, use `mmcontext.simulator` for synthetic fixtures.
  Import-light tests (artifact contract, dispatch, metrics, collect) run in CI
  and the sandbox; full embedding runs need `torch` + `mmcontext` + built
  images and run locally. Pass `--basetemp=/tmp/pt` in restricted sandboxes.
- **No heavy deps at import time.** `import mmcontext_benchmark` must stay light;
  concrete adapters import torch/anndata/mmcontext lazily inside `run()`.
- **Don't special-case a model in the orchestrator or eval.** New behaviour goes
  into an adapter (+ a `meta.yaml` flag the eval reads), never into the loops.

## Running

```bash
pip install -e ".[dev,test]"            # add [data] to build datasets, [plot] for plots
python scripts/run_benchmark.py                       # full grid
python scripts/run_benchmark.py models=mmcontext_only # no containers needed
python scripts/run_benchmark.py stage=eval            # re-score existing artifacts
```

Containers (build once, from repo root):

```bash
docker build -t mmcontext-bench/scsa:latest         -f src/mmcontext_benchmark/containers/scsa/Dockerfile .
docker build -t mmcontext-bench/cellwhisperer:latest -f src/mmcontext_benchmark/containers/cellwhisperer/Dockerfile .
docker build -t mmcontext-bench/calmate:latest      -f src/mmcontext_benchmark/containers/calmate/Dockerfile .
```

## Storage

Heavy paths are all under `settings.*` in `conf/benchmark.yaml`
(`computation_root`, `final_root`, `work_root`, `adata_cache`, `hf_cache`,
`scsa.calmate_store_dir`). Point them at a fast external SSD for real runs.
