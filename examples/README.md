# Examples

Data-embedding tutorials ported from the old `mmcontext/tutorials/`:

- `pretrained_inference.ipynb` — embed data + zero-shot annotation with a
  pretrained MMContext model (uses `adata_hf_datasets` to build the dataset).
- `train_new.ipynb` — train a new MMContext model on omics/proteomics data.

These were removed from the `mmcontext` repo in the benchmark split
(MIGRATION_PLAN.md, Phase 1) to keep the core package free of the
`adata_hf_datasets` dependency.
