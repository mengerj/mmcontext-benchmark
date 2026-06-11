#!/usr/bin/env python
"""In-container entrypoint for SCSA.

Runs *inside* the SCSA image (which provides SCSA.py, the marker database, a
numpy<2 environment, and optionally the calmate CLI). Reads an input AnnData +
spec from the bind-mounted work dir and writes ``predictions_<label>.parquet``
files following the benchmark artifact contract.

This ports ``mmcontext.embed.scsa_utils`` (``create_marker_csv``, ``run_scsa``,
``map_predictions_to_cells``) — minus the venv bootstrapping, which the
container replaces. Metric computation happens host-side
(:mod:`mmcontext_benchmark.eval.classification`).

Image conventions (override via env):
    SCSA_DIR  default /opt/SCSA           (contains SCSA.py)
    SCSA_DB   default /opt/SCSA/whole_v2.db
    CALMATE_BIN  optional path to the calmate console script
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import anndata as ad
import pandas as pd
import scanpy as sc

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("scsa-entrypoint")

SCSA_DIR = Path(os.getenv("SCSA_DIR", "/opt/SCSA"))
SCSA_DB = Path(os.getenv("SCSA_DB", str(SCSA_DIR / "whole_v2.db")))


def create_marker_csv(adata, output_csv, cluster_col, resolution, n_top_genes, n_neighbors=15, n_pcs=50, random_state=0):
    """Cluster (if needed) and write a SCSA-format marker CSV. Returns (adata, cluster_col)."""
    needs_clustering = cluster_col not in adata.obs.columns
    if "gene_names" in adata.var.columns:
        adata.var.index = adata.var["gene_names"]

    if needs_clustering:
        logger.info("No cluster column %r — preprocessing + Louvain", cluster_col)
        sc.pp.highly_variable_genes(adata, n_top_genes=n_top_genes, flavor="seurat_v3")
        adata = adata[:, adata.var.highly_variable].copy()
        adata_for_markers = adata.copy()
        sc.pp.scale(adata, max_value=10)
        sc.tl.pca(adata, svd_solver="arpack", n_comps=n_pcs)
        sc.pp.neighbors(adata, n_neighbors=n_neighbors, n_pcs=n_pcs, random_state=random_state)
        sc.tl.louvain(adata, resolution=resolution, key_added=cluster_col, random_state=random_state)
        adata_for_markers.obs[cluster_col] = adata.obs[cluster_col]
    else:
        logger.info("Using existing cluster column %r", cluster_col)
        adata_for_markers = adata.copy()
        if "log1p" in adata.layers:
            adata_for_markers.X = adata.layers["log1p"].copy()
        elif adata.raw is not None:
            adata_for_markers = adata.raw.to_adata()
            adata_for_markers.obs[cluster_col] = adata.obs[cluster_col]

    logger.info("Found %d clusters", adata.obs[cluster_col].nunique())
    sc.tl.rank_genes_groups(adata_for_markers, groupby=cluster_col, method="t-test")
    result = adata_for_markers.uns["rank_genes_groups"]
    groups = result["names"].dtype.names
    dat = pd.DataFrame(
        {
            group + "_" + key[:1]: result[key][group]
            for group in groups
            for key in ["names", "logfoldchanges", "scores", "pvals"]
        }
    )
    dat.to_csv(output_csv, index=True)
    logger.info("Wrote marker CSV → %s", output_csv)
    return adata, cluster_col


def run_scsa(csv_path, output_path, params):
    """Invoke SCSA.py (container python has numpy<2)."""
    cmd = [
        sys.executable, str(SCSA_DIR / "SCSA.py"),
        "-d", str(SCSA_DB),
        "-i", str(csv_path),
        "-s", "scanpy",
        "-o", str(output_path),
        "-f", str(params["foldchange"]),
        "-p", str(params["pvalue"]),
        "-g", params["species"],
        "-k", params["tissue"],
        "-T", "normal",
        "-t", "cellmarker",
        "-m", "txt",
    ]
    if params.get("gensymbol", True):
        cmd.append("-E")
    logger.info("Running SCSA: %s", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(SCSA_DIR))
    if res.returncode != 0:
        logger.error("SCSA failed: %s", res.stderr)
        raise RuntimeError(f"SCSA exited {res.returncode}")
    return output_path


def map_predictions_to_cells(scsa_result_file, adata, cluster_col, annotation_key):
    """Map cluster-level SCSA predictions to cells (top Z-score per cluster)."""
    if not Path(scsa_result_file).exists() or Path(scsa_result_file).stat().st_size == 0:
        logger.warning("Empty SCSA result — all 'Unknown'")
        return pd.DataFrame(
            {
                "sample_idx": adata.obs.index,
                "true_labels": adata.obs[annotation_key].values,
                "predicted_labels": "Unknown",
            }
        )
    scsa = pd.read_csv(scsa_result_file, sep="\t")
    cluster_pred = {}
    for cluster in scsa["Cluster"].unique():
        cd = scsa[scsa["Cluster"] == cluster].copy()
        cd["Z-score"] = pd.to_numeric(cd["Z-score"], errors="coerce")
        cd = cd.dropna(subset=["Z-score"])
        if len(cd):
            cluster_pred[str(cluster)] = cd.loc[cd["Z-score"].idxmax()]["Cell Type"]
    rows = []
    for idx, cluster in enumerate(adata.obs[cluster_col]):
        rows.append(
            {
                "sample_idx": adata.obs.index[idx],
                "true_labels": adata.obs[annotation_key].iloc[idx],
                "predicted_labels": cluster_pred.get(str(cluster), "Unknown"),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text())
    params = spec["params"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    adata = ad.read_h5ad(args.input)
    marker_csv = out / "markers.csv"
    adata, cluster_col = create_marker_csv(
        adata,
        marker_csv,
        cluster_col=params["cluster_col"],
        resolution=params["resolution"],
        n_top_genes=params["n_top_genes"],
    )
    scsa_out = out / "scsa_result.txt"
    run_scsa(marker_csv, scsa_out, params)

    for label in spec["bio_label_list"]:
        if label not in adata.obs.columns:
            logger.warning("Label %r not in obs; skipping", label)
            continue
        preds = map_predictions_to_cells(scsa_out, adata, cluster_col, label)
        # Optional calmate harmonisation could add *_mapped columns here.
        preds.to_parquet(out / f"predictions_{label}.parquet", index=False)
        logger.info("Wrote predictions_%s.parquet (%d cells)", label, len(preds))


if __name__ == "__main__":
    main()
