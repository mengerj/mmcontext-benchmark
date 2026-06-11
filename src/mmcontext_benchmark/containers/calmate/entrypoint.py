#!/usr/bin/env python
"""In-container entrypoint for calmate label harmonisation.

Maps a SCSA predictions table's free-text ``predicted_labels`` and
``true_labels`` to Cell Ontology terms so they can be compared fairly, writing
``predicted_labels_mapped`` / ``true_labels_mapped`` columns back.

Ports ``mmcontext.embed.scsa_utils.harmonize_labels`` — minus the venv lookup,
which the container replaces — and keeps its review semantics:

* ``calmate map`` records candidate mappings in a **persistent store**
  (bind-mounted from the host so reviews survive across runs).
* If the store has *unreviewed* mappings, harmonisation stops and a status file
  asks for a one-time manual review (``calmate --store <store> review``); the
  predictions table is left unmapped.
* Once reviewed, ``calmate apply`` writes the ``*_mapped`` columns.

Status is written as JSON to ``--status`` with ``{"status": "ok" | "needs_review"
| "failed", ...}`` so the host adapter can react without parsing logs.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("calmate-entrypoint")

REVIEWED_TRUE = {"true", "1", "yes"}


def _run(args: list[str], label: str) -> tuple[bool, str]:
    cmd = ["calmate", *args]
    logger.info("calmate %s: %s", label, " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    out = (res.stdout or "") + (res.stderr or "")
    for line in out.strip().splitlines():
        logger.info("calmate[%s]: %s", label, line)
    return res.returncode == 0, out.strip()


def _count_unreviewed(store: Path) -> int:
    if not store.exists():
        return 0
    try:
        df = pd.read_csv(store)
    except Exception:
        return 1  # be conservative
    if "reviewed" not in df.columns:
        return 0
    mask = df["reviewed"].astype(str).str.strip().str.lower().isin(REVIEWED_TRUE)
    return int((~mask).sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--status", required=True)
    args = ap.parse_args()

    pred_path = Path(args.predictions)
    out_path = Path(args.out)
    store = Path(args.store)
    status_path = Path(args.status)
    store.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(pred_path)
    work_csv = out_path.with_suffix(".calmate_in.csv")
    df.to_csv(work_csv, index=False)
    store_arg = ["--store", str(store)]
    cache_arg = ["--cache-dir", args.cache] if args.cache else []

    def write_status(payload: dict) -> None:
        status_path.write_text(json.dumps(payload, indent=2))

    # 1) map predicted + true labels into the persistent store.
    ok, out = _run(
        [*store_arg, "map", str(work_csv), "-c", "predicted_labels", "-o", f"scsa:{args.dataset}", *cache_arg],
        "map predicted",
    )
    if not ok:
        write_status({"status": "failed", "step": "map predicted", "message": out})
        return
    ok, out = _run(
        [*store_arg, "map", str(work_csv), "-c", "true_labels", "-o", f"ground_truth:{args.dataset}", *cache_arg],
        "map true",
    )
    if not ok:
        write_status({"status": "failed", "step": "map true", "message": out})
        return

    # 2) gate on manual review.
    n_unreviewed = _count_unreviewed(store)
    if n_unreviewed > 0:
        logger.warning("%d mapping(s) need review — leaving predictions unmapped", n_unreviewed)
        write_status(
            {
                "status": "needs_review",
                "n_unreviewed": n_unreviewed,
                "store": str(store),
                "review_hint": f"calmate --store {store} review",
            }
        )
        return

    # 3) apply mappings → *_mapped columns.
    inter = out_path.with_suffix(".mapped_pred.csv")
    ok, out = _run(
        [*store_arg, "apply", str(work_csv), "-c", "predicted_labels", "-o", str(inter), "--all"], "apply predicted"
    )
    if not ok:
        write_status({"status": "failed", "step": "apply predicted", "message": out})
        return
    final = out_path.with_suffix(".harmonized.csv")
    ok, out = _run([*store_arg, "apply", str(inter), "-c", "true_labels", "-o", str(final), "--all"], "apply true")
    if not ok:
        write_status({"status": "failed", "step": "apply true", "message": out})
        return

    mapped = pd.read_csv(final)
    mapped.to_parquet(out_path, index=False)
    for tmp in (work_csv, inter, final):
        Path(tmp).unlink(missing_ok=True)
    write_status({"status": "ok", "n_unreviewed": 0})
    logger.info("Wrote harmonised predictions → %s", out_path)


if __name__ == "__main__":
    main()
