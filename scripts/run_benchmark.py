"""Hydra entrypoint: embed (+ predict) then evaluate, across a model/dataset grid.

Usage (from the repo root)::

    python scripts/run_benchmark.py                      # full grid from defaults
    python scripts/run_benchmark.py models=mmcontext_only stage=embed
    python scripts/run_benchmark.py stage=eval           # eval only (artifacts exist)

The config composes a ``datasets`` list and a ``models`` list (see ``conf/``).
mmcontext models need no ``kind`` (auto-detected old vs new); external tools
declare ``kind: scsa`` / ``kind: cellwhisperer`` and are run in their containers.
"""

from __future__ import annotations

import logging
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf

from mmcontext_benchmark.adapters.registry import resolve_kind
from mmcontext_benchmark.collect import collect_metrics
from mmcontext_benchmark.embed.orchestrate import run_benchmark_embed, specs_from_cfg
from mmcontext_benchmark.eval.pipeline import run_eval

logger = logging.getLogger(__name__)

# Third-party loggers that spam INFO (e.g. httpx logs every HF range request as
# "206 Partial Content" while datasets download). Quieted to WARNING.
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "huggingface_hub", "filelock", "fsspec")


def _quiet_noisy_loggers() -> None:
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


@hydra.main(version_base=None, config_path="../conf", config_name="benchmark")
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    _quiet_noisy_loggers()
    datasets, models = specs_from_cfg(cfg)
    settings = OmegaConf.to_container(cfg.settings, resolve=True)
    embed = OmegaConf.to_container(cfg.embed, resolve=True)
    eval_cfg = OmegaConf.to_container(cfg.get("eval", {}), resolve=True)
    stage = cfg.get("stage", "all")

    # Optionally skip whole adapter kinds (e.g. run models=all but skip the
    # container-backed externals while iterating): settings.skip_kinds=[scsa,cellwhisperer]
    skip_kinds = set(settings.get("skip_kinds") or [])
    if skip_kinds:
        kept = [m for m in models if resolve_kind(m) not in skip_kinds]
        dropped = [m.name for m in models if resolve_kind(m) in skip_kinds]
        if dropped:
            logger.info("Skipping kinds %s → dropped models: %s", sorted(skip_kinds), dropped)
        models = kept

    if stage in ("all", "embed"):
        run_benchmark_embed(datasets, models, settings=settings, embed=embed)

    if stage in ("all", "eval"):
        combined = run_eval(
            datasets,
            models,
            input_root=Path(settings["computation_root"]),
            final_root=Path(settings["final_root"]),
            suite=tuple(eval_cfg.get("suite", ["LabelSimilarity"])),
            eval_cfg=eval_cfg,
        )
        if stage == "all" and not combined.empty:
            collect = eval_cfg.get("collect", {})
            collect_metrics(
                eval_root=settings["final_root"],
                output_dir=collect.get("output_dir", str(Path(settings["final_root"]) / "collected")),
                metrics=collect.get("metrics"),
                model_order=[m.name for m in models],
                display_names={m.name: (m.displayed_name or m.name) for m in models},
            )


if __name__ == "__main__":
    main()
