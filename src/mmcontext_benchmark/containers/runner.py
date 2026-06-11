"""Run external tools inside containers.

Per the design decision "container per tool", each competitor model
(CellWhisperer, SCSA) ships as its own image with its dependencies frozen
inside. The host-side adapter prepares an input directory, calls
:class:`ContainerRunner` to execute the image's entrypoint with that directory
bind-mounted, then reads the produced artifacts back. This replaces the old
per-tool venv + ``subprocess`` + interpreter-path approach.

Both Docker and Apptainer/Singularity are supported (set ``engine`` in the
benchmark ``settings.container`` config), so the same images run on a laptop
(Docker) and on a SLURM cluster (Apptainer), which usually disallows the Docker
daemon.
"""

from __future__ import annotations

import logging
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class ContainerConfig:
    """Container execution settings (from ``settings.container`` in YAML)."""

    engine: str = "docker"  # "docker" | "apptainer" | "singularity"
    gpus: str | None = None  # e.g. "all" (docker) — ignored if engine has no GPU flag
    images: dict[str, str] = field(default_factory=dict)  # kind -> image ref / .sif path
    build_context: str | None = None  # dir holding the per-tool Dockerfiles
    extra_args: list[str] = field(default_factory=list)

    @classmethod
    def from_cfg(cls, cfg) -> ContainerConfig:
        from mmcontext_benchmark.adapters.base import _to_plain_dict

        d = _to_plain_dict(cfg) if cfg is not None else {}
        return cls(
            engine=d.get("engine", "docker"),
            gpus=d.get("gpus"),
            images=dict(d.get("images") or {}),
            build_context=d.get("build_context"),
            extra_args=list(d.get("extra_args") or []),
        )


class ContainerRunner:
    """Execute a command inside a container image with host directories mounted."""

    def __init__(self, config: ContainerConfig) -> None:
        self.config = config

    def image_for(self, kind: str) -> str:
        """Resolve the image reference / .sif path for an adapter *kind*."""
        try:
            return self.config.images[kind]
        except KeyError:
            raise KeyError(
                f"No container image configured for kind {kind!r}. "
                f"Set settings.container.images.{kind} in your config."
            ) from None

    def run(
        self,
        kind: str,
        command: list[str],
        *,
        binds: dict[str | Path, str],
        env: dict[str, str] | None = None,
        workdir: str | None = None,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess:
        """Run *command* inside the image for *kind*.

        Parameters
        ----------
        kind : str
            Adapter kind, used to resolve the image.
        command : list[str]
            Command + args to execute *inside* the container.
        binds : dict
            Host path -> container path mounts.
        env : dict, optional
            Environment variables to set inside the container.
        workdir : str, optional
            Working directory inside the container.
        timeout : int, optional
            Seconds before the run is killed.
        """
        image = self.image_for(kind)
        engine = self.config.engine
        if engine == "docker":
            argv = self._docker_argv(image, command, binds, env, workdir)
        elif engine in ("apptainer", "singularity"):
            argv = self._apptainer_argv(image, command, binds, env, workdir)
        else:
            raise ValueError(f"Unknown container engine {engine!r}")

        logger.info("Running container (%s): %s", engine, " ".join(shlex.quote(a) for a in argv))
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        if result.returncode != 0:
            logger.error("Container run failed (%d).\nstdout:\n%s\nstderr:\n%s", result.returncode, result.stdout, result.stderr)
            raise RuntimeError(f"Container for kind {kind!r} exited with {result.returncode}")
        logger.debug("Container stdout:\n%s", result.stdout)
        return result

    # ------------------------------------------------------------------
    def _docker_argv(self, image, command, binds, env, workdir):
        argv = ["docker", "run", "--rm"]
        if self.config.gpus:
            argv += ["--gpus", self.config.gpus]
        for host, cont in binds.items():
            argv += ["-v", f"{Path(host).resolve()}:{cont}"]
        for k, v in (env or {}).items():
            argv += ["-e", f"{k}={v}"]
        if workdir:
            argv += ["-w", workdir]
        argv += self.config.extra_args
        argv.append(image)
        argv += command
        return argv

    def _apptainer_argv(self, image, command, binds, env, workdir):
        argv = [self.config.engine, "exec"]
        if self.config.gpus:
            argv += ["--nv"]  # apptainer GPU flag
        for host, cont in binds.items():
            argv += ["--bind", f"{Path(host).resolve()}:{cont}"]
        for k, v in (env or {}).items():
            argv += ["--env", f"{k}={v}"]
        if workdir:
            argv += ["--pwd", workdir]
        argv += self.config.extra_args
        argv.append(image)
        argv += command
        return argv
